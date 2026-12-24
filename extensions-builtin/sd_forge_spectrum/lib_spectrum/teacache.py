"""Multi-model TeaCache (CVPR 2025) and First-Block Cache (FBCache) for DiTs.

Both modes run zero-weight-quantization cross-step residual reuse on top of
Spectrum's existing pre-head capture seam and ``fast_forward`` head adapter,
covering the DiTs of ``_ARCH_SPECS`` and FLUX.1/2 without modifying per-model
block loops:

- **TeaCache**: intercepts Block 0's pre-hook, measures relative L1 drift of the
  timestep-modulated input (with online self-calibration against true pre-head
  output drift), and on a cache hit exits before Block 0 (0 transformer blocks
  executed), adding the cached residual and running the exact current-timestep
  ``final_layer`` head.
- **FirstBlock**: executes only Block 0, measures relative L1 drift of Block 0's
  output residual ``x_out - x_in``, and on a cache hit exits immediately after
  Block 0 (skipping Blocks 1..N-1), adding the cached deep residual and running
  the exact current-timestep ``final_layer`` head.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from lib_spectrum.modes import restore_history_tensor, should_offload_history, store_history_tensor

_EPS = 1e-6


class _EarlyExitCacheHit(Exception):
    """Internal control-flow signal raised by a Block-0 hook to skip remaining DiT blocks."""

    def __init__(self, feature: torch.Tensor) -> None:
        super().__init__()
        self.feature = feature


@dataclass(frozen=True)
class DiTBlockProbe:
    """Architecture-specific descriptor for Block 0 input/output extraction and target slicing."""

    arch: str
    first_block: nn.Module
    token_slice: str  # "exact" | "head" | "tail"
    img_output_index: int | None  # None when block returns tensor directly
    img_input_key: str | None
    mod_input_key: str | None
    mod_input_index: int


def _unwrap_block(block: nn.Module) -> nn.Module:
    return getattr(block, "_orig_mod", block)


def _first_module(dit: nn.Module, attr: str) -> nn.Module | None:
    blocks = getattr(dit, attr, None)
    if isinstance(blocks, (nn.ModuleList, list, tuple)) and len(blocks) > 0 and isinstance(blocks[0], nn.Module):
        return _unwrap_block(blocks[0])
    return None


_ARCH_SPECS: dict[str, tuple[str, str, str, int | None, str | None, str | None, int]] = {
    "Anima": ("anima", "blocks", "exact", None, None, None, 1),
    "Flux3": ("flux3", "single_blocks", "head", None, None, None, 1),
    "QwenImageTransformer2DModel": ("qwen", "transformer_blocks", "head", 1, "hidden_states", "temb", 3),
    "QwenImage21Transformer2DModel": ("qwen21", "transformer_blocks", "tail", None, None, None, 1),
    "MOSSImage": ("moss", "layers", "head", None, None, None, 1),
    "NextDiT": ("zimage", "layers", "exact", None, None, "adaln_input", 3),
}


def resolve_dit_probe(dit: nn.Module | None) -> DiTBlockProbe | None:
    """Resolve Block 0 and its tensor conventions for explicitly verified DiTs."""

    if dit is None:
        return None
    cls_name = type(dit).__name__
    spec = _ARCH_SPECS.get(cls_name)
    if spec is None and "Flux" in cls_name and cls_name != "Flux3":
        spec = ("flux", "double_blocks", "head", 0, "img", "vec", 2)
    if spec is not None and (blk := _first_module(dit, spec[1])) is not None:
        return DiTBlockProbe(spec[0], blk, spec[2], spec[3], spec[4], spec[5], spec[6])
    return None


def _first_batch_tensor(obj, batch: int) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj if obj.ndim >= 1 and obj.shape[0] == batch else None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if (found := _first_batch_tensor(item, batch)) is not None:
                return found
        return None
    for attr in ("scale", "shift"):
        if (val := getattr(obj, attr, None)) is not None:
            if (found := _first_batch_tensor(val, batch)) is not None:
                return found
    return None


def _extract_block_inputs(probe: DiTBlockProbe, args: tuple, kwargs: dict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    x_in = kwargs.get(probe.img_input_key) if probe.img_input_key else None
    if x_in is None and args:
        x_in = args[0]
    if not isinstance(x_in, torch.Tensor):
        return None, None
    raw_mod = kwargs.get(probe.mod_input_key) if probe.mod_input_key else None
    if raw_mod is None and len(args) > probe.mod_input_index:
        raw_mod = args[probe.mod_input_index]
    mod_t = _first_batch_tensor(raw_mod, x_in.shape[0])
    # Clone detached boundary snapshots so in-place block updates (e.g. MOSS addcmul_)
    # cannot mutate the recorded pre-block input tensor.
    x_snap = x_in.detach().clone()
    mod_snap = x_snap if (mod_t is None or mod_t is x_in) else mod_t.detach().clone()
    return x_snap, mod_snap


def _extract_block_output(probe: DiTBlockProbe, output) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output.detach().clone()
    if isinstance(output, tuple) and probe.img_output_index is not None and len(output) > probe.img_output_index:
        item = output[probe.img_output_index]
        return item.detach().clone() if isinstance(item, torch.Tensor) else None
    return None


def _slice_to_target(tensor: torch.Tensor, target_shape: tuple[int, ...], mode: str) -> torch.Tensor | None:
    if tuple(tensor.shape[1:]) == target_shape[1:]:
        return tensor
    if tensor.ndim == len(target_shape) == 3 and tensor.shape[2] == target_shape[2]:
        target_tokens = target_shape[1]
        if tensor.shape[1] >= target_tokens:
            if mode == "tail":
                return tensor[:, -target_tokens:]
            return tensor[:, :target_tokens]
    return None


def _rel_l1(cur: torch.Tensor, prev: torch.Tensor) -> float:
    cur_f = cur.detach().float()
    prev_f = restore_history_tensor(prev, cur.device).detach().float()
    num = (cur_f - prev_f).abs().mean()
    den = prev_f.abs().mean().clamp_min(_EPS)
    val = float((num / den).cpu().tolist())
    return val if math.isfinite(val) else float("inf")


@dataclass
class _BranchCache:
    residual: torch.Tensor | None = None
    probe: torch.Tensor | None = None
    actual_probe: torch.Tensor | None = None
    last_x_in: torch.Tensor | None = None
    last_feature: torch.Tensor | None = None
    feature_shape: tuple[int, ...] | None = None
    feature_dtype: torch.dtype | None = None
    accumulated: float = 0.0
    consecutive_skips: int = 0
    gain: float = 1.0
    calibrated: bool = False


class BlockCacheController:
    """Unified TeaCache (pre-Block-0 skip) and FirstBlock (post-Block-0 skip) state machine."""

    def __init__(self, *, mode: str, probe: DiTBlockProbe, threshold: float, max_skip: int) -> None:
        if mode not in ("TeaCache", "FirstBlock"):
            raise ValueError(f"Unsupported block cache mode: {mode}")
        self.mode = mode
        self.probe = probe
        self.threshold = max(1e-4, float(threshold))
        self.max_skip = max(1, int(max_skip))
        self.branches: dict[Hashable, _BranchCache] = {}
        self.hits = 0
        self.misses = 0
        self._install_hooks()

    def _install_hooks(self) -> None:
        blk = self.probe.first_block
        if not hasattr(blk, "_remi_block_cache_local"):
            blk._remi_block_cache_local = threading.local()
        if not getattr(blk, "_remi_block_cache_hooks_installed", False):
            blk.register_forward_pre_hook(_block0_pre_hook, with_kwargs=True)
            blk.register_forward_hook(_block0_post_hook)
            blk._remi_block_cache_hooks_installed = True

    def reset(self) -> None:
        self.branches.clear()
        self.hits = 0
        self.misses = 0

    def drop_branches(self, keys: Sequence[Hashable] | None = None) -> None:
        if keys is None:
            self.branches.clear()
            return
        for key in keys:
            self.branches.pop(key, None)

    def tracked_keys(self) -> set[Hashable]:
        return set(self.branches)

    def ready(self, _keys: Sequence[Hashable], _batch: int = 0) -> bool:
        return False

    @staticmethod
    def _is_clean_call(args: dict) -> bool:
        c_dict = args.get("c") or {}
        if c_dict.get("control") is not None:
            return False
        t_opts = c_dict.get("transformer_options") or {}
        if t_opts.get("patches_replace", {}).get("dit"):
            return False
        patches = t_opts.get("patches")
        return not (isinstance(patches, dict) and any(patches.values()))

    def step(
        self,
        state,
        *,
        actual_forward: Callable,
        model_function: Callable,
        args: dict,
        capture_module: nn.Module,
        fast_forward: Callable,
        keys: Sequence[Hashable],
        compatible: bool,
        new_step: bool,
        branch_step: bool,
    ) -> torch.Tensor:
        clean = self._is_clean_call(args)
        if not clean:
            self.drop_branches(keys)
        is_branch_call = new_step or branch_step
        allow_skip = clean and compatible and is_branch_call and state.step >= state.warmup_steps and not state.forecasting_ended
        feeds = clean and is_branch_call and compatible and state.feeds_forecasts
        result, hit = run_block_cached_step(
            self,
            actual_forward=actual_forward,
            model_function=model_function,
            args=args,
            state=state,
            capture_module=capture_module,
            fast_forward=fast_forward,
            keys=keys,
            allow_skip=allow_skip,
            feeds=feeds,
        )
        if new_step:
            state.mode = "cached" if hit else "actual"
            state.log_step()
            state.cached_completed(keys) if hit else state.actual_completed()
        return result

    def _entry_reusable(self, entry: _BranchCache | None, x_chunk: torch.Tensor, p_chunk: torch.Tensor) -> bool:
        return (
            entry is not None
            and entry.residual is not None
            and entry.probe is not None
            and entry.feature_shape is not None
            and entry.consecutive_skips < self.max_skip
            and entry.probe.shape == p_chunk.shape
            and _slice_to_target(x_chunk, entry.feature_shape, self.probe.token_slice) is not None
        )

    def _branch_drift(self, key: Hashable, x_chunk: torch.Tensor, p_chunk: torch.Tensor) -> float | None:
        entry = self.branches.get(key)
        if not self._entry_reusable(entry, x_chunk, p_chunk):
            return None
        assert entry is not None and entry.probe is not None
        scaled = _rel_l1(p_chunk, entry.probe) * entry.gain
        if self.mode == "TeaCache" and entry.last_x_in is not None and entry.last_x_in.shape == x_chunk.shape:
            scaled = max(scaled, _rel_l1(x_chunk, entry.last_x_in))
        return scaled if (entry.accumulated + scaled) < self.threshold else None

    def _can_reuse(self, keys: Sequence[Hashable], x_base: torch.Tensor, probe_tensor: torch.Tensor) -> tuple[bool, list[float]]:
        n = len(keys)
        if x_base.shape[0] % n != 0 or probe_tensor.shape[0] % n != 0:
            return False, []
        drifts: list[float] = []
        for key, x_chunk, p_chunk in zip(keys, x_base.chunk(n, dim=0), probe_tensor.chunk(n, dim=0)):
            if (scaled := self._branch_drift(key, x_chunk, p_chunk)) is None:
                return False, []
            drifts.append(scaled)
        return True, drifts

    def _reconstruct(self, keys: Sequence[Hashable], x_base: torch.Tensor, probe_tensor: torch.Tensor, drifts: list[float]) -> torch.Tensor:
        out_chunks: list[torch.Tensor] = []
        for key, x_chunk, p_chunk, scaled in zip(keys, x_base.chunk(len(keys), dim=0), probe_tensor.chunk(len(keys), dim=0), drifts):
            entry = self.branches[key]
            assert entry.residual is not None and entry.feature_shape is not None
            sliced = _slice_to_target(x_chunk, entry.feature_shape, self.probe.token_slice)
            assert sliced is not None
            res = restore_history_tensor(entry.residual, sliced.device)
            feat = sliced.to(entry.feature_dtype or res.dtype) + res.to(entry.feature_dtype or res.dtype)
            out_chunks.append(feat)
            entry.accumulated += scaled
            entry.consecutive_skips += 1
            entry.probe = p_chunk.detach().clone()
            if self.mode == "TeaCache":
                offload = should_offload_history(x_chunk, slots=2)
                entry.last_x_in = store_history_tensor(x_chunk, offload_cpu=offload)
        self.hits += 1
        return torch.cat(out_chunks, dim=0)

    def _update_branch_entry(self, key: Hashable, x_chunk: torch.Tensor, p_chunk: torch.Tensor, f_chunk: torch.Tensor, *, offload: bool) -> None:
        sliced = _slice_to_target(x_chunk, tuple(f_chunk.shape), self.probe.token_slice)
        if sliced is None:
            return
        entry = self.branches.setdefault(key, _BranchCache())
        # Measure input and output drift over the exact same actual-to-actual interval
        if entry.actual_probe is not None and entry.last_feature is not None:
            if entry.actual_probe.shape == p_chunk.shape and entry.last_feature.shape == f_chunk.shape:
                d_in = _rel_l1(p_chunk, entry.actual_probe)
                d_out = _rel_l1(f_chunk, entry.last_feature)
                if d_in > 1e-4 and math.isfinite(d_out):
                    raw_gain = max(0.01, min(10.0, d_out / d_in))
                    entry.gain = (0.5 * entry.gain + 0.5 * raw_gain) if entry.calibrated else raw_gain
                    entry.calibrated = True
        residual = f_chunk.detach() - sliced.detach().to(f_chunk.dtype)
        entry.residual = store_history_tensor(residual, offload_cpu=offload)
        entry.last_feature = store_history_tensor(f_chunk, offload_cpu=offload)
        entry.last_x_in = store_history_tensor(x_chunk, offload_cpu=offload) if self.mode == "TeaCache" else None
        probe_snap = p_chunk.detach().clone()
        entry.probe = probe_snap
        entry.actual_probe = probe_snap
        entry.feature_shape = tuple(f_chunk.shape)
        entry.feature_dtype = f_chunk.dtype
        entry.accumulated = 0.0
        entry.consecutive_skips = 0

    def record_actual(
        self,
        keys: Sequence[Hashable],
        x_base: torch.Tensor | None,
        probe_tensor: torch.Tensor | None,
        pre_head_feature: torch.Tensor | None,
    ) -> None:
        self.misses += 1
        n = len(keys)
        if x_base is None or probe_tensor is None or pre_head_feature is None or n == 0:
            return
        if x_base.shape[0] % n != 0 or probe_tensor.shape[0] % n != 0 or pre_head_feature.shape[0] % n != 0:
            return
        offload = should_offload_history(pre_head_feature, slots=max(2, n * 2))
        for key, x_chunk, p_chunk, f_chunk in zip(keys, x_base.chunk(n, dim=0), probe_tensor.chunk(n, dim=0), pre_head_feature.chunk(n, dim=0)):
            self._update_branch_entry(key, x_chunk, p_chunk, f_chunk, offload=offload)


@dataclass
class _ActiveBlockCall:
    controller: BlockCacheController
    keys: Sequence[Hashable]
    allow_skip: bool
    x_in: torch.Tensor | None = None
    mod_in: torch.Tensor | None = None
    x_out: torch.Tensor | None = None
    probe_out: torch.Tensor | None = None


def _is_prefill_call(probe: DiTBlockProbe, args: tuple, kwargs: dict) -> bool:
    """True for one-shot prefix / reference KV prefill calls (Qwen-2.1, MOSS-Image)."""

    if kwargs.get("kv_out") is not None:
        return True
    return probe.arch == "moss" and len(args) >= 7 and args[6] is not None


def _block0_pre_hook(module: nn.Module, args: tuple, kwargs: dict) -> None:
    local = getattr(module, "_remi_block_cache_local", None)
    call: _ActiveBlockCall | None = getattr(local, "call", None)
    if call is None or call.x_in is not None or _is_prefill_call(call.controller.probe, args, kwargs):
        return
    ctrl = call.controller
    x_in, mod_in = _extract_block_inputs(ctrl.probe, args, kwargs)
    call.x_in = x_in
    call.mod_in = mod_in
    if ctrl.mode == "TeaCache" and call.allow_skip and x_in is not None and mod_in is not None:
        ok, drifts = ctrl._can_reuse(call.keys, x_in, mod_in)
        if ok:
            raise _EarlyExitCacheHit(ctrl._reconstruct(call.keys, x_in, mod_in, drifts))


def _block0_post_hook(module: nn.Module, _args: tuple, output) -> None:
    local = getattr(module, "_remi_block_cache_local", None)
    call: _ActiveBlockCall | None = getattr(local, "call", None)
    if call is None or call.x_in is None or call.x_out is not None:
        return
    ctrl = call.controller
    if ctrl.mode != "FirstBlock":
        return
    x_out = _extract_block_output(ctrl.probe, output)
    call.x_out = x_out
    if x_out is None or x_out.shape != call.x_in.shape:
        return
    res0 = x_out - call.x_in
    call.probe_out = res0
    if call.allow_skip:
        ok, drifts = ctrl._can_reuse(call.keys, x_out, res0)
        if ok:
            raise _EarlyExitCacheHit(ctrl._reconstruct(call.keys, x_out, res0, drifts))


def run_block_cached_step(
    controller: BlockCacheController,
    *,
    actual_forward: Callable,
    model_function: Callable,
    args: dict,
    state,
    capture_module: nn.Module,
    fast_forward: Callable,
    keys: Sequence[Hashable],
    allow_skip: bool,
    feeds: bool,
) -> tuple[torch.Tensor, bool]:
    """Run one denoising call with TeaCache or FirstBlock early-exit residual caching.

    Returns ``(denoised_output, was_cache_hit)``.
    """

    call = _ActiveBlockCall(controller=controller, keys=keys, allow_skip=allow_skip)
    blk_local = controller.probe.first_block._remi_block_cache_local
    cap_local = capture_module._forge_spectrum_local
    blk_local.call = call
    cap_local.state = state if feeds else None
    state.captured_feature = None
    try:
        result = actual_forward(model_function, args)
        captured = state.captured_feature
    except _EarlyExitCacheHit as hit:
        result = fast_forward(args["timestep"], args["input"], hit.feature, args.get("c"))
        return result, True
    finally:
        blk_local.call = None
        cap_local.state = None
        state.captured_feature = None

    if feeds:
        if controller.mode == "TeaCache":
            controller.record_actual(keys, call.x_in, call.mod_in, captured)
        else:
            controller.record_actual(keys, call.x_out, call.probe_out, captured)
    return result, False
