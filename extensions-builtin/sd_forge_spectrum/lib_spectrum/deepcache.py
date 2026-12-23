"""DeepCache (CVPR 2024) shallow-branch / deep-trunk caching for SDXL & SD UNets.

On cached denoising steps, ``IntegratedUNet2DConditionModel.forward`` executes
only the ``depth`` shallowest encoder (``input_blocks[:depth]``) and decoder
(``output_blocks[-depth:]``) blocks plus ``out`` at the exact current timestep,
reusing the cached deep trunk feature from ``input_blocks[depth:] -> middle_block
-> output_blocks[:-depth]`` (which holds all heavy SDXL attention blocks).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import torch

from lib_spectrum.modes import restore_history_tensor, should_offload_history, store_history_tensor

DEEPCACHE_OPT_KEY = "_remi_deepcache"


def is_deepcache_unet(dit) -> bool:
    """True when ``dit`` exposes a symmetric UNet encoder/middle/decoder hierarchy."""

    if dit is None:
        return False
    in_blocks = getattr(dit, "input_blocks", None)
    out_blocks = getattr(dit, "output_blocks", None)
    return (
        hasattr(dit, "middle_block")
        and in_blocks is not None
        and out_blocks is not None
        and len(in_blocks) >= 3
        and len(in_blocks) == len(out_blocks)
    )


def default_branch_depth(dit) -> int:
    """Default shallow branch depth (3 for 9-block SDXL, skipping all attention blocks)."""

    n_blocks = len(dit.input_blocks)
    return max(1, min(3, n_blocks // 3))


@dataclass
class _TrunkEntry:
    trunk: torch.Tensor
    shape: tuple[int, ...]
    dtype: torch.dtype


class DeepCacheController:
    """Per-branch cached deep-trunk store for UNet DeepCache steps."""

    def __init__(self, *, depth: int) -> None:
        self.depth = max(1, int(depth))
        self.entries: dict[Hashable, _TrunkEntry] = {}
        self.hits = 0
        self.misses = 0

    def reset(self) -> None:
        self.entries.clear()
        self.hits = 0
        self.misses = 0

    def drop_branches(self, keys: Sequence[Hashable] | None = None) -> None:
        if keys is None:
            self.entries.clear()
            return
        for key in keys:
            self.entries.pop(key, None)

    def tracked_keys(self) -> set[Hashable]:
        return set(self.entries)

    def step(
        self,
        state,
        *,
        actual_forward: Callable,
        model_function: Callable,
        args: dict,
        capture_module=None,
        fast_forward=None,
        keys: Sequence[Hashable],
        compatible: bool,
        new_step: bool,
        branch_step: bool,
    ) -> torch.Tensor:
        feeds = (new_step or branch_step) and compatible and state.feeds_forecasts
        result, hit = run_deepcache_step(
            self,
            actual_forward=actual_forward,
            model_function=model_function,
            args=args,
            keys=keys,
            use_cached=(state.mode == "cached" and compatible),
            feeds=feeds,
        )
        if new_step:
            state.cached_completed(keys) if hit else state.actual_completed()
        return result

    def ready(self, keys: Sequence[Hashable], batch: int) -> bool:
        if not keys or batch % len(keys) != 0:
            return False
        per_branch = batch // len(keys)
        return all((e := self.entries.get(k)) is not None and e.shape[0] == per_branch for k in keys)

    def assemble_trunk(self, keys: Sequence[Hashable], device: torch.device) -> torch.Tensor | None:
        parts: list[torch.Tensor] = []
        expected_tail: tuple[int, ...] | None = None
        for key in keys:
            entry = self.entries.get(key)
            if entry is None:
                return None
            if expected_tail is None:
                expected_tail = entry.shape[1:]
            elif entry.shape[1:] != expected_tail:
                return None
            parts.append(restore_history_tensor(entry.trunk, device))
        return torch.cat(parts, dim=0)

    def record_trunk(self, keys: Sequence[Hashable], trunk: torch.Tensor | None) -> None:
        if trunk is None or not keys or trunk.shape[0] % len(keys) != 0:
            return
        offload = should_offload_history(trunk, slots=max(2, len(keys) * 2))
        for key, chunk in zip(keys, trunk.chunk(len(keys), dim=0)):
            stored = store_history_tensor(chunk, offload_cpu=offload)
            self.entries[key] = _TrunkEntry(trunk=stored, shape=tuple(chunk.shape), dtype=chunk.dtype)


_BLOCKED_PATCHES = ("input_block_patch", "input_block_patch_after_skip", "output_block_patch", "middle_patch", "attn1_patch", "attn2_patch", "attn1_output_patch", "attn2_output_patch")


def _has_blocked_hooks(t_opts: dict) -> bool:
    if t_opts.get("block_modifiers") or t_opts.get("block_inner_modifiers"):
        return True
    patches = t_opts.get("patches") or {}
    patches_replace = t_opts.get("patches_replace") or {}
    return any(k in patches for k in _BLOCKED_PATCHES) or bool(patches_replace.get("attn1") or patches_replace.get("attn2"))


def _eligible_options(args: dict) -> tuple[dict, dict] | None:
    c_orig = args.get("c")
    if not isinstance(c_orig, dict) or c_orig.get("control") is not None:
        return None
    t_opts = dict(c_orig.get("transformer_options") or {})
    return None if _has_blocked_hooks(t_opts) else (c_orig, t_opts)


def run_deepcache_step(
    controller: DeepCacheController,
    *,
    actual_forward: Callable,
    model_function: Callable,
    args: dict,
    keys: Sequence[Hashable],
    use_cached: bool,
    feeds: bool,
) -> tuple[torch.Tensor, bool]:
    """Run one UNet forward step in DeepCache capture or shallow-branch reuse mode."""

    eligible = _eligible_options(args)
    if eligible is None:
        controller.drop_branches(keys)
        return actual_forward(model_function, args), False
    c_orig, t_opts = eligible

    if use_cached and controller.ready(keys, args["input"].shape[0]):
        if (trunk := controller.assemble_trunk(keys, args["input"].device)) is not None:
            payload = {"mode": "reuse", "depth": controller.depth, "trunk": trunk, "used": False}
            t_opts[DEEPCACHE_OPT_KEY] = payload
            out = actual_forward(model_function, {**args, "c": {**c_orig, "transformer_options": t_opts}})
            if payload["used"]:
                controller.hits += 1
                return out, True
            return out, False

    if feeds:
        payload = {"mode": "capture", "depth": controller.depth, "captured": None}
        t_opts[DEEPCACHE_OPT_KEY] = payload
        out = actual_forward(model_function, {**args, "c": {**c_orig, "transformer_options": t_opts}})
        controller.record_trunk(keys, payload["captured"])
    else:
        out = actual_forward(model_function, args)
    controller.misses += 1
    return out, False
