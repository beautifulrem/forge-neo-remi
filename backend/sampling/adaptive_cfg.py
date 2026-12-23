"""Universal Adaptive Unconditional CFG Caching (FasterCache) for diffusion sampling.

Skips redundant unconditional branch evaluations during Classifier-Free Guidance
(``cond_scale > 1``) once the guidance residual ``delta = cond - uncond`` stabilizes,
reconstructing ``uncond_pred = cond_pred - delta_est`` with FasterCache 2D spatial
Fourier frequency-weighted residual compensation (preserving high-frequency details
while cutting model forward batch size in half on cached steps).

Works across all CFG-guided model families with **zero model-weight quantization**:
Anima, SDXL, Qwen-Image v1/2.1, MOSS-Image, Z-Image Base, and FLUX with CFG.

Opt-in via :func:`attach_adaptive_cfg_cache` or ``REMI_ADAPTIVE_CFG_CACHE=1``;
explicit kill switch ``REMI_ADAPTIVE_CFG_CACHE=0``.
"""

from __future__ import annotations

import math
import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch

from backend.nn._cache import tensor_version
from backend.sampling.condition import valid_src_sig

_MODEL_OPTIONS_KEY = "remi_adaptive_cfg_cache"
_RUN_OWNER_KEY = "_remi_adaptive_cfg_run_owner"
_RUN_CACHES: dict[int, tuple[weakref.ref[Any], AdaptiveCFGCache, int | None]] = {}


def adaptive_cfg_env_mode() -> str:
    """Return ``"0"`` (forced off), ``"1"`` (env opt-in), or ``"auto"`` (explicit attach only)."""

    raw = os.environ.get("REMI_ADAPTIVE_CFG_CACHE", "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return "0"
    if raw in ("1", "true", "on", "yes"):
        return "1"
    return "auto"


@dataclass(frozen=True)
class AdaptiveCFGCacheConfig:
    """Configuration for FasterCache-style unconditional branch caching."""

    enabled: bool = True
    warmup_steps: int = 3
    cooldown_steps: int = 2
    max_consecutive: int = 2
    drift_thresh: float = 0.20
    high_freq_boost: float = 0.12
    freq_cutoff: float = 0.25
    cpu_offload: bool = False


@dataclass(frozen=True)
class _StepToken:
    skipped: bool
    step_idx: int
    total_steps: int | None
    sigma: float
    shape: tuple[int, ...]
    cond_sig: tuple[Any, ...]
    model_epoch: tuple[Any, ...]
    reset_needed: bool


def _rel_l1(a: torch.Tensor, b: torch.Tensor, ref_scale: torch.Tensor | None = None) -> float:
    af, bf = a.float(), b.float()
    denom = float(bf.abs().mean().item())
    if ref_scale is not None:
        denom = max(denom, 0.25 * float(ref_scale.float().abs().mean().item()))
    if denom < 1e-6:
        return 0.0 if float((af - bf).abs().mean().item()) < 1e-6 else 1.0
    return float((af - bf).abs().mean().item()) / denom


_UNSUPPORTED_COND_KEYS = ("area", "mask", "control", "batch_indices", "hooks", "gligen", "timestep_start", "timestep_end")


def _cond_is_simple(items: list[dict] | None) -> bool:
    if not items or len(items) != 1:
        return False
    entry = items[0]
    if not isinstance(entry, dict):
        return False
    return not any(k in entry for k in _UNSUPPORTED_COND_KEYS)


def _tensor_id(obj: Any) -> Any:
    tensor = obj if isinstance(obj, torch.Tensor) else getattr(obj, "cond", None)
    if not isinstance(tensor, torch.Tensor):
        return None
    src_sig = valid_src_sig(tensor)
    if src_sig is not None:
        return ("src", src_sig[1])
    ver = tensor_version(tensor)
    if ver >= 0:
        return ("ref", id(tensor), int(tensor.data_ptr()), tuple(tensor.shape), tensor.dtype, ver)
    # Inference tensors (torch.inference_mode()) do not track _version; compare exact contents
    return ("inf", tensor)


def _cond_fingerprint(cond: list[dict] | None, uncond: list[dict] | None) -> tuple[Any, ...]:
    sig: list[Any] = []
    for items in (cond, uncond):
        entry = items[0] if items else {}
        mc = entry.get("model_conds")
        mapping: dict[Any, Any] = mc if isinstance(mc, dict) else entry
        pairs = []
        for k, v in sorted(mapping.items()):
            tid = _tensor_id(v)
            if tid is not None:
                pairs.append((k, tid))
        sig.append(tuple(pairs))
    return tuple(sig)


def _sig_item_equal(pv: Any, cv: Any) -> bool:
    if pv[0] != cv[0]:
        return False
    if pv[0] != "inf":
        return bool(pv == cv)
    pt, ct = pv[1], cv[1]
    return pt.shape == ct.shape and pt.dtype == ct.dtype and pt.device == ct.device and torch.equal(pt, ct)


def _sigs_equal(prev_sig: tuple[Any, ...], cur_sig: tuple[Any, ...]) -> bool:
    if len(prev_sig) != len(cur_sig):
        return False
    for p_branch, c_branch in zip(prev_sig, cur_sig, strict=True):
        if len(p_branch) != len(c_branch):
            return False
        if not all(pk == ck and _sig_item_equal(pv, cv) for (pk, pv), (ck, cv) in zip(p_branch, c_branch, strict=True)):
            return False
    return True


def _snapshot_sig(sig: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(
        tuple((k, ("inf", v[1].detach().clone()) if v[0] == "inf" else v) for k, v in branch)
        for branch in sig
    )


def _resolve_step_info(timestep: torch.Tensor, model_options: dict) -> tuple[int | None, int | None, float]:
    sigma = float(timestep.reshape(-1)[0].item()) if timestep.numel() > 0 else 0.0
    opts = model_options.get("transformer_options") or {}
    sigmas = opts.get("sampling_sigmas")
    if not isinstance(sigmas, torch.Tensor) or sigmas.numel() < 2:
        return None, None, sigma
    total = int(sigmas.numel()) - 1
    diffs = (sigmas.detach().float().cpu() - sigma).abs()
    idx = int(torch.argmin(diffs).item())
    return min(idx, max(0, total - 1)), total, sigma


def _build_low_freq_mask(h: int, w: int, cutoff: float, device: torch.device) -> torch.Tensor:
    fy = torch.fft.fftfreq(h, device=device)
    fx = torch.fft.rfftfreq(w, device=device)
    radius_sq = fy[:, None].pow(2) + fx[None, :].pow(2)
    return radius_sq <= float(cutoff * cutoff)


def frequency_compensate_delta(
    delta: torch.Tensor,
    *,
    high_freq_boost: float,
    freq_cutoff: float,
    progress: float,
    mask_cache: dict[tuple[int, int, float, str], torch.Tensor] | None = None,
) -> torch.Tensor:
    """FasterCache 2D Fourier frequency-weighted compensation for cached CFG delta ``(cond - uncond)``."""

    if high_freq_boost == 0.0 or delta.ndim not in (4, 5) or delta.shape[-2] < 4 or delta.shape[-1] < 4:
        return delta
    h, w = int(delta.shape[-2]), int(delta.shape[-1])
    key = (h, w, float(freq_cutoff), str(delta.device))
    if mask_cache is not None and key in mask_cache:
        low_mask = mask_cache[key]
    else:
        low_mask = _build_low_freq_mask(h, w, freq_cutoff, delta.device)
        if mask_cache is not None:
            if len(mask_cache) >= 8:
                mask_cache.clear()
            mask_cache[key] = low_mask
    df = delta.float()
    spec = torch.fft.rfft2(df)
    low = torch.fft.irfft2(spec * low_mask, s=(h, w))
    high = df - low
    scale_high = 1.0 + float(high_freq_boost) * max(0.0, min(1.0, float(progress)))
    return (low + scale_high * high).to(dtype=delta.dtype)


def _model_epoch(model: Any, model_options: dict) -> tuple[Any, ...]:
    owner = model_options.get(_RUN_OWNER_KEY)
    return (
        id(model) if model is not None else None,
        getattr(model, "current_weight_patches_uuid", None),
        bool(getattr(owner, "_refiner_pass", False)),
    )


def _options_allow_cfg_cache(model_options: dict) -> bool:
    if model_options.get("disable_cfg1_optimization", False):
        return False
    if "sampler_cfg_function" in model_options or model_options.get("sampler_post_cfg_function"):
        return False
    wrapper = model_options.get("model_function_wrapper")
    if wrapper is not None and getattr(wrapper, "__spectrum_cache_safe__", None) is False:
        return False
    t_opts = model_options.get("transformer_options") or {}
    return not t_opts.get("forge_spectrum_force_actual")


class AdaptiveCFGCache:
    """Stateful FasterCache unconditional-branch cache for a sampling run."""

    def __init__(self, config: AdaptiveCFGCacheConfig | None = None):
        self.config = config if config is not None else AdaptiveCFGCacheConfig()
        self._delta: torch.Tensor | None = None
        self._prev_cond: torch.Tensor | None = None
        self._shape: tuple[int, ...] | None = None
        self._cond_sig: tuple[Any, ...] | None = None
        self._model_epoch: tuple[Any, ...] | None = None
        self._last_sigma: float | None = None
        self._last_step_idx: int | None = None
        self._step_counter = 0
        self._consecutive_skips = 0
        self._last_drift = 0.0
        self._force_refresh = False
        self._freq_masks: dict[tuple[int, int, float, str], torch.Tensor] = {}
        self.total_steps_seen = 0
        self.uncond_skipped = 0

    def reset(self) -> None:
        self._delta = None
        self._prev_cond = None
        self._shape = None
        self._cond_sig = None
        self._model_epoch = None
        self._last_sigma = None
        self._last_step_idx = None
        self._step_counter = 0
        self._consecutive_skips = 0
        self._last_drift = 0.0
        self._force_refresh = False
        self._freq_masks.clear()

    def stats(self) -> dict[str, int | float]:
        ratio = self.uncond_skipped / self.total_steps_seen if self.total_steps_seen > 0 else 0.0
        return {
            "total_steps": self.total_steps_seen,
            "uncond_skipped": self.uncond_skipped,
            "skip_ratio": ratio,
        }

    def _store_tensor(self, t: torch.Tensor) -> torch.Tensor:
        detached = t.detach()
        if self.config.cpu_offload and detached.is_cuda:  # pragma: no cover -- CUDA CPU offload
            return detached.to(device="cpu", non_blocking=False)
        return detached.clone()

    def _should_reset(self, x: torch.Tensor, step_idx: int | None, sigma: float) -> bool:
        if self._shape is not None and tuple(x.shape) != self._shape:
            return True
        if step_idx == 0 and self._delta is not None:
            return True
        return self._last_sigma is not None and sigma > self._last_sigma * 1.05 + 1e-6

    def _can_skip(self, step_idx: int, total_steps: int | None) -> bool:
        cfg = self.config
        if self._delta is None or self._force_refresh:
            return False
        if step_idx < cfg.warmup_steps:
            return False
        if total_steps is not None and step_idx >= max(cfg.warmup_steps, total_steps - cfg.cooldown_steps):
            return False
        if self._consecutive_skips >= cfg.max_consecutive:
            return False
        return self._last_drift <= cfg.drift_thresh

    def _is_eligible(self, cond, uncond, cond_scale: float, model_options: dict) -> bool:
        if not self.config.enabled or adaptive_cfg_env_mode() == "0":
            return False
        if uncond is None or cond_scale <= 1.0 or math.isclose(cond_scale, 1.0):
            return False
        return _options_allow_cfg_cache(model_options)

    def before_eval(
        self,
        cond: list[dict] | None,
        uncond: list[dict] | None,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cond_scale: float,
        model_options: dict,
        *,
        model: Any = None,
    ) -> tuple[list[dict] | None, _StepToken | None]:
        """Decide whether to evaluate or skip the unconditional branch on this step."""

        if not self._is_eligible(cond, uncond, cond_scale, model_options):
            return uncond, None
        if not (_cond_is_simple(cond) and _cond_is_simple(uncond)):
            self.reset()
            return uncond, None

        step_idx_opt, total_steps, sigma = _resolve_step_info(timestep, model_options)
        epoch = _model_epoch(model, model_options)
        epoch_changed = self._model_epoch is not None and epoch != self._model_epoch
        reset_needed = epoch_changed or self._should_reset(x, step_idx_opt, sigma)
        cond_sig = _cond_fingerprint(cond, uncond)
        prompt_changed = self._cond_sig is not None and not _sigs_equal(self._cond_sig, cond_sig)
        step_repeated = (not reset_needed) and step_idx_opt is not None and self._last_step_idx == step_idx_opt
        step_idx = step_idx_opt if step_idx_opt is not None else (0 if reset_needed else self._step_counter)
        can_skip = (not reset_needed) and (not prompt_changed) and (not step_repeated) and self._can_skip(step_idx, total_steps)
        token = _StepToken(
            skipped=can_skip,
            step_idx=step_idx,
            total_steps=total_steps,
            sigma=sigma,
            shape=tuple(x.shape),
            cond_sig=cond_sig,
            model_epoch=epoch,
            reset_needed=reset_needed,
        )
        return (None if can_skip else uncond), token

    def _commit_meta(self, token: _StepToken, committed_sig: tuple[Any, ...]) -> None:
        self._shape = token.shape
        self._cond_sig = committed_sig
        self._model_epoch = token.model_epoch
        self._last_sigma = token.sigma
        self._last_step_idx = token.step_idx
        self._step_counter = token.step_idx + 1
        self.total_steps_seen += 1

    def after_eval(self, cond_pred: torch.Tensor, uncond_pred: torch.Tensor, token: _StepToken) -> torch.Tensor:
        """Update cached guidance delta on full steps or reconstruct ``uncond_pred`` on skipped steps."""

        if not token.skipped:
            delta = cond_pred - uncond_pred
            prev_delta_src = None if token.reset_needed else self._delta
            drift = _rel_l1(delta, prev_delta_src.to(device=delta.device, dtype=delta.dtype), ref_scale=cond_pred) if prev_delta_src is not None else 0.0
            stored_delta = self._store_tensor(delta)
            stored_cond = self._store_tensor(cond_pred)
            committed_sig = _snapshot_sig(token.cond_sig)
            if token.reset_needed:
                self.reset()
            self._delta = stored_delta
            self._prev_cond = stored_cond
            self._last_drift = drift
            self._consecutive_skips = 0
            self._force_refresh = False
            self._commit_meta(token, committed_sig)
            return uncond_pred

        assert self._delta is not None
        delta_dev = self._delta.to(device=cond_pred.device, dtype=cond_pred.dtype)
        progress = token.step_idx / max(1, (token.total_steps or (token.step_idx + 1)) - 1)
        delta_est = frequency_compensate_delta(
            delta_dev,
            high_freq_boost=self.config.high_freq_boost,
            freq_cutoff=self.config.freq_cutoff,
            progress=progress,
            mask_cache=self._freq_masks,
        )
        reconstructed = cond_pred - delta_est
        force_refresh = self._force_refresh
        if self._prev_cond is not None:
            cond_drift = _rel_l1(cond_pred, self._prev_cond.to(device=cond_pred.device, dtype=cond_pred.dtype))
            force_refresh = cond_drift > (self.config.drift_thresh * 1.5)
        stored_cond = self._store_tensor(cond_pred)
        committed_sig = self._cond_sig if self._cond_sig is not None else _snapshot_sig(token.cond_sig)
        self._prev_cond = stored_cond
        self._force_refresh = force_refresh
        self._consecutive_skips += 1
        self.uncond_skipped += 1
        self._commit_meta(token, committed_sig)
        return reconstructed


def _select_run_owner(model_options: dict, model: Any) -> Any:
    opts = model_options.get("transformer_options") or {}
    # Prefer sampling_sigmas (per-trajectory lifetime, auto-freed on normal exit or skip)
    for cand in (opts.get("sampling_sigmas"), model_options.get(_RUN_OWNER_KEY), model):
        if cand is None:
            continue
        try:
            weakref.ref(cand)
        except TypeError:
            continue
        return cand
    return None


def _get_or_create_run_cache(owner: Any, cfg: AdaptiveCFGCacheConfig, model_id: int | None) -> AdaptiveCFGCache:
    oid = id(owner)
    entry = _RUN_CACHES.get(oid)
    if entry is not None and entry[0]() is owner and entry[1].config == cfg:
        return entry[1]
    cache = AdaptiveCFGCache(cfg)

    def _evict(dead_ref: weakref.ref[Any], key: int = oid) -> None:
        cur = _RUN_CACHES.get(key)
        if cur is not None and cur[0] is dead_ref:
            _RUN_CACHES.pop(key, None)

    _RUN_CACHES[oid] = (weakref.ref(owner, _evict), cache, model_id)
    return cache


def resolve_cfg_cache(model_options: dict, *, model: Any = None) -> AdaptiveCFGCache | None:
    """Return an attached or env-enabled ``AdaptiveCFGCache`` scoped to the sampling run."""

    mode = adaptive_cfg_env_mode()
    if mode == "0":
        return None
    entry = model_options.get(_MODEL_OPTIONS_KEY)
    if isinstance(entry, AdaptiveCFGCache):
        return entry
    if isinstance(entry, AdaptiveCFGCacheConfig):
        cfg = entry
    elif mode == "1":
        cfg = AdaptiveCFGCacheConfig()
    else:
        return None
    owner = _select_run_owner(model_options, model)
    if owner is None:
        return AdaptiveCFGCache(cfg)
    return _get_or_create_run_cache(owner, cfg, id(model) if model is not None else None)


def run_with_cfg_cache(
    eval_fn: Any,
    model: Any,
    cond: list[dict] | None,
    uncond: list[dict] | None,
    x: torch.Tensor,
    timestep: torch.Tensor,
    cond_scale: float,
    model_options: dict,
    *,
    bypass: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``eval_fn(model, cond, uncond, x, timestep, model_options)`` with optional
    FasterCache unconditional branch caching when attached or enabled via env."""

    if bypass or uncond is None:
        return eval_fn(model, cond, uncond, x, timestep, model_options)
    cfg_cache = resolve_cfg_cache(model_options, model=model)
    if cfg_cache is None:
        return eval_fn(model, cond, uncond, x, timestep, model_options)
    uncond_arg, token = cfg_cache.before_eval(cond, uncond, x, timestep, cond_scale, model_options, model=model)
    cond_pred, uncond_pred = eval_fn(model, cond, uncond_arg, x, timestep, model_options)
    if token is not None:
        try:
            uncond_pred = cfg_cache.after_eval(cond_pred, uncond_pred, token)
        except Exception:
            cfg_cache.reset()
            if token.skipped:
                return eval_fn(model, cond, uncond, x, timestep, model_options)
    return cond_pred, uncond_pred


def release_cfg_cache(model_options: dict | None = None, *, model: Any = None) -> None:
    """Explicitly reset and evict any cached CFG residuals at trajectory exit."""

    opts = model_options if isinstance(model_options, dict) else {}
    entry = opts.get(_MODEL_OPTIONS_KEY)
    if isinstance(entry, AdaptiveCFGCache):
        entry.reset()
    t_opts = opts.get("transformer_options") or {}
    oids = {id(c) for c in (t_opts.get("sampling_sigmas"), opts.get(_RUN_OWNER_KEY), model) if c is not None}
    if model is not None:
        mid = id(model)
        oids.update(k for k, rec in _RUN_CACHES.items() if rec[2] == mid)
    for oid in oids:
        rec = _RUN_CACHES.pop(oid, None)
        if rec is not None:
            rec[1].reset()


def attach_adaptive_cfg_cache(model_patcher: Any, config: AdaptiveCFGCacheConfig | None = None) -> Any:
    """Clone ``model_patcher`` and attach an immutable :class:`AdaptiveCFGCacheConfig`
    so each cloned sampling run gets its own isolated :class:`AdaptiveCFGCache`."""

    cloned = model_patcher.clone()
    cloned.model_options[_MODEL_OPTIONS_KEY] = config if config is not None else AdaptiveCFGCacheConfig()
    return cloned
