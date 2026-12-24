"""Spectrum feature forecasting for Forge Neo's built-in Spectrum panel.

On Anima the cache lives immediately before the DiT ``final_layer``.  Cached
steps still run the timestep embedding, final projection, unpatchify, and the
model's native flow-prediction conversion.  This is intentionally narrower than
caching the whole denoised output: the latter silently reuses stale timestep
semantics.  Other architectures fall back to forecasting the model output, as
upstream Forge Neo's Spectrum does.
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
import weakref
from collections.abc import Hashable, Sequence

import torch

from backend.nn.dit_registry import (
    fast_forward_anima as _fast_forward,  # noqa: F401 -- backward-compat re-export for tests
    match_spectrum_capability,
    resolve_spectrum_capture_module,
)
from lib_spectrum.deepcache import DeepCacheController, default_branch_depth, is_deepcache_unet
from lib_spectrum.modes import (
    FORECAST_MODES,
    MagCacheForecaster,
    MagCacheTracker,
    TaylorSeerForecaster,
    restore_history_tensor,
    should_offload_history,
    store_history_tensor,
)
from lib_spectrum.sea import SeaCalibration, flow_time, l1rel, sea_filter
from lib_spectrum.teacache import BlockCacheController, resolve_dit_probe
from modules import spectrum_force
from modules.anima_support import call_model_wrapper, is_anima_auxiliary_denoiser, process_ref, sigma_value

logger = logging.getLogger("Spectrum")

COMPAT_POLICIES = ("Conservative", "Strict", "Legacy / fastest")


class ChebyshevForecaster:
    """Sliding-window Chebyshev ridge regression with Taylor blending."""

    def __init__(self, degree: int, history_size: int, lam: float, steps: int, weight: float):
        if history_size < degree + 2:
            raise ValueError("Spectrum history size must be at least polynomial degree + 2")
        self.degree = int(degree)
        self.history_size = int(history_size)
        self.lam = float(lam)
        self.steps = max(1, int(steps))
        self.weight = float(weight)
        self.features: list[torch.Tensor] = []
        self.times: list[float] = []
        self.shape = None
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self._acc_buf: torch.Tensor | None = None

    def _tau(self, value):
        return 2.0 * value / self.steps - 1.0

    def _design(self, taus: torch.Tensor) -> torch.Tensor:
        taus = taus.reshape(-1, 1)
        columns = [torch.ones_like(taus)]
        if self.degree > 0:
            columns.append(taus)
        for _ in range(2, self.degree + 1):
            columns.append(2.0 * taus * columns[-1] - columns[-2])
        return torch.cat(columns[: self.degree + 1], dim=1)

    @property
    def ready(self) -> bool:
        return len(self.features) >= max(2, self.degree + 2)

    def update(self, step: int, feature: torch.Tensor) -> None:
        if self.shape is not None and tuple(feature.shape) != self.shape:
            self.clear()
        self.shape = tuple(feature.shape)
        self.device = feature.device
        self.dtype = feature.dtype
        self.features.append(store_history_tensor(feature, offload_cpu=should_offload_history(feature, self.history_size)))
        self.times.append(float(step))
        if len(self.features) > self.history_size:
            del self.features[0]
            del self.times[0]

    @torch.no_grad()
    def predict(self, step: int, out: torch.Tensor | None = None) -> torch.Tensor:
        """The forecast feature at ``step`` in the stored features' dtype,
        written into ``out`` (e.g. a branch's rows of a batched feature) when
        given."""

        if not self.features:
            raise RuntimeError("Spectrum forecast requested before warmup")
        if out is not None and tuple(out.shape) != self.shape:
            raise ValueError(f"Spectrum forecast of shape {self.shape} cannot be written to {tuple(out.shape)}")
        original_dtype = self.features[-1].dtype
        # The ridge system is only (history x degree): solve it on the CPU
        # instead of a dozen tiny GPU kernels plus a readback per branch.
        # In float64: at Regularization 0 the normal matrix's condition
        # number reaches ~1e9 at degree 8, beyond float32's precision.
        times = torch.tensor(self.times, dtype=torch.float64)
        design = self._design(self._tau(times))
        regularizer = self.lam * torch.eye(design.shape[1], dtype=torch.float64)
        normal = design.T @ design + regularizer
        query = torch.tensor([self._tau(float(step))], dtype=torch.float64)
        query_design = self._design(query)
        try:
            factor = torch.linalg.cholesky(normal)
            history_projection = torch.cholesky_solve(design.T, factor)
        except (RuntimeError, torch.linalg.LinAlgError):
            history_projection = torch.linalg.pinv(normal) @ design.T
        weights = (query_design @ history_projection).squeeze(0).tolist()
        # The forecast is a weighted sum of the stored features: the
        # Chebyshev fit and the Taylor extrapolation
        # ``latest + scale * (latest - previous)`` are both linear in them.
        # Blending in this tiny weight space leaves one accumulator as the
        # only feature-sized temporary.
        if len(self.features) >= 2 and self.weight < 1.0:
            dt = max(self.times[-1] - self.times[-2], 1e-8)
            scale = (float(step) - self.times[-1]) / dt
            taylor_share = 1.0 - self.weight
            weights = [self.weight * weight for weight in weights]
            weights[-1] += taylor_share * (1.0 + scale)
            weights[-2] -= taylor_share * scale
        if out is None:
            out = torch.empty(self.shape, dtype=self.dtype or original_dtype, device=self.device or self.features[-1].device)
        # Accumulate in float32: straight into ``out`` when that is float32,
        # else in a preallocated float32 scratch buffer cast into ``out`` at the end.
        if out.dtype == torch.float32:
            prediction = out
        else:
            buf = self._acc_buf
            if buf is None or tuple(buf.shape) != self.shape or buf.device != out.device:
                buf = torch.empty(self.shape, dtype=torch.float32, device=out.device)
                self._acc_buf = buf
            prediction = buf
        prediction.zero_()
        for weight, feature in zip(weights, self.features):
            src = restore_history_tensor(feature, prediction.device)
            prediction.add_(src.reshape(self.shape), alpha=float(weight))
        if prediction is not out:
            out.copy_(prediction)
        return out

    def clear(self) -> None:
        self.features.clear()
        self.times.clear()
        self.shape = None
        self.device = None
        self.dtype = None
        self._acc_buf = None


def predict_branches(forecasters: Sequence[ChebyshevForecaster], step: int) -> torch.Tensor:
    """The forecasts of ``forecasters`` (one per branch, in batch order)
    concatenated along the batch, each written into its rows of one output."""

    latest = forecasters[0].features[-1]
    rows = [forecaster.shape[0] for forecaster in forecasters]
    out_device = forecasters[0].device or latest.device
    out_dtype = forecasters[0].dtype or latest.dtype
    output = torch.empty((sum(rows), *forecasters[0].shape[1:]), dtype=out_dtype, device=out_device)
    start = 0
    for forecaster, count in zip(forecasters, rows):
        forecaster.predict(step, out=output[start : start + count])
        start += count
    return output


def _is_flow_predictor(predictor) -> bool:
    from backend.modules.k_prediction import PredictionDiscreteFlow, PredictionFlux

    return isinstance(predictor, (PredictionDiscreteFlow, PredictionFlux))


def _capture_feature(module, args):
    local = getattr(module, "_forge_spectrum_local", None)
    state = getattr(local, "state", None)
    if state is not None and args:
        # No copy here: the forecasters clone the per-branch slices they keep.
        state.captured_feature = args[0].detach()


def _ensure_capture_hook(target_module) -> None:
    target_module = resolve_spectrum_capture_module(target_module)
    if not hasattr(target_module, "_forge_spectrum_local"):
        target_module._forge_spectrum_local = threading.local()
    if not getattr(target_module, "_forge_spectrum_hook_installed", False):
        target_module.register_forward_pre_hook(_capture_feature)
        target_module._forge_spectrum_hook_installed = True


def _branch_info(args, batch: int):
    raw = args.get("cond_or_uncond", [])
    try:
        branches = [int(item) for item in raw]
    except (TypeError, ValueError):
        return [], False
    valid = bool(branches) and batch % len(branches) == 0
    return branches, valid


def _branch_keys(branches: Sequence[int]) -> list:
    """Per-chunk keys of a call's forecasters and signatures: the branch
    value, and ``(branch, n)`` for its ``n``-th repeat in the call (AND
    sub-prompts share ``cond_or_uncond`` 0), so repeated chunks are never
    merged into one history."""
    seen: dict[int, int] = {}
    keys = []
    for branch in branches:
        count = seen.get(branch, 0)
        seen[branch] = count + 1
        keys.append(branch if count == 0 else (branch, count))
    return keys


def _safe_simple_branches(branches: Sequence[int]) -> bool:
    return len(branches) in (1, 2) and len(set(branches)) == len(branches) and all(item in (0, 1) for item in branches)


_SAMPLE_INDEX_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, int]] = {}
_SAMPLE_INDEX_CACHE_MAX = 32
_SIG_MEMO_SIZE = 4


def _sample_index(per_branch: int, count: int, device: torch.device) -> tuple[torch.Tensor, int]:
    key = (per_branch, count, device)
    cached = _SAMPLE_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    stride = max(1, per_branch // 16)
    offsets = torch.arange(0, per_branch, stride, device=device)[:16]
    index = (torch.arange(count, device=device)[:, None] * per_branch + offsets).reshape(-1)
    result = (index, int(offsets.numel()))
    if len(_SAMPLE_INDEX_CACHE) >= _SAMPLE_INDEX_CACHE_MAX:
        _SAMPLE_INDEX_CACHE.clear()
    _SAMPLE_INDEX_CACHE[key] = result
    return result


def _read_sigma(timestep) -> float:
    if torch.is_tensor(timestep) and timestep.numel() > 0:
        return float(timestep.detach().reshape(-1)[:1].cpu().tolist()[0])
    return sigma_value(timestep)


def _tensor_version(tensor: torch.Tensor):
    return None if tensor.is_inference() else tensor._version


def _call_samples(timestep, conditioning, branches: Sequence[int]):
    """A model call's sigma and its per-branch conditioning signatures (None
    when the conditioning cannot be split), read with one host transfer.

    A signature is a small content sample used to invalidate forecasts on
    prompt changes: ``(branch shape, dtype, up to 16 strided values)``,
    computed every call.  The sigma and every branch's sample are gathered on
    the device and copied together; each branch is a contiguous run of the
    flattened context.  Without a splittable context (or with the timestep on
    another device) the sigma is read on its own through ``sigma_value``.
    """
    context = conditioning.get("c_crossattn") if isinstance(conditioning, dict) and branches else None
    if not torch.is_tensor(context) or context.shape[0] % len(branches):
        return sigma_value(timestep), None
    count = len(branches)
    shape = (context.shape[0] // count, *context.shape[1:])
    per_branch = context.numel() // count
    fused = torch.is_tensor(timestep) and timestep.numel() > 0 and timestep.device == context.device
    # float64 sigmas stay exact; context samples upcast losslessly.
    work_dtype = torch.promote_types(timestep.dtype, torch.float32) if fused else torch.float32
    parts = [timestep.detach().reshape(-1)[:1].to(work_dtype)] if fused else []
    size = 0
    if per_branch:
        index, size = _sample_index(per_branch, count, context.device)
        parts.append(context.detach().reshape(-1).index_select(0, index).to(work_dtype))
    values = torch.cat(parts).cpu().tolist() if parts else []
    sigma = float(values.pop(0)) if fused else sigma_value(timestep)
    samples = [tuple(round(float(value), 6) for value in values[i * size : (i + 1) * size]) for i in range(count)]
    dtype = str(context.dtype)
    return sigma, {key: (shape, dtype, sample) for key, sample in zip(branches, samples)}


def _call_samples_memoized(state: SpectrumState, timestep, conditioning, keys: Sequence):
    context = conditioning.get("c_crossattn") if isinstance(conditioning, dict) and keys else None
    if not torch.is_tensor(context) or context.shape[0] % len(keys):
        return _read_sigma(timestep), None
    keys_key = tuple(keys)
    version = _tensor_version(context)
    shape = tuple(context.shape)
    dtype = context.dtype
    if version is not None:
        for ref, seen_version, seen_keys, seen_shape, seen_dtype, cached_sigs in state._sig_memo:
            if ref() is context and seen_version == version and seen_keys == keys_key and seen_shape == shape and seen_dtype == dtype:
                return _read_sigma(timestep), cached_sigs
    current_sigma, signatures = _call_samples(timestep, conditioning, keys)
    if signatures is not None and version is not None:
        try:
            ref = weakref.ref(context)
        except TypeError:
            ref = None
        if ref is not None:
            state._sig_memo = (
                (ref, version, keys_key, shape, dtype, signatures),
                *(entry for entry in state._sig_memo if entry[0]() is not None and not (entry[0]() is context and entry[2] == keys_key)),
            )[:_SIG_MEMO_SIZE]
    return current_sigma, signatures


def _replaced_blocks(transformer_options) -> tuple:
    """The blocks a call's ``patches_replace`` swaps out (``("dit",
    "('single_block', 22)")``, ...), as a sorted tuple; empty without any.

    A replaced block changes what the model returns for that call, and a
    script can replace blocks for one branch over part of the pass (Skip
    Layer Guidance: the uncond call of a Moss-Image step skips layers between
    two percents). Part of the branch's signature, so its history is rebuilt
    instead of forecast across the switch."""

    replaced = transformer_options.get("patches_replace") if isinstance(transformer_options, dict) else None
    if not isinstance(replaced, dict):
        return ()
    return tuple(sorted((str(name), repr(block)) for name, blocks in replaced.items() if isinstance(blocks, dict) for block in blocks))


class SpectrumState:
    def __init__(
        self,
        *,
        steps,
        window_size,
        flex_window,
        warmup_steps,
        tail_actual_steps,
        schedule,
        sea_beta,
        sea_calibration,
        verbose,
        flow_sigmas=True,
        forecast_mode="Chebyshev",
        taylor_order=2,
        magcache_threshold=0.12,
        magcache_max_skip=2,
        magcache_decay=0.95,
    ):
        self.steps = int(steps)
        self.window_size = float(window_size)
        self.flex_window = float(flex_window)
        self.warmup_steps = int(warmup_steps)
        self.tail_actual_steps = int(tail_actual_steps)
        self.schedule = str(schedule)
        self.sea_beta = float(sea_beta)
        self.sea_calibration = sea_calibration
        self.flow_sigmas = bool(flow_sigmas)
        self.verbose = bool(verbose)
        mode = str(forecast_mode)
        if mode not in FORECAST_MODES:
            logger.warning("Unknown Spectrum forecast_mode %r; using Chebyshev.", mode)
            mode = "Chebyshev"
        self.forecast_mode = mode
        self.effective_mode = mode
        self.taylor_order = max(1, min(int(taylor_order), 4))
        self.magcache_threshold = float(magcache_threshold)
        self.magcache_max_skip = max(1, int(magcache_max_skip))
        self.magcache_decay = float(magcache_decay)
        self.forecasters: dict[Hashable, ChebyshevForecaster | TaylorSeerForecaster | MagCacheForecaster] = {}
        self.magcache_trackers: dict[Hashable, MagCacheTracker] = {}
        self.specialized_cache: BlockCacheController | DeepCacheController | None = None
        self.sea_distances: list[float] = []
        self.sea_delta = sea_calibration.load() if sea_calibration is not None else None
        self.sea_saved = self.sea_delta is not None
        self.warned_wrapper = False
        self.reset()

    def clear_branch_caches(self, keys: Sequence[Hashable] | None = None) -> None:
        if keys is None:
            self.forecasters.clear()
            self.magcache_trackers.clear()
        else:
            for key in keys:
                self.forecasters.pop(key, None)
                self.magcache_trackers.pop(key, None)
        if self.specialized_cache is not None:
            self.specialized_cache.drop_branches(keys)

    def reset(self):
        self.forecasters.clear()
        self.magcache_trackers.clear()
        if self.specialized_cache is not None:
            self.specialized_cache.reset()
        self.step = -1
        # Branches the current step's model calls have run so far
        self.step_branches: set = set()
        self.last_sigma = None
        self.current_window = self.window_size
        self.consecutive_cached = 0
        self.mode = "actual"
        self.captured_feature = None
        self.input_shape = None
        self.conditioning_signature = None
        self.sea_previous = None
        self.sea_accumulated = 0.0
        self.sea_distances.clear()
        self.was_forced = False
        self._sig_memo: tuple = ()

    def advance(self, sigma: float, latent: torch.Tensor, copies: int = 1) -> bool:
        """``copies``: how many branch chunks (cond, uncond, AND sub-prompts)
        the call batches ``latent`` into. Each chunk is the same x, so SEA
        filters and compares only the first one."""

        if self.last_sigma is not None and sigma > self.last_sigma + 1e-7:
            self.reset()
        new_step = self.last_sigma is None or abs(sigma - self.last_sigma) > 1e-7
        if not new_step:
            return False
        self.step += 1
        self.last_sigma = sigma
        if self.schedule == "SEA (auto-calibrated)":
            if copies > 1 and latent.shape[0] % copies == 0:
                latent = latent[: latent.shape[0] // copies]
            current = sea_filter(latent, flow_time(sigma, self.flow_sigmas), self.sea_beta)
            previous = self.sea_previous
            if previous is not None and current.shape[1:] == previous.shape[1:]:
                # Without branch info (copies 1) a CFG range dropping the
                # uncond copies still changes the batch (2 -> 1). Every branch
                # chunk is the same x, so row i is image i % batch in both:
                # compare the rows the two steps share.
                rows = min(current.shape[0], previous.shape[0])
                distance = l1rel(current[:rows], previous[:rows])
                self.sea_accumulated += distance
                if self.warmup_steps <= self.step < self.stop_at and self.sea_delta is None:
                    self.sea_distances.append(distance)
            self.sea_previous = current
        self._finish_sea_calibration_if_ready()
        return True

    @property
    def stop_at(self):
        return max(self.warmup_steps, self.steps - self.tail_actual_steps)

    def _finish_sea_calibration_if_ready(self):
        if self.schedule != "SEA (auto-calibrated)" or self.sea_saved or self.step < self.stop_at:
            return
        if self.sea_calibration is not None and self.sea_distances:
            self.sea_saved = True
            try:
                self.sea_delta = self.sea_calibration.solve_and_save(self.sea_distances)
            except Exception as error:
                logger.warning("Spectrum SEA calibration could not be saved: %s", error)
            else:
                logger.info("Spectrum SEA calibration saved (delta=%.7g); it will be used on the next matching generation.", self.sea_delta)

    @property
    def forecasting_ended(self) -> bool:
        """Every step from here on runs actual (see :meth:`decide`)."""
        return self.step >= self.stop_at

    @property
    def feeds_forecasts(self) -> bool:
        """Whether this step's feature can still serve a forecast: the last
        step that may be cached is ``stop_at - 1``, and it can only use
        features from the steps before it."""
        return self.step < self.stop_at - 1

    def ready(self, branches, batch: int = 0):
        if self.specialized_cache is not None:
            return self.specialized_cache.ready(branches, batch)
        return all(key in self.forecasters and self.forecasters[key].ready for key in branches)

    def decide(self, branches, batch: int = 0):
        if self.step < self.warmup_steps or self.forecasting_ended or not self.ready(branches, batch):
            return "actual"
        if self.effective_mode == "MagCache":
            can_skip = all(key in self.magcache_trackers and self.magcache_trackers[key].should_skip() for key in branches)
            return "cached" if can_skip else "actual"
        if self.schedule == "SEA (auto-calibrated)" and self.sea_delta is not None:
            return "cached" if self.sea_accumulated < self.sea_delta else "actual"
        divisor = max(1, math.floor(self.current_window))
        return "actual" if (self.consecutive_cached + 1) % divisor == 0 else "cached"

    def log_step(self):
        if self.verbose:
            logger.info("Spectrum step %d/%d sigma=%.6g mode=%s", self.step + 1, self.steps, self.last_sigma, self.mode)

    def actual_completed(self):
        if self.step >= self.warmup_steps:
            self.current_window = round(self.current_window + self.flex_window, 3)
        self.consecutive_cached = 0
        if self.schedule == "SEA (auto-calibrated)" and self.sea_delta is not None:
            self.sea_accumulated = 0.0

    def cached_completed(self, branches=None):
        self.consecutive_cached += 1
        if self.effective_mode == "MagCache":
            targets = branches if branches is not None else self.magcache_trackers.keys()
            for key in targets:
                tracker = self.magcache_trackers.get(key)
                if tracker is not None:
                    tracker.record_skip()


def _build_sea_calibration(
    sea_cache_dir: str,
    sea_cache_context: dict,
    dit,
    kmodel,
    feature_cache: bool,
    steps: int,
    warmup_steps: int,
    tail_actual_steps: int,
    window_size: int,
    flex_window: float,
    refresh_ratio: float,
    sea_beta: float,
) -> SeaCalibration:
    return SeaCalibration(
        cache_dir=sea_cache_dir,
        # Latent statistics differ per architecture, so calibrations
        # must not be shared between e.g. SDXL and Anima.
        context={
            **dict(sea_cache_context or {}),
            "model": type(dit if dit is not None else kmodel).__name__,
            "cache": "feature" if feature_cache else "output",
        },
        steps=int(steps),
        warmup_steps=int(warmup_steps),
        tail_actual_steps=tail_actual_steps,
        window_size=float(window_size),
        flex_window=float(flex_window),
        refresh_ratio=float(refresh_ratio),
        sea_beta=float(sea_beta),
    )


def _sync_step_state(state: SpectrumState, input_x, keys, signatures, new_step: bool) -> None:
    shape_changed = state.input_shape is not None and tuple(input_x.shape[1:]) != state.input_shape
    previous_signatures = state.conditioning_signature
    if shape_changed or signatures is None or previous_signatures is None:
        if shape_changed or signatures != previous_signatures:
            state.clear_branch_caches()
        state.conditioning_signature = signatures
    else:
        # Per branch: the unconditional one may drop out of a step
        # (CFG 1, a limited CFG range) without invalidating the
        # conditional forecaster's history.
        dropped = [key for key, sig in signatures.items() if key in previous_signatures and previous_signatures[key] != sig]
        if dropped:
            state.clear_branch_caches(dropped)
        state.conditioning_signature = {**previous_signatures, **signatures}
    if new_step:
        # A branch missing from a step would forecast across the gap.
        # Judged on the whole previous step: a split step's later
        # calls bring the other branch.
        tracked = set(state.forecasters) | (state.specialized_cache.tracked_keys() if state.specialized_cache is not None else set())
        missing = [key for key in tracked if key not in state.step_branches]
        if missing:
            state.clear_branch_caches(missing)
        state.step_branches = set(keys)
        if state.forecasting_ended:
            # Nothing is forecast again this pass: free the
            # (full-resolution) history before the tail, VAE decode
            # and Hires rather than when the next pass starts.
            state.clear_branch_caches()
    else:
        state.step_branches.update(keys)
    state.input_shape = tuple(input_x.shape[1:])


def _check_step_compatibility(
    state: SpectrumState,
    branches,
    valid_branches: bool,
    transformer_options: dict,
    current_sigma: float,
    new_step: bool,
    compat_policy: str,
    old_wrapper,
) -> bool:
    compatible = valid_branches
    forced = spectrum_force.is_forced(transformer_options.get(spectrum_force.KEY), current_sigma)
    if new_step:
        if state.was_forced and not forced:
            # Forecasters were not updated inside the forced window;
            # rebuild history instead of extrapolating across it.
            state.clear_branch_caches()
            state.current_window = state.window_size
            state.consecutive_cached = 0
        state.was_forced = forced
    if forced:
        compatible = False
    if compat_policy != "Legacy / fastest":
        compatible = compatible and _safe_simple_branches(branches)
        if old_wrapper is not None and not getattr(old_wrapper, "__spectrum_cache_safe__", False):
            compatible = False
            if not state.warned_wrapper:
                logger.warning("Spectrum conservative mode is using actual forwards because an earlier model wrapper is not cache-safe.")
                state.warned_wrapper = True
    return compatible


def _capture_actual_forward(actual_forward, model_function, args, state: SpectrumState, capture_module, feature_cache: bool, feeds: bool):
    if feature_cache and feeds:
        capture_local = capture_module._forge_spectrum_local
        capture_local.state = state
        state.captured_feature = None
        feature = None
        try:
            result = actual_forward(model_function, args)
            feature = state.captured_feature
        finally:
            capture_local.state = None
            state.captured_feature = None
        return result, feature
    result = actual_forward(model_function, args)
    return result, None if feature_cache else result


def _record_actual_features(
    state: SpectrumState,
    keys,
    feature,
    *,
    degree: int,
    history_size: int,
    lam: float,
    steps: int,
    weight: float,
) -> None:
    if feature is None or feature.shape[0] % len(keys) != 0:
        return
    for key, chunk in zip(keys, feature.chunk(len(keys), dim=0)):
        forecaster = state.forecasters.get(key)
        if forecaster is None:
            if state.effective_mode == "TaylorSeer":
                forecaster = TaylorSeerForecaster(order=state.taylor_order, history_size=history_size)
            elif state.effective_mode == "MagCache":
                forecaster = MagCacheForecaster(decay=state.magcache_decay)
            else:
                forecaster = ChebyshevForecaster(degree, history_size, lam, steps, weight)
            state.forecasters[key] = forecaster
        if state.effective_mode == "MagCache":
            tracker = state.magcache_trackers.get(key)
            if tracker is None:
                tracker = MagCacheTracker(
                    threshold=state.magcache_threshold,
                    max_skip=state.magcache_max_skip,
                    decay=state.magcache_decay,
                )
                state.magcache_trackers[key] = tracker
            prev_feat = forecaster.features[-1] if forecaster.features else None
            tracker.observe_actual(chunk, prev_feat)
        forecaster.update(state.step, chunk)


def _bind_fast_forward(spectrum_cap, dit, predictor):
    fn = spectrum_cap.spectrum_fast_forward if spectrum_cap is not None else None
    if fn is None:
        return None
    try:
        takes_cond = "cond" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_cond = False
    return (lambda s, x, f, c: fn(dit, predictor, s, x, f, cond=c)) if takes_cond else (lambda s, x, f, _c: fn(dit, predictor, s, x, f))


def _init_specialized_cache(state: SpectrumState, dit, feature_cache: bool, fast_forward, window_size: int) -> None:
    mode = state.forecast_mode
    if mode not in ("TeaCache", "FirstBlock", "DeepCache"):
        return
    scale = max(0.5, float(window_size) / 2.0)
    max_skip = max(1, int(window_size))
    if mode == "DeepCache" and is_deepcache_unet(dit):
        state.specialized_cache = DeepCacheController(depth=default_branch_depth(dit))
        return
    probe = resolve_dit_probe(dit) if (feature_cache and fast_forward is not None) else None
    if probe is not None:
        eff_mode = "FirstBlock" if mode == "DeepCache" else mode
        # both modes compare the calibrated drift of the output, so they share the threshold (0.08 for
        # FirstBlock never skipped a step on FLUX.2 klein, whose steps drift 0.08-0.17)
        state.specialized_cache = BlockCacheController(mode=eff_mode, probe=probe, threshold=0.15 * scale, max_skip=max_skip)
        return
    fallback = "Chebyshev" if mode == "DeepCache" else "MagCache"
    logger.info("Spectrum %s is unavailable on %s; falling back to %s.", mode, type(dit).__name__, fallback)
    state.effective_mode = fallback


class SpectrumNode:
    @staticmethod
    def patch(
        model,
        steps: int,
        weight: float,
        degree: int,
        lam: float,
        window_size: int,
        flex_window: float,
        warmup_steps: int,
        stop_caching_step: float,
        tail_actual_steps: int,
        history_size: int,
        schedule: str,
        refresh_ratio: float,
        sea_beta: float,
        compat_policy: str,
        verbose: bool,
        sea_cache_dir: str,
        sea_cache_context: dict,
        process=None,
        *,
        forecast_mode: str = "Chebyshev",
        taylor_order: int = 2,
        magcache_threshold: float = 0.12,
        magcache_max_skip: int = 2,
        magcache_decay: float = 0.95,
    ):
        history_size = max(int(history_size), int(degree) + 2)
        if compat_policy not in COMPAT_POLICIES:
            logger.warning("Unknown Spectrum compatibility policy %r; using Conservative.", compat_policy)
            compat_policy = "Conservative"
        if compat_policy == "Strict":
            # Forge exposes no stable per-conditioning UUIDs, so Strict never
            # caches: skip the wrapper and its per-call bookkeeping entirely.
            logger.info("Spectrum Strict policy runs every step actual; Spectrum is not installed for this pass.")
            return model

        new_model = model.clone()
        kmodel = new_model.model
        dit = getattr(kmodel, "diffusion_model", None)
        predictor = getattr(kmodel, "predictor", None)
        spectrum_cap = match_spectrum_capability(dit) if dit is not None and predictor is not None else None
        capture_module = getattr(dit, spectrum_cap.spectrum_capture_attr) if spectrum_cap is not None else None
        feature_cache = spectrum_cap is not None

        # Every pass starts from forge_objects_after_applying_lora, so any
        # existing wrapper was installed in this pass (scripts run in load
        # order, e.g. Guidance/Regional before Spectrum) and must be kept.
        old_wrapper = new_model.model_options.get("model_function_wrapper")
        # Upstream Forge Neo runs actual from step int(steps * stop) on (25 x
        # 0.9: 3 tail steps); the epsilon only absorbs float noise (90 x 0.7).
        tail_from_fraction = max(0, int(steps) - int(float(steps) * float(stop_caching_step) + 1e-9))
        tail_actual_steps = max(int(tail_actual_steps), tail_from_fraction)
        calibration = (
            _build_sea_calibration(
                sea_cache_dir, sea_cache_context, dit, kmodel, feature_cache,
                steps, warmup_steps, tail_actual_steps, window_size, flex_window, refresh_ratio, sea_beta,
            )
            if schedule == "SEA (auto-calibrated)"
            else None
        )
        state = SpectrumState(
            steps=steps,
            window_size=window_size,
            flex_window=flex_window,
            warmup_steps=warmup_steps,
            tail_actual_steps=tail_actual_steps,
            schedule=schedule,
            sea_beta=sea_beta,
            sea_calibration=calibration,
            verbose=verbose,
            flow_sigmas=_is_flow_predictor(predictor),
            forecast_mode=forecast_mode,
            taylor_order=taylor_order,
            magcache_threshold=magcache_threshold,
            magcache_max_skip=magcache_max_skip,
            magcache_decay=magcache_decay,
        )
        if feature_cache:
            _ensure_capture_hook(capture_module)
        if process is not None:
            # Lets the script free the (GPU) feature history after generation.
            # Earlier passes are finished, so free their history right away
            # instead of keeping it alive (e.g. during the larger hires pass).
            for previous_state in getattr(process, "_spectrum_states", None) or ():
                previous_state.reset()
            setattr(process, "_spectrum_states", [state])
        # The wrapper lives on the patcher past this generation: no strong p
        process = process_ref(process)
        fast_forward = _bind_fast_forward(spectrum_cap, dit, predictor)
        _init_specialized_cache(state, dit, feature_cache, fast_forward, window_size)

        def actual_forward(model_function, args):
            return call_model_wrapper(old_wrapper, model_function, args)

        def wrapper(model_function, args):
            if is_anima_auxiliary_denoiser(process):
                return actual_forward(model_function, args)

            input_x = args["input"]
            sigma = args["timestep"]
            branches, valid_branches = _branch_info(args, input_x.shape[0])
            keys = _branch_keys(branches)
            transformer_options = args.get("c", {}).get("transformer_options", {})
            policy_compatible = valid_branches and (
                compat_policy == "Legacy / fastest"
                or (_safe_simple_branches(branches) and (old_wrapper is None or bool(getattr(old_wrapper, "__spectrum_cache_safe__", False))))
            )
            sampled_signatures = policy_compatible and not state.forecasting_ended
            if sampled_signatures:
                current_sigma, signatures = _call_samples_memoized(state, sigma, args.get("c"), keys)
            else:
                current_sigma = _read_sigma(sigma)
                signatures = None
            new_step = state.advance(current_sigma, input_x, len(branches) if valid_branches else 1)
            if policy_compatible and not sampled_signatures and not state.forecasting_ended:
                # A higher sigma triggered state.reset() on an otherwise ended state.
                _, signatures = _call_samples_memoized(state, sigma, args.get("c"), keys)
            if signatures is not None and (replaced := _replaced_blocks(transformer_options)):
                signatures = {key: (*signature, replaced) for key, signature in signatures.items()}
            # When one CFG batch does not fit, Forge runs uncond and cond as
            # separate calls at the same sigma (uncond first): each branch's
            # first call at a sigma is its step, not a repeated-sigma call.
            branch_step = not new_step and not state.step_branches.intersection(keys)

            _sync_step_state(state, input_x, keys, signatures, new_step)
            compatible = _check_step_compatibility(
                state, branches, valid_branches, transformer_options, current_sigma, new_step, compat_policy, old_wrapper,
            )

            if new_step:
                state.mode = state.decide(keys, input_x.shape[0]) if compatible else "actual"
                # TeaCache / FirstBlock decide inside the call, at Block 0: they log their own step
                if not isinstance(state.specialized_cache, BlockCacheController):
                    state.log_step()
            elif compat_policy != "Legacy / fastest" and not branch_step:
                state.mode = "actual"

            if state.specialized_cache is not None:
                return state.specialized_cache.step(
                    state,
                    actual_forward=actual_forward,
                    model_function=model_function,
                    args=args,
                    capture_module=capture_module,
                    fast_forward=fast_forward,
                    keys=keys,
                    compatible=compatible,
                    new_step=new_step,
                    branch_step=branch_step,
                )

            # A split step's later branch follows the step's decision, as the
            # same branch would in one batch; it is not another cached step.
            if state.mode == "cached" and compatible and state.ready(keys, input_x.shape[0]):
                feature = predict_branches([state.forecasters[key] for key in keys], state.step)
                if fast_forward is not None:
                    result = fast_forward(sigma, input_x, feature, args.get("c"))
                else:
                    result = feature.to(input_x.dtype)
                if not branch_step:
                    state.cached_completed(keys)
                return result

            # Only a new, cacheable step (of these branches) a later forecast
            # can use feeds the forecasters: skip capturing (a full-resolution
            # feature) on forced / repeated / other calls and from the last
            # cacheable step on.
            feeds = (new_step or branch_step) and compatible and state.feeds_forecasts
            result, feature = _capture_actual_forward(actual_forward, model_function, args, state, capture_module, feature_cache, feeds)
            if feeds:
                _record_actual_features(state, keys, feature, degree=degree, history_size=history_size, lam=lam, steps=steps, weight=weight)
            if new_step:
                state.actual_completed()
            return result

        new_model.set_model_unet_function_wrapper(wrapper)
        return new_model
