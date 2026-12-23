"""Opt-in Spectrum forecasting & adaptive caching modes: TaylorSeer, MagCache,
TeaCache, FirstBlock, and DeepCache, plus optional CPU-pinned history offload.

- **TaylorSeer** (:class:`TaylorSeerForecaster`, arXiv:2503.06923): higher-order
  finite-difference Taylor / Newton divided-difference feature extrapolation.
- **MagCache** (:class:`MagCacheTracker` + :class:`MagCacheForecaster`,
  arXiv:2506.09045): magnitude-decay adaptive skip caching.
- **TeaCache** (:mod:`lib_spectrum.teacache`, CVPR 2025): self-calibrated
  timestep/modulation drift caching skipping all DiT transformer blocks on hit.
- **FirstBlock** (:mod:`lib_spectrum.teacache`): first-block residual drift
  caching running only Block 0 and skipping Blocks 1..N-1 on hit.
- **DeepCache** (:mod:`lib_spectrum.deepcache`, CVPR 2024): UNet shallow outer
  encoder/decoder execution at current timestep with cached deep trunk reuse.
"""

from __future__ import annotations

import math
import os

import torch

FORECAST_MODES: tuple[str, ...] = ("Chebyshev", "TaylorSeer", "MagCache", "TeaCache", "FirstBlock", "DeepCache")

_EPS = 1e-8
_CPU_HISTORY_THRESHOLD_BYTES = 64 * 1024 * 1024


def should_offload_history(tensor: torch.Tensor, slots: int = 1) -> bool:
    """Whether to store Spectrum history tensors in pinned host RAM on CUDA.

    Controlled by ``REMI_SPECTRUM_CPU_HISTORY``:
    - ``0`` / ``off`` / ``false``: keep history resident on the compute device.
    - ``1`` / ``on`` / ``true``: always offload CUDA history tensors to pinned CPU RAM.
    - ``auto`` (default): offload CUDA tensors once ``slots`` copies reach 64 MiB.
    """

    mode = os.environ.get("REMI_SPECTRUM_CPU_HISTORY", "auto").strip().lower()
    if mode in ("0", "false", "off", "no") or tensor.device.type != "cuda":
        return False
    if mode in ("1", "true", "on", "yes"):
        return True
    return tensor.numel() * tensor.element_size() * max(1, int(slots)) >= _CPU_HISTORY_THRESHOLD_BYTES


def store_history_tensor(tensor: torch.Tensor, *, offload_cpu: bool) -> torch.Tensor:
    """Clone ``tensor`` onto CPU pinned RAM when ``offload_cpu`` is active on CUDA."""

    detached = tensor.detach()
    if offload_cpu and detached.device.type == "cuda":
        try:
            buf = torch.empty(detached.shape, dtype=detached.dtype, pin_memory=True)
            buf.copy_(detached, non_blocking=False)
            return buf
        except RuntimeError:
            return detached.to(device="cpu", copy=True)
    return detached.clone()


def restore_history_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return ``tensor`` on ``device`` (async H2D when pinned on CPU)."""

    if tensor.device == device:
        return tensor
    return tensor.to(device=device, non_blocking=device.type == "cuda" and tensor.is_pinned())


def _newton_extrapolation_weights(times: list[float], query: float) -> list[float]:
    """Return scalar combination weights ``w_0, ..., w_{m-1}`` such that
    ``sum(w_i * f(t_i))`` equals the degree-(m-1) Newton interpolating /
    Taylor-extrapolating polynomial evaluated at ``query``.
    """

    m = len(times)
    if m == 1:
        return [1.0]

    weights = [0.0] * m
    for j in range(m):
        num = 1.0
        den = 1.0
        tj = times[j]
        for k in range(m):
            if k == j:
                continue
            diff = tj - times[k]
            den *= _EPS if abs(diff) < _EPS and diff >= 0 else (-_EPS if abs(diff) < _EPS else diff)
            num *= query - times[k]
        weights[j] = num / den
    return weights


class _HistoryForecasterBase:
    """Shared feature-history buffer, optional CPU-pinned offload, and float32 accumulator."""

    _label: str = "Spectrum"

    def __init__(self, history_size: int) -> None:
        self.history_size = history_size
        self.features: list[torch.Tensor] = []
        self.times: list[float] = []
        self.shape: tuple[int, ...] | None = None
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self._acc_buf: torch.Tensor | None = None

    def _push_feature(self, step: int, feature: torch.Tensor, *, dedup_same_step: bool = False) -> None:
        if self.shape is not None and tuple(feature.shape) != self.shape:
            self.clear()
        self.shape = tuple(feature.shape)
        self.device = feature.device
        self.dtype = feature.dtype
        stored = store_history_tensor(feature, offload_cpu=should_offload_history(feature, self.history_size))
        step_f = float(step)
        if dedup_same_step and self.times and abs(self.times[-1] - step_f) < _EPS:
            self.features[-1] = stored
            return
        self.features.append(stored)
        self.times.append(step_f)
        if len(self.features) > self.history_size:
            del self.features[0]
            del self.times[0]

    def _prepare_output(self, out: torch.Tensor | None) -> torch.Tensor:
        if not self.features:
            raise RuntimeError(f"{self._label} forecast requested before warmup")
        if out is not None and tuple(out.shape) != self.shape:
            raise ValueError(f"{self._label} forecast of shape {self.shape} cannot be written to {tuple(out.shape)}")
        if out is None:
            latest = self.features[-1]
            out = torch.empty(self.shape, dtype=self.dtype or latest.dtype, device=self.device or latest.device)
        return out

    def _float32_acc(self, out: torch.Tensor) -> torch.Tensor:
        if out.dtype == torch.float32:
            return out
        buf = self._acc_buf
        if buf is None or tuple(buf.shape) != self.shape or buf.device != out.device:
            buf = torch.empty(self.shape, dtype=torch.float32, device=out.device)
            self._acc_buf = buf
        return buf

    def clear(self) -> None:
        self.features.clear()
        self.times.clear()
        self.shape = None
        self.device = None
        self.dtype = None
        self._acc_buf = None


class TaylorSeerForecaster(_HistoryForecasterBase):
    """Higher-order finite-difference feature extrapolation (TaylorSeer)."""

    _label = "TaylorSeer"

    def __init__(self, order: int = 2, history_size: int | None = None) -> None:
        order = max(1, min(int(order), 4))
        self.order = order
        super().__init__(max(order + 1, int(history_size)) if history_size is not None else order + 1)

    @property
    def ready(self) -> bool:
        return len(self.features) >= self.order + 1

    def update(self, step: int, feature: torch.Tensor) -> None:
        self._push_feature(step, feature, dedup_same_step=True)

    @torch.no_grad()
    def predict(self, step: int, out: torch.Tensor | None = None) -> torch.Tensor:
        out = self._prepare_output(out)
        window = min(len(self.features), self.order + 1)
        weights = _newton_extrapolation_weights(self.times[-window:], float(step))
        acc = self._float32_acc(out)
        acc.zero_()
        for weight, feat in zip(weights, self.features[-window:]):
            src = restore_history_tensor(feat, acc.device)
            acc.add_(src.reshape(self.shape), alpha=float(weight))
        if acc is not out:
            out.copy_(acc)
        return out


class MagCacheTracker:
    """Magnitude-decay adaptive skip scheduler (MagCache)."""

    def __init__(self, *, threshold: float = 0.12, max_skip: int = 2, decay: float = 0.95) -> None:
        self.threshold = max(1e-5, float(threshold))
        self.max_skip = max(1, int(max_skip))
        self.decay = max(0.0, min(1.0, float(decay)))
        self.reset()

    def reset(self) -> None:
        self.last_ratio: float | None = None
        self.prev_norm: float | None = None
        self.accumulated_error: float = 0.0
        self.consecutive_skips: int = 0
        self.ratios: list[float] = []

    def observe_actual(self, current: torch.Tensor, previous: torch.Tensor | None) -> float | None:
        """Record an actual forward feature and return its relative L2 drift ratio."""

        cur_f = current.detach().float()
        cur_norm_t = torch.linalg.vector_norm(cur_f)
        ratio: float | None = None
        if previous is not None and previous.shape == current.shape:
            prev_f = restore_history_tensor(previous, current.device).detach().float()
            prev_norm_t = torch.linalg.vector_norm(prev_f)
            diff_norm_t = torch.linalg.vector_norm(cur_f - prev_f)
            cur_norm, prev_norm, diff_norm = (float(v) for v in torch.stack((cur_norm_t, prev_norm_t, diff_norm_t)).cpu().tolist())
            ratio = diff_norm / max(prev_norm, _EPS)
            if math.isfinite(ratio):
                self.last_ratio = ratio
                self.ratios.append(ratio)
        else:
            cur_norm = float(cur_norm_t.cpu().tolist())
        self.prev_norm = cur_norm
        self.accumulated_error = 0.0
        self.consecutive_skips = 0
        return ratio

    def should_skip(self) -> bool:
        """Whether the current step can safely reuse/extrapolate the cached feature."""

        if self.last_ratio is None or self.consecutive_skips >= self.max_skip:
            return False
        step_err = self.last_ratio * (self.decay**self.consecutive_skips)
        return (self.accumulated_error + step_err) < self.threshold

    def record_skip(self) -> None:
        if self.last_ratio is not None:
            self.accumulated_error += self.last_ratio * (self.decay**self.consecutive_skips)
        self.consecutive_skips += 1


class MagCacheForecaster(_HistoryForecasterBase):
    """Magnitude-decayed residual forecaster paired with :class:`MagCacheTracker`."""

    _label = "MagCache"

    def __init__(self, *, decay: float = 0.95) -> None:
        self.decay = max(0.0, min(1.0, float(decay)))
        super().__init__(2)

    @property
    def ready(self) -> bool:
        return len(self.features) >= 2

    def update(self, step: int, feature: torch.Tensor) -> None:
        self._push_feature(step, feature)

    @torch.no_grad()
    def predict(self, step: int, out: torch.Tensor | None = None) -> torch.Tensor:
        out = self._prepare_output(out)
        latest = restore_history_tensor(self.features[-1], out.device)
        if len(self.features) < 2 or self.decay == 0.0:
            out.copy_(latest.reshape(self.shape))
            return out

        prev = restore_history_tensor(self.features[-2], out.device)
        dt = max(self.times[-1] - self.times[-2], _EPS)
        ahead = max(0.0, float(step) - self.times[-1])
        damped_scale = (ahead / dt) * (self.decay ** max(1.0, ahead))
        acc = self._float32_acc(out)
        acc.copy_(latest.reshape(self.shape))
        acc.add_(latest.reshape(self.shape) - prev.reshape(self.shape), alpha=float(damped_scale))
        if acc is not out:
            out.copy_(acc)
        return out
