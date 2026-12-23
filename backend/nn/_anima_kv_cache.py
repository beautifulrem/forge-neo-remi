"""Bounded single-sampling cross-attention K/V cache for Anima DiT."""

from __future__ import annotations

import contextlib
import os
import threading
import weakref

import torch
from torch import nn

from backend import memory_management
from backend.nn._cache import tensor_version
from backend.nn.anima_attention import ANIMA_ATTENTION_MODIFIERS
from backend.sampling.condition import tag_derived_tensor, tensor_version_meta, valid_src_sig

MAX_CACHE_BYTES = 160 * 1024 * 1024  # 160 MiB cap (keeps batch-1 112 MiB well under +5% memory budget)
MAX_CTX_SNAP_BYTES = 8 * 1024 * 1024

_LIVE_CACHES: weakref.WeakSet[_AnimaCrossAttnKVCache] = weakref.WeakSet()
_ACTIVE_TLS = threading.local()


def current_cache() -> _AnimaCrossAttnKVCache | None:
    return getattr(_ACTIVE_TLS, "cache", None)


@contextlib.contextmanager
def activate_cache(cache: _AnimaCrossAttnKVCache | None, ctx: torch.Tensor | None):
    prev_cache = getattr(_ACTIVE_TLS, "cache", None)
    prev_ctx = cache._active_ctx if cache is not None else None
    _ACTIVE_TLS.cache = cache
    if cache is not None:
        cache._active_ctx = ctx
    try:
        yield
    finally:
        _ACTIVE_TLS.cache = prev_cache
        if cache is not None:
            cache._active_ctx = prev_ctx


def _clear_all_anima_ca_kv_caches() -> int:
    freed = 0
    for cache in list(_LIVE_CACHES):
        freed += cache.clear()
    return freed


memory_management.register_cache_clear_hook(_clear_all_anima_ca_kv_caches)


def _has_global_hooks() -> bool:
    mod_ns = nn.modules.module
    return bool(getattr(mod_ns, "_global_forward_hooks", None) or getattr(mod_ns, "_global_forward_pre_hooks", None) or getattr(mod_ns, "_global_backward_hooks", None))


def _module_has_hooks(mod: nn.Module) -> bool:
    return bool(getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None))


def _ca_submodules_eligible(ca: nn.Module) -> tuple[nn.Module, ...] | None:
    if "forward" in ca.__dict__ or "compute_kv" in ca.__dict__ or "compute_qkv" in ca.__dict__:
        return None
    if _module_has_hooks(ca):
        return None
    raw_subs = (getattr(ca, "k_proj", None), getattr(ca, "k_norm", None), getattr(ca, "v_proj", None), getattr(ca, "v_norm", None))
    subs: list[nn.Module] = []
    for sub in raw_subs:
        if not isinstance(sub, nn.Module) or _module_has_hooks(sub) or "forward" in sub.__dict__:
            return None
        if getattr(sub, "weight_function", None) or getattr(sub, "bias_function", None):
            return None
        subs.append(sub)
    return tuple(subs)


def _submodules_param_sig(subs: tuple[nn.Module, ...], device: torch.device) -> tuple | None:
    sig: list[tuple] = []
    for sub in subs:
        for p in sub.parameters(recurse=True):
            if type(p) is not nn.Parameter or type(p.data) is not torch.Tensor or p.device != device:
                return None
            sig.append((id(p), p.data_ptr(), p.storage_offset(), p.shape, p.stride(), p.dtype, tensor_version(p)))
        for b in sub.buffers(recurse=True):
            if type(b) is not torch.Tensor or b.device != device:
                return None
            sig.append((id(b), b.data_ptr(), b.storage_offset(), b.shape, b.stride(), b.dtype, tensor_version(b)))
    return tuple(sig)


def flatten_context_4d(context: torch.Tensor) -> torch.Tensor:
    flat_ctx = context.flatten(1, 2)
    if not torch.compiler.is_compiling() and valid_src_sig(context) is not None:
        tag_derived_tensor(context, flat_ctx)
    return flat_ctx


def _pack_cached_kv(k: torch.Tensor, v: torch.Tensor, device_type: str) -> tuple[torch.Tensor, torch.Tensor]:
    if device_type == "mps" and k.shape[0] == 1:
        return k.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2), v.movedim(-2, 1).contiguous().movedim(1, -2)
    if device_type == "cuda":
        return k, v
    return k.movedim(-2, 1).contiguous().movedim(1, -2), v.movedim(-2, 1).contiguous().movedim(1, -2)


class _AnimaCrossAttnKVCache:
    """Caches static cross-attention (K, V) per Anima block across denoising steps."""

    def __init__(self, *, max_bytes: int = MAX_CACHE_BYTES) -> None:
        self._max_bytes = max_bytes
        self._ctx_ref: weakref.ref[torch.Tensor] | None = None
        self._ctx_meta: tuple | None = None
        self._src_ref: weakref.ref[torch.Tensor] | None = None
        self._src_meta: tuple | None = None
        self._ctx_out_meta: tuple | None = None
        self._active_ctx_ver: int | None = None
        self._ctx_snap: torch.Tensor | None = None
        self._active_ctx: torch.Tensor | None = None
        self._entries: dict[int, tuple[tuple, torch.Tensor, torch.Tensor, int]] = {}
        self._used_bytes: int = 0
        _LIVE_CACHES.add(self)

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def clear(self) -> int:
        freed = self._used_bytes + (self._ctx_snap.nbytes if self._ctx_snap is not None else 0)
        self._entries.clear()
        self._used_bytes = 0
        self._ctx_ref = None
        self._ctx_meta = None
        self._src_ref = None
        self._src_meta = None
        self._ctx_out_meta = None
        self._active_ctx_ver = None
        self._ctx_snap = None
        return freed

    def _matches_context(self, ctx: torch.Tensor) -> bool:
        sig = valid_src_sig(ctx)
        if sig is not None:
            if self._src_ref is None or self._src_meta is None:
                return False
            out_meta = (ctx.shape, ctx.stride(), ctx.dtype, ctx.device)
            return self._src_ref() is sig[0]() and self._src_meta == sig[1] and self._ctx_out_meta == out_meta
        if ctx.is_inference():
            snap = self._ctx_snap
            if snap is None or snap.shape != ctx.shape or snap.dtype != ctx.dtype or snap.device != ctx.device:
                return False
            return bool(torch.equal(snap, ctx))
        if self._ctx_ref is None or self._ctx_meta is None:
            return False
        return self._ctx_ref() is ctx and self._ctx_meta == tensor_version_meta(ctx)

    def context_still_valid(self, ctx: torch.Tensor) -> bool:
        if ctx is not self._active_ctx:
            return False
        if self._src_ref is not None:
            sig = valid_src_sig(ctx)
            return sig is not None and sig[0]() is self._src_ref() and sig[1] == self._src_meta and ctx._version == self._active_ctx_ver
        if ctx.is_inference():
            return self._ctx_snap is not None
        return self._ctx_ref is not None and self._ctx_ref() is ctx and self._ctx_meta == tensor_version_meta(ctx)

    def _forward_eligible(self, model: nn.Module, context: torch.Tensor, transformer_options: dict, has_semantic: bool) -> bool:
        if os.environ.get("REMI_ANIMA_CA_KV_CACHE", "1") == "0":
            return False
        if torch.compiler.is_compiling() or torch.is_grad_enabled() or has_semantic:
            return False
        if transformer_options.get(ANIMA_ATTENTION_MODIFIERS) or transformer_options.get("patches_replace"):
            return False
        if _has_global_hooks() or context.ndim != 3:
            return False
        # On CUDA under raw inference_mode (untagged), verifying snapshot equality via torch.equal
        # forces a per-step device sync; version-tracked tagged tensors avoid any sync.
        if context.device.type == "cuda" and context.is_inference():
            return False
        blocks = getattr(model, "blocks", None)
        if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
            return False
        ca0 = getattr(blocks[0], "cross_attn", None)
        n_heads = getattr(ca0, "n_heads", 0)
        head_dim = getattr(ca0, "head_dim", 0)
        est_bytes = len(blocks) * 2 * context.shape[0] * context.shape[1] * n_heads * head_dim * context.element_size()
        if est_bytes <= 0 or est_bytes > self._max_bytes:
            return False
        if context.is_inference():
            return context.nbytes <= MAX_CTX_SNAP_BYTES and not any(_module_has_hooks(b) for b in blocks)
        return True

    def begin_forward(
        self,
        model: nn.Module,
        context: torch.Tensor,
        transformer_options: dict,
        *,
        has_semantic: bool,
    ) -> _AnimaCrossAttnKVCache | None:
        if not self._forward_eligible(model, context, transformer_options, has_semantic):
            self.clear()
            return None
        sig = valid_src_sig(context)
        if not self._matches_context(context):
            self.clear()
            if sig is not None:
                self._src_ref = sig[0]
                self._src_meta = sig[1]
                self._ctx_out_meta = (context.shape, context.stride(), context.dtype, context.device)
            elif context.is_inference():
                self._ctx_snap = context.detach().clone()
            else:
                self._ctx_ref = weakref.ref(context)
                self._ctx_meta = tensor_version_meta(context)
        self._active_ctx_ver = sig[2] if sig is not None else None
        return self

    def get_or_compute(self, ca: nn.Module, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.context_still_valid(context):
            return None
        subs = _ca_submodules_eligible(ca)
        if subs is None:
            return None
        psig = _submodules_param_sig(subs, context.device)
        if psig is None:
            return None

        key = id(ca)
        hit = self._entries.get(key)
        if hit is not None and hit[0] == psig:
            return hit[1], hit[2]

        if hit is not None:
            self._used_bytes -= hit[3]
            del self._entries[key]

        compute_kv = getattr(ca, "compute_kv", None)
        if not callable(compute_kv):
            return None
        k, v = compute_kv(context, None)
        # Re-verify nothing mutated context or weights during compute_kv.
        if not self.context_still_valid(context) or _submodules_param_sig(subs, context.device) != psig:
            return k, v

        # Store in zero-copy attention layout: row-major K^T on MPS B=1; on CUDA keep native layout.
        k_cached, v_cached = _pack_cached_kv(k, v, context.device.type)
        nbytes = k_cached.nbytes + v_cached.nbytes
        if self._used_bytes + nbytes <= self._max_bytes:
            self._entries[key] = (psig, k_cached, v_cached, nbytes)
            self._used_bytes += nbytes
        return k_cached, v_cached
