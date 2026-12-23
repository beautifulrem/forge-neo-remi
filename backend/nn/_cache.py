"""Shared inference-time caching helpers for DiT models (RoPE, text/ref projections)."""

from __future__ import annotations

import weakref
from collections import OrderedDict

import torch
import torch.nn as nn

ROPE_CACHE_MAX = 4


def _data_ptr(tensor: torch.Tensor) -> int:
    qdata = getattr(tensor, "_qdata", None)
    if isinstance(qdata, torch.Tensor):
        return qdata.data_ptr()
    return tensor.data_ptr()


def tensor_version(tensor: torch.Tensor) -> int:
    """Safely read a tensor's mutation version counter (``-1`` for inference tensors)."""

    if tensor.is_inference():
        return -1
    try:
        return int(getattr(tensor, "_version", 0))
    except RuntimeError:
        return -1


def tensor_token(tensor: torch.Tensor) -> tuple:
    """Identity + content-version key for a tensor in an inference cache."""

    return (id(tensor), _data_ptr(tensor), tensor_version(tensor), tuple(tensor.shape), tensor.dtype, tensor.device)


def has_online_hooks(module: nn.Module) -> bool:
    """True when any submodule carries runtime ``weight_function`` / ``bias_function`` hooks."""

    for child in module.modules():
        if getattr(child, "weight_function", None) or getattr(child, "bias_function", None):
            return True
    return False


def module_state_token(module: nn.Module) -> tuple:
    """Compact cache key tracking parameter identities/versions and runtime weight hooks."""

    params = tuple((id(p), _data_ptr(p), tensor_version(p), p.device, p.dtype) for p in module.parameters())
    hooks = tuple(id(f) for child in module.modules() for f in (*getattr(child, "weight_function", ()), *getattr(child, "bias_function", ())))
    return params, hooks


def options_cacheable(transformer_options: dict | None, *, check_grad: bool = True) -> bool:
    """True when ``transformer_options`` has no dynamic attention overrides or block patches."""

    if check_grad and torch.is_grad_enabled():
        return False
    if not transformer_options:
        return True
    if transformer_options.get("optimized_attention_override") is not None:
        return False
    patches = transformer_options.get("patches")
    return not (isinstance(patches, dict) and any(patches.values()))


def lru_get(cache: OrderedDict, key):
    cached = cache.get(key)
    if cached is not None:
        cache.move_to_end(key)
    return cached


def lru_put(cache: OrderedDict, key, value, max_size: int = ROPE_CACHE_MAX):
    cache[key] = value
    while len(cache) > max_size:
        cache.popitem(last=False)
    return value


def weakref_lru_get(cache: OrderedDict, key, target):
    entry = cache.get(key)
    if entry is None:
        return None
    ref, value = entry
    if ref() is target:
        cache.move_to_end(key)
        return value
    cache.pop(key, None)
    return None


def weakref_lru_put(cache: OrderedDict, key, target, value, max_size: int):
    try:
        ref = weakref.ref(target)
    except TypeError:
        return value
    return lru_put(cache, key, (ref, value), max_size=max_size)[1]


class ContextSnapshotCache:
    """Bounded LRU cache keyed by conditioning tensor identity/version with a
    content-snapshot fallback for freshly concatenated CFG batches.

    Fast path (zero device sync): matches ``(extra_key, id, data_ptr, version)``
    guarded by a ``weakref``. Fallback path (handles ``cond_cat`` creating a new
    ``torch.cat`` tensor per step): verifies shape/dtype/device and ``torch.equal``
    against a cloned snapshot.
    """

    def __init__(self, max_entries: int = 4) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[int, tuple] = OrderedDict()
        self._next_id = 1

    def clear(self) -> None:
        self._entries.clear()

    @staticmethod
    def _matches(entry: tuple, extra_key: tuple, tensor: torch.Tensor, tid: int, ptr: int, ver: int) -> bool:
        e_extra, wref, e_tid, e_ptr, e_ver, snap, _ = entry
        if e_extra != extra_key:
            return False
        if ver >= 0 and wref is not None and wref() is tensor and e_tid == tid and e_ptr == ptr and e_ver == ver:
            return True
        return snap.shape == tensor.shape and snap.dtype == tensor.dtype and snap.device == tensor.device and torch.equal(snap, tensor)

    def lookup(self, tensor: torch.Tensor, extra_key: tuple):
        """Return ``(entry_id, value)`` on hit, or ``(None, None)`` on miss."""

        tid, ptr, ver = id(tensor), _data_ptr(tensor), tensor_version(tensor)
        for entry_id, entry in list(self._entries.items()):
            if self._matches(entry, extra_key, tensor, tid, ptr, ver):
                self._entries.move_to_end(entry_id)
                return entry_id, entry[-1]
        return None, None

    def put(self, tensor: torch.Tensor, extra_key: tuple, value):
        """Insert ``value`` and return ``(entry_id, value)``."""

        try:
            wref = weakref.ref(tensor)
        except TypeError:
            wref = None
        entry_id = self._next_id
        self._next_id += 1
        self._entries[entry_id] = (
            extra_key,
            wref,
            id(tensor),
            _data_ptr(tensor),
            tensor_version(tensor),
            tensor.detach().clone(),
            value,
        )
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return entry_id, value


def cached_txt_embed(
    cache: ContextSnapshotCache,
    tensor: torch.Tensor,
    modules: tuple[nn.Module | None, ...],
    embed_fn,
    transformer_options: dict | None,
) -> torch.Tensor:
    """Cache cross-step text-embedding projections with clone-on-hit protection."""

    active = tuple(m for m in modules if m is not None)
    cacheable = options_cacheable(transformer_options) and not any(has_online_hooks(m) for m in active)
    if cacheable:
        extra_key = tuple(module_state_token(m) for m in active)
        _, cached = cache.lookup(tensor, extra_key)
        if cached is not None:
            return cached.clone()
    embedded = embed_fn(tensor)
    if cacheable:
        cache.put(tensor, extra_key, embedded.detach().clone())
    return embedded

