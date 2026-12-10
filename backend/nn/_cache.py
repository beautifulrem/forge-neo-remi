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
