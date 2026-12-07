"""Compatibility shim: extended DiT capabilities now register directly in ``backend.nn.dit_registry``."""

from __future__ import annotations

from backend.nn.dit_advice import (
    _ernie_structured_advice,
    _fibo1_structured_advice,
    _fibo_structured_advice,
    _sd3_structured_advice,
    _zimage_structured_advice,
)
from backend.nn.dit_registry import register_extended_dit_capabilities

__all__ = [
    "_ernie_structured_advice",
    "_fibo1_structured_advice",
    "_fibo_structured_advice",
    "_sd3_structured_advice",
    "_zimage_structured_advice",
    "register_extended_dit_capabilities",
]
