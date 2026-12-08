"""Compatibility re-export of :mod:`remi.server.guard` for A1111/Forge
extensions that import ``modules.extension_route_guard``."""

from __future__ import annotations

from remi.server import guard as _guard


def __getattr__(name: str):
    return getattr(_guard, name)
