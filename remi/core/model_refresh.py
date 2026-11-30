"""Extension model folders rescanned with the model refreshes.

An extension that lists its own model folder (ControlNet's ``models/ControlNet``)
reads it once at start; a file added while the server runs would be listed only
after a restart. :func:`on_models_refresh` has the server's model refreshes
(``POST /api/v2/models/refresh``, the Networks "refresh all") call the
extension's rescan too. The registry lives here, below the server, so
extension code never imports ``remi.server`` (architecture.md's layers).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

log = logging.getLogger(__name__)

_HOOKS: dict[str, Callable[[], object]] = {}


def on_models_refresh(name: str, callback: Callable[[], object]) -> None:
    """Have the model refreshes also call ``callback()``. One callback per
    ``name``: a script module imported again on "Reload UI" replaces its own."""

    _HOOKS[name] = callback


def refresh_extension_models() -> None:
    """Call the :func:`on_models_refresh` callbacks; one that raises is logged
    and does not stop the others."""

    for name, callback in list(_HOOKS.items()):
        try:
            callback()
        except Exception:  # an extension's rescan must not fail the refresh
            log.exception("model refresh of %s failed", name)
