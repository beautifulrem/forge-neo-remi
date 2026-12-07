"""``PATCH /api/v2/options``: validate every value against its setting's
widget, then apply them (running ``onchange`` side effects), save
``config.json`` and report which keys changed.

The model selection (checkpoint, VAE/text encoder modules, low-bits dtype)
goes through the model manager, as the model bar did: it is remembered for
the current UI preset and the next generation loads it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from remi.setting_values import frozen_reason  # noqa: F401 - re-exported for routes/core.py
from remi.ui import ParamError

MODEL_KEYS = ("sd_model_checkpoint", "forge_additional_modules", "forge_unet_storage_dtype")


def _error(key: str, message: str) -> ParamError:
    return ParamError(message, owner="settings", param=key)


def coerce_values(opts: Any, values: Any, cmd_opts: Any) -> dict[str, Any]:
    """The coerced values, or :class:`ValidationError` listing every rejected one."""

    from remi.server.runtime import unet_dtypes
    from remi.ui.settings import validate_settings

    return validate_settings(opts, values, cmd_opts, mode="webui", unet_dtypes=unet_dtypes)


def apply_values(opts: Any, values: Mapping[str, Any], config_filename: str | None) -> tuple[list[str], list[ParamError]]:
    """Apply coerced values: ``(changed keys, failures)``; saves the options when something changed."""

    from remi.server import runtime

    model_handlers = {
        "sd_model_checkpoint": runtime.select_checkpoint,
        "forge_additional_modules": runtime.select_modules,
        "forge_unet_storage_dtype": runtime.select_unet_dtype,
    }
    changed: list[str] = []
    failed: list[ParamError] = []
    for key, value in values.items():
        try:
            if (handler := model_handlers.get(key)) is not None:
                done = handler(value)
            else:
                before = opts.data.get(key)
                done = opts.set(key, value)
                if not done and value != before and opts.data.get(key) != value:
                    failed.append(_error(key, "the setting rejected the value"))
                    continue
        except Exception as error:
            failed.append(_error(key, f"{type(error).__name__}: {error}"))
            continue
        if done:
            changed.append(key)
    if changed and config_filename:
        opts.save(config_filename)
    return changed, failed
