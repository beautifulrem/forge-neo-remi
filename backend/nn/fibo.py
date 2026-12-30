"""Bria Fibo 2.0 license metadata, VGL 2.0 JSON prompt helpers, detection and LoRA key mapping.

The DiT is ``backend.nn.fibo2.Fibo2Transformer`` (the released architecture); the text encoder and
caption cleaning are in ``backend.text_processing.fibo2_engine``. Fibo 2.0 weights are distributed
under **CC BY-NC 4.0** (non-commercial use unless licensed directly from Bria).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import torch

from backend.nn.anima_diffusers import dit_lora_key_map
from backend.nn.fibo2 import (
    FIBO2_MAX_REFERENCES,
    is_diffusers_fibo2_transformer,
    is_fibo2_state_dict,
)

FIBO_LICENSE = "CC-BY-NC-4.0"
FIBO_COMMERCIAL_USE = False
FIBO_LICENSE_NOTICE = (
    "Bria Fibo 2.0 weights are licensed under CC BY-NC 4.0 "
    "(non-commercial use only without a commercial license from Bria)."
)
FIBO_MAX_REFERENCES = FIBO2_MAX_REFERENCES

# region VGL 2.0 JSON structured prompt protocol

VGL_REQUIRED_FIELDS: tuple[str, ...] = (
    "short_description",
    "objects",
    "background_setting",
    "lighting",
    "aesthetics",
    "photographic_characteristics",
    "style_medium",
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_vgl_prompt(prompt: str) -> dict[str, Any] | None:
    """Parse a VGL 2.0 JSON structured prompt, or return ``None`` for plain text."""

    if not isinstance(prompt, str):
        return None
    stripped = _CODE_FENCE_RE.sub("", prompt.strip()).strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def validate_vgl_prompt(vgl: Mapping[str, Any]) -> list[str]:
    """Validate a VGL 2.0 structured prompt dict; returns a list of issues (empty = valid).
    Each is a ``Sentence``: its English text, and a template the UI translates."""

    from remi.ui.sentence import Sentence

    if not isinstance(vgl, Mapping):
        return [Sentence("The VGL prompt must be a JSON object.")]

    issues: list[str] = [
        Sentence("The VGL prompt lacks the required field '{{field}}'.", field=field)
        for field in VGL_REQUIRED_FIELDS
        if field not in vgl
    ]
    issues.extend(
        Sentence("VGL field '{{field}}' must be a non-empty string.", field=field)
        for field in ("short_description", "style_medium")
        if field in vgl and (not isinstance(vgl[field], str) or not vgl[field].strip())
    )

    if "objects" in vgl:
        objs = vgl["objects"]
        if not isinstance(objs, list):
            issues.append(Sentence("VGL field '{{field}}' must be a JSON array.", field="objects"))
        else:
            for idx, item in enumerate(objs):
                if not isinstance(item, Mapping):
                    issues.append(Sentence("VGL objects[{{index}}] must be a JSON object.", index=idx))
                    continue
                if not isinstance(item.get("description"), str) or not str(item.get("description")).strip():
                    issues.append(Sentence("VGL objects[{{index}}] needs a non-empty 'description'.", index=idx))

    for sub_obj in ("lighting", "aesthetics", "photographic_characteristics"):
        if sub_obj in vgl and not isinstance(vgl[sub_obj], Mapping):
            issues.append(Sentence("VGL field '{{field}}' must be a JSON object.", field=sub_obj))

    return issues


# endregion


# region Detection and LoRA


def is_fibo_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """A Fibo 2.0 DiT, native (ComfyUI) or Diffusers layout, with or without a prefix."""
    return is_fibo2_state_dict(state_dict) or is_diffusers_fibo2_transformer(state_dict)


def fibo_lora_key_map(sd: Mapping[str, torch.Tensor]) -> dict[str, object]:
    return dit_lora_key_map(sd)


# endregion
