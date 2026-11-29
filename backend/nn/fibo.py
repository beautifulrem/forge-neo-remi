"""Bria Fibo 2.0 license metadata, VGL 2.0 JSON prompt helpers, detection aliases and workflow advice.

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

from backend.nn.fibo2 import (
    DIFFUSERS_CLASS,  # noqa: F401  (re-exported)
    DIFFUSERS_PIPELINE_CLASSES,  # noqa: F401
    FIBO2_INT8_LINEAR_SUFFIXES,
    FIBO2_MAX_REFERENCES,
    FIBO2_SENSITIVE_PREFIXES,
    fast_forward_fibo2,
    fibo2_diffusers_primary_file,
    is_diffusers_fibo2_transformer,
    is_fibo2_checkpoint_dir,
    is_fibo2_diffusers_dir,
    is_fibo2_state_dict,
    is_sharded_fibo2_transformer_dir,
    load_fibo2_diffusers_dir,
)

FIBO_LICENSE = "CC-BY-NC-4.0"
FIBO_COMMERCIAL_USE = False
FIBO_LICENSE_NOTICE = (
    "Bria Fibo 2.0 weights are licensed under CC BY-NC 4.0 "
    "(non-commercial use only without a commercial license from Bria)."
)
FIBO_MAX_REFERENCES = FIBO2_MAX_REFERENCES

FIBO_SENSITIVE_PREFIXES = FIBO2_SENSITIVE_PREFIXES
FIBO_INT8_LINEAR_SUFFIXES = FIBO2_INT8_LINEAR_SUFFIXES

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

    issues: list[str] = []
    for field in VGL_REQUIRED_FIELDS:
        if field not in vgl:
            issues.append(Sentence("The VGL prompt lacks the required field '{{field}}'.", field=field))

    for field in ("short_description", "style_medium"):
        if field in vgl and (not isinstance(vgl[field], str) or not vgl[field].strip()):
            issues.append(Sentence("VGL field '{{field}}' must be a non-empty string.", field=field))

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


def format_vgl_for_encoder(prompt: str) -> str:
    """The text Qwen3-VL-4B reads for a VGL JSON caption (a generation), or plain prose untouched."""

    from backend.text_processing.fibo2_engine import build_prompt

    if parse_vgl_prompt(prompt) is None:
        return prompt
    # as the pipeline: keys in their order, empty values and scores dropped, compact
    return build_prompt(_CODE_FENCE_RE.sub("", prompt.strip()).strip())[0]


# endregion


# region Detection, Diffusers dir loading, LoRA, Spectrum & workflow advice


def is_fibo_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """A Fibo 2.0 DiT, native (ComfyUI) or Diffusers layout, with or without a prefix."""
    return is_fibo2_state_dict(state_dict) or is_diffusers_fibo2_transformer(state_dict)


fibo_diffusers_primary_file = fibo2_diffusers_primary_file
is_fibo_diffusers_dir = is_fibo2_diffusers_dir
is_sharded_fibo_transformer_dir = is_sharded_fibo2_transformer_dir
is_fibo_checkpoint_dir = is_fibo2_checkpoint_dir
load_fibo_diffusers_dir = load_fibo2_diffusers_dir


def fibo_lora_key_map(sd: Mapping[str, torch.Tensor]) -> dict[str, object]:
    key_map: dict[str, object] = {}

    def register(bare: str, target: str) -> None:
        flat = bare.replace(".", "_")
        for prefix in ("", "diffusion_model.", "transformer.", "base_model.model.", "base_model.model.diffusion_model.", "base_model.model.transformer."):
            key_map[f"{prefix}{bare}"] = target
        key_map[f"lora_unet_{flat}"] = target
        key_map[f"lycoris_{flat}"] = target
        key_map[f"lora_transformer_{flat}"] = target

    for k in sd:
        if k.startswith("diffusion_model.") and k.endswith(".weight"):
            register(k[len("diffusion_model.") : -len(".weight")], k)
    return key_map


fast_forward_fibo = fast_forward_fibo2


_FIBO_TURBO_RE = re.compile(r"(?:^|[-_ /])(?:turbo|4[-_]?steps?|edit[-_ ]?turbo)(?:$|[-_ /.])", re.IGNORECASE)


def fibo_workflow_advice(p, *, opts=None) -> list[str]:
    """Non-blocking workflow advice for Bria Fibo 2.0 (4-step Edit Turbo vs Dev,
    VGL JSON validation, reference limits, and CC BY-NC 4.0 license notice)."""

    sd_model = getattr(p, "sd_model", None)
    if sd_model is None or not (getattr(sd_model, "is_fibo_engine", False) or type(sd_model).__name__ == "Fibo2"):
        return []

    from backend.nn.dit_registry import _prompt_and_checkpoint_names
    from remi.ui.sentence import Sentence

    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    combined = " ".join([ckpt_name, *lora_names]).strip()
    is_turbo = bool(getattr(sd_model, "is_fibo_turbo", False)) or bool(combined and _FIBO_TURBO_RE.search(combined))

    advice: list[str] = []
    steps = getattr(p, "steps", None)
    cfg = getattr(p, "cfg_scale", None)
    if is_turbo:
        if (isinstance(steps, (int, float)) and steps > 8) or (isinstance(cfg, (int, float)) and cfg > 1.5):
            advice.append(
                Sentence("Bria Fibo 2.0 Edit Turbo detected with steps={{steps}}, cfg={{cfg}}: the 4-step Edit Turbo variant works best at 4 steps with CFG 1.0.", steps=steps, cfg=cfg)
            )
    elif isinstance(steps, (int, float)) and steps <= 8 and isinstance(cfg, (int, float)) and cfg <= 1.2:
        advice.append(
            Sentence("Bria Fibo 2.0 Dev detected with steps={{steps}}, cfg={{cfg}}: the undistilled 8.1B Dev checkpoint typically needs ~28-50 steps and CFG 3.5-5.0.", steps=steps, cfg=cfg)
        )

    prompt = getattr(p, "prompt", None)
    if isinstance(prompt, str) and prompt.strip().startswith("{"):
        parsed = parse_vgl_prompt(prompt)
        if parsed is None:
            advice.append("Bria Fibo 2.0: prompt begins with '{' but is not valid JSON; fix syntax or use the VGL JSON Builder.")
        else:
            advice.extend(validate_vgl_prompt(parsed))  # each a sentence of its own (the UI translates it)

    refs = [*(getattr(sd_model, "ref_latents", None) or ())]
    if getattr(sd_model, "ini_latent", None) is not None:
        refs.append(sd_model.ini_latent)
    if len(refs) > FIBO_MAX_REFERENCES:
        advice.append(Sentence("Bria Fibo 2.0 supports at most {{max}} reference images; {{count}} are attached.", max=FIBO_MAX_REFERENCES, count=len(refs)))

    return advice


# endregion
