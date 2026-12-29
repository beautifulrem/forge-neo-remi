"""Z-Image variant detection: Turbo, Base, Omni, Edit.

What tells the releases apart (checked against the Hub, 2026-11):

- ``Tongyi-MAI/Z-Image-Turbo`` and ``Tongyi-MAI/Z-Image`` (Base) share one transformer layout and both
  declare ``ZImagePipeline``; their Diffusers folders differ only in ``scheduler/scheduler_config.json``
  (``shift`` 3.0 Turbo, 6.0 Base). Their single files (``Comfy-Org/Z-Image[-Turbo]``) carry no metadata,
  so a single file is told apart by its name or, failing that, by ``x_pad_token``: that token is only
  trained on token counts that are not a multiple of 32, so it survives most fine-tunes and every
  repackaging (bf16, int8 ConvRot) of the two official releases.
- Z-Image-Omni-Base and Z-Image-Edit are announced, not released. diffusers' ``ZImageOmniPipeline`` (the
  only published reference) adds a SigLIP2 branch to the transformer (``siglip_embedder``,
  ``siglip_refiner``, ``siglip_pad_token``; config ``siglip_feat_dim``) and a ``siglip`` pipeline
  component, so those keys mark the Omni layout. Edit has no public spec. An Omni transformer named "edit" uses
  the Edit label. A filename alone cannot enable reference conditioning.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping

import torch

TURBO, BASE, OMNI, EDIT, UNKNOWN = "turbo", "base", "omni", "edit", "unknown"
ZIMAGE_VARIANTS = (TURBO, BASE, OMNI, EDIT)
REFERENCE_VARIANTS = frozenset({OMNI, EDIT})
DEFAULT_VARIANT = UNKNOWN
"""An unnamed file that matches neither official ``x_pad_token``: unconfirmed variant."""

LABELS = {TURBO: "Z-Image-Turbo", BASE: "Z-Image Base", OMNI: "Z-Image-Omni", EDIT: "Z-Image-Edit", UNKNOWN: "Z-Image"}

SAMPLING = {
    # Tongyi-MAI/Z-Image-Turbo: model card 8 NFE (9 steps), guidance 0 (CFG 1); scheduler shift 3.0
    TURBO: {"steps": 9, "cfg": 1.0, "shift": 3.0},
    # Tongyi-MAI/Z-Image: model card 28-50 steps, guidance 3.0-5.0; scheduler shift 6.0
    BASE: {"steps": 30, "cfg": 4.0, "shift": 6.0},
    # Tongyi-MAI/Z-Image README model zoo: Omni-Base and Edit run 50 steps with CFG (no scheduler published)
    OMNI: {"steps": 50, "cfg": 4.0, "shift": None},
    EDIT: {"steps": 50, "cfg": 4.0, "shift": None},
}

SIGLIP_KEYS = ("siglip_embedder.", "siglip_refiner.", "siglip_pad_token")

TURBO_NAME_RE = re.compile(r"(?:(?:^|[-_ ./])(?:turbo|zit|distill(?:ed)?|[48][-_]?steps?)|(?-i:(?<=[a-z])ZIT))(?:$|[-_ ./\d])", re.IGNORECASE)
OMNI_NAME_RE = re.compile(r"(?:^|[-_ ./])omni(?:$|[-_ ./])", re.IGNORECASE)
EDIT_NAME_RE = re.compile(r"(?:^|[-_ ./])edit(?:$|[-_ ./\d])", re.IGNORECASE)
BASE_NAME_RE = re.compile(r"(?:^|[-_ ./])base(?:$|[-_ ./\d])", re.IGNORECASE)

# First 32 values of ``x_pad_token`` in the official releases (bf16, Comfy-Org/Z-Image[-Turbo] split files)
_X_PAD_SIGNATURES = {
    BASE: (0.039062, -0.166016, -0.133789, -0.043457, 0.294922, -0.025879, -0.116699, -0.032715, 0.140625, 0.093262, -0.04834, -0.157227, 0.070312, -0.055176, -0.222656, 0.044434, 0.123047, -0.007538, -0.242188, -0.058838, 0.067871, -0.170898, -0.488281, -0.099609, 0.141602, -0.083496, 0.06543, 0.178711, -0.033691, -0.170898, -0.137695, -0.015564),
    TURBO: (0.061768, -0.067383, -0.027466, 0.004791, 0.155273, -0.019409, -0.044189, 0.042236, 0.072266, -0.019897, -0.035156, -0.071289, -0.000534, -0.011108, -0.150391, 0.031738, 0.069336, 0.03418, -0.086426, -0.029785, -0.002853, -0.064941, -0.172852, -0.019165, -0.037354, -0.033447, 0.03418, 0.050781, 0.010193, -0.078125, -0.062988, 0.022583),
}
_SIGNATURE_MIN_COSINE = 0.97  # the two releases sit at 0.88 to each other


def _strip(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def has_siglip_branch(keys) -> bool:
    return any(_strip(k).startswith(SIGLIP_KEYS) for k in keys)


def variant_from_name(name: str | os.PathLike | None) -> str | None:
    """The variant a file or folder name states, if any (Edit before Omni before Turbo before Base)."""

    if not name:
        return None
    stem = os.path.basename(os.path.normpath(os.fspath(name)))
    for variant, pattern in ((EDIT, EDIT_NAME_RE), (OMNI, OMNI_NAME_RE), (TURBO, TURBO_NAME_RE), (BASE, BASE_NAME_RE)):
        if pattern.search(stem):
            return variant
    return None


def variant_from_x_pad_token(state_dict: Mapping[str, torch.Tensor]) -> str | None:
    """Base or Turbo when ``x_pad_token`` still matches one official release, else ``None``."""

    token = next((v for k, v in state_dict.items() if _strip(k) == "x_pad_token"), None)
    if not isinstance(token, torch.Tensor) or token.numel() < 32 or not token.is_floating_point():
        return None
    try:
        values = token.detach().reshape(-1)[:32].float().cpu()
    except Exception:
        return None
    scores = {v: torch.nn.functional.cosine_similarity(values, torch.tensor(sig), dim=0).item() for v, sig in _X_PAD_SIGNATURES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= _SIGNATURE_MIN_COSINE else None


def detect_zimage_variant(state_dict: Mapping[str, torch.Tensor], *, path: str | os.PathLike | None = None, metadata: Mapping | None = None) -> str:
    """Variant of a loaded Z-Image transformer: structural SigLIP weights, explicit metadata, non-reference name, then ``x_pad_token``."""

    named = variant_from_name(path)
    if has_siglip_branch(state_dict.keys()):
        return EDIT if named == EDIT else OMNI
    declared = str((metadata or {}).get("zimage_variant", "") or "").lower()
    if declared in ZIMAGE_VARIANTS or declared == UNKNOWN:
        return declared
    if named is not None and named not in REFERENCE_VARIANTS:
        return named
    return variant_from_x_pad_token(state_dict) or UNKNOWN


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def variant_from_diffusers_dir(root: str | os.PathLike) -> str | None:
    """Variant a Diffusers pipeline folder declares: Omni (SigLIP component / config / pipeline class), else Base or
    Turbo from ``scheduler_config.json``'s ``shift`` (6.0 Base, 3.0 Turbo), else ``None``."""

    root = os.fspath(root)
    index = _read_json(os.path.join(root, "model_index.json"))
    transformer = _read_json(os.path.join(root, "transformer", "config.json"))
    if "siglip" in index or transformer.get("siglip_feat_dim") or "Omni" in str(index.get("_class_name", "")):
        return EDIT if variant_from_name(root) == EDIT else OMNI
    shift = _read_json(os.path.join(root, "scheduler", "scheduler_config.json")).get("shift")
    if isinstance(shift, (int, float)):
        if abs(float(shift) - 6.0) < 1e-3:
            return BASE
        if abs(float(shift) - 3.0) < 1e-3:
            return TURBO
    return None


def siglip_dirs(root: str | os.PathLike) -> tuple[str, str] | None:
    """``(model_dir, processor_dir)`` of a pipeline folder's SigLIP2 vision encoder (``ZImageOmniPipeline``)."""

    root = os.fspath(root)
    model_dir = os.path.join(root, "siglip")
    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        return None
    processor_dir = os.path.join(root, "siglip_processor")
    if not os.path.isfile(os.path.join(processor_dir, "preprocessor_config.json")):
        processor_dir = model_dir
    return model_dir, processor_dir
