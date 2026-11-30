"""Reading model-file metadata for the network browser (no WebUI imports).

* :func:`build_tags` — the training dataset tags of a kohya-trained network
  (``ss_tag_frequency``), most frequent first (from sd_forge_lora's editor).
* :func:`training_info` — the training facts the metadata dialog shows.
* :func:`detect_arch` — the ``PresetArch`` name a network or checkpoint was
  made for, from ``modelspec.*`` / ``ss_*`` keys (None when unknown).
* :func:`normalize_user_metadata` — validates an edit of the JSON sidecar.
"""

from __future__ import annotations

import base64
import binascii
import datetime
import json
import math
import os
import re
from collections.abc import Mapping
from typing import Any

from backend.nn.anima_layout import declared_depth as anima_declared_depth
from remi.image_meta import utf8_text
from remi.setting_values import MAX_NESTING, nested_deeper
from remi.ui.errors import ParamError
from remi.ui.sentence import Sentence

_ANIMA_DEPTH_LABELS: dict[int, str] = {
    28: "2B (28 blocks)",
    40: "2.9B (40 blocks)",
    52: "3.8B (52 blocks)",
}

ARCHS = ("sd", "xl", "flux", "klein", "qwen", "lumina", "zit", "wan", "anima", "ernie", "pid", "krea", "qwen21", "moss", "flux3", "sd3")
"""``modules_forge.presets.PresetArch`` names (kept in sync by a test)."""
SD_VERSIONS = ("Unknown", *ARCHS)
"""Values of the user-metadata ``sd version`` key (sd_forge_lora's ``network.SD_VERSION``)."""

HIDDEN_METADATA_KEYS = ("ssmd_cover_images", "modelspec.thumbnail")
"""Embedded images: far too large to show as text."""

TEXT_FIELDS = ("description", "activation text", "negative text", "notes")
USER_TEXT_LIMIT = 16 * 1024
PREFERRED_WEIGHT_LIMIT = 100
"""``preferred weight`` must lie in ±this (the editor uses the same bound)."""
PREFERRED_MODULES_KEY = "vae_te"
"""A checkpoint's preferred VAE / text encoder file names, applied with the
checkpoint (upstream 1f2f068d; the same sidecar key as upstream's editor)."""
PREFERRED_MODULES_LIMIT = 16


def preferred_modules(user: Mapping[str, Any]) -> list[str]:
    """The checkpoint's preferred modules (``vae_te``; upstream's older
    editor wrote one name as ``vae``), file names only."""

    value = user.get(PREFERRED_MODULES_KEY)
    if value is None:
        value = user.get("vae")
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return list(dict.fromkeys(os.path.basename(str(name).replace("\\", "/")) for name in value if isinstance(name, str) and name.strip() and name != "Built in"))[:PREFERRED_MODULES_LIMIT]


def _finite(text: str) -> float | None:
    number = float(text)
    return number if math.isfinite(number) else None


def loads(text: str | bytes) -> Any:
    """JSON with ``Infinity``, ``NaN`` and numbers out of a float's range
    (``1e999``) read as None: model files and sidecars are anyone's, and
    no answer of the API can hold those (nor can ``int()`` take them)."""

    return json.loads(text, parse_constant=lambda _name: None, parse_float=_finite)


def parse_json(value: Any) -> Any:
    """``value`` decoded when it is a JSON object/array string (safetensors
    headers keep nested values as strings); the string itself when it is not
    JSON or nests deeper than ``MAX_NESTING`` levels."""

    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            decoded = loads(value)
        except (ValueError, RecursionError):
            return value
        # read, but no answer could hold it (the serializer gives up past a few hundred levels) nor could it be walked
        return value if nested_deeper(decoded, MAX_NESTING) else utf8_text(decoded)
    return value


def _is_non_comma_tagset(tags: Mapping[str, int]) -> bool:
    return sum(len(tag) for tag in tags) / len(tags) >= 16


_re_word = re.compile(r"[-_\w']+")


def build_tags(metadata: Mapping[str, Any]) -> list[tuple[str, int]]:
    """``(tag, count)`` of the training captions, most frequent first.
    Captions that are sentences rather than tag lists are split into words
    of three letters or more."""

    tags: dict[str, int] = {}
    frequency = parse_json(metadata.get("ss_tag_frequency"))
    if isinstance(frequency, Mapping):
        for folder_tags in frequency.values():
            if not isinstance(folder_tags, Mapping):
                continue
            for tag, count in folder_tags.items():
                tag = str(tag).strip()
                if not tag:
                    continue
                try:
                    tags[tag] = tags.get(tag, 0) + int(count)
                except (TypeError, ValueError, OverflowError):
                    continue

    if tags and _is_non_comma_tagset(tags):
        words: dict[str, int] = {}
        for text, count in tags.items():
            for word in _re_word.findall(text):
                if len(word) >= 3:
                    words[word] = words.get(word, 0) + count
        tags = words

    return sorted(tags.items(), key=lambda item: (-item[1], item[0]))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text != "None" else None


def network_type(metadata: Mapping[str, Any]) -> str | None:
    """``LyCORIS`` (incl. its LoCon/LoHa/LoKr algorithms), ``DoRA`` or
    ``LoRA`` for kohya-style networks; None without training metadata."""

    module = (_text(metadata.get("ss_network_module")) or "").lower()
    args = parse_json(metadata.get("ss_network_args"))
    algo = str(args.get("algo", "")).lower() if isinstance(args, Mapping) else ""
    if "lycoris" in module or algo:
        return "LyCORIS"
    if isinstance(args, Mapping) and str(args.get("dora_wd", "")).lower() in ("true", "1"):
        return "DoRA"
    if module:
        return "LoRA"
    return None


def training_info(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The facts of a kohya / modelspec header worth showing: names,
    base model, network module and size, when it was trained, the bucket
    resolutions and the dataset size (absent keys are left out)."""

    info: dict[str, Any] = {}
    for key, name in (
        ("ss_output_name", "output_name"),
        ("ss_sd_model_name", "base_model"),
        ("ss_base_model_version", "base_model_version"),
        ("modelspec.architecture", "architecture"),
        ("modelspec.title", "title"),
        ("modelspec.author", "author"),
        ("modelspec.description", "description"),
        ("modelspec.license", "license"),
        ("ss_network_module", "module"),
        ("ss_optimizer", "optimizer"),
    ):
        if value := _text(metadata.get(key)):
            info[name] = value
    for key, name in (("ss_network_dim", "dim"), ("ss_network_alpha", "alpha"), ("ss_clip_skip", "clip_skip"), ("ss_epoch", "epochs"), ("ss_steps", "steps"), ("ss_learning_rate", "learning_rate"), ("ss_num_train_images", "train_images")):
        number = _number(metadata.get(key))
        if number is not None:
            info[name] = int(number) if number.is_integer() else number
    if kind := network_type(metadata):
        info["network_type"] = kind
    is_anima_meta = detect_arch(metadata) == "anima" or "anima" in (_text(metadata.get("ss_sd_model_name")) or "").lower()
    if is_anima_meta and (depth := anima_declared_depth(metadata)) is not None:
        info["anima_depth"] = _ANIMA_DEPTH_LABELS.get(depth, f"{depth} blocks")

    started = _number(metadata.get("ss_training_started_at")) or _number(metadata.get("ss_training_finished_at"))
    if started:
        try:
            info["trained_at"] = datetime.datetime.fromtimestamp(started, datetime.UTC).isoformat()
        except (OverflowError, OSError, ValueError):
            pass

    buckets = parse_json(metadata.get("ss_bucket_info"))
    if isinstance(buckets, Mapping) and isinstance(buckets.get("buckets"), Mapping):
        resolutions: dict[str, int] = {}
        for bucket in buckets["buckets"].values():
            try:
                width, height = bucket["resolution"]
                resolutions[f"{int(width)}x{int(height)}"] = resolutions.get(f"{int(width)}x{int(height)}", 0) + int(bucket.get("count", 0))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        if resolutions:
            info["resolutions"] = [{"resolution": name, "count": count} for name, count in sorted(resolutions.items(), key=lambda item: -item[1])]

    dirs = parse_json(metadata.get("ss_dataset_dirs"))
    if isinstance(dirs, Mapping):
        images = 0
        for params in dirs.values():
            if isinstance(params, Mapping):
                images += int(_number(params.get("img_count")) or 0)
        if images:
            info["dataset_size"] = images
    return info


_ARCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (arch, re.compile(pattern))
    for arch, pattern in (
        ("qwen21", r"qwen[-_ ]?image[-_ ]?2\.?1"),
        ("qwen", r"qwen[-_ ]?image"),
        ("flux3", r"flux[-_. ]?3"),
        ("klein", r"flux[-_. ]?2|klein"),
        # FLUX.1 Krea [dev] is a Flux.1 model; "krea" alone is Krea 2
        ("flux", r"flux.*krea|krea[-_. ]?flux"),
        ("krea", r"krea"),
        ("flux", r"flux"),
        ("sd3", r"stable-diffusion-v?3|(?:^|[^a-z])sd[-_ ]?3(?:[-_.]?5)?(?:[^0-9]|$)"),
        ("xl", r"(?:^|[^a-z])(?:sdxl|stable-diffusion-xl|xl[-_]?v?1|sd[-_]?xl|illustrious|pony|noobai)"),
        ("lumina", r"lumina"),
        ("zit", r"z[-_]?image"),
        ("wan", r"(?:^|[^a-z])wan[-_ ]?2"),
        ("anima", r"anima"),
        ("ernie", r"ernie"),
        ("pid", r"(?:^|[^a-z])pid(?:[^a-z]|$)"),
        ("moss", r"moss[-_ ]?(?:image|base|edit)"),
        ("sd", r"stable-diffusion-v1|(?:^|[^a-z])sd[-_ ]?v?1(?:[-_.]?5)?(?:[^0-9]|$)"),
    )
)


def detect_arch(metadata: Mapping[str, Any]) -> str | None:
    """The ``PresetArch`` name from ``modelspec.architecture``,
    ``ss_base_model_version``, ``base_model``, ``adapter_config`` or the
    network module; None when the header does not say (SD 2.x, unknown trainers)."""

    if str(metadata.get("ss_v2", "")).lower() == "true":
        return None
    for key in ("modelspec.architecture", "ss_base_model_version", "base_model", "ss_network_module"):
        value = (_text(metadata.get(key)) or "").lower()
        if not value:
            continue
        for arch, pattern in _ARCH_PATTERNS:
            if pattern.search(value):
                return arch
    adapter_cfg = parse_json(metadata.get("adapter_config"))
    if isinstance(adapter_cfg, Mapping) and "moss" in str(adapter_cfg.get("format", "")).lower():
        return "moss"
    unsloth_meta = parse_json(metadata.get("unsloth_metadata"))
    if isinstance(unsloth_meta, Mapping):
        family = str(unsloth_meta.get("family", "")).lower()
        for arch, pattern in _ARCH_PATTERNS:
            if pattern.search(family):
                return arch
    if any(key == "anima_num_blocks" or key.startswith("anima_v2_adapter_") for key in metadata):
        return "anima"
    return None


def cover_image(metadata: Mapping[str, Any]) -> bytes | None:
    """The first embedded cover image (``ssmd_cover_images``, base64)."""

    covers = parse_json(metadata.get("ssmd_cover_images"))
    if not isinstance(covers, list):
        return None
    for cover in covers:
        if isinstance(cover, str) and cover:
            try:
                return base64.b64decode(cover, validate=False)
            except (binascii.Error, ValueError):
                continue
    return None


def visible_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The header without embedded images, nested JSON strings decoded."""

    return {str(key): parse_json(value) for key, value in metadata.items() if key not in HIDDEN_METADATA_KEYS}


def parse_tags(value: Any) -> list[str]:
    """User tags: a list of strings or one comma-separated string."""

    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)):
        return []
    seen: dict[str, None] = {}
    for tag in value:
        text = str(tag).strip()
        if text:
            seen.setdefault(text, None)
    return list(seen)


def preferred_weight(user: Mapping[str, Any]) -> float | None:
    """The user's preferred weight; None when unset or 0 (= the default multiplier)."""

    weight = _number(user.get("preferred weight"))
    return weight if weight else None


def normalize_user_metadata(values: Mapping[str, Any]) -> dict[str, Any]:
    """Checks the known keys of a user-metadata edit (``None`` removes a
    key) and returns them normalised; unknown keys pass unchanged.

    Raises a ``ParamError`` (a ValueError) on ``user_metadata`` naming the
    first bad key, with a sentence the UI translates."""

    out: dict[str, Any] = {}
    for key, value in values.items():
        key = str(key)
        if value is None:
            out[key] = None
        elif key in TEXT_FIELDS:
            if not isinstance(value, str):
                raise ParamError(Sentence("{{key}} must be text", key=repr(key)), param="user_metadata")
            if len(value) > USER_TEXT_LIMIT:
                raise ParamError(Sentence("{{key}} is too long", key=repr(key)), param="user_metadata")
            out[key] = value
        elif key == "preferred weight":
            number = value if isinstance(value, (int, float)) and not isinstance(value, bool) else _number(value) if isinstance(value, str) and value.strip() else None
            if number is None or not math.isfinite(number) or not -PREFERRED_WEIGHT_LIMIT <= number <= PREFERRED_WEIGHT_LIMIT:
                raise ParamError(Sentence("{{key}} must be a number between {{minimum}} and {{maximum}}", key=repr(key), minimum=-PREFERRED_WEIGHT_LIMIT, maximum=PREFERRED_WEIGHT_LIMIT), param="user_metadata")
            out[key] = float(number)
        elif key == "sd version":
            if value not in SD_VERSIONS:
                raise ParamError(Sentence("{{key}} must be one of {{choices}}", key=repr(key), choices=", ".join(SD_VERSIONS)), param="user_metadata")
            out[key] = value
        elif key == "tags":
            if not isinstance(value, (str, list, tuple)):
                raise ParamError(Sentence("{{key}} must be a list of text", key=repr(key)), param="user_metadata")
            out[key] = parse_tags(value)
        elif key == PREFERRED_MODULES_KEY:
            if not isinstance(value, (list, tuple)) or not all(isinstance(name, str) for name in value):
                raise ParamError(Sentence("{{key}} must be a list of file names", key=repr(key)), param="user_metadata")
            if len(value) > PREFERRED_MODULES_LIMIT:
                raise ParamError(Sentence("{{key}} holds at most {{maximum}} names", key=repr(key), maximum=PREFERRED_MODULES_LIMIT), param="user_metadata")
            names = preferred_modules({key: value})
            out[key] = names or None
        else:
            out[key] = value
    return out
