"""Structured infotext parsing, parameter diffing, and output comparison."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from remi.image_meta import clip_infotext

if TYPE_CHECKING:
    from remi.files import FileStore

# Both run on text of any size (an image's own infotext, the compare form) under the GIL, so they
# stay linear. A tag never spans another "<" ("<lora:a<lora:a..." tried every "<" to the end of the
# text; "<lora:sty <lora:style:0.7>" now reads the inner tag). A key starts the line or follows a
# comma or a colon, the only places the first try at a chunk can fail and the next one succeed, and
# has no leading space to give back (a run without a colon was tried at every character); a key of
# only spaces still matches (and is skipped) as before.
_LORA_TAG_RE = re.compile(r"<(?:lora|lyco):([^:<>]+):([^<>]+)>", re.IGNORECASE)
_KV_RE = re.compile(r'(?<![^,:])(\s*+[^\s:,][^:,\n]*?|\s++):\s*+("(?:\\.|[^"\\])*"|\{[^{}]*\}|\[[^\[\]]*\]|[^,\n]*?)(?:,|$)')

_CORE_PARAM_MAP: dict[str, str] = {
    "Steps": "scripts.sampler.steps",
    "Sampler": "scripts.sampler.sampler_name",
    "Schedule type": "scripts.sampler.scheduler",
    "CFG scale": "core.cfg_scale",
    "Distilled CFG Scale": "core.distilled_cfg_scale",
    "Seed": "scripts.seed.seed",
    "Size": "core.size",
    "Model": "core.model",
    "Model hash": "core.model_hash",
    "Denoising strength": "core.denoising_strength",
    "Clip skip": "core.clip_skip",
    "Hires upscale": "core.hr_scale",
    "Hires steps": "core.hr_second_pass_steps",
    "Hires upscaler": "core.hr_upscaler",
    "Hires resize": "core.hr_resize",
    "Hires CFG Scale": "core.hr_cfg",
    "RNG": "core.rng",
    "Module 1": "core.module_1",
    "Version": "core.version",
}

_EXT_GROUP_PREFIXES: tuple[tuple[str, str], ...] = (
    ("ADetailer", "ADetailer"),
    ("ControlNet", "ControlNet"),
    ("DAVE", "DAVE"),
    ("FreeFuse", "FreeFuse"),
    ("Anima", "Anima"),
    ("Regional", "Regional"),
    ("Spectrum", "Spectrum"),
    ("NAG", "NAG"),
    ("Lora", "LoRA"),
    ("TI", "Embeddings"),
    ("Hires", "Hires"),
    ("Soft inpainting", "Soft Inpainting"),
    ("MultiDiffusion", "MultiDiffusion"),
    ("Detail Daemon", "Detail Daemon"),
)

_ADOPT_CORE_FIELDS: dict[str, tuple[str, bool]] = {
    "CFG scale": ("cfg_scale", True),
    "Distilled CFG Scale": ("distilled_cfg_scale", True),
    "Denoising strength": ("denoising_strength", True),
    "Hires steps": ("hr_second_pass_steps", True),
    "Hires upscaler": ("hr_upscaler", False),
}

_ADOPT_SCRIPT_FIELDS: dict[str, tuple[str, str, bool]] = {
    "Steps": ("sampler", "steps", True),
    "Sampler": ("sampler", "sampler_name", False),
    "Schedule type": ("sampler", "scheduler", False),
    "Seed": ("seed", "seed", True),
}


def _unquote(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return text


def _coerce_scalar(value: str) -> Any:
    text = _unquote(value)
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." not in text and "e" not in low:
            return int(text)
    except ValueError:
        pass
    try:
        num = float(text)
        if math.isfinite(num):
            return num
    except ValueError:
        pass
    return text


def _extract_loras(prompt: str, negative: str, params: Mapping[str, str]) -> dict[str, Any]:
    loras: dict[str, Any] = {}
    for text in (prompt, negative):
        for match in _LORA_TAG_RE.finditer(text or ""):
            name = match.group(1).strip()
            raw_weight = match.group(2).strip()
            try:
                parsed = float(raw_weight)
                weight: Any = parsed if math.isfinite(parsed) else raw_weight
            except ValueError:
                weight = raw_weight
            loras[name] = weight
    lora_hashes = params.get("Lora hashes")
    if lora_hashes:
        cleaned = _unquote(lora_hashes)
        for part in cleaned.split(","):
            if ":" in part:
                name = part.split(":", 1)[0].strip()
                if name and name not in loras:
                    loras[name] = 1.0
    return loras


def _split_prompt_tokens(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    tokens: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([<":
            depth += 1
            buf.append(ch)
        elif ch in ")]>":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in (",\n") and depth == 0:
            part = "".join(buf).strip()
            if part:
                tokens.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def _diff_tokens(text_a: str, text_b: str) -> dict[str, Any]:
    tokens_a = _split_prompt_tokens(text_a)
    tokens_b = _split_prompt_tokens(text_b)
    rem_b = Counter(tokens_b)
    unchanged: list[str] = []
    removed: list[str] = []
    for tok in tokens_a:
        if rem_b[tok] > 0:
            unchanged.append(tok)
            rem_b[tok] -= 1
        else:
            removed.append(tok)

    rem_a = Counter(tokens_a)
    added: list[str] = []
    for tok in tokens_b:
        if rem_a[tok] > 0:
            rem_a[tok] -= 1
        else:
            added.append(tok)

    return {
        "a": text_a,
        "b": text_b,
        "added": added,
        "removed": removed,
        "unchanged": unchanged,
    }


def _looks_like_params_line(line: str) -> bool:
    return bool(re.search(r"(?:^|,\s*)(?:Steps|Sampler|CFG scale|Seed|Size|Model|Denoising strength):", line))


def parse_infotext_fields(infotext: str | None) -> dict[str, Any]:
    """Parse A1111/Forge/Remi infotext into prompt, negative, params and LoRAs."""

    # rows stored before infotext was capped on ingest may be longer
    text = clip_infotext(infotext or "").replace("\r\n", "\n").strip()
    if not text:
        return {"prompt": "", "negative_prompt": "", "params": {}, "loras": {}}

    lines = text.split("\n")
    param_line = ""
    if lines and _looks_like_params_line(lines[-1]):
        param_line = lines.pop()

    prompt_lines: list[str] = []
    negative_lines: list[str] = []
    in_negative = False
    for line in lines:
        if not in_negative and line.startswith("Negative prompt:"):
            in_negative = True
            rest = line[len("Negative prompt:") :].strip()
            if rest:
                negative_lines.append(rest)
        elif in_negative:
            negative_lines.append(line)
        else:
            prompt_lines.append(line)

    prompt = "\n".join(prompt_lines).strip()
    negative = "\n".join(negative_lines).strip()
    params: dict[str, str] = {}
    if param_line:
        for match in _KV_RE.finditer(param_line):
            key = match.group(1).strip()
            val = _unquote(match.group(2))
            if key:
                params[key] = val

    loras = _extract_loras(prompt, negative, params)
    return {"prompt": prompt, "negative_prompt": negative, "params": params, "loras": loras}


def _extension_group(key: str) -> str:
    low = key.lower()
    for prefix, group in _EXT_GROUP_PREFIXES:
        if low.startswith(prefix.lower()):
            return group
    return "Other"


def _build_adopt_patch(source: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Build a one-click form patch adopting ``source``'s values wherever they differ from ``other``."""

    core: dict[str, Any] = {}
    scripts: dict[str, dict[str, Any]] = {}
    raw_params: dict[str, Any] = {}

    if source["prompt"] != other["prompt"]:
        core["prompt"] = source["prompt"]
    if source["negative_prompt"] != other["negative_prompt"]:
        core["negative_prompt"] = source["negative_prompt"]

    oth_p = other["params"]
    for key, val in source["params"].items():
        if oth_p.get(key) == val:
            continue
        scalar = _coerce_scalar(val)
        raw_params[key] = scalar
        if key == "Size" and "x" in val.lower():
            parts = val.lower().split("x", 1)
            if parts[0].strip().isdigit() and parts[1].strip().isdigit():
                core["width"] = int(parts[0].strip())
                core["height"] = int(parts[1].strip())
        elif key == "Hires upscale":
            core["enable_hr"] = True
            core["hr_scale"] = scalar
        elif (core_spec := _ADOPT_CORE_FIELDS.get(key)) is not None:
            field, coerce = core_spec
            core[field] = scalar if coerce else val
        elif (script_spec := _ADOPT_SCRIPT_FIELDS.get(key)) is not None:
            script_id, field, coerce = script_spec
            scripts.setdefault(script_id, {})[field] = scalar if coerce else val

    return {"core": core, "scripts": scripts, "raw_params": raw_params}


def diff_parameters(infotext_a: str | None, infotext_b: str | None) -> dict[str, Any]:
    """Compute structured diffs between two infotexts and one-click adoption patches."""

    parsed_a = parse_infotext_fields(infotext_a)
    parsed_b = parse_infotext_fields(infotext_b)

    prompt_diff = _diff_tokens(parsed_a["prompt"], parsed_b["prompt"])
    negative_diff = _diff_tokens(parsed_a["negative_prompt"], parsed_b["negative_prompt"])

    params_a: dict[str, str] = parsed_a["params"]
    params_b: dict[str, str] = parsed_b["params"]
    all_keys = list(dict.fromkeys([*params_a.keys(), *params_b.keys()]))

    core_diffs: list[dict[str, Any]] = []
    all_core: list[dict[str, Any]] = []
    extension_diffs: list[dict[str, Any]] = []

    for key in all_keys:
        in_a = key in params_a
        in_b = key in params_b
        val_a = _coerce_scalar(params_a[key]) if in_a else None
        val_b = _coerce_scalar(params_b[key]) if in_b else None
        changed = not (in_a and in_b and val_a == val_b)
        if key in _CORE_PARAM_MAP:
            all_core.append({"key": key, "a": val_a, "b": val_b, "changed": changed})
            if changed:
                kind = "changed" if (in_a and in_b) else ("added" if in_b else "removed")
                core_diffs.append({"key": key, "field": _CORE_PARAM_MAP[key], "a": val_a, "b": val_b, "kind": kind})
        elif changed:
            kind = "changed" if (in_a and in_b) else ("added" if in_b else "removed")
            extension_diffs.append({"group": _extension_group(key), "key": key, "a": val_a, "b": val_b, "kind": kind})

    loras_a: dict[str, Any] = parsed_a["loras"]
    loras_b: dict[str, Any] = parsed_b["loras"]
    lora_diffs: list[dict[str, Any]] = []
    for name in sorted(set(loras_a) | set(loras_b)):
        in_a, in_b = name in loras_a, name in loras_b
        if in_a and in_b and loras_a[name] == loras_b[name]:
            continue
        kind = "changed" if (in_a and in_b) else ("added" if in_b else "removed")
        lora_diffs.append({"name": name, "a": loras_a.get(name), "b": loras_b.get(name), "kind": kind})

    identical = (
        parsed_a["prompt"] == parsed_b["prompt"]
        and parsed_a["negative_prompt"] == parsed_b["negative_prompt"]
        and not core_diffs
        and not lora_diffs
        and not extension_diffs
    )

    return {
        "identical": identical,
        "prompt_diff": prompt_diff,
        "negative_diff": negative_diff,
        "core_diffs": core_diffs,
        "all_core": all_core,
        "lora_diffs": lora_diffs,
        "extension_diffs": extension_diffs,
        "adopt_b_patch": _build_adopt_patch(parsed_b, parsed_a),
        "adopt_a_patch": _build_adopt_patch(parsed_a, parsed_b),
    }


def _resolve_infotext(files: FileStore, file_id: str | None, infotext: str | None) -> str | None:
    if file_id is None:
        return infotext
    rec = files.get(file_id)
    if rec is None:
        from remi.library import BoardError

        raise BoardError(f"no output {file_id!r}", status=404)
    return (rec.infotext or "") if infotext is None else infotext


def compare_outputs(
    files: FileStore,
    *,
    id_a: str | None = None,
    id_b: str | None = None,
    infotext_a: str | None = None,
    infotext_b: str | None = None,
) -> dict[str, Any]:
    """Compare two gallery outputs (by file id and/or explicit infotext)."""

    text_a = _resolve_infotext(files, id_a, infotext_a)
    text_b = _resolve_infotext(files, id_b, infotext_b)
    diff = diff_parameters(text_a, text_b)
    return {
        "id_a": id_a,
        "id_b": id_b,
        "infotext_a": text_a or "",
        "infotext_b": text_b or "",
        **diff,
    }


__all__ = [
    "compare_outputs",
    "diff_parameters",
    "parse_infotext_fields",
]
