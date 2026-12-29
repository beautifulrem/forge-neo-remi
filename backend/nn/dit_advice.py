"""Structured and runtime workflow advice evaluators for built-in DiT families."""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from backend.nn.zimage_variant import REFERENCE_VARIANTS, SAMPLING, TURBO_NAME_RE, variant_from_name
from remi.ui.sentence import Sentence, sentence_fields

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class AdviceItem:
    """Actionable structured workflow advice for pre-submit UI chips and runtime hints."""

    code: str
    severity: Severity
    message: str
    patch: dict[str, Any] | None = None
    action_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "patch": dict(self.patch) if self.patch is not None else None,
        }
        if self.action_label is not None:
            data["action_label"] = self.action_label
        data.update(sentence_fields(self.message))
        return data


_MOSS_FEW_STEP_RE = re.compile(r"(?:^|[-_ /])(?:turbo|dmd2?|idm|2[-_]?steps?|3[-_]?steps?|4[-_]?steps?|8[-_]?steps?|16[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_2STEP_RE = re.compile(r"(?:^|[-_ /])(?:2[-_]?steps?|idm[-_ ]?2[-_ ]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_3STEP_RE = re.compile(r"(?:^|[-_ /])(?:3[-_]?steps?|mini[-_ ]?turbo)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_DMD2_8STEP_RE = re.compile(r"(?:^|[-_ /])(?:dmd2|8[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_4STEP_RE = re.compile(r"(?:^|[-_ /])4[-_]?steps?(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_16STEP_RE = re.compile(r"(?:^|[-_ /])16[-_]?steps?(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_KROMOSS_RE = re.compile(r"(?:^|[-_ /])kromoss(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_OPD_RE = re.compile(r"(?:^|[-_ /])opd(?:[-_ ]?prim(?:ed|ing))?(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_EDIT_RE = re.compile(r"(?:^|[-_ /])(?:moss[-_ ]?edit|moss[-_ ]?image[-_ ]?edit)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_EDIT_HQ_RE = re.compile(r"(?:^|[-_ /])edit[-_ ]?hq(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_EDIT_HQ_V5_RE = re.compile(r"edit[-_ ]?hq[-_ ]?v5", re.IGNORECASE)
_MOSS_CHARREF_RE = re.compile(r"(?:^|[-_ /])(?:char[-_ ]?ref|character[-_ ]?ref)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_COLOR_DEPTH_RE = re.compile(r"color[-_ ]?depth[-_ ]?control", re.IGNORECASE)
_MOSS_SMALL_ENCODER_RE = re.compile(r"(?:qwen[-_ .]?3[._]?5[-_ ]?(?:0[._]?8|2|4)b|smaller[-_ ]?encoder|mini[-_ ]?encoder|encoder[-_ ]?adapter)", re.IGNORECASE)
_KREA2_TURBO_RE = re.compile(r"(?:^|[-_ /])turbo(?:$|[-_ /.])", re.IGNORECASE)
_KREA2_RAW_RE = re.compile(r"(?:^|[-_ /])raw(?:$|[-_ /.])", re.IGNORECASE)
_KREA2_EDIT_RE = re.compile(r"(?:^|[-_ /])(?:krea[-_ ]?2[-_ ]?(?:(?:identity|general)[-_ ]?)?edit|krea2edit)(?:$|[-_ /.])", re.IGNORECASE)
_KREA2_EDIT_V2_BOOST = (
    (re.compile(r"(?:^|[-_ /])krea[-_ ]?2[-_ ]?identity[-_ ]?edit[-_ ]?v2(?:$|[-_ /.])", re.IGNORECASE), "Identity Edit V2", 2.0),
    (re.compile(r"(?:^|[-_ /])krea[-_ ]?2[-_ ]?general[-_ ]?edit[-_ ]?v2(?:$|[-_ /.])", re.IGNORECASE), "General Edit V2", 4.0),
)
_ANIMA_DISTILLED_LORA_RE = re.compile(r"(?:^|[^a-z0-9])(?:turbo|lightning|lcm|hyper|dmd2?)(?:[^a-z0-9]|$)", re.IGNORECASE)
_ANIMA_EDIT_RE = re.compile(r"(?:^|[^a-z0-9])edit(?:[^a-z0-9]|$)", re.IGNORECASE)
_LORA_WITH_WEIGHT_RE = re.compile(r"<(?:lora|lyco):([^:>]+)(?::([^:>]*))?", re.IGNORECASE)
_RGBA_PROMPT_RE = re.compile(r"(?:\brgba\b|\btransparent\b|\balpha\s+channel\b|透明背景|透明图|透明通道)", re.IGNORECASE)

FLUX3_MAX_REFERENCES = 10
QWEN21_MAX_REFERENCES = 10
_QWEN21_TURBO_RE = re.compile(r"(?:^|[-_ /])(?:turbo\d*|distill(?:ed)?|8[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_QWEN21_RGBA_PROMPT_RE = _RGBA_PROMPT_RE
_ERNIE_TURBO_RE = re.compile(r"(?:^|[-_ /])(?:turbo|distill(?:ed)?|8[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_FIBO_TURBO_RE = re.compile(r"(?:^|[-_ /])(?:turbo|4[-_]?steps?|edit[-_ ]?turbo)(?:$|[-_ /.])", re.IGNORECASE)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float))


def _high_steps_or_cfg(steps: Any, cfg: Any, step_limit: int | float, cfg_limit: float = 1.5, *, strict_steps: bool = False) -> bool:
    step_hit = _is_num(steps) and (steps > step_limit if strict_steps else steps >= step_limit)
    return step_hit or (_is_num(cfg) and cfg > cfg_limit)


def _low_steps_cfg(steps: Any, cfg: Any, step_limit: int | float, cfg_limit: float, *, either: bool = False, strict_steps: bool = False) -> bool:
    step_hit = _is_num(steps) and (steps < step_limit if strict_steps else steps <= step_limit)
    cfg_hit = _is_num(cfg) and cfg <= cfg_limit
    return (step_hit or cfg_hit) if either else (step_hit and cfg_hit)


def _opt_bool(opts: Any, key: str, default: bool) -> bool:
    return bool(getattr(opts, key, default)) if opts is not None else default


def _model_for(p: Any, flag: str, cls_name: str | None = None) -> Any | None:
    sd_model = getattr(p, "sd_model", None)
    if sd_model is not None and (getattr(sd_model, flag, False) or (cls_name is not None and type(sd_model).__name__ == cls_name)):
        return sd_model
    return None


def _combined(ckpt_name: str, lora_names: list[str]) -> str:
    return " ".join([ckpt_name, *lora_names]).strip()


def _step_cfg_patch(steps: int, cfg: float, **extra: Any) -> dict[str, Any]:
    return {"sampler.steps": {"value": steps}, "cfg_scale": {"value": cfg}, **{key: {"value": val} for key, val in extra.items()}}


def _opt_patch(opt_key: str, opt_val: Any) -> dict[str, Any]:
    return {"__options__": {opt_key: opt_val}}


def _active_lora_names_from_prompts(prompts: list[str]) -> list[str]:
    names: list[str] = []
    for prompt_text in prompts:
        for match in _LORA_WITH_WEIGHT_RE.finditer(prompt_text):
            name = match.group(1).strip()
            raw_weight = (match.group(2) or "").strip()
            if raw_weight:
                try:
                    if float(raw_weight) == 0.0:
                        continue
                except ValueError:
                    pass
            if name:
                names.append(name)
    return names


def _prompt_and_checkpoint_names(p) -> tuple[str, list[str]]:
    sd_model = getattr(p, "sd_model", None)
    ckpt_name = str(getattr(getattr(sd_model, "sd_checkpoint_info", None), "name", "") or "")
    texts = [
        t
        for t in (getattr(p, "prompt", None), getattr(p, "hr_prompt", None), *(getattr(p, "all_prompts", None) or ()), *(getattr(p, "prompts", None) or ()), *(getattr(p, "hr_prompts", None) or ()))
        if isinstance(t, str) and t
    ]
    return ckpt_name, _active_lora_names_from_prompts(texts)


def _resolve_opts(opts):
    if opts is not None:
        return opts
    try:
        from modules import shared

        return shared.opts
    except Exception:
        return None


def _count_sd_model_refs(sd_model: Any) -> int:
    return len(getattr(sd_model, "ref_latents", None) or ()) + (1 if getattr(sd_model, "ini_latent", None) is not None else 0)


def _workflow_messages(structured_fn: Callable[..., list[AdviceItem]]) -> Callable[..., list[str]]:
    def _advice(p, *, opts=None) -> list[str]:
        return [item.message for item in structured_fn(p, opts=opts)]

    return _advice


def _rgba_jpeg_item(code: str, message: Sentence) -> AdviceItem:
    return AdviceItem(code, "warning", message, _opt_patch("samples_format", "png"), action_label="Switch Output to PNG")


def _zimage_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured workflow advice for Z-Image (Turbo, Base, Omni / Edit)."""

    if (sd_model := _model_for(p, "is_zimage_engine", "ZImage")) is None:
        return []

    from backend.nn.zimage_variant import DEFAULT_VARIANT, LABELS, REFERENCE_VARIANTS, TURBO, variant_from_name

    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    variant = getattr(sd_model, "zimage_variant", None) or variant_from_name(ckpt_name) or DEFAULT_VARIANT
    if variant not in REFERENCE_VARIANTS and any(TURBO_NAME_RE.search(name) for name in lora_names):
        variant = TURBO  # a Turbo / distill LoRA (Comfy-Org's distill patch) on Base samples like Turbo
    label, rec = LABELS[variant], SAMPLING[variant]
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)

    items: list[AdviceItem] = []
    if variant == TURBO:
        if _high_steps_or_cfg(steps, cfg, 16):
            items.append(AdviceItem("zimage.turbo_mismatch", "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the 8-step distilled Turbo variant works best at ~8 steps with CFG 1.0.", label=label, steps=steps, cfg=cfg), _step_cfg_patch(SAMPLING["turbo"]["steps"], SAMPLING["turbo"]["cfg"])))
    elif _low_steps_cfg(steps, cfg, 10, 1.2):
        if variant in REFERENCE_VARIANTS:
            items.append(AdviceItem("zimage.omni_low_steps", "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the undistilled Omni / Edit models run ~{{rec_steps}} steps with CFG.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"]), _step_cfg_patch(SAMPLING["omni"]["steps"], SAMPLING["omni"]["cfg"])))
        else:
            items.append(AdviceItem("zimage.base_low_steps", "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: undistilled Z-Image Base typically needs ~28-50 steps, CFG 3.0-5.0 and Shift {{shift}} (or use Z-Image-Turbo for 8-step CFG 1.0).", label=label, steps=steps, cfg=cfg, shift=rec["shift"]), _step_cfg_patch(SAMPLING["base"]["steps"], SAMPLING["base"]["cfg"], distilled_cfg_scale=SAMPLING["base"]["shift"])))

    if variant in REFERENCE_VARIANTS:
        do_ref = _opt_bool(opts, "zimage_do_reference", True)
        if _count_sd_model_refs(sd_model) > 0 and not do_ref:
            items.append(AdviceItem("zimage.ref_disabled", "warning", Sentence("Z-Image: reference images are attached while [Z-Image] Enable Reference is off."), _opt_patch("zimage_do_reference", True)))
        elif do_ref and getattr(sd_model, "zimage_siglip_available", None) is False:
            items.append(AdviceItem("zimage.info", "info", Sentence("Z-Image: no SigLIP2 image encoder was found next to this Omni / Edit checkpoint; reference images condition through their VAE latents only.")))
    return items


def _ernie_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured workflow advice for ERNIE-Image (Base vs Turbo)."""

    if _model_for(p, "is_ernie_engine", "ErnieImage") is None:
        return []

    combined = _combined(*_prompt_and_checkpoint_names(p))
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)
    if combined and _ERNIE_TURBO_RE.search(combined):
        if _high_steps_or_cfg(steps, cfg, 16):
            return [AdviceItem("ernie.turbo_mismatch", "warning", Sentence("ERNIE-Image Turbo detected with steps={{steps}}, cfg={{cfg}}: the distilled Turbo variant works best at ~8 steps with CFG 1.0.", steps=steps, cfg=cfg), _step_cfg_patch(8, 1.0))]
    elif _low_steps_cfg(steps, cfg, 12, 1.2):
        return [AdviceItem("ernie.base_low_steps", "warning", Sentence("ERNIE-Image Base (8B Apache-2.0) detected with steps={{steps}}, cfg={{cfg}}: undistilled Base typically needs ~28-50 steps with CFG 3.5-4.5.", steps=steps, cfg=cfg), _step_cfg_patch(32, 4.0))]
    return []


def _fibo_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured workflow advice for Bria Fibo 2.0 (Edit Turbo vs Dev, VGL JSON, reference cap)."""

    if (sd_model := _model_for(p, "is_fibo_engine", "Fibo2")) is None:
        return []

    from backend.nn.fibo import FIBO_MAX_REFERENCES, parse_vgl_prompt, validate_vgl_prompt

    combined = _combined(*_prompt_and_checkpoint_names(p))
    is_turbo = bool(getattr(sd_model, "is_fibo_turbo", False)) or bool(combined and _FIBO_TURBO_RE.search(combined))
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)

    items: list[AdviceItem] = []
    if is_turbo:
        if _high_steps_or_cfg(steps, cfg, 8, strict_steps=True):
            items.append(AdviceItem("fibo.turbo_mismatch", "warning", Sentence("Bria Fibo 2.0 Edit Turbo detected with steps={{steps}}, cfg={{cfg}}: the 4-step Edit Turbo variant works best at 4 steps with CFG 1.0.", steps=steps, cfg=cfg), _step_cfg_patch(4, 1.0)))
    elif _low_steps_cfg(steps, cfg, 8, 1.2):
        items.append(AdviceItem("fibo.dev_low_steps", "warning", Sentence("Bria Fibo 2.0 Dev detected with steps={{steps}}, cfg={{cfg}}: the undistilled 8.1B Dev checkpoint typically needs ~28-50 steps and CFG 3.5-5.0.", steps=steps, cfg=cfg), _step_cfg_patch(30, 5.0)))

    prompt = getattr(p, "prompt", None)
    if isinstance(prompt, str) and prompt.strip().startswith("{"):
        parsed = parse_vgl_prompt(prompt)
        if parsed is None:
            items.append(AdviceItem("fibo.vgl_or_ref", "warning", Sentence("Bria Fibo 2.0: prompt begins with '{' but is not valid JSON; fix syntax or use the VGL JSON Builder.")))
        else:
            items.extend(AdviceItem("fibo.vgl_or_ref", "warning", msg) for msg in validate_vgl_prompt(parsed))

    ref_count = _count_sd_model_refs(sd_model)
    if ref_count > FIBO_MAX_REFERENCES:
        items.append(AdviceItem("fibo.vgl_or_ref", "warning", Sentence("Bria Fibo 2.0 supports at most {{max}} reference images; {{count}} are attached.", max=FIBO_MAX_REFERENCES, count=ref_count)))
    return items


_FIBO1_DISTILLED_CODES = {"edit-turbo": "fibo1.turbo_mismatch", "1.5": "fibo1.v15_mismatch", "lite": "fibo1.lite_mismatch"}


def _fibo1_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured workflow advice for Bria FIBO v1 (base, 1.5, lite, edit, edit-turbo)."""

    if (sd_model := _model_for(p, "is_fibo1_engine")) is None:
        return []

    from backend.nn.fibo import parse_vgl_prompt
    from backend.nn.fibo1 import FIBO1_DISTILLED, FIBO1_EDIT10_REFERENCES, FIBO1_LABELS, FIBO1_MAX_REFERENCES, FIBO1_SAMPLING

    variant = getattr(sd_model, "fibo1_variant", None) or "base"
    label, rec = FIBO1_LABELS.get(variant, FIBO1_LABELS["base"]), FIBO1_SAMPLING.get(variant, FIBO1_SAMPLING["base"])
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)
    items: list[AdviceItem] = []

    if variant in FIBO1_DISTILLED:
        if _high_steps_or_cfg(steps, cfg, 2 * rec["steps"], strict_steps=True):
            items.append(AdviceItem(_FIBO1_DISTILLED_CODES[variant], "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the distilled checkpoint works best at {{rec_steps}} steps with CFG 1.0.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"]), _step_cfg_patch(rec["steps"], 1.0)))
    elif _low_steps_cfg(steps, cfg, 12, 1.2):
        items.append(AdviceItem("fibo1.low_steps", "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the undistilled checkpoint needs ~30-50 steps and CFG 5.0.", label=label, steps=steps, cfg=cfg), _step_cfg_patch(FIBO1_SAMPLING["base"]["steps"], FIBO1_SAMPLING["base"]["cfg"])))

    refs = len(getattr(sd_model, "ref_latents", None) or ()) + (1 if getattr(sd_model, "ini_latent", None) is not None or getattr(p, "init_images", None) else 0)
    if variant in ("edit", "edit-turbo"):
        do_ref = _opt_bool(opts, "fibo1_do_reference", True)
        if refs and not do_ref:
            items.append(AdviceItem("fibo1.ref_disabled", "warning", Sentence("Bria Fibo-Edit: an image to edit is attached while [FIBO Edit] Enable Reference is off: it runs plain img2img."), _opt_patch("fibo1_do_reference", True)))
        elif do_ref and getattr(p, "init_images", None) and _is_num(strength := getattr(p, "denoising_strength", None)) and strength < 1.0:
            items.append(AdviceItem("fibo1.denoise", "warning", Sentence("Bria Fibo-Edit edits from noise: Denoising strength {{strength}} keeps part of the input image's latent; set it to 1.0.", strength=strength), {"denoising_strength": {"value": 1.0}}))
        limit = getattr(sd_model, "fibo1_max_references", FIBO1_MAX_REFERENCES)
        if refs > limit == FIBO1_EDIT10_REFERENCES:
            items.append(AdviceItem("fibo1.edit10_one_image", "warning", Sentence("Bria Fibo-Edit 1.0 edits one image: the other {{count}} attached are not used (Fibo-Edit 1.5 takes up to {{max}}).", count=refs - limit, max=FIBO1_MAX_REFERENCES)))
        elif refs > limit:
            items.append(AdviceItem("fibo1.info", "info", Sentence("Bria Fibo-Edit supports at most {{max}} images to edit; {{count}} are attached.", max=limit, count=refs)))
        prompt = getattr(p, "prompt", None)
        if isinstance(prompt, str) and prompt.strip():
            parsed = parse_vgl_prompt(prompt)
            if parsed is None or "edit_instruction" not in parsed:
                items.append(AdviceItem("fibo1.info", "info", Sentence("Bria Fibo-Edit was trained on VGL JSON prompts with an \"edit_instruction\" field (the edited image's caption, then the instruction).")))
    return items


def _sd3_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """One-click patches to the detected release's model-card steps and CFG (backend.nn.sd3.SD3_SAMPLING)."""

    if (sd_model := _model_for(p, "is_sd3_engine")) is None:
        return []

    from backend.nn.sd3 import SD3_LABELS, SD3_SAMPLING

    variant = getattr(sd_model, "sd3_variant", None) or "sd3.5-large"
    label, rec = SD3_LABELS.get(variant, SD3_LABELS["sd3.5-large"]), SD3_SAMPLING.get(variant, SD3_SAMPLING["sd3.5-large"])
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)
    patch = _step_cfg_patch(rec["steps"], rec["cfg"])
    if variant == "sd3.5-large-turbo":
        if _high_steps_or_cfg(steps, cfg, 2 * rec["steps"], strict_steps=True):
            return [AdviceItem("sd3.turbo_mismatch", "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the distilled checkpoint works best at {{rec_steps}} steps with CFG 1.0.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"]), patch)]
    elif _low_steps_cfg(steps, cfg, 12, 1.2):
        return [AdviceItem("sd3.low_steps", "warning", Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the undistilled checkpoint needs ~{{rec_steps}} steps and CFG {{rec_cfg}}.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"], rec_cfg=rec["cfg"]), patch)]
    return []


def flux_tools_workflow_advice(p, *, opts=None) -> list:
    """Non-blocking advice for FLUX.1 Fill / Depth / Canny: official Distilled CFG, steps, and Fill denoise."""

    from backend.nn.flux_tools import RECIPES, tool_kind

    sd_model = getattr(p, "sd_model", None)
    channels_fn = getattr(sd_model, "flux_extra_channels", None)
    if not callable(channels_fn):
        return []
    info = getattr(sd_model, "sd_checkpoint_info", None)
    parts = [str(getattr(info, "filename", "") or getattr(info, "name", "") or "")]
    for params in (getattr(p, "extra_network_data", None) or {}).get("lora", []) or []:
        parts.extend(str(item) for item in getattr(params, "items", []) or [])
    try:
        kind = tool_kind(channels_fn(), " ".join(parts))
    except Exception:
        return []
    if kind is None:
        return []

    advice: list = []
    cfg = getattr(p, "distilled_cfg_scale", None)
    if kind in RECIPES and _is_num(cfg):
        label, rec_cfg, rec_steps = RECIPES[kind]
        if abs(float(cfg) - rec_cfg) > rec_cfg / 2:
            advice.append(Sentence("{{label}} detected with Distilled CFG {{cfg}}: the official recipe is Distilled CFG {{rec_cfg}} with {{rec_steps}} steps.", label=label, cfg=cfg, rec_cfg=rec_cfg, rec_steps=rec_steps))
    elif kind == "control" and _is_num(cfg) and cfg < 5:
        advice.append(Sentence("FLUX.1 Depth / Canny detected with Distilled CFG {{cfg}}: the official recipe is 10 for Depth and 30 for Canny.", cfg=cfg))
    if kind == "fill" and getattr(p, "init_images", None) and _is_num(strength := getattr(p, "denoising_strength", None)) and strength < 1.0:
        advice.append(Sentence("FLUX.1 Fill inpaints from noise: Denoising strength {{strength}} keeps part of the masked area; the official setting is 1.0.", strength=strength))
    return advice


zimage_workflow_advice = _workflow_messages(_zimage_structured_advice)
ernie_workflow_advice = _workflow_messages(_ernie_structured_advice)
fibo_workflow_advice = _workflow_messages(_fibo_structured_advice)
fibo1_workflow_advice = _workflow_messages(_fibo1_structured_advice)
sd3_workflow_advice = _workflow_messages(_sd3_structured_advice)


def _is_white_color(value: object) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"#fff", "#ffffff", "#ffffffff", "fff", "ffffff", "white"}:
            return True
        if text.startswith("rgb"):
            nums = [int(n) for n in re.findall(r"\d+", text)[:3]]
            return nums == [255, 255, 255]
        return False
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        try:
            return all(int(c) == 255 for c in value[:3])
        except (TypeError, ValueError):
            return False
    return False


def _has_transparent_alpha_image(image: object) -> bool:
    getbands, getchannel = getattr(image, "getbands", None), getattr(image, "getchannel", None)
    if not (callable(getbands) and callable(getchannel)):
        return False
    try:
        if "A" not in getbands():
            return False
        extrema = getchannel("A").getextrema()
    except Exception:
        return False
    return isinstance(extrema, tuple) and len(extrema) >= 1 and extrema[0] < 255


def _moss_recommended_steps(combined: str) -> int:
    for pattern, count in ((_MOSS_2STEP_RE, 2), (_MOSS_3STEP_RE, 3), (_MOSS_4STEP_RE, 4), (_MOSS_DMD2_8STEP_RE, 8), (_MOSS_16STEP_RE, 16)):
        if pattern.search(combined):
            return count
    return 8


def _samples_format(opts: Any) -> str:
    return str(getattr(opts, "samples_format", "png") or "png").lower() if opts is not None else "png"


def _evaluate_anima_advice(
    *,
    ckpt_name: str,
    lora_names: list[str],
    prompt: str,
    steps: int | float | None,
    cfg: int | float | None,
    has_refs: bool,
    has_transparent_init: bool,
    opts: Any,
    vae_is_rgba: bool = False,
) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    lower_ckpt = ckpt_name.lower()
    is_turbo = "turbo" in lower_ckpt
    has_distilled_lora = any(_ANIMA_DISTILLED_LORA_RE.search(n) for n in lora_names)

    if _is_num(steps) and _is_num(cfg):
        if is_turbo and (cfg > 1.5 or steps > 16):
            items.append(AdviceItem("anima.turbo_mismatch", "warning", Sentence("Anima-Turbo checkpoint with CFG {{cfg}} / {{steps}} steps: it is distilled for CFG 1 and 8-12 steps (see the Official Turbo preset); higher values over-cook it.", cfg=f"{cfg:g}", steps=int(steps)), _step_cfg_patch(10, 1.0, **{"sampler.sampler_name": "Euler"}), action_label="Set Turbo (10 steps · CFG 1.0)"))
        elif not is_turbo and "anima" in lower_ckpt and cfg <= 1.0 and steps <= 12 and not has_distilled_lora:
            items.append(AdviceItem("anima.base_low_steps", "warning", Sentence("Non-Turbo Anima checkpoint with CFG {{cfg}} / {{steps}} steps: Base/Aesthetic need about 30-50 steps and CFG 4-5 (Turbo checkpoints are meant for these settings).", cfg=f"{cfg:g}", steps=int(steps)), _step_cfg_patch(36, 4.5), action_label="Set Base (36 steps · CFG 4.5)"))

    has_edit_hint = bool(_ANIMA_EDIT_RE.search(ckpt_name)) or any(_ANIMA_EDIT_RE.search(n) for n in lora_names)
    if opts is not None and not _opt_bool(opts, "anima_do_reference", False) and has_edit_hint and has_refs:
        items.append(AdviceItem("anima.edit_ref_disabled", "warning", message="Anima Edit model/LoRA detected with an input or reference image while '[Anima] Enable Reference' (anima_do_reference) is off: enable it so Anima stacks the reference frame instead of running plain img2img.", patch=_opt_patch("anima_do_reference", True), action_label="Enable Anima Reference"))

    if vae_is_rgba and has_transparent_init:
        bg = getattr(opts, "img2img_background_color", "#808080") if opts is not None else "#808080"
        if not _is_white_color(bg):
            items.append(AdviceItem("anima.rgba_non_white_bg", "warning", Sentence("Anima RGBA (4-channel) VAE with a transparent img2img input and img2img_background_color={{color}}: set img2img_background_color to #ffffff (white) to avoid dark-fringe alpha artifacts.", color=repr(bg)), _opt_patch("img2img_background_color", "#ffffff"), action_label="Set White Background (#ffffff)"))

    fmt = _samples_format(opts)
    if (vae_is_rgba or "rgba" in lower_ckpt or (isinstance(prompt, str) and bool(_RGBA_PROMPT_RE.search(prompt)))) and fmt in ("jpg", "jpeg"):
        items.append(_rgba_jpeg_item("anima.rgba_jpeg_format", Sentence("Anima RGBA transparent setup detected while samples_format={{format}}: JPEG drops the alpha channel; switch the output format to PNG or WebP to keep transparency.", format=repr(fmt))))
    return items


def _anima_runtime_advice_items(p, *, opts=None) -> list[AdviceItem]:
    from backend.args import dynamic_args

    sd_model = getattr(p, "sd_model", None)
    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    init_images = getattr(p, "init_images", None) or ()
    vae = getattr(getattr(sd_model, "forge_objects", None), "vae", None)
    return _evaluate_anima_advice(
        ckpt_name=ckpt_name,
        lora_names=lora_names,
        prompt=str(getattr(p, "prompt", "") or ""),
        steps=getattr(p, "steps", None),
        cfg=getattr(p, "cfg_scale", None),
        has_refs=bool(init_images) or bool(getattr(dynamic_args, "ref_latents", None)) or bool(getattr(sd_model, "ref_latents", None)),
        has_transparent_init=bool(init_images) and any(_has_transparent_alpha_image(img) for img in init_images),
        opts=_resolve_opts(opts),
        vae_is_rgba=getattr(vae, "output_channels", 3) == 4,
    )


def anima_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured workflow advice for Anima runtime passes."""

    from backend.args import dynamic_args

    if not (dynamic_args.anima or getattr(getattr(p, "sd_model", None), "is_anima_engine", False)):
        return []
    return _anima_runtime_advice_items(p, opts=opts)


def anima_workflow_advice(p, *, opts=None) -> list[str]:
    """Collect actionable setup hints for an Anima generation pass."""

    return [item.message for item in _anima_runtime_advice_items(p, opts=opts) if item.code != "anima.rgba_jpeg_format"]


def _moss_uses_smaller_encoder(opts: Any) -> bool:
    if opts is None:
        return False
    modules = getattr(opts, "forge_additional_modules", None) or ()
    if isinstance(modules, str):
        modules = (modules,)
    return any(_MOSS_SMALL_ENCODER_RE.search(str(m)) for m in modules)


def _evaluate_moss_advice(*, ckpt_name: str, lora_names: list[str], steps: int | float | None, cfg: int | float | None, has_refs: bool, opts: Any) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    ref_mode = getattr(opts, "moss_do_reference", "Disable") if opts is not None else "Disable"
    combined = _combined(ckpt_name, lora_names)
    is_charref = bool(combined and _MOSS_CHARREF_RE.search(combined))
    is_edit_hq = bool(combined and _MOSS_EDIT_HQ_RE.search(combined))
    is_edit_hq_v5 = bool(combined and _MOSS_EDIT_HQ_V5_RE.search(combined))

    if has_refs and ref_mode == "Disable":
        if is_charref:
            items.append(AdviceItem("moss.ref_disabled", "warning", message="MOSS-Image CharRef: reference images are attached while [Moss-Image] Reference Method is 'Disable'; switch to 'Vision Only' (free pose/restaging) or 'ai-toolkit'.", patch=_opt_patch("moss_do_reference", "Vision Only"), action_label="Enable Vision Only"))
        elif is_edit_hq:
            items.append(AdviceItem("moss.ref_disabled", "warning", message="MOSS-Image Edit-HQ: reference images are attached while [Moss-Image] Reference Method is 'Disable'; switch to 'ai-toolkit' (vision+latent) or 'Moss-Image-Edit'.", patch=_opt_patch("moss_do_reference", "ai-toolkit"), action_label="Enable ai-toolkit"))
        else:
            items.append(AdviceItem("moss.ref_disabled", "warning", message="MOSS-Image: reference images are attached while [Moss-Image] Reference Method is 'Disable'; switch it to 'Moss-Image-Edit' (for chinoll/Edit-HQ LoRAs) or 'ai-toolkit' (for vision+latent Edit LoRAs).", patch=_opt_patch("moss_do_reference", "Moss-Image-Edit"), action_label="Enable Moss-Image-Edit"))

    if ref_mode in ("ai-toolkit", "Vision Only") and _moss_uses_smaller_encoder(opts):
        items.append(
            AdviceItem(
                "moss.small_encoder_vision_conflict",
                "warning",
                message="MOSS-Image: smaller Qwen3.5 (0.8B/2B/4B) encoder adapters are text-only and cannot run vision reference modes ('ai-toolkit' / 'Vision Only'); switch to 'Moss-Image-Edit' (latent-only) or load Qwen3.5-9B with vision weights.",
                patch=_opt_patch("moss_do_reference", "Moss-Image-Edit"),
                action_label="Switch to Moss-Image-Edit",
            )
        )

    if combined and _MOSS_FEW_STEP_RE.search(combined):
        is_fast = bool(_MOSS_2STEP_RE.search(combined) or _MOSS_3STEP_RE.search(combined) or _MOSS_DMD2_8STEP_RE.search(combined) or _MOSS_4STEP_RE.search(combined))
        if _high_steps_or_cfg(steps, cfg, 20 if is_fast else 30, 1.5 if is_fast else 2.0):
            target_steps = _moss_recommended_steps(combined)
            variant = "MOSS-Image / Kromoss Turbo/DMD2" if _MOSS_KROMOSS_RE.search(combined) or "dmd2" in combined.lower() else "MOSS-Image Turbo/DMD"
            items.append(
                AdviceItem(
                    "moss.dmd_turbo_mismatch",
                    "warning",
                    Sentence("{{variant}} detected with steps={{steps}}, cfg={{cfg}}: distilled/Turbo variants typically work best at 2-16 steps and CFG 1.0 (with SLG automatically disabled at CFG 1).", variant=variant, steps=steps, cfg=cfg),
                    _step_cfg_patch(target_steps, 1.0),
                    action_label="Set 2 steps · CFG 1.0" if target_steps == 2 else "Set 3 steps · CFG 1.0" if target_steps == 3 else "Set 4 steps · CFG 1.0" if target_steps == 4 else "Set 16 steps · CFG 1.0" if target_steps == 16 else "Set 8 steps · CFG 1.0",
                )
            )
    elif combined and _MOSS_OPD_RE.search(combined) and _is_num(steps) and _is_num(cfg) and (steps > 40 or cfg <= 1.2):
        items.append(
            AdviceItem(
                "moss.opd_primed_recipe",
                "info",
                Sentence("MOSS-Image / Kromoss OPD-primed checkpoint detected with steps={{steps}}, cfg={{cfg}}: OPD-primed models typically work well around 24-32 steps and CFG 2.5-3.5.", steps=steps, cfg=cfg),
                _step_cfg_patch(28, 3.0),
                action_label="Set 28 steps · CFG 3.0",
            )
        )

    if is_edit_hq_v5 and ref_mode in ("ai-toolkit", "Vision Only"):
        vision_px = getattr(opts, "moss_vision_size", 384) if opts is not None else 384
        if _is_num(vision_px) and vision_px < 512:
            items.append(
                AdviceItem(
                    "moss.edit_hq_v5_vision_size",
                    "info",
                    message="MOSS-Image Edit-HQ v5 is trained at 512px Qwen3.5 vision resolution (currently < 512); raise [Moss-Image] Vision Size to 512 for sharper instruction following.",
                    patch=_opt_patch("moss_vision_size", 512),
                    action_label="Set Vision Size 512",
                )
            )

    if combined and (_MOSS_EDIT_RE.search(combined) or is_edit_hq) and ref_mode == "Disable" and not has_refs:
        target_mode = "ai-toolkit" if is_edit_hq else "Moss-Image-Edit"
        items.append(AdviceItem("moss.edit_lora_ref_disabled", "info", message="MOSS-Image Edit LoRA detected while [Moss-Image] Reference Method is 'Disable'; enable 'Moss-Image-Edit' or 'ai-toolkit' in Settings when supplying reference images.", patch=_opt_patch("moss_do_reference", target_mode), action_label="Enable ai-toolkit" if is_edit_hq else "Enable Moss-Image-Edit"))
    elif is_charref and ref_mode == "Disable" and not has_refs:
        items.append(AdviceItem("moss.charref_ref_disabled", "info", message="MOSS-Image CharRef LoRA detected while [Moss-Image] Reference Method is 'Disable'; enable 'Vision Only' when supplying character reference images.", patch=_opt_patch("moss_do_reference", "Vision Only"), action_label="Enable Vision Only"))

    if combined and _MOSS_COLOR_DEPTH_RE.search(combined):
        items.append(AdviceItem("moss.color_depth_control_hint", "info", message="MOSS-Image Color/Depth control LoRA active: attach 1 or 2 ControlNet units with Model 'None' (Preprocessor 'None' feeds the Color slot; Depth preprocessors feed the Depth slot)."))

    return items


def _runtime_ref_advice(flag: str, evaluate: Callable[..., list[AdviceItem]]):
    def _advice(p, *, opts=None) -> list[AdviceItem]:
        from backend.args import dynamic_args

        if not getattr(dynamic_args, flag, False):
            return []
        ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
        return evaluate(ckpt_name=ckpt_name, lora_names=lora_names, steps=getattr(p, "steps", None), cfg=getattr(p, "cfg_scale", None), has_refs=_count_sd_model_refs(getattr(p, "sd_model", None)) > 0, opts=_resolve_opts(opts))

    return _advice


moss_structured_advice = _runtime_ref_advice("moss", _evaluate_moss_advice)
moss_workflow_advice = _workflow_messages(moss_structured_advice)


def _evaluate_krea2_advice(*, ckpt_name: str, lora_names: list[str], steps: int | float | None, cfg: int | float | None, has_refs: bool, opts: Any) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    do_ref = _opt_bool(opts, "krea2_do_reference", False)
    if has_refs and not do_ref:
        items.append(AdviceItem("krea2.ref_disabled", "warning", message="Krea 2: reference images are attached while [Krea2] Enable Reference is off; enable it in Settings when using a Krea 2 Edit LoRA.", patch=_opt_patch("krea2_do_reference", True), action_label="Enable Krea 2 Reference"))

    combined = _combined(ckpt_name, lora_names)
    is_turbo = bool(combined and _KREA2_TURBO_RE.search(combined))
    is_raw_only = bool(ckpt_name and _KREA2_RAW_RE.search(ckpt_name)) and not is_turbo

    if is_turbo:
        if _high_steps_or_cfg(steps, cfg, 20):
            items.append(AdviceItem("krea2.turbo_mismatch", "warning", Sentence("Krea-2-Turbo detected with steps={{steps}}, cfg={{cfg}}: Turbo is step-distilled and typically works best at ~8 steps with CFG 1.0.", steps=steps, cfg=cfg), _step_cfg_patch(8, 1.0), action_label="Set Turbo (8 steps · CFG 1.0)"))
    elif is_raw_only and _low_steps_cfg(steps, cfg, 12, 1.0, either=True):
        items.append(AdviceItem("krea2.raw_low_steps", "warning", Sentence("Krea-2-Raw detected with steps={{steps}}, cfg={{cfg}}: the undistilled Raw base typically needs ~28-52 steps and CFG 3.5-4.5 (or a Krea-2 Turbo LoRA for 8-step CFG 1.0).", steps=steps, cfg=cfg), _step_cfg_patch(32, 4.0), action_label="Set Raw (32 steps · CFG 4.0)"))
    if combined and _KREA2_EDIT_RE.search(combined) and not do_ref and not has_refs:
        items.append(AdviceItem("krea2.edit_lora_ref_disabled", "info", message="Krea 2 Edit LoRA detected while [Krea2] Enable Reference is off; enable [Krea2] Enable Reference in Settings when supplying reference images.", patch=_opt_patch("krea2_do_reference", True), action_label="Enable Krea 2 Reference"))
    boost = getattr(opts, "krea2_ref_boost", 1.0) if opts is not None else 1.0
    if do_ref and has_refs and _is_num(boost) and boost == 1.0:
        for pattern, name, recommended in _KREA2_EDIT_V2_BOOST:
            if pattern.search(combined):
                items.append(AdviceItem("krea2.edit_v2_ref_boost", "info", Sentence("Krea 2 {{name}} LoRA with [Krea2] Reference Boost at 1 (off): the LoRA's recommended setting is {{boost}}.", name=name, boost=f"{recommended:g}"), _opt_patch("krea2_ref_boost", recommended), action_label="Set the recommended Reference Boost"))
                break
    return items


krea2_structured_advice = _runtime_ref_advice("krea2", _evaluate_krea2_advice)
krea2_workflow_advice = _workflow_messages(krea2_structured_advice)


def _evaluate_flux3_advice(*, distilled: bool | None, prompt: str | None, steps: int | float | None, cfg: int | float | None, ref_count: int, opts: Any, require_non_empty_prompt_for_short: bool = False) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    if distilled is True:
        if _is_num(cfg) and cfg > 1.0:
            items.append(AdviceItem("flux3.distilled_cfg", "warning", Sentence("FLUX.3 Klein (step-distilled) with cfg={{cfg}}: the distilled flow-map model samples without classifier-free guidance; use CFG 1.0 (the negative prompt is then skipped) and about 16 steps.", cfg=cfg), _step_cfg_patch(16, 1.0), action_label="Set Distilled (16 steps · CFG 1.0)"))
    elif distilled is False and _low_steps_cfg(steps, cfg, 28, 1.0, either=True, strict_steps=True):
        items.append(AdviceItem("flux3.base_low_steps", "warning", Sentence("FLUX.3 Klein Base with steps={{steps}}, cfg={{cfg}}: the undistilled base typically needs about 50 steps with CFG around 3.5 (use the distilled Klein checkpoint for 16-step CFG 1 sampling).", steps=steps, cfg=cfg), _step_cfg_patch(50, 3.5), action_label="Set Base (50 steps · CFG 3.5)"))

    if ref_count > 0 and not _opt_bool(opts, "flux3_do_reference", True):
        items.append(AdviceItem("flux3.ref_disabled", "warning", message="FLUX.3: reference images are attached while [FLUX.3] Enable Reference is off; they are ignored (plain img2img).", patch=_opt_patch("flux3_do_reference", True), action_label="Enable FLUX.3 Reference"))
    if ref_count > FLUX3_MAX_REFERENCES:
        items.append(AdviceItem("flux3.too_many_refs", "warning", Sentence("FLUX.3 was trained with at most {{max}} reference images; {{count}} are attached.", max=FLUX3_MAX_REFERENCES, count=ref_count)))

    if isinstance(prompt, str) and (not require_non_empty_prompt_for_short or prompt.strip()) and len(re.findall(r"[\w']+", prompt)) < 8 and "[" not in prompt:
        items.append(AdviceItem("flux3.short_prompt", "info", message="FLUX.3 is trained on long, detailed captions (about 100-350 words, as written by its prompt upsampler); a short prompt leaves the scene under-specified. Describe medium, scene, subjects and layout, or place elements with the FLUX.3 Layout panel."))
    return items


def flux3_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured hints for FLUX.3 Image Klein (Base vs step-distilled, references, captions)."""

    from backend.args import dynamic_args

    if not dynamic_args.flux3:
        return []
    sd_model = getattr(p, "sd_model", None)
    return _evaluate_flux3_advice(distilled=bool(getattr(sd_model, "is_flux3_distilled", False)), prompt=getattr(p, "prompt", None), steps=getattr(p, "steps", None), cfg=getattr(p, "cfg_scale", None), ref_count=_count_sd_model_refs(sd_model), opts=_resolve_opts(opts))


flux3_workflow_advice = _workflow_messages(flux3_structured_advice)


def _evaluate_qwen21_advice(*, is_turbo: bool | None, prompt: str | None, steps: int | float | None, cfg: int | float | None, ref_count: int, opts: Any) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    if is_turbo is True:
        if _high_steps_or_cfg(steps, cfg, 16):
            items.append(AdviceItem("qwen21.turbo_mismatch", "warning", Sentence("Qwen-Image-2.1 Turbo detected with steps={{steps}}, cfg={{cfg}}: the 8-step distilled Turbo checkpoint/LoRA works best at ~8 steps with CFG 1.0.", steps=steps, cfg=cfg), _step_cfg_patch(8, 1.0), action_label="Set Turbo (8 steps · CFG 1.0)"))
    elif is_turbo is False and _low_steps_cfg(steps, cfg, 12, 1.0):
        items.append(AdviceItem("qwen21.base_low_steps", "warning", Sentence("Qwen-Image-2.1 Base detected with steps={{steps}}, cfg={{cfg}}: the undistilled Base model typically needs ~32-40 steps and CFG 2.5-4.0 (use Qwen-Image-2.1-Turbo or a Turbo LoRA for 8-step CFG 1.0).", steps=steps, cfg=cfg), _step_cfg_patch(32, 2.5), action_label="Set Base (32 steps · CFG 2.5)"))

    if ref_count > 0 and not _opt_bool(opts, "qwen21_do_reference", True):
        items.append(AdviceItem("qwen21.ref_disabled", "warning", message="Qwen-Image-2.1: reference images are attached while [Qwen 2.1] Enable Reference is off; they are ignored (plain img2img).", patch=_opt_patch("qwen21_do_reference", True), action_label="Enable Qwen 2.1 Reference"))
    if ref_count > QWEN21_MAX_REFERENCES:
        items.append(AdviceItem("qwen21.too_many_refs", "warning", Sentence("Qwen-Image-2.1 was trained with at most {{max}} reference images; {{count}} are attached.", max=QWEN21_MAX_REFERENCES, count=ref_count)))

    fmt = _samples_format(opts)
    if isinstance(prompt, str) and _QWEN21_RGBA_PROMPT_RE.search(prompt) and fmt in ("jpg", "jpeg"):
        items.append(_rgba_jpeg_item("qwen21.rgba_jpeg_format", Sentence("Qwen-Image-2.1 RGBA transparent prompt detected while samples_format={{format}}: JPEG drops the alpha channel; switch the output format to PNG or WebP to keep transparency.", format=repr(fmt))))
    return items


def qwen21_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured hints for Qwen-Image-2.1 (Base vs Turbo, references, RGBA output)."""

    from backend.args import dynamic_args

    if not dynamic_args.qwen21:
        return []
    sd_model = getattr(p, "sd_model", None)
    combined = _combined(*_prompt_and_checkpoint_names(p))
    is_turbo = bool(combined and _QWEN21_TURBO_RE.search(combined)) or not getattr(sd_model, "use_dynamic_shifting", True)
    return _evaluate_qwen21_advice(is_turbo=is_turbo, prompt=getattr(p, "prompt", None), steps=getattr(p, "steps", None), cfg=getattr(p, "cfg_scale", None), ref_count=_count_sd_model_refs(sd_model), opts=_resolve_opts(opts))


qwen21_workflow_advice = _workflow_messages(qwen21_structured_advice)


def _call_advice_fn(fn: Callable[..., Any], *args: Any, opts: Any = None) -> list[Any]:
    return list(fn(*args, opts=opts) if opts is not None and "opts" in inspect.signature(fn).parameters else fn(*args))


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if _is_num(value):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _extract_form_state(preset: str, tab: str, values: Mapping[str, Any] | None, opts: Any, *, preset_aliases: tuple[str, ...] = ()) -> dict[str, Any]:
    raw: Mapping[str, Any] = values if isinstance(values, Mapping) else {}
    core: Mapping[str, Any] = raw["core"] if isinstance(raw.get("core"), Mapping) else raw
    sampler: Mapping[str, Any] = raw["sampler"] if isinstance(raw.get("sampler"), Mapping) else {}

    steps = _to_number(sampler.get("steps") if "steps" in sampler else core.get("steps"))
    prompt = str(core.get("prompt") or "")
    lora_names = _active_lora_names_from_prompts([t for t in (prompt, str(core.get("hr_prompt") or "")) if t])

    stitch_refs = sum(
        len([r for r in owner_vals.get("references") if r])
        for owner_key, owner_vals in raw.items()
        if isinstance(owner_vals, Mapping)
        and (owner_key in ("imagestitch_integrated", "image_stitch", "imagestitch") or ("references" in owner_vals and "enable" in owner_vals))
        and owner_vals.get("enable")
        and isinstance(owner_vals.get("references"), (list, tuple))
    )
    has_init_img = tab == "img2img" and bool(core.get("init_img"))

    ckpt_name = ""
    if opts is not None:
        for key in (preset, *preset_aliases):
            if key and (found := getattr(opts, f"forge_checkpoint_{key}", None)):
                ckpt_name = str(found)
                break
        if not ckpt_name:
            ckpt_name = str(getattr(opts, "sd_model_checkpoint", None) or "")
    if not ckpt_name and isinstance(core.get("checkpoint"), str):
        ckpt_name = core["checkpoint"]

    return {
        "core": core,
        "sampler": sampler,
        "steps": int(steps) if steps is not None and steps.is_integer() else steps,
        "cfg": _to_number(core.get("cfg_scale")),
        "prompt": prompt,
        "lora_names": lora_names,
        "ref_count": stitch_refs + (1 if has_init_img else 0),
        "stitch_refs": stitch_refs,
        "has_init_img": has_init_img,
        "ckpt_name": ckpt_name,
    }


@dataclass(frozen=True)
class FewStepRecipe:
    """What a distilled checkpoint or LoRA samples with, by its file name."""

    label: str
    name_re: re.Pattern[str]
    steps: int  # when the name does not say ("4steps", "8-step")
    license: str
    extra: tuple[tuple[str, Any], ...] = ()  # more form values the weights need
    lora: bool = False  # a LoRA of this name is few-step weights too, not a style for them


_KLEIN_TOKEN = re.compile(r"(?<![a-z])klein(?![a-z])", re.IGNORECASE)
_KLEIN_SIZE_PATTERN = r"(?<![a-z0-9])(?:klein)?({})b(?![a-z0-9])"
_KLEIN_SIZE = re.compile(_KLEIN_SIZE_PATTERN.format("[0-9]+"), re.IGNORECASE)
_NAMED_STEPS_RE = re.compile(r"(?<![0-9])([1-9][0-9]?)[-_ ]?steps?(?![a-z])", re.IGNORECASE)


def _name_re(words: str) -> re.Pattern[str]:
    return re.compile(rf"(?:^|[^a-z0-9])(?:{words})(?:[^a-z]|$)", re.IGNORECASE)


_ZIMAGE_TURBO = FewStepRecipe("Z-Image Turbo", TURBO_NAME_RE, SAMPLING["turbo"]["steps"], "Apache-2.0", (("distilled_cfg_scale", SAMPLING["turbo"]["shift"]),))

# By DiT family (or preset, for a family without a capability); the first matching recipe counts.
FEW_STEP_RECIPES: dict[str, tuple[FewStepRecipe, ...]] = {
    "flux2": (
        FewStepRecipe("FLUX.2 klein 9B", re.compile(_KLEIN_SIZE_PATTERN.format("9"), re.IGNORECASE), 4, "FLUX Non-Commercial"),
        FewStepRecipe("FLUX.2 klein 4B", re.compile(_KLEIN_SIZE_PATTERN.format("4"), re.IGNORECASE), 4, "Apache-2.0"),
    ),
    "qwen": (FewStepRecipe("Qwen-Image Lightning", _name_re("qwen.*lightning"), 8, "Apache-2.0", lora=True),),
    "wan": (FewStepRecipe("Wan LightX2V", _name_re("lightx2v|wan.*lightning"), 4, "Apache-2.0", (("distilled_cfg_scale", 5.0),), lora=True),),
    "xl": (FewStepRecipe("SDXL DMD2", _name_re("dmd2"), 4, "CC BY-NC 4.0", (("sampler.sampler_name", "LCM"),), lora=True),),
    "zimage": (_ZIMAGE_TURBO, replace(_ZIMAGE_TURBO, name_re=_name_re("turbo.*distill(?:ed)?"), lora=True)),
    "ernie": (FewStepRecipe("ERNIE-Image Turbo", _ERNIE_TURBO_RE, 8, "Apache-2.0"),),
}


def _few_step_advice(dit_key: str, state: Mapping[str, Any]) -> list[AdviceItem]:
    """The recipe of the distilled weights a form uses, when its steps or CFG are the undistilled model's."""

    ckpt_name = os.path.basename(state["ckpt_name"])
    # The 4B and 9B licenses differ. Require an unambiguous size in either order.
    if dit_key == "flux2" and ("base" in ckpt_name.lower() or not _KLEIN_TOKEN.search(ckpt_name) or len(set(_KLEIN_SIZE.findall(ckpt_name))) != 1):
        return []
    if dit_key == "zimage" and variant_from_name(ckpt_name) in REFERENCE_VARIANTS:
        return []  # the Turbo distillation is for Base weights
    recipes = FEW_STEP_RECIPES.get(dit_key, ())
    # a LoRA names its own steps: the last one in the prompt counts, and the checkpoint only without one
    loras = map(os.path.basename, _active_lora_names_from_prompts([state["prompt"]])[::-1])
    for name, recipe in [*((name, recipe) for name in loras for recipe in recipes if recipe.lora), *((ckpt_name, recipe) for recipe in recipes)]:
        if recipe.name_re.search(name):
            steps = int(named.group(1)) if (named := _NAMED_STEPS_RE.search(name)) else recipe.steps
            if not _high_steps_or_cfg(state["steps"], state["cfg"], 2 * steps, strict_steps=True):
                return []
            message = Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: it is distilled for {{rec_steps}} steps with CFG 1.0. Few-step weights draw less varied images. License: {{license}}.", label=recipe.label, steps=state["steps"], cfg=state["cfg"], rec_steps=steps, license=recipe.license)
            return [AdviceItem("few_step.mismatch", "warning", message, _step_cfg_patch(steps, 1.0, **dict(recipe.extra)))]
    return []


def _evaluate_form_for_dit(dit_key: str, state: Mapping[str, Any], opts: Any) -> list[AdviceItem]:
    if dit_key == "anima":
        return _evaluate_anima_advice(ckpt_name=state["ckpt_name"], lora_names=state["lora_names"], prompt=state["prompt"], steps=state["steps"], cfg=state["cfg"], has_refs=state["ref_count"] > 0, has_transparent_init=False, opts=opts, vae_is_rgba="rgba" in state["ckpt_name"].lower())
    if dit_key in ("moss", "krea2"):
        fn = _evaluate_moss_advice if dit_key == "moss" else _evaluate_krea2_advice
        return fn(ckpt_name=state["ckpt_name"], lora_names=state["lora_names"], steps=state["steps"], cfg=state["cfg"], has_refs=state["ref_count"] > 0, opts=opts)
    if dit_key == "flux3":
        lower = state["ckpt_name"].lower()
        distilled = False if "base" in lower else (True if any(t in lower for t in ("distill", "turbo", "klein")) else None) if lower else None
        return _evaluate_flux3_advice(distilled=distilled, prompt=state["prompt"], steps=state["steps"], cfg=state["cfg"], ref_count=state["ref_count"], opts=opts, require_non_empty_prompt_for_short=True)
    if dit_key == "qwen21":
        combined = " ".join([state["ckpt_name"], *state["lora_names"]]).strip()
        is_turbo = (True if _QWEN21_TURBO_RE.search(combined) else (False if state["ckpt_name"] else None)) if combined else None
        return _evaluate_qwen21_advice(is_turbo=is_turbo, prompt=state["prompt"], steps=state["steps"], cfg=state["cfg"], ref_count=state["ref_count"], opts=opts)
    return _few_step_advice(dit_key, state)
