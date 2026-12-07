"""Structured and runtime workflow advice evaluators for built-in DiT families."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from remi.ui.sentence import Sentence, sentence_fields


@dataclass(frozen=True)
class AdviceItem:
    """Actionable structured workflow advice for pre-submit UI chips and runtime hints."""

    code: str
    severity: Literal["info", "warning", "error"]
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


_MOSS_FEW_STEP_RE = re.compile(r"(?:^|[-_ /])(?:turbo|dmd2?|4[-_]?steps?|8[-_]?steps?|16[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_DMD2_8STEP_RE = re.compile(r"(?:^|[-_ /])(?:dmd2|8[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_4STEP_RE = re.compile(r"(?:^|[-_ /])4[-_]?steps?(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_16STEP_RE = re.compile(r"(?:^|[-_ /])16[-_]?steps?(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_KROMOSS_RE = re.compile(r"(?:^|[-_ /])kromoss(?:$|[-_ /.])", re.IGNORECASE)
_MOSS_EDIT_RE = re.compile(r"(?:^|[-_ /])(?:moss[-_ ]?edit|moss[-_ ]?image[-_ ]?edit)(?:$|[-_ /.])", re.IGNORECASE)
_KREA2_TURBO_RE = re.compile(r"(?:^|[-_ /])turbo(?:$|[-_ /.])", re.IGNORECASE)
_KREA2_RAW_RE = re.compile(r"(?:^|[-_ /])raw(?:$|[-_ /.])", re.IGNORECASE)
_KREA2_EDIT_RE = re.compile(r"(?:^|[-_ /])(?:krea[-_ ]?2[-_ ]?(?:(?:identity|general)[-_ ]?)?edit|krea2edit)(?:$|[-_ /.])", re.IGNORECASE)
# conradlocke/krea2-identity-edit: krea2_identity_edit_v2*.safetensors / krea2_general_edit_v2*.safetensors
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
        prompt_text
        for prompt_text in (
            getattr(p, "prompt", None),
            getattr(p, "hr_prompt", None),
            *(getattr(p, "all_prompts", None) or ()),
            *(getattr(p, "prompts", None) or ()),
            *(getattr(p, "hr_prompts", None) or ()),
        )
        if isinstance(prompt_text, str) and prompt_text
    ]
    lora_names = _active_lora_names_from_prompts(texts)
    return ckpt_name, lora_names


def _resolve_opts(opts):
    if opts is not None:
        return opts
    try:
        from modules import shared

        return shared.opts
    except Exception:
        return None


def _count_sd_model_refs(sd_model: Any) -> int:
    refs = len(getattr(sd_model, "ref_latents", None) or ())
    return refs + (1 if getattr(sd_model, "ini_latent", None) is not None else 0)


def _workflow_messages(structured_fn: Callable[..., list[AdviceItem]]) -> Callable[..., list[str]]:
    def _advice(p, *, opts=None) -> list[str]:
        return [item.message for item in structured_fn(p, opts=opts)]

    return _advice


def _too_many_refs_item(code: str, message: Sentence) -> AdviceItem:
    return AdviceItem(code=code, severity="warning", message=message, patch=None)


def _rgba_jpeg_item(code: str, message: Sentence) -> AdviceItem:
    return AdviceItem(code=code, severity="warning", message=message, patch={"__options__": {"samples_format": "png"}}, action_label="Switch Output to PNG")


def _structured_advice_from_messages(
    messages: list[Any],
    rules: tuple[tuple[str, str, Literal["info", "warning", "error"], dict[str, Any] | None], ...],
    default: tuple[str, Literal["info", "warning", "error"], dict[str, Any] | None],
) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    for msg in messages:
        for needle, code, severity, patch in rules:
            if needle in msg:
                items.append(AdviceItem(code=code, severity=severity, message=msg, patch=dict(patch) if patch else None))
                break
        else:
            code, severity, patch = default
            items.append(AdviceItem(code=code, severity=severity, message=msg, patch=dict(patch) if patch else None))
    return items


def _zimage_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    from backend.nn.zimage_diffusers import zimage_workflow_advice
    from backend.nn.zimage_variant import SAMPLING as ZIMAGE_SAMPLING

    rules = (
        ("Z-Image-Turbo detected", "zimage.turbo_mismatch", "warning", {"sampler.steps": {"value": ZIMAGE_SAMPLING["turbo"]["steps"]}, "cfg_scale": {"value": ZIMAGE_SAMPLING["turbo"]["cfg"]}}),
        ("Z-Image Base detected", "zimage.base_low_steps", "warning", {"sampler.steps": {"value": ZIMAGE_SAMPLING["base"]["steps"]}, "cfg_scale": {"value": ZIMAGE_SAMPLING["base"]["cfg"]}, "distilled_cfg_scale": {"value": ZIMAGE_SAMPLING["base"]["shift"]}}),
        ("Omni / Edit models run", "zimage.omni_low_steps", "warning", {"sampler.steps": {"value": ZIMAGE_SAMPLING["omni"]["steps"]}, "cfg_scale": {"value": ZIMAGE_SAMPLING["omni"]["cfg"]}}),
        ("[Z-Image] Enable Reference is off", "zimage.ref_disabled", "warning", {"__options__": {"zimage_do_reference": True}}),
    )
    return _structured_advice_from_messages(zimage_workflow_advice(p, opts=opts), rules, ("zimage.info", "info", None))


def _ernie_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    from backend.nn.ernie_diffusers import ernie_workflow_advice

    return _structured_advice_from_messages(
        ernie_workflow_advice(p, opts=opts),
        (("Turbo", "ernie.turbo_mismatch", "warning", {"sampler.steps": {"value": 8}, "cfg_scale": {"value": 1.0}}),),
        ("ernie.base_low_steps", "warning", {"sampler.steps": {"value": 32}, "cfg_scale": {"value": 4.0}}),
    )


def _fibo_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    from backend.nn.fibo import fibo_workflow_advice

    rules = (
        ("Edit Turbo", "fibo.turbo_mismatch", "warning", {"sampler.steps": {"value": 4}, "cfg_scale": {"value": 1.0}}),
        ("Dev detected", "fibo.dev_low_steps", "warning", {"sampler.steps": {"value": 30}, "cfg_scale": {"value": 5.0}}),
    )
    return _structured_advice_from_messages(fibo_workflow_advice(p, opts=opts), rules, ("fibo.vgl_or_ref", "warning", None))


def _fibo1_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    from backend.nn.fibo1 import FIBO1_SAMPLING, fibo1_workflow_advice

    rules = (
        ("Fibo-Edit 1.5 Turbo detected", "fibo1.turbo_mismatch", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["edit-turbo"]["steps"]}, "cfg_scale": {"value": 1.0}}),
        ("FIBO 1.5 detected", "fibo1.v15_mismatch", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["1.5"]["steps"]}, "cfg_scale": {"value": 1.0}}),
        ("Fibo-lite detected", "fibo1.lite_mismatch", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["lite"]["steps"]}, "cfg_scale": {"value": 1.0}}),
        ("undistilled checkpoint", "fibo1.low_steps", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["base"]["steps"]}, "cfg_scale": {"value": FIBO1_SAMPLING["base"]["cfg"]}}),
        ("Enable Reference is off", "fibo1.ref_disabled", "warning", {"__options__": {"fibo1_do_reference": True}}),
        ("edits from noise", "fibo1.denoise", "warning", {"denoising_strength": {"value": 1.0}}),
        ("Fibo-Edit 1.0 edits one image", "fibo1.edit10_one_image", "warning", None),
    )
    return _structured_advice_from_messages(fibo1_workflow_advice(p, opts=opts), rules, ("fibo1.info", "info", None))


def _sd3_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """One-click patches to the detected release's model-card steps and CFG (backend.nn.sd3.SD3_SAMPLING)."""

    from backend.nn.sd3 import SD3_SAMPLING, sd3_workflow_advice

    rec = SD3_SAMPLING.get(getattr(getattr(p, "sd_model", None), "sd3_variant", None) or "sd3.5-large", SD3_SAMPLING["sd3.5-large"])
    patch = {"sampler.steps": {"value": rec["steps"]}, "cfg_scale": {"value": rec["cfg"]}}
    return [AdviceItem(code="sd3.turbo_mismatch" if "distilled" in msg else "sd3.low_steps", severity="warning", message=msg, patch=dict(patch)) for msg in sd3_workflow_advice(p, opts=opts)]


def _is_white_color(value: object) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"#fff", "#ffffff", "#ffffffff", "fff", "ffffff", "white"}:
            return True
        if text.startswith("rgb"):
            nums = [int(n) for n in re.findall(r"\d+", text)[:3]]
            return len(nums) == 3 and nums == [255, 255, 255]
        return False
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        try:
            return all(int(c) == 255 for c in value[:3])
        except (TypeError, ValueError):
            return False
    return False


def _has_transparent_alpha_image(image: object) -> bool:
    getbands = getattr(image, "getbands", None)
    getchannel = getattr(image, "getchannel", None)
    if not callable(getbands) or not callable(getchannel):
        return False
    try:
        if "A" not in getbands():
            return False
        extrema = getchannel("A").getextrema()
    except Exception:
        return False
    return isinstance(extrema, tuple) and len(extrema) >= 1 and extrema[0] < 255


def _moss_recommended_steps(combined: str) -> int:
    if _MOSS_4STEP_RE.search(combined):
        return 4
    if _MOSS_DMD2_8STEP_RE.search(combined):
        return 8
    if _MOSS_16STEP_RE.search(combined):
        return 16
    return 8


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

    if isinstance(steps, (int, float)) and isinstance(cfg, (int, float)):
        if is_turbo and (cfg > 1.5 or steps > 16):
            items.append(
                AdviceItem(
                    code="anima.turbo_mismatch",
                    severity="warning",
                    message=(
                        Sentence("Anima-Turbo checkpoint with CFG {{cfg}} / {{steps}} steps: it is distilled for CFG 1 and 8-12 steps (see the Official Turbo preset); higher values over-cook it.", cfg=f"{cfg:g}", steps=int(steps))
                    ),
                    patch={"sampler.steps": {"value": 10}, "cfg_scale": {"value": 1.0}, "sampler.sampler_name": {"value": "Euler"}},
                    action_label="Set Turbo (10 steps · CFG 1.0)",
                )
            )
        elif not is_turbo and "anima" in lower_ckpt and cfg <= 1.0 and steps <= 12 and not has_distilled_lora:
            items.append(
                AdviceItem(
                    code="anima.base_low_steps",
                    severity="warning",
                    message=(
                        Sentence("Non-Turbo Anima checkpoint with CFG {{cfg}} / {{steps}} steps: Base/Aesthetic need about 30-50 steps and CFG 4-5 (Turbo checkpoints are meant for these settings).", cfg=f"{cfg:g}", steps=int(steps))
                    ),
                    patch={"sampler.steps": {"value": 36}, "cfg_scale": {"value": 4.5}},
                    action_label="Set Base (36 steps · CFG 4.5)",
                )
            )

    has_edit_hint = bool(_ANIMA_EDIT_RE.search(ckpt_name)) or any(_ANIMA_EDIT_RE.search(n) for n in lora_names)
    do_ref = bool(getattr(opts, "anima_do_reference", False)) if opts is not None else False
    if opts is not None and not do_ref and has_edit_hint and has_refs:
        items.append(
            AdviceItem(
                code="anima.edit_ref_disabled",
                severity="warning",
                message="Anima Edit model/LoRA detected with an input or reference image while '[Anima] Enable Reference' (anima_do_reference) is off: enable it so Anima stacks the reference frame instead of running plain img2img.",
                patch={"__options__": {"anima_do_reference": True}},
                action_label="Enable Anima Reference",
            )
        )

    if vae_is_rgba and has_transparent_init:
        bg = getattr(opts, "img2img_background_color", "#808080") if opts is not None else "#808080"
        if not _is_white_color(bg):
            items.append(
                AdviceItem(
                    code="anima.rgba_non_white_bg",
                    severity="warning",
                    message=Sentence("Anima RGBA (4-channel) VAE with a transparent img2img input and img2img_background_color={{color}}: set img2img_background_color to #ffffff (white) to avoid dark-fringe alpha artifacts.", color=repr(bg)),
                    patch={"__options__": {"img2img_background_color": "#ffffff"}},
                    action_label="Set White Background (#ffffff)",
                )
            )

    samples_format = str(getattr(opts, "samples_format", "png") or "png").lower() if opts is not None else "png"
    wants_rgba = vae_is_rgba or "rgba" in lower_ckpt or (isinstance(prompt, str) and bool(_RGBA_PROMPT_RE.search(prompt)))
    if wants_rgba and samples_format in ("jpg", "jpeg"):
        items.append(
            _rgba_jpeg_item(
                "anima.rgba_jpeg_format",
                Sentence("Anima RGBA transparent setup detected while samples_format={{format}}: JPEG drops the alpha channel; switch the output format to PNG or WebP to keep transparency.", format=repr(samples_format)),
            )
        )
    return items


def _anima_runtime_advice_items(p, *, opts=None) -> list[AdviceItem]:
    from backend.args import dynamic_args

    sd_model = getattr(p, "sd_model", None)
    active_opts = _resolve_opts(opts)
    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    init_images = getattr(p, "init_images", None) or ()
    has_refs = bool(init_images) or bool(getattr(dynamic_args, "ref_latents", None)) or bool(getattr(sd_model, "ref_latents", None))
    vae = getattr(getattr(sd_model, "forge_objects", None), "vae", None)
    vae_is_rgba = getattr(vae, "output_channels", 3) == 4
    has_transparent_init = bool(init_images) and any(_has_transparent_alpha_image(img) for img in init_images)
    return _evaluate_anima_advice(
        ckpt_name=ckpt_name,
        lora_names=lora_names,
        prompt=str(getattr(p, "prompt", "") or ""),
        steps=getattr(p, "steps", None),
        cfg=getattr(p, "cfg_scale", None),
        has_refs=has_refs,
        has_transparent_init=has_transparent_init,
        opts=active_opts,
        vae_is_rgba=vae_is_rgba,
    )


def anima_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured workflow advice for Anima runtime passes."""

    from backend.args import dynamic_args

    sd_model = getattr(p, "sd_model", None)
    if not (dynamic_args.anima or getattr(sd_model, "is_anima_engine", False)):
        return []
    return _anima_runtime_advice_items(p, opts=opts)


def anima_workflow_advice(p, *, opts=None) -> list[str]:
    """Collect actionable setup hints for an Anima generation pass."""

    return [item.message for item in _anima_runtime_advice_items(p, opts=opts) if item.code != "anima.rgba_jpeg_format"]


def _evaluate_moss_advice(
    *,
    ckpt_name: str,
    lora_names: list[str],
    steps: int | float | None,
    cfg: int | float | None,
    has_refs: bool,
    opts: Any,
) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    ref_mode = getattr(opts, "moss_do_reference", "Disable") if opts is not None else "Disable"
    if has_refs and ref_mode == "Disable":
        items.append(
            AdviceItem(
                code="moss.ref_disabled",
                severity="warning",
                message="MOSS-Image: reference images are attached while [Moss-Image] Reference Method is 'Disable'; switch it to 'Moss-Image-Edit' (for chinoll/Edit-HQ LoRAs) or 'ai-toolkit' (for vision+latent Edit LoRAs).",
                patch={"__options__": {"moss_do_reference": "Moss-Image-Edit"}},
                action_label="Enable Moss-Image-Edit",
            )
        )

    combined = " ".join([ckpt_name, *lora_names]).strip()
    if combined and _MOSS_FEW_STEP_RE.search(combined):
        is_dmd2_or_8step = bool(_MOSS_DMD2_8STEP_RE.search(combined) or _MOSS_4STEP_RE.search(combined))
        step_threshold = 20 if is_dmd2_or_8step else 30
        cfg_threshold = 1.5 if is_dmd2_or_8step else 2.0
        if (isinstance(steps, (int, float)) and steps >= step_threshold) or (isinstance(cfg, (int, float)) and cfg > cfg_threshold):
            target_steps = _moss_recommended_steps(combined)
            variant = "MOSS-Image / Kromoss Turbo/DMD2" if _MOSS_KROMOSS_RE.search(combined) or "dmd2" in combined.lower() else "MOSS-Image Turbo/DMD"
            items.append(
                AdviceItem(
                    code="moss.dmd_turbo_mismatch",
                    severity="warning",
                    message=(
                        Sentence("{{variant}} detected with steps={{steps}}, cfg={{cfg}}: distilled/Turbo variants typically work best at 4-16 steps and CFG 1.0 (with SLG automatically disabled at CFG 1).", variant=variant, steps=steps, cfg=cfg)
                    ),
                    patch={"sampler.steps": {"value": target_steps}, "cfg_scale": {"value": 1.0}},
                    # one catalog key per step count: the SPA translates the label as a whole
                    action_label="Set 4 steps · CFG 1.0" if target_steps == 4 else "Set 16 steps · CFG 1.0" if target_steps == 16 else "Set 8 steps · CFG 1.0",
                )
            )
    if combined and _MOSS_EDIT_RE.search(combined) and ref_mode == "Disable" and not has_refs:
        items.append(
            AdviceItem(
                code="moss.edit_lora_ref_disabled",
                severity="info",
                message="MOSS-Image Edit LoRA detected while [Moss-Image] Reference Method is 'Disable'; enable 'Moss-Image-Edit' or 'ai-toolkit' in Settings when supplying reference images.",
                patch={"__options__": {"moss_do_reference": "Moss-Image-Edit"}},
                action_label="Enable Moss-Image-Edit",
            )
        )
    return items


def moss_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured hints for common MOSS-Image / Kromoss DMD2 configuration pitfalls."""

    from backend.args import dynamic_args

    if not dynamic_args.moss:
        return []

    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    return _evaluate_moss_advice(
        ckpt_name=ckpt_name,
        lora_names=lora_names,
        steps=getattr(p, "steps", None),
        cfg=getattr(p, "cfg_scale", None),
        has_refs=_count_sd_model_refs(getattr(p, "sd_model", None)) > 0,
        opts=_resolve_opts(opts),
    )


moss_workflow_advice = _workflow_messages(moss_structured_advice)


def _evaluate_krea2_advice(
    *,
    ckpt_name: str,
    lora_names: list[str],
    steps: int | float | None,
    cfg: int | float | None,
    has_refs: bool,
    opts: Any,
) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    do_ref = bool(getattr(opts, "krea2_do_reference", False)) if opts is not None else False
    if has_refs and not do_ref:
        items.append(
            AdviceItem(
                code="krea2.ref_disabled",
                severity="warning",
                message="Krea 2: reference images are attached while [Krea2] Enable Reference is off; enable it in Settings when using a Krea 2 Edit LoRA.",
                patch={"__options__": {"krea2_do_reference": True}},
                action_label="Enable Krea 2 Reference",
            )
        )

    combined = " ".join([ckpt_name, *lora_names]).strip()
    is_turbo = bool(combined and _KREA2_TURBO_RE.search(combined))
    is_raw_only = bool(ckpt_name and _KREA2_RAW_RE.search(ckpt_name)) and not is_turbo

    if is_turbo:
        if (isinstance(steps, (int, float)) and steps >= 20) or (isinstance(cfg, (int, float)) and cfg > 1.5):
            items.append(
                AdviceItem(
                    code="krea2.turbo_mismatch",
                    severity="warning",
                    message=(
                        Sentence("Krea-2-Turbo detected with steps={{steps}}, cfg={{cfg}}: Turbo is step-distilled and typically works best at ~8 steps with CFG 1.0.", steps=steps, cfg=cfg)
                    ),
                    patch={"sampler.steps": {"value": 8}, "cfg_scale": {"value": 1.0}},
                    action_label="Set Turbo (8 steps · CFG 1.0)",
                )
            )
    elif is_raw_only and ((isinstance(steps, (int, float)) and steps <= 12) or (isinstance(cfg, (int, float)) and cfg <= 1.0)):
        items.append(
            AdviceItem(
                code="krea2.raw_low_steps",
                severity="warning",
                message=(
                    Sentence("Krea-2-Raw detected with steps={{steps}}, cfg={{cfg}}: the undistilled Raw base typically needs ~28-52 steps and CFG 3.5-4.5 (or a Krea-2 Turbo LoRA for 8-step CFG 1.0).", steps=steps, cfg=cfg)
                ),
                patch={"sampler.steps": {"value": 32}, "cfg_scale": {"value": 4.0}},
                action_label="Set Raw (32 steps · CFG 4.0)",
            )
        )
    if combined and _KREA2_EDIT_RE.search(combined) and not do_ref and not has_refs:
        items.append(
            AdviceItem(
                code="krea2.edit_lora_ref_disabled",
                severity="info",
                message="Krea 2 Edit LoRA detected while [Krea2] Enable Reference is off; enable [Krea2] Enable Reference in Settings when supplying reference images.",
                patch={"__options__": {"krea2_do_reference": True}},
                action_label="Enable Krea 2 Reference",
            )
        )
    boost = getattr(opts, "krea2_ref_boost", 1.0) if opts is not None else 1.0
    if do_ref and has_refs and isinstance(boost, (int, float)) and boost == 1.0:
        for pattern, name, recommended in _KREA2_EDIT_V2_BOOST:
            if pattern.search(combined):
                items.append(
                    AdviceItem(
                        code="krea2.edit_v2_ref_boost",
                        severity="info",
                        message=Sentence("Krea 2 {{name}} LoRA with [Krea2] Reference Boost at 1 (off): the LoRA's recommended setting is {{boost}}.", name=name, boost=f"{recommended:g}"),
                        patch={"__options__": {"krea2_ref_boost": recommended}},
                        action_label="Set the recommended Reference Boost",
                    )
                )
                break
    return items


def krea2_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured hints for common Krea 2 Raw / Turbo / Edit configuration pitfalls."""

    from backend.args import dynamic_args

    if not dynamic_args.krea2:
        return []

    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    return _evaluate_krea2_advice(
        ckpt_name=ckpt_name,
        lora_names=lora_names,
        steps=getattr(p, "steps", None),
        cfg=getattr(p, "cfg_scale", None),
        has_refs=_count_sd_model_refs(getattr(p, "sd_model", None)) > 0,
        opts=_resolve_opts(opts),
    )


krea2_workflow_advice = _workflow_messages(krea2_structured_advice)


def _evaluate_flux3_advice(
    *,
    distilled: bool | None,
    prompt: str | None,
    steps: int | float | None,
    cfg: int | float | None,
    ref_count: int,
    opts: Any,
    require_non_empty_prompt_for_short: bool = False,
) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    if distilled is True:
        if isinstance(cfg, (int, float)) and cfg > 1.0:
            items.append(
                AdviceItem(
                    code="flux3.distilled_cfg",
                    severity="warning",
                    message=(
                        Sentence("FLUX.3 Klein (step-distilled) with cfg={{cfg}}: the distilled flow-map model samples without classifier-free guidance; use CFG 1.0 (the negative prompt is then skipped) and about 16 steps.", cfg=cfg)
                    ),
                    patch={"cfg_scale": {"value": 1.0}, "sampler.steps": {"value": 16}},
                    action_label="Set Distilled (16 steps · CFG 1.0)",
                )
            )
    elif distilled is False and ((isinstance(steps, (int, float)) and steps < 28) or (isinstance(cfg, (int, float)) and cfg <= 1.0)):
        items.append(
            AdviceItem(
                code="flux3.base_low_steps",
                severity="warning",
                message=(
                    Sentence("FLUX.3 Klein Base with steps={{steps}}, cfg={{cfg}}: the undistilled base typically needs about 50 steps with CFG around 3.5 (use the distilled Klein checkpoint for 16-step CFG 1 sampling).", steps=steps, cfg=cfg)
                ),
                patch={"sampler.steps": {"value": 50}, "cfg_scale": {"value": 3.5}},
                action_label="Set Base (50 steps · CFG 3.5)",
            )
        )

    if ref_count > 0 and not bool(getattr(opts, "flux3_do_reference", True) if opts is not None else True):
        items.append(
            AdviceItem(
                code="flux3.ref_disabled",
                severity="warning",
                message="FLUX.3: reference images are attached while [FLUX.3] Enable Reference is off; they are ignored (plain img2img).",
                patch={"__options__": {"flux3_do_reference": True}},
                action_label="Enable FLUX.3 Reference",
            )
        )
    if ref_count > FLUX3_MAX_REFERENCES:
        items.append(_too_many_refs_item("flux3.too_many_refs", Sentence("FLUX.3 was trained with at most {{max}} reference images; {{count}} are attached.", max=FLUX3_MAX_REFERENCES, count=ref_count)))

    if isinstance(prompt, str) and (not require_non_empty_prompt_for_short or prompt.strip()) and len(re.findall(r"[\w']+", prompt)) < 8 and "[" not in prompt:
        items.append(
            AdviceItem(
                code="flux3.short_prompt",
                severity="info",
                message=(
                    "FLUX.3 is trained on long, detailed captions (about 100-350 words, as written by its prompt upsampler); a short "
                    "prompt leaves the scene under-specified. Describe medium, scene, subjects and layout, or place elements with the "
                    "FLUX.3 Layout panel."
                ),
                patch=None,
            )
        )
    return items


def flux3_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured hints for FLUX.3 Image Klein (Base vs step-distilled, references, captions)."""

    from backend.args import dynamic_args

    if not dynamic_args.flux3:
        return []

    sd_model = getattr(p, "sd_model", None)
    return _evaluate_flux3_advice(
        distilled=bool(getattr(sd_model, "is_flux3_distilled", False)),
        prompt=getattr(p, "prompt", None),
        steps=getattr(p, "steps", None),
        cfg=getattr(p, "cfg_scale", None),
        ref_count=_count_sd_model_refs(sd_model),
        opts=_resolve_opts(opts),
        require_non_empty_prompt_for_short=False,
    )


flux3_workflow_advice = _workflow_messages(flux3_structured_advice)


def _evaluate_qwen21_advice(
    *,
    is_turbo: bool | None,
    prompt: str | None,
    steps: int | float | None,
    cfg: int | float | None,
    ref_count: int,
    opts: Any,
) -> list[AdviceItem]:
    items: list[AdviceItem] = []
    if is_turbo is True:
        if (isinstance(steps, (int, float)) and steps >= 16) or (isinstance(cfg, (int, float)) and cfg > 1.5):
            items.append(
                AdviceItem(
                    code="qwen21.turbo_mismatch",
                    severity="warning",
                    message=(
                        Sentence("Qwen-Image-2.1 Turbo detected with steps={{steps}}, cfg={{cfg}}: the 8-step distilled Turbo checkpoint/LoRA works best at ~8 steps with CFG 1.0.", steps=steps, cfg=cfg)
                    ),
                    patch={"sampler.steps": {"value": 8}, "cfg_scale": {"value": 1.0}},
                    action_label="Set Turbo (8 steps · CFG 1.0)",
                )
            )
    elif is_turbo is False and (isinstance(steps, (int, float)) and steps <= 12) and (isinstance(cfg, (int, float)) and cfg <= 1.0):
        items.append(
            AdviceItem(
                code="qwen21.base_low_steps",
                severity="warning",
                message=(
                    Sentence("Qwen-Image-2.1 Base detected with steps={{steps}}, cfg={{cfg}}: the undistilled Base model typically needs ~32-40 steps and CFG 2.5-4.0 (use Qwen-Image-2.1-Turbo or a Turbo LoRA for 8-step CFG 1.0).", steps=steps, cfg=cfg)
                ),
                patch={"sampler.steps": {"value": 32}, "cfg_scale": {"value": 2.5}},
                action_label="Set Base (32 steps · CFG 2.5)",
            )
        )

    if ref_count > 0 and not bool(getattr(opts, "qwen21_do_reference", True) if opts is not None else True):
        items.append(
            AdviceItem(
                code="qwen21.ref_disabled",
                severity="warning",
                message="Qwen-Image-2.1: reference images are attached while [Qwen 2.1] Enable Reference is off; they are ignored (plain img2img).",
                patch={"__options__": {"qwen21_do_reference": True}},
                action_label="Enable Qwen 2.1 Reference",
            )
        )
    if ref_count > QWEN21_MAX_REFERENCES:
        items.append(_too_many_refs_item("qwen21.too_many_refs", Sentence("Qwen-Image-2.1 was trained with at most {{max}} reference images; {{count}} are attached.", max=QWEN21_MAX_REFERENCES, count=ref_count)))

    samples_format = str(getattr(opts, "samples_format", "png") or "png").lower() if opts is not None else "png"
    if isinstance(prompt, str) and _QWEN21_RGBA_PROMPT_RE.search(prompt) and samples_format in ("jpg", "jpeg"):
        items.append(
            _rgba_jpeg_item(
                "qwen21.rgba_jpeg_format",
                Sentence("Qwen-Image-2.1 RGBA transparent prompt detected while samples_format={{format}}: JPEG drops the alpha channel; switch the output format to PNG or WebP to keep transparency.", format=repr(samples_format)),
            )
        )
    return items


def qwen21_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Structured hints for Qwen-Image-2.1 (Base vs Turbo, references, RGBA output)."""

    from backend.args import dynamic_args

    if not dynamic_args.qwen21:
        return []

    sd_model = getattr(p, "sd_model", None)
    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    combined = " ".join([ckpt_name, *lora_names]).strip()
    is_turbo = bool(combined and _QWEN21_TURBO_RE.search(combined)) or not getattr(sd_model, "use_dynamic_shifting", True)
    return _evaluate_qwen21_advice(
        is_turbo=is_turbo,
        prompt=getattr(p, "prompt", None),
        steps=getattr(p, "steps", None),
        cfg=getattr(p, "cfg_scale", None),
        ref_count=_count_sd_model_refs(sd_model),
        opts=_resolve_opts(opts),
    )


qwen21_workflow_advice = _workflow_messages(qwen21_structured_advice)


def _call_advice_fn(fn: Callable[..., Any], *args: Any, opts: Any = None) -> list[Any]:
    if opts is not None and "opts" in inspect.signature(fn).parameters:
        return list(fn(*args, opts=opts))
    return list(fn(*args))


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _extract_form_state(
    preset: str,
    tab: str,
    values: Mapping[str, Any] | None,
    opts: Any,
    *,
    preset_aliases: tuple[str, ...] = (),
) -> dict[str, Any]:
    raw: Mapping[str, Any] = values if isinstance(values, Mapping) else {}
    raw_core = raw.get("core")
    core: Mapping[str, Any] = raw_core if isinstance(raw_core, Mapping) else raw
    raw_sampler = raw.get("sampler")
    sampler: Mapping[str, Any] = raw_sampler if isinstance(raw_sampler, Mapping) else {}

    steps = _to_number(sampler.get("steps") if "steps" in sampler else core.get("steps"))
    cfg = _to_number(core.get("cfg_scale"))
    prompt = str(core.get("prompt") or "")
    hr_prompt = str(core.get("hr_prompt") or "")
    prompt_texts = [t for t in (prompt, hr_prompt) if t]
    lora_names = _active_lora_names_from_prompts(prompt_texts)

    stitch_refs = 0
    for owner_key, owner_vals in raw.items():
        if not isinstance(owner_vals, Mapping):
            continue
        if (
            (owner_key in ("imagestitch_integrated", "image_stitch", "imagestitch") or ("references" in owner_vals and "enable" in owner_vals))
            and owner_vals.get("enable")
        ):
            refs_val = owner_vals.get("references")
            if isinstance(refs_val, (list, tuple)):
                stitch_refs += len([r for r in refs_val if r])

    has_init_img = tab == "img2img" and bool(core.get("init_img"))
    ref_count = stitch_refs + (1 if has_init_img else 0)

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
        "cfg": cfg,
        "prompt": prompt,
        "lora_names": lora_names,
        "ref_count": ref_count,
        "stitch_refs": stitch_refs,
        "has_init_img": has_init_img,
        "ckpt_name": ckpt_name,
    }
