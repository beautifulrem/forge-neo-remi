from __future__ import annotations

from collections import UserList
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import Any, Literal, NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt, field_validator


@dataclass
class SkipImg2ImgOrig:
    steps: int
    sampler_name: str
    width: int
    height: int


class Arg(NamedTuple):
    attr: str
    name: str


class ArgsList(UserList):
    @cached_property
    def attrs(self) -> tuple[str, ...]:
        return tuple(attr for attr, _ in self)

    @cached_property
    def names(self) -> tuple[str, ...]:
        return tuple(name for _, name in self)


def _ad(label: str) -> str:
    return f"ADetailer {label}"


_CNET_GSE = _ad("ControlNet guidance start/end")
_EXTRA_POP_RULES: tuple[tuple[str, list[str] | None, Any], ...] = tuple(
    (_ad(k), [_ad(p) for p in pops] if pops is not None else None, cond)
    for k, pops, cond in (
        ("model classes", None, None),
        ("prompt", None, None),
        ("negative prompt", None, None),
        ("mask only top k", ["mask only top k", "method to decide top k masks"], 0),
        ("mask min ratio", None, 0.0),
        ("mask max ratio", None, 1.0),
        ("x offset", None, 0),
        ("y offset", None, 0),
        ("mask merge invert", None, "None"),
        ("inpaint only masked", ["inpaint padding"], None),
        ("use inpaint width height", ["use inpaint width height", "inpaint width", "inpaint height"], None),
        ("use separate steps", ["use separate steps", "steps"], None),
        ("use separate CFG scale", ["use separate CFG scale", "CFG scale"], None),
        ("use separate checkpoint", ["use separate checkpoint", "checkpoint"], None),
        ("use separate VAE", ["use separate VAE", "VAE"], None),
        ("use separate sampler", ["use separate sampler", "sampler", "scheduler"], None),
        ("sampler", None, "Use same sampler"),
        ("scheduler", None, "Use same scheduler"),
        ("use separate noise multiplier", ["use separate noise multiplier", "noise multiplier"], None),
        ("restore face", None, None),
        ("ControlNet model", ["ControlNet model", "ControlNet module", "ControlNet weight", "ControlNet guidance start/end"], "None"),
        ("ControlNet module", None, "None"),
        ("ControlNet weight", None, 1.0),
        ("ControlNet guidance start/end", None, (0.0, 1.0)),
    )
)


class ADetailerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_model: str = "None"
    ad_model_classes: str = ""
    ad_tab_enable: bool = True
    ad_prompt: str = ""
    ad_negative_prompt: str = ""
    ad_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    ad_mask_filter_method: Literal["Area", "Confidence"] = "Area"
    ad_mask_k: NonNegativeInt = 0
    ad_mask_min_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    ad_mask_max_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    ad_dilate_erode: int = 4
    ad_x_offset: int = 0
    ad_y_offset: int = 0
    ad_mask_merge_invert: Literal["None", "Merge", "Merge and Invert"] = "None"
    ad_mask_blur: NonNegativeInt = 4
    ad_denoising_strength: float = Field(default=0.4, ge=0.0, le=1.0)
    ad_inpaint_only_masked: bool = True
    ad_inpaint_only_masked_padding: NonNegativeInt = 32
    ad_use_inpaint_width_height: bool = False
    ad_inpaint_width: PositiveInt = 512
    ad_inpaint_height: PositiveInt = 512
    ad_use_steps: bool = False
    ad_steps: PositiveInt = Field(default=20, ge=1, le=150)
    ad_use_cfg_scale: bool = False
    ad_cfg_scale: PositiveFloat = Field(default=4.0, ge=1.0, le=24.0)
    ad_use_checkpoint: bool = False
    ad_checkpoint: Optional[str] = None
    ad_use_vae: bool = False
    ad_vae: Optional[str] = None
    ad_use_sampler: bool = False
    ad_sampler: str = "Use same sampler"
    ad_scheduler: str = "Use same scheduler"
    ad_use_noise_multiplier: bool = False
    ad_noise_multiplier: float = Field(default=1.0, ge=0.5, le=1.5)
    ad_restore_face: bool = False
    ad_controlnet_model: str = "None"
    ad_controlnet_module: str = "None"
    ad_controlnet_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    ad_controlnet_guidance_start_end: tuple[float, float] = Field(default=(0.0, 1.0))
    is_api: bool = True

    @field_validator("is_api", mode="before")
    @classmethod
    def is_api_validator(cls, v: Any):
        return type(v) is not tuple

    @staticmethod
    def pop_param(key: str, pops: list[str] = None, condition: Any = None, *, params: dict[str, Any]):
        if key not in params:
            return
        value = params[key]
        if (not bool(value)) if condition is None else value == condition:
            for k in [key] if pops is None else pops:
                params.pop(k, None)

    def extra_params(self, suffix: str = "") -> dict[str, Any]:
        if self.need_skip():
            return {}
        p = {name: getattr(self, attr) for attr, name in ALL_ARGS}
        p.pop("ADetailer tab enable", None)
        for key, pops, condition in _EXTRA_POP_RULES:
            self.pop_param(key, pops, condition, params=p)
        if _CNET_GSE in p:
            p[_CNET_GSE] = str(p.pop(_CNET_GSE))
        return {k + suffix: v for k, v in p.items()} if suffix else p

    def is_mediapipe(self) -> bool:
        return not self.ad_model.lower().endswith(".pt")

    def need_skip(self) -> bool:
        return self.ad_model == "None" or self.ad_tab_enable is False


_all_args = [
    (attr, _ad(label))
    for attr, label in (
        ("ad_model", "model"), ("ad_model_classes", "model classes"), ("ad_tab_enable", "tab enable"),
        ("ad_prompt", "prompt"), ("ad_negative_prompt", "negative prompt"), ("ad_confidence", "confidence"),
        ("ad_mask_filter_method", "method to decide top k masks"), ("ad_mask_k", "mask only top k"),
        ("ad_mask_min_ratio", "mask min ratio"), ("ad_mask_max_ratio", "mask max ratio"),
        ("ad_x_offset", "x offset"), ("ad_y_offset", "y offset"), ("ad_dilate_erode", "dilate erode"),
        ("ad_mask_merge_invert", "mask merge invert"), ("ad_mask_blur", "mask blur"),
        ("ad_denoising_strength", "denoising strength"), ("ad_inpaint_only_masked", "inpaint only masked"),
        ("ad_inpaint_only_masked_padding", "inpaint padding"), ("ad_use_inpaint_width_height", "use inpaint width height"),
        ("ad_inpaint_width", "inpaint width"), ("ad_inpaint_height", "inpaint height"),
        ("ad_use_steps", "use separate steps"), ("ad_steps", "steps"),
        ("ad_use_cfg_scale", "use separate CFG scale"), ("ad_cfg_scale", "CFG scale"),
        ("ad_use_checkpoint", "use separate checkpoint"), ("ad_checkpoint", "checkpoint"),
        ("ad_use_vae", "use separate VAE"), ("ad_vae", "VAE"),
        ("ad_use_sampler", "use separate sampler"), ("ad_sampler", "sampler"), ("ad_scheduler", "scheduler"),
        ("ad_use_noise_multiplier", "use separate noise multiplier"), ("ad_noise_multiplier", "noise multiplier"),
        ("ad_restore_face", "restore face"), ("ad_controlnet_model", "ControlNet model"),
        ("ad_controlnet_module", "ControlNet module"), ("ad_controlnet_weight", "ControlNet weight"),
        ("ad_controlnet_guidance_start_end", "ControlNet guidance start/end"),
    )
]
ALL_ARGS = ArgsList(Arg(*args) for args in _all_args)

BBOX_SORTBY = ["None", "Position (left to right)", "Position (center to edge)", "Area (large to small)"]
MASK_MERGE_INVERT = ["None", "Merge", "Merge and Invert"]
SCRIPT_DEFAULT = ",".join(sorted(("dynamic_prompting", "dynamic_thresholding", "wildcard_recursive", "wildcards", "lora_block_weight", "negpip")))
BUILTIN_SCRIPT = ",".join(("soft_inpainting", "hypertile_script"))


class InpaintBBoxMatchMode(Enum):
    OFF = "Off"
    STRICT = "Strict"
    FREE = "Free"


INPAINT_BBOX_MATCH_MODES = [m.value for m in InpaintBBoxMatchMode]
