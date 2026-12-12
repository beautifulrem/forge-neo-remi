"""MOSS-Image spatial control & reference-attention biasing (Remi).

Unifies both spatial conditioning paradigms in the MOSS-Image ecosystem without
duplicating the DiT forward or ControlNet runtime:

1. **Color / Depth Concat Control** (ComfyUI PR #17206 / ``darask0`` /
   ``moss_image_color_depth_control.safetensors``):
   - A control LoRA that widens ``video_embedder.weight`` from ``[3072, 128]``
     to ``[3072, 384]`` (``128`` noisy latent + ``128`` color latent + ``128``
     depth latent, with zero channels meaning "no control").
   - ControlNet units with a Depth preprocessor feed the Depth slot
     (``channels 128..256``); units with ``None`` / Color / non-depth
     preprocessors feed the Color slot (``channels 0..128``). Two units run
     color + depth simultaneously with independent weights and step windows.

2. **Reference-Conditioned Control LoRAs** (``thedeoxen/moss-image-control-loras``:
   Canny, Depth, Pose, Normal, Lineart, Scribble, Segmentation):
   - Standard-width (``128``-channel) MOSS LoRAs conditioned by passing the
     preprocessed control map as a VAE reference latent.
   - ControlNet units run any Forge preprocessor, encode the control map via
     MOSS's VAE + ``process_in``, and attach it to ``moss_control_refs`` on
     the pass's cloned ``UnetPatcher`` (with per-unit strength & step window).
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)
_SHARED_MOSS_CONTROL_STATE: weakref.WeakValueDictionary[tuple[str, int, int], _SharedLoraState] = weakref.WeakValueDictionary()


class _SharedLoraState:
    """Holder shared across multiple ControlNet units pointing at the same MOSS control LoRA file."""

    def __init__(self, state_dict: dict[str, torch.Tensor], metadata: dict[str, Any], is_concat: bool, ckpt_path: str):
        self.state_dict = state_dict
        self.metadata = metadata
        self.is_concat = is_concat
        self.ckpt_path = ckpt_path

LATENT_CHANNELS = 128
COLOR_DEPTH_CHANNELS = 256
VIDEO_EMBEDDER_KEY = "diffusion_model.video_embedder.weight"
CONCAT_SLOTS_KEY = "moss_concat_slots"
CONTROL_REFS_KEY = "moss_control_refs"
APPLIED_CONTROL_LORAS_KEY = "moss_applied_control_loras"

_DEPTH_PREPROCESSOR_RE = re.compile(r"(?:depth|midas|zoe|leres|marigold)", re.IGNORECASE)
_REF_CONTROL_NAME_RE = re.compile(
    r"(?:canny|depth|pose|openpose|normal|lineart|scribble|hed|softedge|seg(?:ment)?|control|color[-_ ]?depth)",
    re.IGNORECASE,
)
_MOSS_KEY_PREFIXES = ("diffusion_model.", "transformer.", "base_model.model.", "model.")
_LORA_SUFFIXES = (
    ".lora_A.weight",
    ".lora_B.weight",
    ".lora_A.default.weight",
    ".lora_B.default.weight",
    ".lora_down.weight",
    ".lora_up.weight",
    ".lokr_w1",
    ".lokr_w2",
    ".lokr_w1_a",
    ".lokr_w1_b",
    ".lokr_w2_a",
    ".lokr_w2_b",
    ".alpha",
    ".dora_scale",
)


@dataclass(frozen=True)
class ConcatSlot:
    """One slot (``"color"`` or ``"depth"``) for MOSS 384-channel concat control."""

    latent: torch.Tensor
    strength: float = 1.0
    start_percent: float = 0.0
    end_percent: float = 1.0

    def active_at(self, step_percent: float) -> bool:
        return self.strength != 0.0 and self.start_percent <= step_percent <= self.end_percent


@dataclass(frozen=True)
class ControlRefEntry:
    """One ControlNet-supplied MOSS reference latent with strength & step window."""

    latent: torch.Tensor
    strength: float = 1.0
    start_percent: float = 0.0
    end_percent: float = 1.0

    def active_at(self, step_percent: float) -> bool:
        return self.strength != 0.0 and self.start_percent <= step_percent <= self.end_percent


def _strip_moss_prefix(key: str) -> str:
    for prefix in _MOSS_KEY_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _has_moss_block_keys(keys: Iterable[str]) -> bool:
    for key in keys:
        bare = _strip_moss_prefix(key)
        if bare.startswith("layers.") and ".proj." in bare:
            return True
    return False


def is_moss_concat_control_lora(
    state_dict_or_keys: Mapping[str, Any] | Iterable[str],
    metadata: Mapping[str, Any] | None = None,
) -> bool:
    """True for MOSS Color/Depth concat control LoRAs (widened ``video_embedder.weight``
    plus MOSS block LoRA weights, e.g. ``moss_image_color_depth_control.safetensors``)."""

    if isinstance(state_dict_or_keys, Mapping):
        keys = list(state_dict_or_keys.keys())
        tensors = state_dict_or_keys
    else:
        keys = list(state_dict_or_keys)
        tensors = None

    if not keys or not _has_moss_block_keys(keys):
        return False
    if any(_strip_moss_prefix(k) == "shared_block_modulation.weight" for k in keys):
        return False

    ve_key = None
    for key in keys:
        bare = _strip_moss_prefix(key)
        if bare in ("video_embedder.weight", "video_embedder.set_weight"):
            ve_key = key
            break
    if ve_key is None:
        return False

    if tensors is not None:
        tensor = tensors.get(ve_key)
        if isinstance(tensor, torch.Tensor):
            return tensor.ndim == 2 and int(tensor.shape[1]) > LATENT_CHANNELS

    has_lora = any(k.endswith(_LORA_SUFFIXES) for k in keys)
    return has_lora or bool(metadata and metadata.get("hayate_lora_format"))


def is_moss_reference_control_lora(
    keys: Iterable[str],
    metadata: Mapping[str, Any] | None = None,
    filename: str = "",
) -> bool:
    """True for MOSS reference-conditioned Control LoRAs placed in ``models/ControlNet/``
    (e.g. ``thedeoxen`` Canny/Depth/Pose/Normal/Lineart/Scribble/Segmentation LoRAs)."""

    key_list = list(keys)
    if not key_list or not _has_moss_block_keys(key_list):
        return False
    if is_moss_concat_control_lora(key_list, metadata):
        return False
    if any(_strip_moss_prefix(k) == "shared_block_modulation.weight" for k in key_list):
        return False
    if not all(k.endswith(_LORA_SUFFIXES) for k in key_list):
        return False

    base_name = os.path.basename(filename) if filename else ""
    if base_name and _REF_CONTROL_NAME_RE.search(base_name):
        return True
    if metadata:
        joined = " ".join(str(v) for v in metadata.values() if isinstance(v, (str, int, float)))
        if joined and _REF_CONTROL_NAME_RE.search(joined):
            return True
    return False


def slot_for_preprocessor(preprocessor_name: str | None) -> str:
    """Route Depth preprocessors to the ``"depth"`` concat slot and everything else to ``"color"``."""

    if preprocessor_name and _DEPTH_PREPROCESSOR_RE.search(preprocessor_name):
        return "depth"
    return "color"


def _patch_input_width(value: Any) -> int:
    """Input width a ``set`` / ``SetWeightAdapter`` / padded ``diff`` patch sets ``video_embedder`` to."""

    from modules_forge.packages.comfy.weight_adapter import LoRAAdapter, WeightAdapterBase

    if isinstance(value, LoRAAdapter):
        reshape = value.weights[5]
        return int(reshape[1]) if reshape is not None and len(reshape) > 1 else 0
    if isinstance(value, WeightAdapterBase):
        weights = getattr(value, "weights", None)
        if isinstance(weights, tuple) and weights and torch.is_tensor(weights[0]) and weights[0].ndim == 2:
            return int(weights[0].shape[1])
        return 0
    if isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], str):
        patch_type, inner = value
        if patch_type == "set" and isinstance(inner, (tuple, list)) and inner and torch.is_tensor(inner[0]) and inner[0].ndim == 2:
            return int(inner[0].shape[1])
        if patch_type == "diff" and isinstance(inner, (tuple, list)) and len(inner) > 1 and isinstance(inner[1], dict) and inner[1].get("pad_weight") and torch.is_tensor(inner[0]) and inner[0].ndim == 2:
            return int(inner[0].shape[1])
    return 0


def video_embedder_width(unet_patcher: Any) -> int:
    """Effective input channel width of MOSS ``video_embedder`` once active LoRA patches apply."""

    diffusion_model = unet_patcher.model.diffusion_model
    ve = getattr(diffusion_model, "video_embedder", None)
    weight = getattr(ve, "weight", None)
    if weight is None or weight.ndim != 2:
        return LATENT_CHANNELS

    backup = (getattr(unet_patcher, "backup", None) or {}).get(VIDEO_EMBEDDER_KEY)
    base_weight = backup.weight if backup is not None else weight
    width = int(base_weight.shape[1])

    for patch in (getattr(unet_patcher, "patches", None) or {}).get(VIDEO_EMBEDDER_KEY, ()):
        strength = patch[0] if len(patch) > 0 else 1.0
        if strength == 0.0:
            continue
        width = max(width, _patch_input_width(patch[1]))

    for wrapper in (getattr(unet_patcher, "weight_wrapper_patches", None) or {}).get(VIDEO_EMBEDDER_KEY, ()):
        for patch in getattr(wrapper, "patch", ()):
            strength = patch[0] if len(patch) > 0 else 1.0
            if strength == 0.0:
                continue
            width = max(width, _patch_input_width(patch[1]))

    return width


def extra_channels(unet_patcher: Any) -> int:
    """Extra latent input channels accepted by MOSS ``video_embedder`` (``0`` or ``256``)."""

    diffusion_model = unet_patcher.model.diffusion_model
    latent_channels = int(getattr(diffusion_model, "latent_channels", LATENT_CHANNELS))
    return max(0, video_embedder_width(unet_patcher) - latent_channels)


def _match_batch(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    if tensor.shape[0] == batch:
        return tensor
    reps = -(-batch // tensor.shape[0])
    return tensor.repeat(reps, *([1] * (tensor.ndim - 1)))[:batch]


def _fit_latent_spatial(latent: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    if tuple(latent.shape[-2:]) == target_hw:
        return latent
    return F.interpolate(latent.float(), size=target_hw, mode="bilinear", align_corners=False)


def assemble_concat_condition(
    slots: Mapping[str, ConcatSlot] | None,
    x: torch.Tensor,
    *,
    channels: int = COLOR_DEPTH_CHANNELS,
    step_percent: float = 0.0,
    fallback: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Assemble MOSS's ``channels``-wide concat tensor (``[color (128) | depth (128)]``)
    matched to ``x``'s ``(B, _, H, W)``, dtype, and device.

    Returns ``(tensor, defaulted)`` where ``defaulted=True`` means no active
    control map applied on this step (zeros = no control per ComfyUI PR #17206).
    """

    batch, _, h, w = x.shape
    out = x.new_zeros((batch, channels, h, w))

    applied = False
    if isinstance(slots, Mapping) and slots:
        slot_offsets = (("color", 0), ("depth", LATENT_CHANNELS))
        for name, offset in slot_offsets:
            if offset + LATENT_CHANNELS > channels:
                continue
            slot = slots.get(name)
            if slot is None or not slot.active_at(step_percent):
                continue
            lat = _fit_latent_spatial(slot.latent, (h, w))
            lat = _match_batch(lat, batch).to(device=x.device, dtype=x.dtype)
            if lat.shape[1] < LATENT_CHANNELS:
                lat = F.pad(lat, (0, 0, 0, 0, 0, LATENT_CHANNELS - lat.shape[1]))
            elif lat.shape[1] > LATENT_CHANNELS:
                lat = lat[:, :LATENT_CHANNELS]
            if slot.strength != 1.0:
                lat = lat * float(slot.strength)
            out[:, offset : offset + LATENT_CHANNELS] = lat
            applied = True
        return out, not applied

    if torch.is_tensor(fallback) and fallback.ndim == 4 and fallback.shape[1] == channels:
        fitted = _fit_latent_spatial(fallback, (h, w))
        return _match_batch(fitted, batch).to(device=x.device, dtype=x.dtype), False

    return out, True


def active_control_refs(
    entries: Sequence[ControlRefEntry] | None,
    *,
    step_percent: float = 0.0,
) -> list[tuple[torch.Tensor, float]]:
    """Return ``[(latent, strength), ...]`` for ControlNet reference units active at ``step_percent``."""

    if not entries:
        return []
    return [(entry.latent, float(entry.strength)) for entry in entries if entry.active_at(step_percent)]


def build_ref_attention_bias(
    video_len: int,
    query_len: int,
    base_key_len: int,
    ref_counts_and_strengths: Sequence[tuple[int, float]],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Additive attention logit bias ``(1, 1, query_len, total_key_len)`` for MOSS reference tokens.

    For each reference block with ``strength != 1.0``, adds ``log(max(strength, 1e-4))``
    to the generated video tokens' query rows (``[:video_len]``) over that reference's
    key columns. Returns ``None`` when every reference has ``strength == 1.0`` so the
    fast unmasked attention path (Flash / Sage / SDPA) runs untouched.
    """

    if not ref_counts_and_strengths or all(abs(strength - 1.0) < 1e-6 for _, strength in ref_counts_and_strengths):
        return None
    total_refs = sum(count for count, _ in ref_counts_and_strengths)
    total_key_len = base_key_len + total_refs
    bias = torch.zeros((1, 1, query_len, total_key_len), device=device, dtype=dtype)
    offset = base_key_len
    for count, strength in ref_counts_and_strengths:
        if abs(strength - 1.0) >= 1e-6:
            bias[:, :, :video_len, offset : offset + count] = math.log(max(float(strength), 1e-4))
        offset += count
    return bias


def reference_key_bias(
    base_key_len: int,
    ref_counts_and_strengths: Sequence[tuple[int, float]],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """The compact ``(1, 1, 1, total_key_len)`` form of the ref bias: it only depends on
    the key column, so a single query row broadcasts to every video query row. Used with
    split-row attention (``reference_attention``) instead of the dense ``(Q, K)`` mask."""

    return build_ref_attention_bias(1, 1, base_key_len, ref_counts_and_strengths, device=device, dtype=dtype)


def uses_reference_kv(method: str | None, enabled: bool, has_control: bool) -> bool:
    """Whether a forward pass keeps per-layer reference KV — mirroring ``MOSSImage.forward``:
    control refs with no explicit method route to ``index_timestep_zero_text_start`` (cached),
    while ``index``/``index_timestep_zero`` (and no method at all) run the joint pass."""

    if method is None and has_control:
        method = "index_timestep_zero_text_start"
    return enabled and method not in ("index", "index_timestep_zero", None)


def current_step_percent() -> float:
    """Current denoising progress in ``[0.0, 1.0]`` from ``modules.shared.state``."""

    try:
        from modules import shared

        steps = int(getattr(shared.state, "sampling_steps", 0) or 0)
        step = int(getattr(shared.state, "sampling_step", 0) or 0)
        if steps <= 0:
            return 0.0
        return max(0.0, min(1.0, step / steps))
    except Exception:
        return 0.0


def _shared_file_key(ckpt_path: str | os.PathLike | None) -> tuple[str, int, int] | None:
    if not ckpt_path:
        return None
    try:
        path = os.path.abspath(os.fspath(ckpt_path))
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _read_safetensors_metadata(ckpt_path: str | os.PathLike | None) -> dict[str, Any]:
    if not ckpt_path or not str(ckpt_path).lower().endswith((".safetensors", ".sft")):
        return {}
    try:
        from safetensors import safe_open

        with safe_open(os.fspath(ckpt_path), framework="pt", device="cpu") as f:
            return dict(f.metadata() or {})
    except Exception:
        return {}


def attach_moss_control_unit(
    process: Any,
    cond: torch.Tensor,
    *,
    strength: float = 1.0,
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    preprocessor_name: str | None = None,
    force_concat: bool | None = None,
) -> str:
    """Encode ``cond`` and attach it to ``process.sd_model.forge_objects.unet`` for one sampling pass.

    Returns the routing mode used: ``"disabled"``, ``"concat:color"``, ``"concat:depth"``, or ``"ref"``.
    """

    if strength == 0.0:
        return "disabled"
    if not isinstance(cond, torch.Tensor):
        raise ValueError("MOSS-Image control needs an image tensor from the ControlNet unit")

    sd_model = process.sd_model
    if not getattr(sd_model, "is_moss_engine", False):
        if getattr(process, "is_hr_pass", False):
            logger.warning("MOSS-Image ControlNet unit skipped for non-MOSS hires checkpoint")
            return "disabled"
        raise ValueError("MOSS-Image control requires an active MOSS-Image checkpoint")

    latent = sd_model.control_latent(cond[:, :3])
    unet = sd_model.forge_objects.unet.clone()

    try:
        from backend.nn.dit_control_patch import request_spectrum_window

        unet = request_spectrum_window(unet, start_percent, end_percent, "moss_control", clone=False)
    except Exception:
        pass

    use_concat = force_concat if force_concat is not None else (sd_model.moss_extra_channels() >= COLOR_DEPTH_CHANNELS)
    topts = dict(unet.model_options.get("transformer_options") or {})

    if use_concat:
        slot_name = slot_for_preprocessor(preprocessor_name)
        slots = dict(topts.get(CONCAT_SLOTS_KEY) or {})
        slots[slot_name] = ConcatSlot(latent=latent, strength=float(strength), start_percent=float(start_percent), end_percent=float(end_percent))
        topts[CONCAT_SLOTS_KEY] = slots
        mode = f"concat:{slot_name}"
    else:
        refs = list(topts.get(CONTROL_REFS_KEY) or ())
        refs.append(ControlRefEntry(latent=latent, strength=float(strength), start_percent=float(start_percent), end_percent=float(end_percent)))
        topts[CONTROL_REFS_KEY] = refs
        mode = "ref"

    unet.model_options = {**unet.model_options, "transformer_options": topts}
    sd_model.forge_objects.unet = unet
    logger.info(
        "MOSS-Image control (%s): image %s -> latent %s (weight=%.2f, steps=%.2f..%.2f)",
        mode,
        tuple(cond.shape[-2:]),
        tuple(latent.shape),
        float(strength),
        float(start_percent),
        float(end_percent),
    )
    return mode


class MossControlLoraPatcher:
    """Forge ``ControlModelPatcher`` for MOSS-Image control LoRAs placed in ``models/ControlNet/``:

    - Color/Depth concat control (``moss_image_color_depth_control.safetensors``)
    - Reference-conditioned Control LoRAs (``thedeoxen`` Canny/Depth/Pose/Normal/Lineart/Scribble/Seg)
    """

    anima_compatible: bool = False

    def __init__(self, shared: _SharedLoraState) -> None:
        self.model_patcher = None
        self._shared = shared
        self.strength: float = 1.0
        self.start_percent: float = 0.0
        self.end_percent: float = 1.0
        self.positive_advanced_weighting = None
        self.negative_advanced_weighting = None
        self.advanced_frame_weighting = None
        self.advanced_sigma_weighting = None
        self.advanced_mask_weighting = None
        self._preprocessor_name: str | None = None

    @property
    def is_concat(self) -> bool:
        return self._shared.is_concat

    @staticmethod
    def try_reuse(ckpt_path: str | os.PathLike | None):
        key = _shared_file_key(ckpt_path)
        shared = _SHARED_MOSS_CONTROL_STATE.get(key) if key is not None else None
        if shared is None:
            return None
        logger.info("Reusing MOSS-Image control LoRA weights held by another ControlNet unit")
        return MossControlLoraPatcher(shared)

    @staticmethod
    def try_build_from_state_dict(state_dict: dict[str, torch.Tensor], ckpt_path: str | None = None):
        metadata = _read_safetensors_metadata(ckpt_path)
        is_concat = is_moss_concat_control_lora(state_dict, metadata)
        if not is_concat and not is_moss_reference_control_lora(state_dict.keys(), metadata, ckpt_path or ""):
            return None
        shared = _SharedLoraState(dict(state_dict), metadata, is_concat=is_concat, ckpt_path=str(ckpt_path or "moss_control_lora"))
        if (key := _shared_file_key(ckpt_path)) is not None:
            _SHARED_MOSS_CONTROL_STATE[key] = shared
        return MossControlLoraPatcher(shared)

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        self._preprocessor_name = getattr(getattr(params, "preprocessor", None), "name", None)

    def process_before_conditioning(self, process) -> bool:
        return False

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        unit = kwargs.get("unit")
        weight = float(getattr(unit, "weight", self.strength)) if unit is not None else float(self.strength)
        start = float(getattr(unit, "guidance_start", self.start_percent)) if unit is not None else float(self.start_percent)
        end = float(getattr(unit, "guidance_end", self.end_percent)) if unit is not None else float(self.end_percent)
        if weight == 0.0:
            return

        sd_model = process.sd_model
        if not getattr(sd_model, "is_moss_engine", False):
            if getattr(process, "is_hr_pass", False):
                logger.warning("MOSS-Image Control LoRA skipped for non-MOSS hires checkpoint")
                return
            raise ValueError("MOSS-Image Control LoRA requires an active MOSS-Image checkpoint")

        unet = sd_model.forge_objects.unet
        topts = dict(unet.model_options.get("transformer_options") or {})
        applied = set(topts.get(APPLIED_CONTROL_LORAS_KEY) or ())
        lora_id = self._shared.ckpt_path

        if lora_id not in applied:
            networks = sys.modules.get("networks")
            if networks is None:
                import importlib

                networks = importlib.import_module("networks")
            unet, _ = networks.load_lora_for_models(
                unet,
                None,
                dict(self._shared.state_dict),
                1.0,
                0.0,
                filename=lora_id,
                metadata=self._shared.metadata,
            )
            applied.add(lora_id)
            unet_topts = dict(unet.model_options.get("transformer_options") or {})
            unet_topts[APPLIED_CONTROL_LORAS_KEY] = frozenset(applied)
            unet.model_options = {**unet.model_options, "transformer_options": unet_topts}
            sd_model.forge_objects.unet = unet

        preproc = self._preprocessor_name or getattr(unit, "module", None)
        attach_moss_control_unit(
            process,
            cond,
            strength=weight,
            start_percent=start,
            end_percent=end,
            preprocessor_name=preproc,
            force_concat=self._shared.is_concat,
        )

    def process_after_every_sampling(self, *args, **kwargs):
        return None
