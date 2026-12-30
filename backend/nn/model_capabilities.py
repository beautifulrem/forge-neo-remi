"""Full-stack ModelCapability bridging ``DiTCapability`` and ``PresetArch``.

Provides a single source of truth connecting backend DiT adapters
(``backend.nn.dit_registry``), UI presets (``modules_forge.presets.PresetArch``),
external DiT self-registration (``backend.nn.dit_capabilities_ext``), script
``requires_capabilities`` matching, and Model Bar metadata badges.
"""

from __future__ import annotations

import importlib
import logging
import re
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass
from typing import Any

from backend.nn.dit_registry import DiTCapability, all_dit_capabilities, capability_for_preset, get_dit_capability
from remi.ui.sentence import Sentence

CAPABILITY_LABELS: dict[str, str] = {
    "anima_hooks": "Anima engine hooks",
    "multi_reference": "Multi-reference conditioning",
    "rgba_output": "Native RGBA output",
    "control_blocks": "DiT Control Blocks",
    "structured_layout": "Structured Layout",
    "distilled_cfg1": "Distilled CFG 1",
    "prefix_kv_cache": "Prefix KV Cache",
    "per_block_compile": "Per-block torch.compile",
    "spectrum": "Spectrum forecasting",
    "video": "Video generation",
}

_EXT_LOADED = False


def ensure_ext_capabilities_loaded(*, force: bool = False) -> bool:
    """Import ``backend.nn.dit_capabilities_ext`` so optional/external DiT
    families self-register into ``backend.nn.dit_registry``."""

    global _EXT_LOADED
    if _EXT_LOADED and not force:
        return True
    try:
        mod = importlib.import_module("backend.nn.dit_capabilities_ext")
    except ModuleNotFoundError as exc:
        if exc.name in ("backend.nn.dit_capabilities_ext", "dit_capabilities_ext"):
            return False
        raise
    except ImportError:
        logging.getLogger(__name__).exception("DiT capability extensions failed to import")
        return False
    if callable(register_fn := getattr(mod, "register_extended_dit_capabilities", None)):
        register_fn()
    _EXT_LOADED = True
    return True


def _reset_ext_loaded_for_tests() -> None:
    global _EXT_LOADED
    _EXT_LOADED = False


@dataclass(frozen=True)
class _PresetBaseline:
    preset: str
    engine_label: str
    dit_alias: str | None = None
    capabilities: frozenset[str] = frozenset()
    max_references: int = 0
    reference_slot_format: str | None = None
    reference_slot_start: int = 1
    supports_rgba: bool = False
    supports_control_blocks: bool = False
    supports_cfg_guidance: bool = True
    supports_negative_prompt: bool = True
    attention_backends: tuple[str, ...] = ("sdpa", "flash", "sage")
    quant_formats: tuple[str, ...] = ("bf16", "fp8", "gguf")


_SD_ATTN = ("sdpa", "flash", "sage", "xformers")
_SD_QUANTS = ("fp16", "bf16", "fp8", "gguf")
_PRESET_BASELINES: dict[str, _PresetBaseline] = {
    b.preset: b
    for b in (
        _PresetBaseline("sd", "SD 1.5", attention_backends=_SD_ATTN, quant_formats=_SD_QUANTS),
        _PresetBaseline("xl", "SDXL", attention_backends=_SD_ATTN, quant_formats=_SD_QUANTS),
        _PresetBaseline("flux", "FLUX.1", capabilities=frozenset({"multi_reference", "distilled_cfg1"}), max_references=1, quant_formats=("bf16", "fp8", "gguf", "svdq", "nvfp4")),
        _PresetBaseline("qwen", "Qwen-Image", capabilities=frozenset({"multi_reference", "distilled_cfg1"}), max_references=4, reference_slot_format="Picture {i}"),
        _PresetBaseline("lumina", "Lumina-Image-2.0"),
        _PresetBaseline("wan", "Wan 2.2", capabilities=frozenset({"multi_reference", "video"}), max_references=1),
        _PresetBaseline("pid", "PiD", capabilities=frozenset({"distilled_cfg1"}), quant_formats=("bf16", "fp8")),
    )
}

_PRESET_ALIASES: dict[str, str] = {
    "z-image": "zit",
    "sd15": "sd",
    "sd1": "sd",
    "sdxl": "xl",
    "qwen-2.1": "qwen21",
    "qwen2.1": "qwen21",
    "moss-image": "moss",
    "kromoss": "moss",
    "flux-3": "flux3",
    "flux.3": "flux3",
}

_QUANT_BADGES = (
    (re.compile(r"\.gguf\b|\bgguf\b", re.IGNORECASE), "GGUF"),
    (re.compile(r"(?:nvfp4|\bfp4\b)", re.IGNORECASE), "NVFP4"),
    (re.compile(r"(?:svdq|nunchaku|w4a4)", re.IGNORECASE), "SVDQuant"),
    (re.compile(r"(?:convrot|int8[-_ ]?convrot|int8)", re.IGNORECASE), "INT8-ConvRot"),
    (re.compile(r"(?:fp8|float8|e4m3|e5m2)", re.IGNORECASE), "FP8"),
    (re.compile(r"(?:\bbf16\b|bfloat16)", re.IGNORECASE), "BF16"),
)
_TURBO_RE = re.compile(r"(?:^|[-_ /])(?:turbo\d*|dmd2?|distill(?:ed)?|lightning|4[-_]?steps?|8[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)
_DIFFUSERS_RE = re.compile(r"(?:diffusers|model_index\.json)", re.IGNORECASE)


def normalize_preset_name(preset: str | None) -> str:
    """Normalize a preset or DiT family alias to a canonical preset key."""

    key = str(preset or "sd").strip().lower() or "sd"
    if key in _PRESET_ALIASES:
        return _PRESET_ALIASES[key]
    cap = get_dit_capability(key)
    return cap.preset_arch if cap is not None and cap.preset_arch else key


# The shared settings a reference/edit family's conditioning reads — one policy for the
# prompt cache (``modules.processing.cached_params``) and the pipeline stage fingerprint
# (``remi.jobs.fingerprint``).
CONDITIONING_SETTINGS: dict[str, tuple[str, ...]] = {
    "moss": ("moss_do_reference", "moss_vision_size", "moss_ref_strength", "moss_kv_cache", "moss_negative_vision"),
    "anima": ("anima_semantic_negative", "anima_do_reference"),
    "qwen": ("qwen_edit_prompt_format", "qwen_edit_ref_timestep", "qwen_shift"),
    "qwen21": ("qwen21_do_reference",),
    "zit": ("zimage_do_reference",),
}


def conditioning_settings(preset: str | None, read: Callable[[str], Any]) -> tuple[tuple[str, Any], ...]:
    """``(setting, value)`` pairs the ``preset`` family's conditioning depends on,
    read via ``read`` (``None`` family or one without reference settings: ``()``)."""

    return tuple((key, read(key)) for key in CONDITIONING_SETTINGS.get(normalize_preset_name(preset), ()))


def _slot_start_for_format(slot_format: str | None, fallback: int = 1) -> int:
    return 0 if slot_format and slot_format.strip().lower().startswith(("ref_image_", "ref_")) else (1 if slot_format else fallback)


def _preset_defaults(preset: str) -> tuple[dict[str, Any], bool, bool, int]:
    from modules_forge import presets as forge_presets

    try:
        arch = forge_presets.PresetArch[preset]
    except KeyError:
        return ({"sampler": "Euler", "scheduler": "Simple", "steps": 20, "cfg_scale": 1.0}, False, False, 1)
    defaults = {"sampler": forge_presets.SAMPLERS[arch], "scheduler": forge_presets.SCHEDULERS[arch], "steps": forge_presets.STEPS[arch], "cfg_scale": forge_presets.CFG[arch]}
    return (defaults, forge_presets.use_distill(preset), forge_presets.use_shift(preset), forge_presets.is_video(preset))


def detect_model_badges(
    preset: str | None,
    *,
    checkpoint: str | None = None,
    unet_dtype: str | None = None,
    supports_rgba: bool = False,
    supports_control_blocks: bool = False,
    is_distilled: bool = False,
    infer_distilled: bool = True,
) -> tuple[str, ...]:
    """Derive compact Model Bar metadata badges from checkpoint, dtype, and capabilities."""

    badges: list[str] = []
    ckpt, dtype = str(checkpoint or "").strip(), str(unet_dtype or "").strip()
    combined = f"{ckpt} {dtype}".strip()
    if ckpt and _DIFFUSERS_RE.search(ckpt):
        badges.append("Diffusers")
    if combined:
        for pattern, label in _QUANT_BADGES:
            if pattern.search(combined):
                badges.append(label)
                break
    if is_distilled or (infer_distilled and ckpt and _TURBO_RE.search(ckpt)):
        badges.append("Turbo")
    if supports_rgba:
        badges.append("RGBA")
    if supports_control_blocks:
        badges.append("Control")
    return tuple(badges)


@dataclass(frozen=True)
class ModelCapabilitySummary:
    """Normalized, UI- and runtime-ready view of an architecture's capabilities."""

    preset: str
    dit_name: str | None
    engine_label: str
    capabilities: frozenset[str]
    max_references: int = 0
    reference_slot_format: str | None = None
    reference_slot_start: int = 1
    supports_rgba: bool = False
    supports_control_blocks: bool = False
    supports_cfg_guidance: bool = True
    supports_negative_prompt: bool = True
    attention_backends: tuple[str, ...] = ()
    quant_formats: tuple[str, ...] = ()
    compile_preset: str | None = None
    is_video: bool = False
    frames: int = 1
    use_distill: bool = False
    use_shift: bool = False
    defaults: dict[str, Any] | None = None
    badges: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["capabilities"] = sorted(self.capabilities)
        for key in ("attention_backends", "quant_formats", "badges"):
            data[key] = list(getattr(self, key))
        data["defaults"] = dict(self.defaults) if self.defaults else {}
        return data


def _find_registered_dit(preset: str, baseline: _PresetBaseline | None) -> DiTCapability | None:
    return capability_for_preset(preset) or (get_dit_capability(baseline.dit_alias) if baseline is not None and baseline.dit_alias else None) or get_dit_capability(preset)


def capability_summary_for_preset(
    preset: str | None,
    *,
    checkpoint: str | None = None,
    unet_dtype: str | None = None,
    sd_model: Any = None,
    opts: Any = None,
) -> dict[str, Any]:
    """Build the unified JSON capability summary for ``preset``."""

    ensure_ext_capabilities_loaded()
    norm = normalize_preset_name(preset)
    baseline = _PRESET_BASELINES.get(norm)
    dit = _find_registered_dit(norm, baseline)
    defaults, use_distill, use_shift, frames = _preset_defaults(norm)
    is_video = frames > 1

    if checkpoint is None and opts is not None:
        checkpoint = getattr(opts, f"forge_checkpoint_{norm}", None) or getattr(opts, "sd_model_checkpoint", None)
    if checkpoint is None and sd_model is not None:
        checkpoint = getattr(getattr(sd_model, "sd_checkpoint_info", None), "name", None)
    if unet_dtype is None and opts is not None:
        unet_dtype = getattr(opts, f"forge_unet_storage_dtype_{norm}", None) or getattr(opts, "forge_unet_storage_dtype", None)

    base = baseline or _PresetBaseline(norm, norm.upper(), attention_backends=("sdpa",))
    override = dit.resolve_variant_override(sd_model) if dit is not None and sd_model is not None else None
    if dit is not None:
        caps = set(dit.capabilities)
        for token, cond in (
            ("per_block_compile", bool(dit.compile_preset)),
            ("spectrum", dit.spectrum_fast_forward is not None),
            ("rgba_output", dit.supports_rgba),
            ("control_blocks", dit.supports_control_blocks),
            ("multi_reference", dit.max_references > 0),
            ("video", is_video),
        ):
            if cond:
                caps.add(token)
        if override is not None:
            caps.difference_update(override.remove_capabilities)
            caps.update(override.add_capabilities)
            # An explicit scalar also controls its token, including inherited tokens.
            for token, enabled in (
                ("rgba_output", override.supports_rgba),
                ("control_blocks", override.supports_control_blocks),
                ("multi_reference", None if override.max_references is None else override.max_references > 0),
            ):
                if enabled is not None:
                    if enabled:
                        caps.add(token)
                    else:
                        caps.discard(token)
        slot_fmt = (
            override.reference_slot_format
            if override is not None and override.reference_slot_format is not None
            else (dit.reference_slot_format if dit.reference_slot_format is not None else base.reference_slot_format)
        )
        slot_start = _slot_start_for_format(slot_fmt, base.reference_slot_start)
        supports_rgba = bool(override.supports_rgba) if override is not None and override.supports_rgba is not None else bool(dit.supports_rgba or base.supports_rgba)
        supports_control_blocks = bool(override.supports_control_blocks) if override is not None and override.supports_control_blocks is not None else bool(dit.supports_control_blocks or base.supports_control_blocks)
        engine_label, dit_name, compile_preset = dit.engine_label, dit.name, dit.compile_preset
        max_refs = override.max_references if override is not None and override.max_references is not None else (dit.max_references if dit.max_references > 0 else base.max_references)
        attention_backends = dit.attention_backends or (baseline.attention_backends if baseline else ("sdpa", "flash", "sage"))
        quant_formats = dit.quant_formats or base.quant_formats
    else:
        caps, engine_label, dit_name, compile_preset = set(base.capabilities), base.engine_label, None, None
        max_refs, slot_fmt, slot_start = base.max_references, base.reference_slot_format, base.reference_slot_start
        supports_rgba, supports_control_blocks = base.supports_rgba, base.supports_control_blocks
        attention_backends, quant_formats = base.attention_backends, base.quant_formats

    is_distilled = bool(
        getattr(sd_model, "is_flux3_distilled", False)
        or getattr(sd_model, "is_fibo_turbo", False)
        or getattr(sd_model, "is_fibo_distilled", False)
        or (override is not None and "distilled_cfg1" in override.add_capabilities)
        or (getattr(sd_model, "is_qwen21_engine", False) and not getattr(sd_model, "use_dynamic_shifting", True))
    )
    badges = detect_model_badges(
        norm,
        checkpoint=checkpoint,
        unet_dtype=unet_dtype,
        supports_rgba=supports_rgba,
        supports_control_blocks=supports_control_blocks,
        is_distilled=is_distilled,
        infer_distilled=override is None or "distilled_cfg1" not in override.remove_capabilities,
    )
    return ModelCapabilitySummary(
        preset=norm,
        dit_name=dit_name,
        engine_label=engine_label,
        capabilities=frozenset(caps),
        max_references=max_refs,
        reference_slot_format=slot_fmt,
        reference_slot_start=slot_start,
        supports_rgba=supports_rgba,
        supports_control_blocks=supports_control_blocks,
        supports_cfg_guidance=base.supports_cfg_guidance,
        supports_negative_prompt=base.supports_negative_prompt,
        attention_backends=tuple(attention_backends),
        quant_formats=tuple(quant_formats),
        compile_preset=compile_preset,
        is_video=is_video,
        frames=frames,
        use_distill=use_distill,
        use_shift=use_shift,
        defaults=defaults,
        badges=badges,
    ).to_dict()


def all_preset_capability_summaries() -> dict[str, dict[str, Any]]:
    """Capability summaries for all 16 ``PresetArch`` values plus any extra registered DiTs."""

    from modules_forge.presets import PresetArch

    ensure_ext_capabilities_loaded()
    result = {arch.name: capability_summary_for_preset(arch.name) for arch in PresetArch}
    for cap in all_dit_capabilities():
        key = cap.preset_arch or cap.name
        if key not in result:
            result[key] = capability_summary_for_preset(key)
    return result


def capability_list(declared: Any) -> list[str]:
    """A ``requires_capabilities`` declaration as a list of tokens."""

    if isinstance(declared, str):
        declared = (declared,)
    return [str(cap) for cap in (declared or ()) if cap]


def known_capabilities() -> frozenset[str]:
    """Every capability token a model can expose."""

    return frozenset({*CAPABILITY_LABELS, *(cap for summary in all_preset_capability_summaries().values() for cap in summary["capabilities"])})


def check_script_applicability(
    requires_capabilities: Collection[str] | str | None,
    active_capabilities: Collection[str],
    *,
    engine_label: str | None = None,
    preset: str | None = None,
) -> tuple[bool, str | None]:
    """Evaluate whether a script declaring ``requires_capabilities`` applies to ``active_capabilities``."""

    required = capability_list(requires_capabilities)
    if not required:
        return True, None
    active = set(active_capabilities)
    missing = [cap for cap in required if cap not in active]
    if not missing:
        return True, None
    labels = [CAPABILITY_LABELS.get(cap, cap) for cap in missing]
    if active_desc := (engine_label or preset):
        return False, Sentence("Requires {{capabilities}} (active model: {{model}})", capabilities=labels, model=active_desc)
    return False, Sentence("Requires {{capabilities}}", capabilities=labels)
