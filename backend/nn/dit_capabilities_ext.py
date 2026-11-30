"""Extended DiT Capability registrations (Z-Image, ERNIE-Image, Bria Fibo 2.0, Bria FIBO, SD3 / 3.5).

Self-registers into ``backend.nn.dit_registry`` via ``register_dit_capability()``
without modifying ``backend/nn/dit_registry.py``. Dynamically populates any
extended ``ModelCapability`` fields (``capabilities``, ``preset_arch``,
``max_references``, ``reference_slot_format``, ``supports_rgba``,
``supports_control_blocks``, ``attention_backends``, ``quant_formats``,
``structured_advice``, ``form_advice``) when present on ``DiTCapability``.

Hooked lazily by ``backend.nn.model_capabilities.ensure_ext_capabilities_loaded()``
and by each extended engine on initialization.
"""

from __future__ import annotations

from typing import Any

from backend.nn.dit_registry import AdviceItem, DiTCapability, register_dit_capability
from backend.nn.ernie_diffusers import (
    ERNIE_INT8_LINEAR_SUFFIXES,
    ERNIE_SENSITIVE_PREFIXES,
    ernie_diffusers_primary_file,
    ernie_workflow_advice,
    fast_forward_ernie,
    is_ernie_checkpoint_dir,
    is_ernie_state_dict,
    load_ernie_diffusers_dir,
)
from backend.nn.fibo import (
    FIBO_INT8_LINEAR_SUFFIXES,
    FIBO_MAX_REFERENCES,
    FIBO_SENSITIVE_PREFIXES,
    fibo_diffusers_primary_file,
    fibo_workflow_advice,
    is_fibo_checkpoint_dir,
    is_fibo_state_dict,
    load_fibo_diffusers_dir,
)
from backend.nn.fibo1 import (
    FIBO1_BLOCK_PREFIXES,
    FIBO1_MAX_REFERENCES,
    FIBO1_SAMPLING,
    FIBO1_SENSITIVE_PREFIXES,
    fibo1_diffusers_primary_file,
    fibo1_workflow_advice,
    is_fibo1_checkpoint_dir,
    is_fibo1_state_dict,
    load_fibo1_diffusers_dir,
)
from backend.nn.fibo2 import (
    FIBO2_BLOCK_PREFIXES,
    convert_diffusers_fibo2_transformer,
    fast_forward_fibo2,
    is_diffusers_fibo2_transformer,
)
from backend.nn.flux1_diffusers import flux1_diffusers_primary_file, is_flux1_checkpoint_dir, load_flux1_diffusers_dir
from backend.nn.flux_tools import flux_tools_workflow_advice
from backend.nn.sd3 import (
    SD3_BLOCK_PREFIXES,
    SD3_SAMPLING,
    SD3_SENSITIVE_PREFIXES,
    convert_diffusers_sd3_transformer,
    is_diffusers_sd3_transformer,
    is_sd3_checkpoint_dir,
    is_sd3_state_dict,
    load_sd3_diffusers_dir,
    sd3_diffusers_primary_file,
    sd3_workflow_advice,
)
from backend.nn.zimage_diffusers import (
    ZIMAGE_INT8_LINEAR_SUFFIXES,
    ZIMAGE_SENSITIVE_PREFIXES,
    convert_diffusers_zimage_transformer,
    fast_forward_zimage,
    is_diffusers_zimage_transformer,
    is_zimage_checkpoint_dir,
    is_zimage_state_dict,
    load_zimage_diffusers_dir,
    zimage_diffusers_primary_file,
    zimage_workflow_advice,
)
from backend.nn.zimage_variant import SAMPLING as ZIMAGE_SAMPLING


def _build_capability(**kwargs: Any) -> DiTCapability:
    """Instantiate ``DiTCapability``, filtering optional extended fields to
    those currently declared on ``DiTCapability``."""

    valid_fields = set(DiTCapability.__dataclass_fields__.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return DiTCapability(**filtered)


_ZIMAGE_ADVICE_RULES = (  # one-click patches: each detected variant's sampling defaults (backend.nn.zimage_variant.SAMPLING)
    ("Z-Image-Turbo detected", "zimage.turbo_mismatch", "warning", {"sampler.steps": {"value": ZIMAGE_SAMPLING["turbo"]["steps"]}, "cfg_scale": {"value": ZIMAGE_SAMPLING["turbo"]["cfg"]}}),
    (
        "Z-Image Base detected",
        "zimage.base_low_steps",
        "warning",
        {"sampler.steps": {"value": ZIMAGE_SAMPLING["base"]["steps"]}, "cfg_scale": {"value": ZIMAGE_SAMPLING["base"]["cfg"]}, "distilled_cfg_scale": {"value": ZIMAGE_SAMPLING["base"]["shift"]}},
    ),
    ("Omni / Edit models run", "zimage.omni_low_steps", "warning", {"sampler.steps": {"value": ZIMAGE_SAMPLING["omni"]["steps"]}, "cfg_scale": {"value": ZIMAGE_SAMPLING["omni"]["cfg"]}}),
    ("[Z-Image] Enable Reference is off", "zimage.ref_disabled", "warning", {"__options__": {"zimage_do_reference": True}}),
)
_ERNIE_ADVICE_RULES = (
    ("Turbo", "ernie.turbo_mismatch", "warning", {"sampler.steps": {"value": 8}, "cfg_scale": {"value": 1.0}}),
)
_FIBO_ADVICE_RULES = (
    ("Edit Turbo", "fibo.turbo_mismatch", "warning", {"sampler.steps": {"value": 4}, "cfg_scale": {"value": 1.0}}),
    ("Dev detected", "fibo.dev_low_steps", "warning", {"sampler.steps": {"value": 30}, "cfg_scale": {"value": 5.0}}),
)

_FIBO1_ADVICE_RULES = (  # one-click patches: each variant's sampling (backend.nn.fibo1.FIBO1_SAMPLING)
    ("Fibo-Edit 1.5 Turbo detected", "fibo1.turbo_mismatch", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["edit-turbo"]["steps"]}, "cfg_scale": {"value": 1.0}}),
    ("FIBO 1.5 detected", "fibo1.v15_mismatch", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["1.5"]["steps"]}, "cfg_scale": {"value": 1.0}}),
    ("Fibo-lite detected", "fibo1.lite_mismatch", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["lite"]["steps"]}, "cfg_scale": {"value": 1.0}}),
    ("undistilled checkpoint", "fibo1.low_steps", "warning", {"sampler.steps": {"value": FIBO1_SAMPLING["base"]["steps"]}, "cfg_scale": {"value": FIBO1_SAMPLING["base"]["cfg"]}}),
    ("Enable Reference is off", "fibo1.ref_disabled", "warning", {"__options__": {"fibo1_do_reference": True}}),
    ("edits from noise", "fibo1.denoise", "warning", {"denoising_strength": {"value": 1.0}}),
    ("Fibo-Edit 1.0 edits one image", "fibo1.edit10_one_image", "warning", None),
)


def _structured_advice_from_messages(
    messages: list,
    rules: tuple[tuple[str, str, str, dict[str, Any] | None], ...],
    default: tuple[str, str, dict[str, Any] | None],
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
    return _structured_advice_from_messages(zimage_workflow_advice(p, opts=opts), _ZIMAGE_ADVICE_RULES, ("zimage.info", "info", None))


def _ernie_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    return _structured_advice_from_messages(
        ernie_workflow_advice(p, opts=opts),
        _ERNIE_ADVICE_RULES,
        ("ernie.base_low_steps", "warning", {"sampler.steps": {"value": 32}, "cfg_scale": {"value": 4.0}}),
    )


def _fibo_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    return _structured_advice_from_messages(fibo_workflow_advice(p, opts=opts), _FIBO_ADVICE_RULES, ("fibo.vgl_or_ref", "warning", None))


def _fibo1_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    return _structured_advice_from_messages(fibo1_workflow_advice(p, opts=opts), _FIBO1_ADVICE_RULES, ("fibo1.info", "info", None))


def _sd3_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """One-click patches to the detected release's model-card steps and CFG (backend.nn.sd3.SD3_SAMPLING)."""

    rec = SD3_SAMPLING.get(getattr(getattr(p, "sd_model", None), "sd3_variant", None) or "sd3.5-large", SD3_SAMPLING["sd3.5-large"])
    patch = {"sampler.steps": {"value": rec["steps"]}, "cfg_scale": {"value": rec["cfg"]}}
    return [AdviceItem(code="sd3.turbo_mismatch" if "distilled" in msg else "sd3.low_steps", severity="warning", message=msg, patch=dict(patch)) for msg in sd3_workflow_advice(p, opts=opts)]


def register_extended_dit_capabilities() -> tuple[DiTCapability, ...]:
    """Idempotently register ``zimage``, ``ernie``, ``fibo``, ``fibo1`` and ``sd3`` in ``dit_registry``."""

    zimage_cap = register_dit_capability(
        _build_capability(
            name="zimage",
            dit_cls_name="ZImageTransformer2DModel",
            model_type_name="NextDiT",
            engine_label="Z-Image",
            sensitive_prefixes=ZIMAGE_SENSITIVE_PREFIXES,
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=is_zimage_state_dict,
            block_linear_filter=lambda k: k.startswith(("layers.", "noise_refiner.", "context_refiner.")) and k.endswith(".weight"),
            fp8_rowwise=True,
            int8_convrot_filter=lambda k: k.startswith(("layers.", "noise_refiner.", "context_refiner.")) and k.endswith(ZIMAGE_INT8_LINEAR_SUFFIXES),
            diffusers_arch="z-image/diffusers",
            is_diffusers_dir=is_zimage_checkpoint_dir,
            diffusers_primary_file=zimage_diffusers_primary_file,
            load_diffusers_dir=load_zimage_diffusers_dir,
            is_diffusers_single_file=is_diffusers_zimage_transformer,
            convert_diffusers_single_file=convert_diffusers_zimage_transformer,
            block_attr="layers",
            compile_preset="Z-Image per-block",
            matches_engine=lambda model: bool(getattr(model, "is_zimage_engine", False) or type(model).__name__ == "ZImage"),
            non_matching_engine_reason="Z-Image per-block ignored: non-Z-Image model",
            spectrum_required_attrs=("zimage_final_input", "final_layer", "t_embedder", "compute_zimage_final"),
            spectrum_capture_attr="zimage_final_input",
            spectrum_fast_forward=fast_forward_zimage,
            workflow_advice=zimage_workflow_advice,
            capabilities=frozenset({"multi_reference", "control_blocks", "distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="zit",
            max_references=4,
            reference_slot_format=None,
            supports_rgba=False,
            supports_control_blocks=True,
            attention_backends=("sdpa", "flash", "sage"),
            quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "svdq_w4a4", "gguf"),
            structured_advice=_zimage_structured_advice,
        )
    )

    ernie_cap = register_dit_capability(
        _build_capability(
            name="ernie",
            dit_cls_name="ErnieImageTransformer2DModel",
            model_type_name="ErnieImageModel",
            engine_label="ERNIE-Image",
            sensitive_prefixes=ERNIE_SENSITIVE_PREFIXES,
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=is_ernie_state_dict,
            block_linear_filter=lambda k: k.startswith("layers.") and k.endswith(".weight"),
            fp8_rowwise=True,
            int8_convrot_filter=lambda k: k.startswith("layers.") and k.endswith(ERNIE_INT8_LINEAR_SUFFIXES),
            diffusers_arch="ernie-image/diffusers",
            is_diffusers_dir=is_ernie_checkpoint_dir,
            diffusers_primary_file=ernie_diffusers_primary_file,
            load_diffusers_dir=load_ernie_diffusers_dir,
            block_attr="layers",
            compile_preset="ERNIE-Image per-block",
            matches_engine=lambda model: bool(getattr(model, "is_ernie_engine", False) or type(model).__name__ == "ErnieImage"),
            non_matching_engine_reason="ERNIE-Image per-block ignored: non-ERNIE-Image model",
            spectrum_required_attrs=("final_norm", "final_linear", "time_proj", "time_embedding", "layers"),
            spectrum_capture_attr="final_norm",
            spectrum_fast_forward=fast_forward_ernie,
            workflow_advice=ernie_workflow_advice,
            capabilities=frozenset({"distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="ernie",
            max_references=0,
            reference_slot_format=None,
            supports_rgba=False,
            supports_control_blocks=False,
            attention_backends=("sdpa", "flash", "sage"),
            quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
            structured_advice=_ernie_structured_advice,
        )
    )

    fibo_cap = register_dit_capability(
        _build_capability(
            name="fibo",
            dit_cls_name="BriaFibo2Transformer2DModel",
            model_type_name="Fibo2Transformer",
            engine_label="Bria Fibo 2.0",
            sensitive_prefixes=FIBO_SENSITIVE_PREFIXES,
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=is_fibo_state_dict,
            block_linear_filter=lambda k: k.startswith(FIBO2_BLOCK_PREFIXES) and k.endswith(".weight"),
            fp8_rowwise=True,
            int8_convrot_filter=lambda k: k.startswith(FIBO2_BLOCK_PREFIXES) and k.endswith(FIBO_INT8_LINEAR_SUFFIXES),
            diffusers_arch="fibo-2.0/diffusers",
            is_diffusers_dir=is_fibo_checkpoint_dir,
            diffusers_primary_file=fibo_diffusers_primary_file,
            load_diffusers_dir=load_fibo_diffusers_dir,
            is_diffusers_single_file=is_diffusers_fibo2_transformer,
            convert_diffusers_single_file=convert_diffusers_fibo2_transformer,
            block_attr="layers",
            compile_preset="Fibo-2.0 per-block",
            matches_engine=lambda model: bool(getattr(model, "is_fibo_engine", False) or type(model).__name__ == "Fibo2"),
            non_matching_engine_reason="Fibo-2.0 per-block ignored: non-Bria Fibo 2.0 model",
            spectrum_required_attrs=("fibo_final_input", "final_layer", "t_embedder", "compute_fibo_final"),
            spectrum_capture_attr="fibo_final_input",
            spectrum_fast_forward=fast_forward_fibo2,
            workflow_advice=fibo_workflow_advice,
            capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="fibo",
            max_references=FIBO_MAX_REFERENCES,
            reference_slot_format="image_{i}",
            supports_rgba=False,
            supports_control_blocks=False,
            attention_backends=("sdpa", "flash", "sage"),
            quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
            structured_advice=_fibo_structured_advice,
        )
    )

    fibo1_cap = register_dit_capability(
        _build_capability(
            name="fibo1",
            dit_cls_name="BriaFiboTransformer2DModel",
            model_type_name="Fibo1Transformer",
            engine_label="Bria FIBO",
            sensitive_prefixes=FIBO1_SENSITIVE_PREFIXES,
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=is_fibo1_state_dict,
            block_linear_filter=lambda k: k.startswith(FIBO1_BLOCK_PREFIXES) and k.endswith(".weight") and ".norm" not in k,
            fp8_rowwise=True,
            diffusers_arch="fibo/diffusers",
            is_diffusers_dir=is_fibo1_checkpoint_dir,
            diffusers_primary_file=fibo1_diffusers_primary_file,
            load_diffusers_dir=load_fibo1_diffusers_dir,
            matches_engine=lambda model: bool(getattr(model, "is_fibo1_engine", False)),
            workflow_advice=fibo1_workflow_advice,
            capabilities=frozenset({"structured_layout", "multi_reference", "distilled_cfg1"}),  # Fibo-Edit; FIBO 1.5 / Fibo-lite / Edit 1.5 Turbo
            max_references=FIBO1_MAX_REFERENCES,
            reference_slot_format=None,
            supports_rgba=False,
            supports_control_blocks=False,
            attention_backends=("sdpa", "flash", "sage"),
            quant_formats=("bf16", "fp8", "scaled_fp8", "gguf"),
            structured_advice=_fibo1_structured_advice,
        )
    )

    sd3_cap = register_dit_capability(  # Remi: Stable Diffusion 3 / 3.5 (backend/nn/sd3.py)
        _build_capability(
            name="sd3",
            dit_cls_name="SD3Transformer2DModel",
            model_type_name="MMDiTX",
            engine_label="Stable Diffusion 3",
            sensitive_prefixes=SD3_SENSITIVE_PREFIXES,
            sensitive_module_types=("RMSNorm", "LayerNorm"),
            matches_state_dict=is_sd3_state_dict,
            block_linear_filter=lambda k: k.startswith(SD3_BLOCK_PREFIXES) and k.endswith(".weight") and ".ln_" not in k,
            fp8_rowwise=True,
            diffusers_arch="stable-diffusion-v3/diffusers",
            is_diffusers_dir=is_sd3_checkpoint_dir,
            diffusers_primary_file=sd3_diffusers_primary_file,
            load_diffusers_dir=load_sd3_diffusers_dir,
            is_diffusers_single_file=is_diffusers_sd3_transformer,
            convert_diffusers_single_file=convert_diffusers_sd3_transformer,
            matches_engine=lambda model: bool(getattr(model, "is_sd3_engine", False)),
            workflow_advice=sd3_workflow_advice,
            capabilities=frozenset({"distilled_cfg1"}),  # SD 3.5 Large Turbo
            preset_arch="sd3",
            max_references=0,
            reference_slot_format=None,
            supports_rgba=False,
            supports_control_blocks=False,
            attention_backends=("sdpa", "flash", "sage"),
            quant_formats=("bf16", "fp16", "fp8", "scaled_fp8", "gguf"),
            structured_advice=_sd3_structured_advice,
        )
    )

    # FLUX.1 Fill / Depth / Canny: advice only (sentinel class names match no model, file or preset)
    register_dit_capability(
        _build_capability(
            name="flux1_tools",
            dit_cls_name="Flux1ToolsAdvice",
            model_type_name="Flux1ToolsAdvice",
            engine_label="FLUX.1 Tools",
            workflow_advice=flux_tools_workflow_advice,
        )
    )
    # FLUX.1 Diffusers folders ([dev], [schnell], Fill, Depth, Canny, Kontext): loading only; the model is
    # the FLUX.1 single file's once converted, so nothing else (class, preset, quantization) is claimed
    register_dit_capability(
        _build_capability(
            name="flux1_diffusers",
            dit_cls_name="FluxTransformer2DModel (Diffusers layout)",
            model_type_name="FluxTransformer2DModel (Diffusers layout)",
            engine_label="FLUX.1",
            diffusers_arch="flux-1/diffusers",
            is_diffusers_dir=is_flux1_checkpoint_dir,
            diffusers_primary_file=flux1_diffusers_primary_file,
            load_diffusers_dir=load_flux1_diffusers_dir,
        )
    )

    return (zimage_cap, ernie_cap, fibo_cap, fibo1_cap, sd3_cap)
