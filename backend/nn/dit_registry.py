"""Declarative capability registry for DiT architectures (Anima, MOSS-Image,
Krea 2, FLUX.3, Qwen-Image-2.1, and future models).

Centralizes per-architecture metadata and hooks so shared infrastructure
(on-the-fly quantization, Diffusers/sharded checkpoint discovery and loading,
per-block ``torch.compile``, Spectrum pre-head forecasting, and workflow advice)
stays data-driven and upstream Forge Neo files keep minimal 1–3 line hooks.

Kept lightweight (stdlib + ``torch`` at import time; all model/loader imports
are deferred inside callables) so standalone extension tests import cleanly.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from backend.nn.dit_advice import (
    _KREA2_EDIT_RE as _KREA2_EDIT_RE,
)
from backend.nn.dit_advice import (
    _QWEN21_TURBO_RE,
    FLUX3_MAX_REFERENCES,
    QWEN21_MAX_REFERENCES,
    AdviceItem,
    _call_advice_fn,
    _ernie_structured_advice,
    _evaluate_anima_advice,
    _evaluate_flux3_advice,
    _evaluate_krea2_advice,
    _evaluate_moss_advice,
    _evaluate_qwen21_advice,
    _extract_form_state,
    _fibo1_structured_advice,
    _fibo_structured_advice,
    _resolve_opts,
    _sd3_structured_advice,
    _zimage_structured_advice,
    anima_structured_advice,
    flux3_structured_advice,
    flux3_workflow_advice,
    krea2_structured_advice,
    krea2_workflow_advice,
    moss_structured_advice,
    moss_workflow_advice,
    qwen21_structured_advice,
    qwen21_workflow_advice,
)
from backend.nn.dit_advice import (
    _has_transparent_alpha_image as _has_transparent_alpha_image,
)
from backend.nn.dit_advice import (
    _is_white_color as _is_white_color,
)
from backend.nn.dit_advice import (
    _prompt_and_checkpoint_names as _prompt_and_checkpoint_names,
)
from backend.nn.dit_advice import (
    anima_workflow_advice as anima_workflow_advice,
)


@dataclass(frozen=True)
class DiTCapability:
    """Declarative specification of a DiT family's capabilities and hooks."""

    name: str
    dit_cls_name: str
    model_type_name: str
    engine_label: str
    # On-the-fly FP8 / scaled FP8 / INT8-ConvRot quantization
    sensitive_prefixes: tuple[str, ...] = ()
    sensitive_module_types: tuple[str, ...] = ()
    matches_state_dict: Callable[[dict[str, torch.Tensor]], bool] | None = None
    block_linear_filter: Callable[[str], bool] | None = None
    fp8_rowwise: bool = False
    fp8_full_precision_matmul_filter: Callable[[str], bool] | None = None
    int8_convrot_filter: Callable[[str], bool] | None = None
    # Diffusers / sharded checkpoint discovery & conversion
    diffusers_arch: str | None = None
    is_diffusers_dir: Callable[[os.PathLike | str], bool] | None = None
    diffusers_primary_file: Callable[[os.PathLike | str], str | None] | None = None
    load_diffusers_dir: Callable[[os.PathLike | str], tuple[dict[str, torch.Tensor], dict]] | None = None
    is_diffusers_single_file: Callable[[dict[str, torch.Tensor]], bool] | None = None
    convert_diffusers_single_file: Callable[[dict[str, torch.Tensor], str], dict[str, torch.Tensor]] | None = None
    # Per-block torch.compile
    block_attr: str | None = None
    compile_preset: str | None = None
    matches_engine: Callable[[object], bool] | None = None
    non_matching_engine_reason: str | None = None
    # Spectrum pre-head feature forecasting
    spectrum_required_attrs: tuple[str, ...] = ()
    spectrum_capture_attr: str | None = None
    spectrum_fast_forward: Callable[..., torch.Tensor] | None = None
    # Non-blocking workflow advice
    workflow_advice: Callable[..., list[str]] | None = None
    # Full-stack declarative capability metadata (UI visibility, reference slots, execution plan)
    capabilities: frozenset[str] = frozenset()
    preset_arch: str | None = None
    max_references: int = 0
    reference_slot_format: str | None = None
    supports_rgba: bool = False
    supports_control_blocks: bool = False
    attention_backends: tuple[str, ...] = ()
    quant_formats: tuple[str, ...] = ()
    # Structured advice (runtime + pre-submit form-level)
    structured_advice: Callable[..., list[AdviceItem]] | None = None
    form_advice: Callable[..., list[AdviceItem]] | None = None


_REGISTRY: dict[str, DiTCapability] = {}


def register_dit_capability(capability: DiTCapability) -> DiTCapability:
    """Register (or replace) a ``DiTCapability`` by its ``name``."""

    _REGISTRY[capability.name] = capability
    return capability


def unregister_dit_capability(name: str) -> DiTCapability | None:
    """Remove a registered ``DiTCapability`` by ``name`` (mainly for tests)."""

    return _REGISTRY.pop(name, None)


def all_dit_capabilities() -> tuple[DiTCapability, ...]:
    return tuple(_REGISTRY.values())


def get_dit_capability(name: str) -> DiTCapability | None:
    return _REGISTRY.get(name)


_PRESET_TO_DIT: dict[str, str] = {
    "krea": "krea2",
    "krea2": "krea2",
    "zit": "zimage",
    "zimage": "zimage",
}
_DIT_TO_PRESET: dict[str, str] = {
    "krea2": "krea",
    "zimage": "zit",
}


def capability_for_preset(preset: str | None) -> DiTCapability | None:
    """Lookup registered ``DiTCapability`` by ``PresetArch`` name or alias."""

    if not preset:
        return None
    key = str(preset).strip().lower()
    if not key:
        return None
    for cap in _REGISTRY.values():
        if cap.preset_arch == key or cap.name == key:
            return cap
    alias = _PRESET_TO_DIT.get(key)
    if alias:
        return _REGISTRY.get(alias)
    return None


def capability_for_dit_cls(cls_name: str) -> DiTCapability | None:
    """Lookup by loader diffusers class name (e.g. ``CosmosTransformer3DModel``)."""

    for cap in _REGISTRY.values():
        if cap.dit_cls_name == cls_name:
            return cap
    return None


def capability_for_model(model: nn.Module) -> DiTCapability | None:
    """Lookup by live ``nn.Module`` class name (e.g. ``Anima``, ``MOSSImage``, ``SingleStreamDiT``)."""

    cls_name = type(model).__name__
    for cap in _REGISTRY.values():
        if cap.model_type_name == cls_name or cap.dit_cls_name == cls_name:
            return cap
    return None


def capability_for_state_dict(state_dict: dict[str, torch.Tensor]) -> DiTCapability | None:
    """Identify the registered DiT family matching ``state_dict``."""

    for cap in _REGISTRY.values():
        if cap.matches_state_dict is not None and cap.matches_state_dict(state_dict):
            return cap
    # Fallback for minimal synthetic Anima-like dicts containing only ``blocks.*`` weights.
    if any(k.startswith("blocks.") for k in state_dict):
        return _REGISTRY.get("anima")
    return None


def default_sensitive_prefixes() -> tuple[str, ...]:
    """Fallback sensitive prefixes for synthetic/untyped DiT modules (Anima + MOSS)."""

    prefixes: list[str] = []
    for name in ("anima", "moss"):
        cap = _REGISTRY.get(name)
        if cap is not None:
            for prefix in cap.sensitive_prefixes:
                if prefix not in prefixes:
                    prefixes.append(prefix)
    return tuple(prefixes)


def default_sensitive_module_types() -> tuple[str, ...]:
    """Union of all registered precision-sensitive module class names."""

    names: list[str] = []
    for cap in _REGISTRY.values():
        for cls_name in cap.sensitive_module_types:
            if cls_name not in names:
                names.append(cls_name)
    return tuple(names)


# region Diffusers / sharded checkpoint helpers


def _ensure_ext_capabilities() -> None:
    # Z-Image, ERNIE-Image and the Fibo families register from backend.nn.dit_capabilities_ext; a folder
    # scan (sd_models.list_models) must not depend on some extension having imported it first
    from backend.nn.model_capabilities import ensure_ext_capabilities_loaded

    ensure_ext_capabilities_loaded()


def is_diffusers_checkpoint_dir(path: os.PathLike | str) -> bool:
    """True for any registered Diffusers or standalone sharded transformer directory."""

    _ensure_ext_capabilities()
    return any(cap.is_diffusers_dir is not None and cap.is_diffusers_dir(path) for cap in _REGISTRY.values())


def diffusers_checkpoint_info(path: os.PathLike | str) -> tuple[str | None, str | None]:
    """Return ``(modelspec_architecture, primary_safetensors_file)`` for a checkpoint dir."""

    _ensure_ext_capabilities()
    for cap in _REGISTRY.values():
        if cap.is_diffusers_dir is not None and cap.is_diffusers_dir(path):
            primary = cap.diffusers_primary_file(path) if cap.diffusers_primary_file is not None else None
            return cap.diffusers_arch, primary
    return None, None


def load_diffusers_checkpoint_dir(path: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load the first registered Diffusers/sharded checkpoint directory matching ``path``."""

    for cap in _REGISTRY.values():
        if cap.is_diffusers_dir is not None and cap.load_diffusers_dir is not None and cap.is_diffusers_dir(path):
            return cap.load_diffusers_dir(path)
    raise FileNotFoundError(f"Unrecognized Diffusers checkpoint directory: {os.fspath(path)}")


def convert_registered_diffusers_mmdit(state_dict: dict[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor] | None:
    """Convert a standalone single-file Diffusers transformer state dict if a registered DiT matches."""

    for cap in _REGISTRY.values():
        if cap.is_diffusers_single_file is not None and cap.convert_diffusers_single_file is not None and cap.is_diffusers_single_file(state_dict):
            return cap.convert_diffusers_single_file(state_dict, output_prefix)
    return None


# endregion


# region Per-block torch.compile helpers


def registered_block_attrs() -> tuple[str, ...]:
    """Unique transformer block ``ModuleList`` attribute names across registered DiTs."""

    attrs: list[str] = []
    for cap in _REGISTRY.values():
        if cap.block_attr and cap.block_attr not in attrs:
            attrs.append(cap.block_attr)
    return tuple(attrs)


def per_block_compile_presets() -> tuple[str, ...]:
    """All registered per-block ``torch.compile`` preset names."""

    return tuple(cap.compile_preset for cap in _REGISTRY.values() if cap.compile_preset)


def capability_for_compile_preset(preset: str | None) -> DiTCapability | None:
    """Return the capability owning ``preset`` (e.g. ``"Anima per-block"``), or ``None``."""

    if not preset:
        return None
    for cap in _REGISTRY.values():
        if cap.compile_preset == preset:
            return cap
    return None


# endregion


# region Spectrum pre-head forecasting helpers


def fast_forward_anima(dit, predictor, sigma, input_x, feature):
    # The feature keeps the compute dtype final_layer saw in the real forward
    # (Anima casts to the context dtype); the parameters' storage dtype (bf16,
    # FP8, ...) is not what the manual-cast layers compute in.
    internal_timestep = predictor.timestep(sigma).float()
    if internal_timestep.ndim == 1:
        internal_timestep = internal_timestep.unsqueeze(1)
    sinusoidal = dit.t_embedder[0](internal_timestep)
    time_embedding, adaln = dit.t_embedder[1](sinusoidal.to(feature.dtype))
    time_embedding = dit.t_embedding_norm(time_embedding)
    model_output = dit.final_layer(feature, time_embedding, adaln_lora_B_T_3D=adaln)
    model_output = dit.unpatchify(model_output)
    spatial = input_x.shape[-3:]
    model_output = model_output[:, :, : spatial[-3], : spatial[-2], : spatial[-1]]
    return predictor.calculate_denoised(sigma, model_output.float(), input_x)


def _fast_forward_head(method_name: str):
    def _forward(dit, predictor, sigma, input_x, feature):
        internal_timestep = predictor.timestep(sigma).float()
        model_output = getattr(dit, method_name)(feature, internal_timestep, tuple(input_x.shape))
        return predictor.calculate_denoised(sigma, model_output.float(), input_x)

    return _forward


fast_forward_moss = _fast_forward_head("compute_video_head")
fast_forward_krea2 = _fast_forward_head("compute_last")
fast_forward_flux3 = _fast_forward_head("compute_final")
fast_forward_qwen21 = fast_forward_flux3


def match_spectrum_capability(dit) -> DiTCapability | None:
    """Return the capability whose Spectrum pre-head seam ``dit`` satisfies."""

    if dit is None:
        return None
    for cap in _REGISTRY.values():
        if cap.spectrum_required_attrs and cap.spectrum_capture_attr and all(hasattr(dit, attr) for attr in cap.spectrum_required_attrs):
            return cap
    return None


def resolve_spectrum_capture_module(target_module):
    """If ``target_module`` is a DiT exposing a registered Spectrum capture attr,
    return that submodule; otherwise return ``target_module`` unchanged."""

    cap = match_spectrum_capability(target_module)
    if cap is not None and cap.spectrum_capture_attr:
        return getattr(target_module, cap.spectrum_capture_attr)
    for cap in _REGISTRY.values():
        attr = cap.spectrum_capture_attr
        if attr and hasattr(target_module, attr):
            return getattr(target_module, attr)
    return target_module


# endregion


# region Workflow advice dispatch


def collect_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Collect structured ``AdviceItem`` hints across all registered DiT capabilities.

    Capabilities providing ``structured_advice`` yield rich items with patches;
    capabilities providing only legacy ``workflow_advice`` are wrapped cleanly.
    """

    items: list[AdviceItem] = []
    for cap in _REGISTRY.values():
        if cap.structured_advice is not None:
            items.extend(_call_advice_fn(cap.structured_advice, p, opts=opts))
        elif cap.workflow_advice is not None:
            items.extend(
                AdviceItem(code=f"{cap.name}.advice", severity="warning", message=msg if isinstance(msg, str) else str(msg))
                for msg in _call_advice_fn(cap.workflow_advice, p, opts=opts)
            )
    return items


def collect_workflow_advice(p, *, opts=None) -> list[str]:
    """Collect non-blocking workflow hints across all registered DiT capabilities."""

    notes: list[str] = []
    for cap in _REGISTRY.values():
        fn = cap.workflow_advice
        if fn is None:
            continue
        notes.extend(_call_advice_fn(fn, p, opts=opts))
    return notes


def derive_model_advice(
    preset: str | None,
    tab: str,
    values: Mapping[str, Any] | None,
    *,
    opts: Any = None,
) -> list[AdviceItem]:
    """Evaluate pre-submit form-level structured advice for ``preset``, ``tab``,
    and form ``values`` (``{"core": {...}, "sampler": {...}, ...}``).

    Used by ``/api/v2/rules/derive``, ``core.__conflicts__``, and
    ``core.__advice__`` to render actionable one-click fix chips before
    generation starts.
    """

    active_opts = _resolve_opts(opts)
    norm_preset = str(preset or "sd").strip().lower() or "sd"
    cap = capability_for_preset(norm_preset)
    canonical_preset = (cap.preset_arch if cap is not None and cap.preset_arch else None) or _DIT_TO_PRESET.get(norm_preset, norm_preset)
    dit_key = cap.name if cap is not None else _PRESET_TO_DIT.get(canonical_preset, canonical_preset)
    aliases = tuple(k for k in (norm_preset, dit_key) if k and k != canonical_preset)
    state = _extract_form_state(canonical_preset, tab, values, active_opts, preset_aliases=aliases)

    if cap is not None and cap.form_advice is not None:
        return list(_call_advice_fn(cap.form_advice, canonical_preset, tab, values, opts=active_opts))

    if dit_key == "anima":
        return _evaluate_anima_advice(
            ckpt_name=state["ckpt_name"],
            lora_names=state["lora_names"],
            prompt=state["prompt"],
            steps=state["steps"],
            cfg=state["cfg"],
            has_refs=state["ref_count"] > 0,
            has_transparent_init=False,
            opts=active_opts,
            vae_is_rgba="rgba" in state["ckpt_name"].lower(),
        )

    if dit_key == "moss":
        return _evaluate_moss_advice(
            ckpt_name=state["ckpt_name"],
            lora_names=state["lora_names"],
            steps=state["steps"],
            cfg=state["cfg"],
            has_refs=state["ref_count"] > 0,
            opts=active_opts,
        )

    if dit_key == "krea2":
        return _evaluate_krea2_advice(
            ckpt_name=state["ckpt_name"],
            lora_names=state["lora_names"],
            steps=state["steps"],
            cfg=state["cfg"],
            has_refs=state["ref_count"] > 0,
            opts=active_opts,
        )

    if dit_key == "flux3":
        lower_ckpt = state["ckpt_name"].lower()
        distilled: bool | None = None
        if lower_ckpt:
            if "base" in lower_ckpt:
                distilled = False
            elif any(tok in lower_ckpt for tok in ("distill", "turbo", "klein")):
                distilled = True
        return _evaluate_flux3_advice(
            distilled=distilled,
            prompt=state["prompt"],
            steps=state["steps"],
            cfg=state["cfg"],
            ref_count=state["ref_count"],
            opts=active_opts,
            require_non_empty_prompt_for_short=True,
        )

    if dit_key == "qwen21":
        combined = " ".join([state["ckpt_name"], *state["lora_names"]]).strip()
        is_turbo: bool | None = None
        if combined:
            if _QWEN21_TURBO_RE.search(combined):
                is_turbo = True
            elif state["ckpt_name"]:
                is_turbo = False
        return _evaluate_qwen21_advice(
            is_turbo=is_turbo,
            prompt=state["prompt"],
            steps=state["steps"],
            cfg=state["cfg"],
            ref_count=state["ref_count"],
            opts=active_opts,
        )

    return []


# endregion


# region Built-in DiT registrations (lazy imports keep startup & standalone tests fast)

_ANIMA_INT8_LINEAR_SUFFIXES = (
    "attn.q_proj.weight",
    "attn.k_proj.weight",
    "attn.v_proj.weight",
    "attn.output_proj.weight",
    "mlp.layer1.weight",
)
_MOSS_INT8_LINEAR_SUFFIXES = (
    ".proj.q.weight",
    ".proj.k.weight",
    ".proj.v.weight",
    ".proj.qkv.weight",
    ".proj.o.weight",
    ".proj.ffn_up_gate.weight",
    ".proj.ffn_down.weight",
)
_KREA2_INT8_LINEAR_SUFFIXES = (
    ".attn.wq.weight",
    ".attn.wk.weight",
    ".attn.wv.weight",
    ".attn.gate.weight",
    ".attn.wo.weight",
    ".mlp.gate.weight",
    ".mlp.up.weight",
    ".mlp.down.weight",
)


def _is_anima_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "x_embedder.proj.1.weight" in sd or any(
        k.startswith("blocks.") and (".self_attn." in k or ".mlp.layer1." in k or ".adaln_modulation_" in k)
        for k in sd
    )


def _is_moss_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "shared_block_modulation.weight" in sd or any(k.startswith("layers.") and ".proj." in k for k in sd)


def _is_krea2_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "txtfusion.projector.weight" in sd or "first.weight" in sd


def _lazy(module: str, *attrs: str) -> Callable[..., Any]:
    """Return a callable that defers importing ``module`` until invocation.

    When multiple ``attrs`` are given, each predicate is called in order until
    one returns a truthy result.
    """

    def _call(*args: Any, **kwargs: Any) -> Any:
        mod = importlib.import_module(module)
        if len(attrs) == 1:
            return getattr(mod, attrs[0])(*args, **kwargs)
        return any(getattr(mod, attr)(*args, **kwargs) for attr in attrs)

    return _call


register_dit_capability(
    DiTCapability(
        name="anima",
        dit_cls_name="CosmosTransformer3DModel",
        model_type_name="Anima",
        engine_label="Anima",
        sensitive_prefixes=(
            "x_embedder.",
            "t_embedder.",
            "t_embedding_norm.",
            "final_layer.",
            "blocks.0.",
            "blocks.1.adaln_modulation_",
            "llm_adapter.",
            "anima_v2_connector.",
        ),
        sensitive_module_types=("RMSNorm",),
        matches_state_dict=_is_anima_state_dict,
        block_linear_filter=lambda k: k.startswith("blocks.") and k.endswith(".weight"),
        fp8_rowwise=False,
        fp8_full_precision_matmul_filter=lambda k: k.endswith("mlp.layer2.weight") or ".adaln_modulation_" in k,
        int8_convrot_filter=lambda k: k.endswith(_ANIMA_INT8_LINEAR_SUFFIXES),
        diffusers_arch="anima/diffusers",
        is_diffusers_dir=_lazy("backend.nn.anima_diffusers", "is_anima_diffusers_dir"),
        diffusers_primary_file=_lazy("backend.nn.anima_diffusers", "anima_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.anima_diffusers", "load_anima_diffusers_dir"),
        is_diffusers_single_file=_lazy("backend.nn.anima_diffusers", "is_diffusers_anima_transformer"),
        convert_diffusers_single_file=_lazy("backend.nn.anima_diffusers", "convert_diffusers_anima_transformer"),
        block_attr="blocks",
        compile_preset="Anima per-block",
        matches_engine=_lazy("modules.anima_support", "is_anima_engine"),
        non_matching_engine_reason="Anima per-block ignored: non-Anima model",
        spectrum_required_attrs=("final_layer", "t_embedder", "t_embedding_norm", "unpatchify"),
        spectrum_capture_attr="final_layer",
        spectrum_fast_forward=fast_forward_anima,
        capabilities=frozenset({"anima_hooks", "multi_reference", "rgba_output", "control_blocks", "per_block_compile", "spectrum"}),
        preset_arch="anima",
        max_references=4,
        reference_slot_format=None,
        supports_rgba=True,
        supports_control_blocks=True,
        attention_backends=("sdpa", "flash", "sage", "masked_sdpa"),
        quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
        structured_advice=anima_structured_advice,
    )
)

register_dit_capability(
    DiTCapability(
        name="moss",
        dit_cls_name="MOSSImageTransformer",
        model_type_name="MOSSImage",
        engine_label="MOSS-Image",
        sensitive_prefixes=(
            "video_embedder.",
            "text_embedder.",
            "time_embedding.",
            "shared_block_modulation.",
            "final_norm_video.",
            "final_linear_video.",
            "video_head_modulation.",
        ),
        sensitive_module_types=("RMSNorm", "SimpleModulation", "DoubleSharedModulation"),
        matches_state_dict=_is_moss_state_dict,
        block_linear_filter=lambda k: k.startswith("layers.") and ".proj." in k and k.endswith(".weight"),
        fp8_rowwise=True,
        int8_convrot_filter=lambda k: k.endswith(_MOSS_INT8_LINEAR_SUFFIXES),
        diffusers_arch="moss-image/diffusers",
        is_diffusers_dir=_lazy("backend.nn.moss_diffusers", "is_moss_diffusers_dir", "is_sharded_moss_transformer_dir"),
        diffusers_primary_file=_lazy("backend.nn.moss_diffusers", "moss_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.moss_diffusers", "load_moss_diffusers_dir"),
        block_attr="layers",
        compile_preset="MOSS-Image per-block",
        matches_engine=lambda model: bool(getattr(model, "is_moss_engine", False)),
        non_matching_engine_reason="MOSS-Image per-block ignored: non-MOSS-Image model",
        spectrum_required_attrs=("video_head_input", "final_norm_video", "final_linear_video", "video_head_modulation", "time_embedding", "compute_video_head"),
        spectrum_capture_attr="video_head_input",
        spectrum_fast_forward=fast_forward_moss,
        workflow_advice=moss_workflow_advice,
        capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
        preset_arch="moss",
        max_references=4,
        reference_slot_format=None,
        supports_rgba=False,
        supports_control_blocks=False,
        attention_backends=("sdpa", "flash", "sage"),
        quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
        structured_advice=moss_structured_advice,
    )
)

register_dit_capability(
    DiTCapability(
        name="krea2",
        dit_cls_name="Krea2Transformer2DModel",
        model_type_name="SingleStreamDiT",
        engine_label="Krea 2",
        sensitive_prefixes=(
            "first.",
            "tmlp.",
            "tproj.",
            "txtfusion.projector.",
            "txtmlp.",
            "last.",
        ),
        sensitive_module_types=("RMSNorm", "SimpleModulation", "DoubleSharedModulation"),
        matches_state_dict=_is_krea2_state_dict,
        block_linear_filter=lambda k: k.startswith(("blocks.", "txtfusion.layerwise_blocks.", "txtfusion.refiner_blocks.")) and k.endswith(".weight"),
        fp8_rowwise=True,
        int8_convrot_filter=lambda k: k.startswith("blocks.") and k.endswith(_KREA2_INT8_LINEAR_SUFFIXES),
        diffusers_arch="krea-2/diffusers",
        is_diffusers_dir=_lazy("backend.nn.krea_diffusers", "is_krea2_diffusers_dir", "is_sharded_krea2_transformer_dir"),
        diffusers_primary_file=_lazy("backend.nn.krea_diffusers", "krea2_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.krea_diffusers", "load_krea2_diffusers_dir"),
        is_diffusers_single_file=_lazy("backend.nn.krea_diffusers", "is_diffusers_krea2_transformer"),
        convert_diffusers_single_file=_lazy("backend.nn.krea_diffusers", "convert_diffusers_krea2_transformer"),
        block_attr="blocks",
        compile_preset="Krea-2 per-block",
        matches_engine=lambda model: bool(getattr(model, "is_krea2_engine", False)),
        non_matching_engine_reason="Krea-2 per-block ignored: non-Krea-2 model",
        spectrum_required_attrs=("last_input", "last", "tmlp", "compute_last"),
        spectrum_capture_attr="last_input",
        spectrum_fast_forward=fast_forward_krea2,
        workflow_advice=krea2_workflow_advice,
        capabilities=frozenset({"multi_reference", "distilled_cfg1", "per_block_compile", "spectrum"}),
        preset_arch="krea",
        max_references=4,
        reference_slot_format=None,
        supports_rgba=False,
        supports_control_blocks=False,
        attention_backends=("sdpa", "flash", "sage"),
        quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
        structured_advice=krea2_structured_advice,
    )
)


_FLUX3_BLOCK_PREFIXES = ("content_mode_blocks.", "txt_mode_blocks.", "single_blocks.")
_FLUX3_INT8_LINEAR_SUFFIXES = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".qkv.weight", ".attn_out.weight", ".mlp_in.weight", ".mlp_out.weight")


def _is_flux3_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "single_stream_modulations.txt.lin.weight" in sd or "content_mode_blocks.image.0.attn_out.weight" in sd


register_dit_capability(
    DiTCapability(
        name="flux3",
        dit_cls_name="Flux3Transformer2DModel",
        model_type_name="Flux3",
        engine_label="FLUX.3",
        # embedders, time MLPs, every per-mode / joint modulation head and the output layer
        sensitive_prefixes=("emb_in.", "txt_in.", "time_in.", "ref_time_in.", "early_stream_modulations.", "single_stream_modulations.", "final_layer."),
        sensitive_module_types=("RMSNorm",),
        matches_state_dict=_is_flux3_state_dict,
        block_linear_filter=lambda k: k.startswith(_FLUX3_BLOCK_PREFIXES) and k.endswith(".weight"),
        fp8_rowwise=True,
        int8_convrot_filter=lambda k: k.startswith(_FLUX3_BLOCK_PREFIXES) and k.endswith(_FLUX3_INT8_LINEAR_SUFFIXES),
        diffusers_arch="flux-3/diffusers",
        is_diffusers_dir=_lazy("backend.nn.flux3_diffusers", "is_flux3_checkpoint_dir"),
        diffusers_primary_file=_lazy("backend.nn.flux3_diffusers", "flux3_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.flux3_diffusers", "load_flux3_diffusers_dir"),
        is_diffusers_single_file=_lazy("backend.nn.flux3_diffusers", "is_diffusers_flux3_transformer"),
        convert_diffusers_single_file=_lazy("backend.nn.flux3_diffusers", "convert_diffusers_flux3_transformer"),
        block_attr="single_blocks",
        compile_preset="FLUX.3 per-block",
        matches_engine=lambda model: bool(getattr(model, "is_flux3_engine", False)),
        non_matching_engine_reason="FLUX.3 per-block ignored: non-FLUX.3 model",
        spectrum_required_attrs=("final_input", "final_layer", "compute_final"),
        spectrum_capture_attr="final_input",
        spectrum_fast_forward=fast_forward_flux3,
        workflow_advice=flux3_workflow_advice,
        capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
        preset_arch="flux3",
        max_references=FLUX3_MAX_REFERENCES,
        reference_slot_format="ref_image_{i}",
        supports_rgba=False,
        supports_control_blocks=False,
        attention_backends=("sdpa", "flash", "sage"),
        quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
        structured_advice=flux3_structured_advice,
    )
)


_QWEN21_INT8_LINEAR_SUFFIXES = (
    ".attn.to_q.weight",
    ".attn.to_k.weight",
    ".attn.to_v.weight",
    ".attn.to_out.0.weight",
    ".img_mlp.gate_up.weight",
    ".img_mlp.gate_layer.weight",
    ".img_mlp.proj.weight",
    ".img_mlp.out.weight",
)


def _is_qwen21_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "txt_in.text_norm.weight" in sd and "modulation.1.weight" in sd


register_dit_capability(
    DiTCapability(
        name="qwen21",
        dit_cls_name="QwenImage21Transformer2DModel",
        model_type_name="QwenImage21Transformer2DModel",
        engine_label="Qwen-Image-2.1",
        sensitive_prefixes=(
            "img_in.",
            "txt_in.",
            "time_text_embed.",
            "modulation.",
            "norm_out.",
            "proj_out.",
        ),
        sensitive_module_types=("RMSNorm", "ZeroCenteredRMSNorm"),
        matches_state_dict=_is_qwen21_state_dict,
        block_linear_filter=lambda k: k.startswith("transformer_blocks.") and k.endswith(".weight"),
        fp8_rowwise=True,
        int8_convrot_filter=lambda k: k.startswith("transformer_blocks.") and k.endswith(_QWEN21_INT8_LINEAR_SUFFIXES),
        diffusers_arch="qwen-image-2.1/diffusers",
        is_diffusers_dir=_lazy("backend.nn.qwen21_diffusers", "is_qwen21_checkpoint_dir"),
        diffusers_primary_file=_lazy("backend.nn.qwen21_diffusers", "qwen21_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.qwen21_diffusers", "load_qwen21_diffusers_dir"),
        block_attr="transformer_blocks",
        compile_preset="Qwen-2.1 per-block",
        matches_engine=lambda model: bool(getattr(model, "is_qwen21_engine", False)),
        non_matching_engine_reason="Qwen-2.1 per-block ignored: non-Qwen-Image-2.1 model",
        spectrum_required_attrs=("final_input", "norm_out", "proj_out", "time_text_embed", "compute_final"),
        spectrum_capture_attr="final_input",
        spectrum_fast_forward=fast_forward_qwen21,
        workflow_advice=qwen21_workflow_advice,
        capabilities=frozenset({"multi_reference", "rgba_output", "control_blocks", "distilled_cfg1", "prefix_kv_cache", "per_block_compile", "spectrum"}),
        preset_arch="qwen21",
        max_references=QWEN21_MAX_REFERENCES,
        reference_slot_format="<image_{i}>",
        supports_rgba=True,
        supports_control_blocks=True,
        attention_backends=("sdpa", "flash", "sage"),
        quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf"),
        structured_advice=qwen21_structured_advice,
    )
)


register_dit_capability(
    DiTCapability(
        name="qwen_image_diffusers",
        # Remi: Qwen-Image / Qwen-Image-Edit (2509, 2511) Diffusers folders only, loaded into the ComfyUI single
        # file's layout: no loader class carries this name, so the Qwen-Image DiT keeps its own behaviour
        dit_cls_name="QwenImageTransformer2DModel (Diffusers layout)",
        model_type_name="QwenImageTransformer2DModel (Diffusers layout)",
        engine_label="Qwen-Image",
        diffusers_arch="qwen-image/diffusers",
        is_diffusers_dir=_lazy("backend.nn.qwen_image_diffusers", "is_qwen_image_checkpoint_dir"),
        diffusers_primary_file=_lazy("backend.nn.qwen_image_diffusers", "qwen_image_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.qwen_image_diffusers", "load_qwen_image_diffusers_dir"),
    )
)


register_dit_capability(
    DiTCapability(
        name="flux2",
        # Diffusers folders and single files only: FLUX.2 runs on the shared FLUX DiT, so no
        # loader class carries this name and on-the-fly quantization keeps its FLUX behaviour
        dit_cls_name="Flux2Transformer2DModel (Diffusers layout)",
        model_type_name="Flux2Transformer2DModel (Diffusers layout)",
        engine_label="FLUX.2",
        diffusers_arch="flux-2/diffusers",
        is_diffusers_dir=_lazy("backend.nn.flux2_diffusers", "is_flux2_checkpoint_dir"),
        diffusers_primary_file=_lazy("backend.nn.flux2_diffusers", "flux2_diffusers_primary_file"),
        load_diffusers_dir=_lazy("backend.nn.flux2_diffusers", "load_flux2_diffusers_dir"),
        is_diffusers_single_file=_lazy("backend.nn.flux2_diffusers", "is_diffusers_flux2_transformer"),
        convert_diffusers_single_file=_lazy("backend.nn.flux2_diffusers", "convert_diffusers_flux2_transformer"),
        capabilities=frozenset({"multi_reference", "distilled_cfg1"}),
        preset_arch="klein",
        max_references=4,
    )
)


_ZIMAGE_INT8_SUFFIXES = (".attention.qkv.weight", ".attention.out.weight", ".feed_forward.w1.weight", ".feed_forward.w2.weight", ".feed_forward.w3.weight")
_ERNIE_INT8_SUFFIXES = (".self_attention.to_q.weight", ".self_attention.to_k.weight", ".self_attention.to_v.weight", ".self_attention.to_out.0.weight", ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.linear_fc2.weight")
_FIBO2_INT8_SUFFIXES = (".attention.qkv.weight", ".attention.out.weight", ".cross_attention.to_q.weight", ".cross_attention.to_kv.weight", ".cross_attention.to_out.weight", ".self_attention.to_q.weight", ".self_attention.to_kv.weight", ".self_attention.to_out.weight", ".feed_forward.w13.weight", ".feed_forward.w2.weight", ".ffn.w13.weight", ".ffn.w2.weight")
_FIBO2_BLOCK_PREFIXES = ("layers.", "noise_refiner.", "perceiver.layers.")
_FIBO1_BLOCK_PREFIXES = ("transformer_blocks.", "single_transformer_blocks.")
_STD_ATTN = ("sdpa", "flash", "sage")
_DIT_QUANTS = ("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf")


def register_extended_dit_capabilities() -> tuple[DiTCapability, ...]:
    """Idempotently register ``zimage``, ``ernie``, ``fibo``, ``fibo1``, ``sd3``,
    ``flux1_tools``, and ``flux1_diffusers`` in ``dit_registry``."""

    zimage_cap = register_dit_capability(
        DiTCapability(
            name="zimage",
            dit_cls_name="ZImageTransformer2DModel",
            model_type_name="NextDiT",
            engine_label="Z-Image",
            sensitive_prefixes=("x_embedder.", "t_embedder.", "cap_embedder.", "final_layer.", "clip_text_pooled_proj.", "time_text_embed.", "x_pad_token", "cap_pad_token", "siglip_embedder.", "siglip_pad_token"),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.zimage_diffusers", "is_zimage_state_dict"),
            block_linear_filter=lambda k: k.startswith(("layers.", "noise_refiner.", "context_refiner.")) and k.endswith(".weight"),
            fp8_rowwise=True,
            int8_convrot_filter=lambda k: k.startswith(("layers.", "noise_refiner.", "context_refiner.")) and k.endswith(_ZIMAGE_INT8_SUFFIXES),
            diffusers_arch="z-image/diffusers",
            is_diffusers_dir=_lazy("backend.nn.zimage_diffusers", "is_zimage_checkpoint_dir"),
            diffusers_primary_file=_lazy("backend.nn.zimage_diffusers", "zimage_diffusers_primary_file"),
            load_diffusers_dir=_lazy("backend.nn.zimage_diffusers", "load_zimage_diffusers_dir"),
            is_diffusers_single_file=_lazy("backend.nn.zimage_diffusers", "is_diffusers_zimage_transformer"),
            convert_diffusers_single_file=_lazy("backend.nn.zimage_diffusers", "convert_diffusers_zimage_transformer"),
            block_attr="layers",
            compile_preset="Z-Image per-block",
            matches_engine=lambda model: bool(getattr(model, "is_zimage_engine", False) or type(model).__name__ == "ZImage"),
            non_matching_engine_reason="Z-Image per-block ignored: non-Z-Image model",
            spectrum_required_attrs=("zimage_final_input", "final_layer", "t_embedder", "compute_zimage_final"),
            spectrum_capture_attr="zimage_final_input",
            spectrum_fast_forward=_lazy("backend.nn.zimage_diffusers", "fast_forward_zimage"),
            workflow_advice=_lazy("backend.nn.zimage_diffusers", "zimage_workflow_advice"),
            capabilities=frozenset({"multi_reference", "control_blocks", "distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="zit",
            max_references=4,
            supports_control_blocks=True,
            attention_backends=_STD_ATTN,
            quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "svdq_w4a4", "gguf"),
            structured_advice=_zimage_structured_advice,
        )
    )
    ernie_cap = register_dit_capability(
        DiTCapability(
            name="ernie",
            dit_cls_name="ErnieImageTransformer2DModel",
            model_type_name="ErnieImageModel",
            engine_label="ERNIE-Image",
            sensitive_prefixes=("x_embedder.", "text_proj.", "time_proj.", "time_embedding.", "adaLN_modulation.", "final_norm.", "final_linear."),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.ernie_diffusers", "is_ernie_state_dict"),
            block_linear_filter=lambda k: k.startswith("layers.") and k.endswith(".weight"),
            fp8_rowwise=True,
            int8_convrot_filter=lambda k: k.startswith("layers.") and k.endswith(_ERNIE_INT8_SUFFIXES),
            diffusers_arch="ernie-image/diffusers",
            is_diffusers_dir=_lazy("backend.nn.ernie_diffusers", "is_ernie_checkpoint_dir"),
            diffusers_primary_file=_lazy("backend.nn.ernie_diffusers", "ernie_diffusers_primary_file"),
            load_diffusers_dir=_lazy("backend.nn.ernie_diffusers", "load_ernie_diffusers_dir"),
            block_attr="layers",
            compile_preset="ERNIE-Image per-block",
            matches_engine=lambda model: bool(getattr(model, "is_ernie_engine", False) or type(model).__name__ == "ErnieImage"),
            non_matching_engine_reason="ERNIE-Image per-block ignored: non-ERNIE-Image model",
            spectrum_required_attrs=("final_norm", "final_linear", "time_proj", "time_embedding", "layers"),
            spectrum_capture_attr="final_norm",
            spectrum_fast_forward=_lazy("backend.nn.ernie_diffusers", "fast_forward_ernie"),
            workflow_advice=_lazy("backend.nn.ernie_diffusers", "ernie_workflow_advice"),
            capabilities=frozenset({"distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="ernie",
            attention_backends=_STD_ATTN,
            quant_formats=_DIT_QUANTS,
            structured_advice=_ernie_structured_advice,
        )
    )
    fibo_cap = register_dit_capability(
        DiTCapability(
            name="fibo",
            dit_cls_name="BriaFibo2Transformer2DModel",
            model_type_name="Fibo2Transformer",
            engine_label="Bria Fibo 2.0",
            sensitive_prefixes=("x_embedder.", "t_embedder.", "final_layer.", "perceiver.latent_queries", "perceiver.norm_out."),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.fibo", "is_fibo_state_dict"),
            block_linear_filter=lambda k: k.startswith(_FIBO2_BLOCK_PREFIXES) and k.endswith(".weight"),
            fp8_rowwise=True,
            int8_convrot_filter=lambda k: k.startswith(_FIBO2_BLOCK_PREFIXES) and k.endswith(_FIBO2_INT8_SUFFIXES),
            diffusers_arch="fibo-2.0/diffusers",
            is_diffusers_dir=_lazy("backend.nn.fibo", "is_fibo_checkpoint_dir"),
            diffusers_primary_file=_lazy("backend.nn.fibo", "fibo_diffusers_primary_file"),
            load_diffusers_dir=_lazy("backend.nn.fibo", "load_fibo_diffusers_dir"),
            is_diffusers_single_file=_lazy("backend.nn.fibo2", "is_diffusers_fibo2_transformer"),
            convert_diffusers_single_file=_lazy("backend.nn.fibo2", "convert_diffusers_fibo2_transformer"),
            block_attr="layers",
            compile_preset="Fibo-2.0 per-block",
            matches_engine=lambda model: bool(getattr(model, "is_fibo_engine", False) or type(model).__name__ == "Fibo2"),
            non_matching_engine_reason="Fibo-2.0 per-block ignored: non-Bria Fibo 2.0 model",
            spectrum_required_attrs=("fibo_final_input", "final_layer", "t_embedder", "compute_fibo_final"),
            spectrum_capture_attr="fibo_final_input",
            spectrum_fast_forward=_lazy("backend.nn.fibo2", "fast_forward_fibo2"),
            workflow_advice=_lazy("backend.nn.fibo", "fibo_workflow_advice"),
            capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="fibo",
            max_references=5,
            reference_slot_format="image_{i}",
            attention_backends=_STD_ATTN,
            quant_formats=_DIT_QUANTS,
            structured_advice=_fibo_structured_advice,
        )
    )
    fibo1_cap = register_dit_capability(
        DiTCapability(
            name="fibo1",
            dit_cls_name="BriaFiboTransformer2DModel",
            model_type_name="Fibo1Transformer",
            engine_label="Bria FIBO",
            sensitive_prefixes=("x_embedder.", "time_embed.", "norm_out.", "proj_out.", "context_embedder."),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.fibo1", "is_fibo1_state_dict"),
            block_linear_filter=lambda k: k.startswith(_FIBO1_BLOCK_PREFIXES) and k.endswith(".weight") and ".norm" not in k,
            fp8_rowwise=True,
            diffusers_arch="fibo/diffusers",
            is_diffusers_dir=_lazy("backend.nn.fibo1", "is_fibo1_checkpoint_dir"),
            diffusers_primary_file=_lazy("backend.nn.fibo1", "fibo1_diffusers_primary_file"),
            load_diffusers_dir=_lazy("backend.nn.fibo1", "load_fibo1_diffusers_dir"),
            matches_engine=lambda model: bool(getattr(model, "is_fibo1_engine", False)),
            workflow_advice=_lazy("backend.nn.fibo1", "fibo1_workflow_advice"),
            capabilities=frozenset({"structured_layout", "multi_reference", "distilled_cfg1"}),
            max_references=4,
            attention_backends=_STD_ATTN,
            quant_formats=("bf16", "fp8", "scaled_fp8", "gguf"),
            structured_advice=_fibo1_structured_advice,
        )
    )
    sd3_cap = register_dit_capability(
        DiTCapability(
            name="sd3",
            dit_cls_name="SD3Transformer2DModel",
            model_type_name="MMDiTX",
            engine_label="Stable Diffusion 3",
            sensitive_prefixes=("x_embedder.", "t_embedder.", "y_embedder.", "context_embedder.", "final_layer.", "pos_embed"),
            sensitive_module_types=("RMSNorm", "LayerNorm"),
            matches_state_dict=_lazy("backend.nn.sd3", "is_sd3_state_dict"),
            block_linear_filter=lambda k: k.startswith("joint_blocks.") and k.endswith(".weight") and ".ln_" not in k,
            fp8_rowwise=True,
            diffusers_arch="stable-diffusion-v3/diffusers",
            is_diffusers_dir=_lazy("backend.nn.sd3", "is_sd3_checkpoint_dir"),
            diffusers_primary_file=_lazy("backend.nn.sd3", "sd3_diffusers_primary_file"),
            load_diffusers_dir=_lazy("backend.nn.sd3", "load_sd3_diffusers_dir"),
            is_diffusers_single_file=_lazy("backend.nn.sd3", "is_diffusers_sd3_transformer"),
            convert_diffusers_single_file=_lazy("backend.nn.sd3", "convert_diffusers_sd3_transformer"),
            matches_engine=lambda model: bool(getattr(model, "is_sd3_engine", False)),
            workflow_advice=_lazy("backend.nn.sd3", "sd3_workflow_advice"),
            capabilities=frozenset({"distilled_cfg1"}),
            preset_arch="sd3",
            attention_backends=_STD_ATTN,
            quant_formats=("bf16", "fp16", "fp8", "scaled_fp8", "gguf"),
            structured_advice=_sd3_structured_advice,
        )
    )
    # FLUX.1 Fill / Depth / Canny: advice only (sentinel class names match no model, file or preset)
    register_dit_capability(
        DiTCapability(
            name="flux1_tools",
            dit_cls_name="Flux1ToolsAdvice",
            model_type_name="Flux1ToolsAdvice",
            engine_label="FLUX.1 Tools",
            workflow_advice=_lazy("backend.nn.flux_tools", "flux_tools_workflow_advice"),
        )
    )
    # FLUX.1 Diffusers folders ([dev], [schnell], Fill, Depth, Canny, Kontext): loading only
    register_dit_capability(
        DiTCapability(
            name="flux1_diffusers",
            dit_cls_name="FluxTransformer2DModel (Diffusers layout)",
            model_type_name="FluxTransformer2DModel (Diffusers layout)",
            engine_label="FLUX.1",
            diffusers_arch="flux-1/diffusers",
            is_diffusers_dir=_lazy("backend.nn.flux1_diffusers", "is_flux1_checkpoint_dir"),
            diffusers_primary_file=_lazy("backend.nn.flux1_diffusers", "flux1_diffusers_primary_file"),
            load_diffusers_dir=_lazy("backend.nn.flux1_diffusers", "load_flux1_diffusers_dir"),
        )
    )
    return (zimage_cap, ernie_cap, fibo_cap, fibo1_cap, sd3_cap)


register_extended_dit_capabilities()

# endregion
