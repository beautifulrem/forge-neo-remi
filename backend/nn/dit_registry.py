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
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from backend.nn.dit_advice import (
    FLUX3_MAX_REFERENCES,
    QWEN21_MAX_REFERENCES,
    AdviceItem,
    _call_advice_fn,
    _ernie_structured_advice,
    _evaluate_form_for_dit,
    _extract_form_state,
    _fibo1_structured_advice,
    _fibo_structured_advice,
    _resolve_opts,
    _sd3_structured_advice,
    _zimage_structured_advice,
    anima_structured_advice,
    ernie_workflow_advice,
    fibo1_workflow_advice,
    fibo_workflow_advice,
    flux3_structured_advice,
    flux3_workflow_advice,
    flux_tools_workflow_advice,
    krea2_structured_advice,
    krea2_workflow_advice,
    moss_structured_advice,
    moss_workflow_advice,
    qwen21_structured_advice,
    qwen21_workflow_advice,
    sd3_workflow_advice,
    zimage_workflow_advice,
)


@dataclass(frozen=True)
class VariantCapabilityOverride:
    """Declarative per-variant capability overrides for a multi-variant ``DiTCapability``."""

    add_capabilities: frozenset[str] = frozenset()
    remove_capabilities: frozenset[str] = frozenset()
    max_references: int | None = None
    reference_slot_format: str | None = None
    supports_rgba: bool | None = None
    supports_control_blocks: bool | None = None


@dataclass(frozen=True)
class DiTCapability:
    """Declarative specification of a DiT family's capabilities and hooks."""

    name: str
    dit_cls_name: str
    model_type_name: str
    engine_label: str
    sensitive_prefixes: tuple[str, ...] = ()
    sensitive_module_types: tuple[str, ...] = ()
    matches_state_dict: Callable[[dict[str, torch.Tensor]], bool] | None = None
    block_linear_filter: Callable[[str], bool] | None = None
    fp8_rowwise: bool = False
    fp8_full_precision_matmul_filter: Callable[[str], bool] | None = None
    int8_convrot_filter: Callable[[str], bool] | None = None
    diffusers_arch: str | None = None
    is_diffusers_dir: Callable[[os.PathLike | str], bool] | None = None
    diffusers_primary_file: Callable[[os.PathLike | str], str | None] | None = None
    load_diffusers_dir: Callable[[os.PathLike | str], tuple[dict[str, torch.Tensor], dict]] | None = None
    is_diffusers_single_file: Callable[[dict[str, torch.Tensor]], bool] | None = None
    convert_diffusers_single_file: Callable[[dict[str, torch.Tensor], str], dict[str, torch.Tensor]] | None = None
    block_attr: str | None = None
    compile_preset: str | None = None
    matches_engine: Callable[[object], bool] | None = None
    non_matching_engine_reason: str | None = None
    spectrum_required_attrs: tuple[str, ...] = ()
    spectrum_capture_attr: str | None = None
    spectrum_fast_forward: Callable[..., torch.Tensor] | None = None
    workflow_advice: Callable[..., list[str]] | None = None
    capabilities: frozenset[str] = frozenset()
    preset_arch: str | None = None
    max_references: int = 0
    reference_slot_format: str | None = None
    supports_rgba: bool = False
    supports_control_blocks: bool = False
    attention_backends: tuple[str, ...] = ()
    quant_formats: tuple[str, ...] = ()
    structured_advice: Callable[..., list[AdviceItem]] | None = None
    form_advice: Callable[..., list[AdviceItem]] | None = None
    lora_key_map: Callable[..., dict[str, object]] | None = None
    variant_resolver: Callable[[Any], str | None] | None = None
    variant_overrides: Mapping[str, VariantCapabilityOverride] | None = None

    def resolve_variant_override(self, sd_model: Any) -> VariantCapabilityOverride | None:
        """Resolve per-variant capability overrides for ``sd_model``, if declared."""

        if sd_model is None or self.variant_resolver is None or not self.variant_overrides:
            return None
        variant = self.variant_resolver(sd_model)
        if not variant:
            return None
        return self.variant_overrides.get(str(variant).strip().lower())


_REGISTRY: dict[str, DiTCapability] = {}
_PRESET_TO_DIT = {"krea": "krea2", "zit": "zimage"}
_DIT_TO_PRESET = {v: k for k, v in _PRESET_TO_DIT.items()}


def _find(pred: Callable[[DiTCapability], bool]) -> DiTCapability | None:
    return next((cap for cap in _REGISTRY.values() if pred(cap)), None)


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


def capability_for_preset(preset: str | None) -> DiTCapability | None:
    """Lookup registered ``DiTCapability`` by ``PresetArch`` name or alias."""

    key = str(preset or "").strip().lower()
    if not key:
        return None
    return _find(lambda c: c.preset_arch == key or c.name == key) or (_REGISTRY.get(alias) if (alias := _PRESET_TO_DIT.get(key)) else None)


def capability_for_dit_cls(cls_name: str) -> DiTCapability | None:
    """Lookup by loader diffusers class name (e.g. ``CosmosTransformer3DModel``)."""

    return _find(lambda c: c.dit_cls_name == cls_name)


def capability_for_model(model: nn.Module) -> DiTCapability | None:
    """Lookup by live ``nn.Module`` class name (e.g. ``Anima``, ``MOSSImage``, ``SingleStreamDiT``)."""

    cls_name = type(model).__name__
    return _find(lambda c: c.model_type_name == cls_name or c.dit_cls_name == cls_name)


def capability_for_state_dict(state_dict: dict[str, torch.Tensor]) -> DiTCapability | None:
    """Identify the registered DiT family matching ``state_dict``."""

    found = _find(lambda c: c.matches_state_dict is not None and c.matches_state_dict(state_dict))
    if found is not None:
        return found
    return _REGISTRY.get("anima") if any(k.startswith("blocks.") for k in state_dict) else None


def default_sensitive_prefixes() -> tuple[str, ...]:
    """Fallback sensitive prefixes for synthetic/untyped DiT modules (Anima + MOSS)."""

    return tuple(dict.fromkeys(p for name in ("anima", "moss") if (cap := _REGISTRY.get(name)) is not None for p in cap.sensitive_prefixes))


def default_sensitive_module_types() -> tuple[str, ...]:
    """Union of all registered precision-sensitive module class names."""

    return tuple(dict.fromkeys(cls_name for cap in _REGISTRY.values() for cls_name in cap.sensitive_module_types))


# region Diffusers / sharded checkpoint helpers


def _ensure_ext_capabilities() -> None:
    from backend.nn.model_capabilities import ensure_ext_capabilities_loaded

    ensure_ext_capabilities_loaded()


def is_diffusers_checkpoint_dir(path: os.PathLike | str) -> bool:
    """True for any registered Diffusers or standalone sharded transformer directory."""

    from backend.nn.anima_diffusers import dir_probe_cache

    _ensure_ext_capabilities()
    with dir_probe_cache():
        return _find(lambda c: c.is_diffusers_dir is not None and c.is_diffusers_dir(path)) is not None


def diffusers_checkpoint_info(path: os.PathLike | str) -> tuple[str | None, str | None]:
    """Return ``(modelspec_architecture, primary_safetensors_file)`` for a checkpoint dir."""

    from backend.nn.anima_diffusers import dir_probe_cache

    _ensure_ext_capabilities()
    with dir_probe_cache():
        cap = _find(lambda c: c.is_diffusers_dir is not None and c.is_diffusers_dir(path))
        if cap is None:
            return None, None
        return cap.diffusers_arch, cap.diffusers_primary_file(path) if cap.diffusers_primary_file is not None else None


def is_rejected_diffusers_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is a recognized unsupported Diffusers/sharded folder
    that checkpoint scanning should prune instead of listing individual shards."""

    if not _might_be_diffusers_dir(path):
        return False
    from backend.nn.anima_diffusers import dir_probe_cache
    from backend.nn.zimage_diffusers import is_rejected_zimage_dir

    with dir_probe_cache():
        return is_rejected_zimage_dir(path)


def load_diffusers_checkpoint_dir(path: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load the first registered Diffusers/sharded checkpoint directory matching ``path``."""

    from backend.nn.anima_diffusers import dir_probe_cache

    with dir_probe_cache():
        cap = _find(lambda c: c.is_diffusers_dir is not None and c.load_diffusers_dir is not None and c.is_diffusers_dir(path))
    if cap is not None and cap.load_diffusers_dir is not None:
        return cap.load_diffusers_dir(path)
    raise FileNotFoundError(f"Unrecognized Diffusers checkpoint directory: {os.fspath(path)}")


def convert_registered_diffusers_mmdit(state_dict: dict[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor] | None:
    """Convert a standalone single-file Diffusers transformer state dict if a registered DiT matches."""

    cap = _find(lambda c: c.is_diffusers_single_file is not None and c.convert_diffusers_single_file is not None and c.is_diffusers_single_file(state_dict))
    return cap.convert_diffusers_single_file(state_dict, output_prefix) if cap is not None and cap.convert_diffusers_single_file is not None else None


_LORA_NAME_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("qwen21", ("qwen-image-2.1",)),
    ("moss", ("moss",)),
    ("zimage", ("lumina", "z-image")),
    ("ernie", ("ernie",)),
    ("krea2", ("krea-2",)),
    ("flux3", ("flux.3",)),
    ("anima", ("anima",)),
    ("sd3", ("stable-diffusion-3",)),
)


def lora_key_map_for_model(model: Any, sd: Mapping[str, torch.Tensor]) -> dict[str, object]:
    """Build DiT-family LoRA key map for ``model`` from registered ``DiTCapability.lora_key_map`` hooks."""
    model_name = str(getattr(getattr(model, "config", None), "huggingface_repo", "") or "").lower()
    diffusion_model = getattr(model, "diffusion_model", None)
    matched: list[DiTCapability] = []
    seen: set[str] = set()

    def _add(cap: DiTCapability | None) -> None:
        if cap is not None and cap.lora_key_map is not None and cap.name not in seen:
            seen.add(cap.name)
            matched.append(cap)

    if getattr(diffusion_model, "is_fibo1", False):
        _add(_REGISTRY.get("fibo1"))
    if diffusion_model is not None:
        _add(capability_for_model(diffusion_model))
    for cap_name, tokens in _LORA_NAME_RULES:
        if any(tok in model_name for tok in tokens):
            _add(_REGISTRY.get(cap_name))
    if "qwen" in model_name and "qwen-image-2.1" not in model_name:
        _add(_REGISTRY.get("qwen_image_diffusers"))

    out: dict[str, object] = {}
    for cap in matched:
        assert cap.lora_key_map is not None
        if cap.name == "sd3":
            cfg = getattr(diffusion_model, "config", None)
            depth = cfg.get("depth") if isinstance(cfg, Mapping) else None
            out.update(cap.lora_key_map(sd, int(depth)) if depth is not None else cap.lora_key_map(sd))
        else:
            out.update(cap.lora_key_map(sd))
    return out


# endregion

# region Per-block torch.compile helpers


def registered_block_attrs() -> tuple[str, ...]:
    """Unique transformer block ``ModuleList`` attribute names across registered DiTs."""

    return tuple(dict.fromkeys(cap.block_attr for cap in _REGISTRY.values() if cap.block_attr))


def per_block_compile_presets() -> tuple[str, ...]:
    """All registered per-block ``torch.compile`` preset names."""

    return tuple(cap.compile_preset for cap in _REGISTRY.values() if cap.compile_preset)


def capability_for_compile_preset(preset: str | None) -> DiTCapability | None:
    """Return the capability owning ``preset`` (e.g. ``"Anima per-block"``), or ``None``."""

    return _find(lambda c: c.compile_preset == preset) if preset else None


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


def _fast_forward_head(method_name: str, *, cond_keys: tuple[str, ...] = ()):
    if not cond_keys:
        def _forward(dit, predictor, sigma, input_x, feature):
            internal_timestep = predictor.timestep(sigma).float()
            model_output = getattr(dit, method_name)(feature, internal_timestep, tuple(input_x.shape))
            return predictor.calculate_denoised(sigma, model_output.float(), input_x)

        return _forward

    def _forward_cond(dit, predictor, sigma, input_x, feature, cond=None):
        internal_timestep = predictor.timestep(sigma).float()
        extra = {k: cond.get(k) for k in cond_keys} if isinstance(cond, Mapping) else {}
        model_output = getattr(dit, method_name)(feature, internal_timestep, tuple(input_x.shape), **extra)
        return predictor.calculate_denoised(sigma, model_output.float(), input_x)

    return _forward_cond


fast_forward_moss = _fast_forward_head("compute_video_head")
fast_forward_krea2 = _fast_forward_head("compute_last")
fast_forward_flux3 = _fast_forward_head("compute_final")
fast_forward_qwen21 = fast_forward_flux3
fast_forward_flux = _fast_forward_head("compute_flux_final", cond_keys=("y", "guidance"))
fast_forward_qwen = _fast_forward_head("compute_qwen_final", cond_keys=("guidance",))
_FLUX_SPECTRUM = {"spectrum_required_attrs": ("flux_final_input", "final_layer", "time_in", "compute_flux_final"), "spectrum_capture_attr": "flux_final_input", "spectrum_fast_forward": fast_forward_flux}


def match_spectrum_capability(dit) -> DiTCapability | None:
    """Return the capability whose Spectrum pre-head seam ``dit`` satisfies."""

    if dit is None:
        return None
    return _find(lambda c: bool(c.spectrum_required_attrs and c.spectrum_capture_attr and all(hasattr(dit, a) for a in c.spectrum_required_attrs)))


def resolve_spectrum_capture_module(target_module):
    """If ``target_module`` is a DiT exposing a registered Spectrum capture attr,
    return that submodule; otherwise return ``target_module`` unchanged."""

    cap = match_spectrum_capability(target_module)
    if cap is not None and cap.spectrum_capture_attr:
        return getattr(target_module, cap.spectrum_capture_attr)
    fallback = _find(lambda c: bool(c.spectrum_capture_attr and hasattr(target_module, c.spectrum_capture_attr)))
    return getattr(target_module, fallback.spectrum_capture_attr) if fallback is not None and fallback.spectrum_capture_attr else target_module


# endregion

# region Workflow advice dispatch


def collect_structured_advice(p, *, opts=None) -> list[AdviceItem]:
    """Collect structured ``AdviceItem`` hints across all registered DiT capabilities."""

    items: list[AdviceItem] = []
    for cap in _REGISTRY.values():
        if cap.structured_advice is not None:
            items.extend(_call_advice_fn(cap.structured_advice, p, opts=opts))
        elif cap.workflow_advice is not None:
            items.extend(AdviceItem(code=f"{cap.name}.advice", severity="warning", message=msg if isinstance(msg, str) else str(msg)) for msg in _call_advice_fn(cap.workflow_advice, p, opts=opts))
    return items


def collect_workflow_advice(p, *, opts=None) -> list[str]:
    """Collect non-blocking workflow hints across all registered DiT capabilities."""

    return [note for cap in _REGISTRY.values() if cap.workflow_advice is not None for note in _call_advice_fn(cap.workflow_advice, p, opts=opts)]


def derive_model_advice(preset: str | None, tab: str, values: Mapping[str, Any] | None, *, opts: Any = None) -> list[AdviceItem]:
    """Evaluate pre-submit form-level structured advice for ``preset``, ``tab``, and form ``values``."""

    active_opts = _resolve_opts(opts)
    norm_preset = str(preset or "sd").strip().lower() or "sd"
    cap = capability_for_preset(norm_preset)
    canonical_preset = (cap.preset_arch if cap is not None and cap.preset_arch else None) or _DIT_TO_PRESET.get(norm_preset, norm_preset)
    dit_key = cap.name if cap is not None else _PRESET_TO_DIT.get(canonical_preset, canonical_preset)
    if cap is not None and cap.form_advice is not None:
        return list(_call_advice_fn(cap.form_advice, canonical_preset, tab, values, opts=active_opts))
    aliases = tuple(k for k in (norm_preset, dit_key) if k and k != canonical_preset)
    return _evaluate_form_for_dit(dit_key, _extract_form_state(canonical_preset, tab, values, active_opts, preset_aliases=aliases), active_opts)


# endregion

# region Built-in DiT registrations (lazy imports keep startup & standalone tests fast)

_STD_ATTN = ("sdpa", "flash", "sage")
_DIT_QUANTS = ("bf16", "fp8", "scaled_fp8", "int8_convrot", "gguf")
_ANIMA_INT8 = ("attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight", "attn.output_proj.weight", "mlp.layer1.weight")
_MOSS_INT8 = (".proj.q.weight", ".proj.k.weight", ".proj.v.weight", ".proj.qkv.weight", ".proj.o.weight", ".proj.ffn_up_gate.weight", ".proj.ffn_down.weight")
_KREA2_INT8 = (".attn.wq.weight", ".attn.wk.weight", ".attn.wv.weight", ".attn.gate.weight", ".attn.wo.weight", ".mlp.gate.weight", ".mlp.up.weight", ".mlp.down.weight")
_FLUX3_PREFIXES = ("content_mode_blocks.", "txt_mode_blocks.", "single_blocks.")
_FLUX3_INT8 = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".qkv.weight", ".attn_out.weight", ".mlp_in.weight", ".mlp_out.weight")
_QWEN21_INT8 = (".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight", ".attn.to_out.0.weight", ".img_mlp.gate_up.weight", ".img_mlp.gate_layer.weight", ".img_mlp.proj.weight", ".img_mlp.out.weight")
_ZIMAGE_PREFIXES = ("layers.", "noise_refiner.", "context_refiner.")
_ZIMAGE_INT8 = (".attention.qkv.weight", ".attention.out.weight", ".feed_forward.w1.weight", ".feed_forward.w2.weight", ".feed_forward.w3.weight")
_ERNIE_INT8 = (".self_attention.to_q.weight", ".self_attention.to_k.weight", ".self_attention.to_v.weight", ".self_attention.to_out.0.weight", ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.linear_fc2.weight")
_FIBO2_PREFIXES = ("layers.", "noise_refiner.", "perceiver.layers.")
_FIBO2_INT8 = (".attention.qkv.weight", ".attention.out.weight", ".cross_attention.to_q.weight", ".cross_attention.to_kv.weight", ".cross_attention.to_out.weight", ".self_attention.to_q.weight", ".self_attention.to_kv.weight", ".self_attention.to_out.weight", ".feed_forward.w13.weight", ".feed_forward.w2.weight", ".ffn.w13.weight", ".ffn.w2.weight")
_FIBO1_PREFIXES = ("transformer_blocks.", "single_transformer_blocks.")


def _lazy(module: str, *attrs: str) -> Callable[..., Any]:
    """Return a callable that defers importing ``module`` until invocation."""

    def _call(*args: Any, **kwargs: Any) -> Any:
        mod = importlib.import_module(module)
        return getattr(mod, attrs[0])(*args, **kwargs) if len(attrs) == 1 else any(getattr(mod, a)(*args, **kwargs) for a in attrs)

    return _call


_SHARD_INDEX_NAMES = ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")


def _might_be_diffusers_dir(path: os.PathLike | str) -> bool:
    root = os.fspath(path)
    return os.path.isdir(root) and (
        os.path.isdir(os.path.join(root, "transformer"))
        or os.path.isfile(os.path.join(root, "config.json"))
        or any(os.path.isfile(os.path.join(root, name)) for name in _SHARD_INDEX_NAMES)
    )


def _diffusers(module: str, prefix: str, arch: str, *, dir_fns: tuple[str, ...] | None = None, single_mod: str | None = None, single_prefix: str | None = None) -> dict[str, Any]:
    lazy_dir = _lazy(module, *(dir_fns or (f"is_{prefix}_checkpoint_dir",)))
    out: dict[str, Any] = {
        "diffusers_arch": arch,
        "is_diffusers_dir": lambda path, _fn=lazy_dir: _might_be_diffusers_dir(path) and _fn(path),
        "diffusers_primary_file": _lazy(module, f"{prefix}_diffusers_primary_file"),
        "load_diffusers_dir": _lazy(module, f"load_{prefix}_diffusers_dir"),
    }
    if single_prefix is not None:
        sm = single_mod or module
        out["is_diffusers_single_file"] = _lazy(sm, f"is_diffusers_{single_prefix}_transformer")
        out["convert_diffusers_single_file"] = _lazy(sm, f"convert_diffusers_{single_prefix}_transformer")
    return out


def _compile(block_attr: str, preset: str, engine_flag: str, *, cls_name: str | None = None, reason_label: str | None = None) -> dict[str, Any]:
    return {
        "block_attr": block_attr,
        "compile_preset": preset,
        "matches_engine": (lambda m, f=engine_flag, c=cls_name: bool(getattr(m, f, False) or (c is not None and type(m).__name__ == c))),
        "non_matching_engine_reason": f"{preset} ignored: non-{reason_label or preset.removesuffix(' per-block')} model",
    }


def _wfilter(prefixes: str | tuple[str, ...], suffixes: str | tuple[str, ...] = ".weight", *, exclude: str | None = None) -> Callable[[str], bool]:
    if exclude is None:
        return lambda k, p=prefixes, s=suffixes: k.startswith(p) and k.endswith(s)
    return lambda k, p=prefixes, s=suffixes, ex=exclude: k.startswith(p) and k.endswith(s) and ex not in k


def _is_anima_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "x_embedder.proj.1.weight" in sd or any(k.startswith("blocks.") and (".self_attn." in k or ".mlp.layer1." in k or ".adaln_modulation_" in k) for k in sd)


def _is_moss_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "shared_block_modulation.weight" in sd or any(k.startswith("layers.") and ".proj." in k for k in sd)


def _is_krea2_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "txtfusion.projector.weight" in sd or "first.weight" in sd


def _is_flux3_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "single_stream_modulations.txt.lin.weight" in sd or "content_mode_blocks.image.0.attn_out.weight" in sd


def _is_qwen21_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    return "txt_in.text_norm.weight" in sd and "modulation.1.weight" in sd


def _qwen21_variant_from_model(sd_model: Any) -> str | None:
    if not (getattr(sd_model, "is_qwen21_engine", False) or type(sd_model).__name__ == "QwenImage21"):
        return None
    use_dynamic_shifting = getattr(sd_model, "use_dynamic_shifting", None)
    if use_dynamic_shifting is None:
        return None
    return "base" if bool(use_dynamic_shifting) else "turbo"


_QWEN21_VARIANT_OVERRIDES: Mapping[str, VariantCapabilityOverride] = MappingProxyType(
    {
        "turbo": VariantCapabilityOverride(
            add_capabilities=frozenset({"distilled_cfg1"}),
        ),
        "base": VariantCapabilityOverride(
            remove_capabilities=frozenset({"distilled_cfg1"}),
        ),
    }
)


def _qwen_variant_from_model(sd_model: Any) -> str | None:
    variant = getattr(sd_model, "qwen_variant", None)
    if isinstance(variant, str) and variant.strip():
        name = variant.strip().lower().replace("-", "_").replace(" ", "_")
        return name if name in _QWEN_VARIANT_OVERRIDES else "t2i"
    is_edit = bool(getattr(sd_model, "is_qwen_edit", False))
    is_distilled = bool(getattr(sd_model, "is_qwen_distilled", False))
    if is_edit and is_distilled:
        return "edit_distilled"
    if is_edit:
        return "edit"
    if is_distilled:
        return "distilled"
    if getattr(sd_model, "is_qwen_engine", False) or type(sd_model).__name__ == "QwenImage" or any(hasattr(sd_model, attr) for attr in ("qwen_variant", "is_qwen_edit", "is_qwen_distilled")):
        return "t2i"
    return None


_QWEN_VARIANT_OVERRIDES: Mapping[str, VariantCapabilityOverride] = MappingProxyType(
    {
        "t2i": VariantCapabilityOverride(
            remove_capabilities=frozenset({"multi_reference", "distilled_cfg1"}),
            max_references=0,
        ),
        "edit": VariantCapabilityOverride(
            add_capabilities=frozenset({"multi_reference"}),
            remove_capabilities=frozenset({"distilled_cfg1"}),
            max_references=4,
            reference_slot_format="Picture {i}",
        ),
        "distilled": VariantCapabilityOverride(
            add_capabilities=frozenset({"distilled_cfg1"}),
            remove_capabilities=frozenset({"multi_reference"}),
            max_references=0,
        ),
        "edit_distilled": VariantCapabilityOverride(
            add_capabilities=frozenset({"multi_reference", "distilled_cfg1"}),
            max_references=4,
            reference_slot_format="Picture {i}",
        ),
    }
)


for _cap in (
    DiTCapability(
        name="anima",
        dit_cls_name="CosmosTransformer3DModel",
        model_type_name="Anima",
        engine_label="Anima",
        sensitive_prefixes=("x_embedder.", "t_embedder.", "t_embedding_norm.", "final_layer.", "blocks.0.", "blocks.1.adaln_modulation_", "llm_adapter.", "anima_v2_connector."),
        sensitive_module_types=("RMSNorm",),
        matches_state_dict=_is_anima_state_dict,
        block_linear_filter=_wfilter("blocks."),
        fp8_rowwise=False,
        fp8_full_precision_matmul_filter=lambda k: k.endswith("mlp.layer2.weight") or ".adaln_modulation_" in k,
        int8_convrot_filter=lambda k: k.endswith(_ANIMA_INT8),
        **_diffusers("backend.nn.anima_diffusers", "anima", "anima/diffusers", dir_fns=("is_anima_diffusers_dir",), single_prefix="anima"),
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
        supports_rgba=True,
        supports_control_blocks=True,
        attention_backends=("sdpa", "flash", "sage", "masked_sdpa"),
        quant_formats=_DIT_QUANTS,
        structured_advice=anima_structured_advice,
        lora_key_map=_lazy("backend.nn.anima_diffusers", "anima_lora_key_map"),
    ),
    DiTCapability(
        name="moss",
        dit_cls_name="MOSSImageTransformer",
        model_type_name="MOSSImage",
        engine_label="MOSS-Image",
        sensitive_prefixes=("video_embedder.", "text_embedder.", "time_embedding.", "shared_block_modulation.", "final_norm_video.", "final_linear_video.", "video_head_modulation."),
        sensitive_module_types=("RMSNorm", "SimpleModulation", "DoubleSharedModulation"),
        matches_state_dict=_is_moss_state_dict,
        block_linear_filter=lambda k: k.startswith("layers.") and ".proj." in k and k.endswith(".weight"),
        fp8_rowwise=True,
        int8_convrot_filter=lambda k: k.endswith(_MOSS_INT8),
        **_diffusers("backend.nn.moss_diffusers", "moss", "moss-image/diffusers", dir_fns=("is_moss_diffusers_dir", "is_sharded_moss_transformer_dir")),
        **_compile("layers", "MOSS-Image per-block", "is_moss_engine"),
        spectrum_required_attrs=("video_head_input", "final_norm_video", "final_linear_video", "video_head_modulation", "time_embedding", "compute_video_head"),
        spectrum_capture_attr="video_head_input",
        spectrum_fast_forward=fast_forward_moss,
        workflow_advice=moss_workflow_advice,
        capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
        preset_arch="moss",
        max_references=4,
        attention_backends=_STD_ATTN,
        quant_formats=_DIT_QUANTS,
        structured_advice=moss_structured_advice,
        lora_key_map=_lazy("backend.nn.moss_diffusers", "moss_lora_key_map"),
    ),
    DiTCapability(
        name="krea2",
        dit_cls_name="Krea2Transformer2DModel",
        model_type_name="SingleStreamDiT",
        engine_label="Krea 2",
        sensitive_prefixes=("first.", "tmlp.", "tproj.", "txtfusion.projector.", "txtmlp.", "last."),
        sensitive_module_types=("RMSNorm", "SimpleModulation", "DoubleSharedModulation"),
        matches_state_dict=_is_krea2_state_dict,
        block_linear_filter=_wfilter(("blocks.", "txtfusion.layerwise_blocks.", "txtfusion.refiner_blocks.")),
        fp8_rowwise=True,
        int8_convrot_filter=_wfilter("blocks.", _KREA2_INT8),
        **_diffusers("backend.nn.krea_diffusers", "krea2", "krea-2/diffusers", dir_fns=("is_krea2_diffusers_dir", "is_sharded_krea2_transformer_dir"), single_prefix="krea2"),
        **_compile("blocks", "Krea-2 per-block", "is_krea2_engine"),
        spectrum_required_attrs=("last_input", "last", "tmlp", "compute_last"),
        spectrum_capture_attr="last_input",
        spectrum_fast_forward=fast_forward_krea2,
        workflow_advice=krea2_workflow_advice,
        capabilities=frozenset({"multi_reference", "distilled_cfg1", "per_block_compile", "spectrum"}),
        preset_arch="krea",
        max_references=4,
        attention_backends=_STD_ATTN,
        quant_formats=_DIT_QUANTS,
        structured_advice=krea2_structured_advice,
        lora_key_map=_lazy("backend.nn.krea_diffusers", "krea2_lora_key_map"),
    ),
    DiTCapability(
        name="flux3",
        dit_cls_name="Flux3Transformer2DModel",
        model_type_name="Flux3",
        engine_label="FLUX.3",
        sensitive_prefixes=("emb_in.", "txt_in.", "time_in.", "ref_time_in.", "early_stream_modulations.", "single_stream_modulations.", "final_layer."),
        sensitive_module_types=("RMSNorm",),
        matches_state_dict=_is_flux3_state_dict,
        block_linear_filter=_wfilter(_FLUX3_PREFIXES),
        fp8_rowwise=True,
        int8_convrot_filter=_wfilter(_FLUX3_PREFIXES, _FLUX3_INT8),
        **_diffusers("backend.nn.flux3_diffusers", "flux3", "flux-3/diffusers", single_prefix="flux3"),
        **_compile("single_blocks", "FLUX.3 per-block", "is_flux3_engine"),
        spectrum_required_attrs=("final_input", "final_layer", "compute_final"),
        spectrum_capture_attr="final_input",
        spectrum_fast_forward=fast_forward_flux3,
        workflow_advice=flux3_workflow_advice,
        capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
        preset_arch="flux3",
        max_references=FLUX3_MAX_REFERENCES,
        reference_slot_format="ref_image_{i}",
        attention_backends=_STD_ATTN,
        quant_formats=_DIT_QUANTS,
        structured_advice=flux3_structured_advice,
        lora_key_map=_lazy("backend.nn.flux3_diffusers", "flux3_lora_key_map"),
    ),
    DiTCapability(
        name="qwen21",
        dit_cls_name="QwenImage21Transformer2DModel",
        model_type_name="QwenImage21Transformer2DModel",
        engine_label="Qwen-Image-2.1",
        sensitive_prefixes=("img_in.", "txt_in.", "time_text_embed.", "modulation.", "norm_out.", "proj_out."),
        sensitive_module_types=("RMSNorm", "ZeroCenteredRMSNorm"),
        matches_state_dict=_is_qwen21_state_dict,
        block_linear_filter=_wfilter("transformer_blocks."),
        fp8_rowwise=True,
        int8_convrot_filter=_wfilter("transformer_blocks.", _QWEN21_INT8),
        **_diffusers("backend.nn.qwen21_diffusers", "qwen21", "qwen-image-2.1/diffusers"),
        **_compile("transformer_blocks", "Qwen-2.1 per-block", "is_qwen21_engine", reason_label="Qwen-Image-2.1"),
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
        attention_backends=_STD_ATTN,
        quant_formats=_DIT_QUANTS,
        structured_advice=qwen21_structured_advice,
        lora_key_map=_lazy("backend.nn.qwen21_diffusers", "qwen21_lora_key_map"),
        variant_resolver=_qwen21_variant_from_model,
        variant_overrides=_QWEN21_VARIANT_OVERRIDES,
    ),
    DiTCapability(
        name="qwen_image_diffusers",
        dit_cls_name="QwenImageTransformer2DModel (Diffusers layout)",
        model_type_name="QwenImageTransformer2DModel (Diffusers layout)",
        engine_label="Qwen-Image",
        **_diffusers("backend.nn.qwen_image_diffusers", "qwen_image", "qwen-image/diffusers"),
        spectrum_required_attrs=("qwen_final_input", "norm_out", "proj_out", "time_text_embed", "compute_qwen_final"),
        spectrum_capture_attr="qwen_final_input",
        spectrum_fast_forward=fast_forward_qwen,
        capabilities=frozenset({"multi_reference", "distilled_cfg1", "spectrum"}),
        preset_arch="qwen",
        max_references=4,
        reference_slot_format="Picture {i}",
        attention_backends=_STD_ATTN,
        quant_formats=("bf16", "fp8", "gguf", "svdq"),
        lora_key_map=_lazy("backend.nn.anima_diffusers", "dit_lora_key_map"),
        variant_resolver=_qwen_variant_from_model,
        variant_overrides=_QWEN_VARIANT_OVERRIDES,
    ),
    DiTCapability(
        name="flux2",
        dit_cls_name="Flux2Transformer2DModel (Diffusers layout)",
        model_type_name="Flux2Transformer2DModel (Diffusers layout)",
        engine_label="FLUX.2",
        **_diffusers("backend.nn.flux2_diffusers", "flux2", "flux-2/diffusers", single_prefix="flux2"),
        **_FLUX_SPECTRUM,
        capabilities=frozenset({"multi_reference", "distilled_cfg1", "spectrum"}),
        preset_arch="klein",
        max_references=4,
    ),
):
    register_dit_capability(_cap)


def _zimage_variant_from_model(sd_model: Any) -> str | None:
    variant = getattr(sd_model, "zimage_variant", None)
    if isinstance(variant, str) and variant.strip():
        name = variant.strip().lower()
        return name if name in _ZIMAGE_VARIANT_OVERRIDES else "unknown"
    if getattr(sd_model, "is_zimage_omni", False):
        return "omni"
    if getattr(sd_model, "is_zimage_turbo", False):
        return "turbo"
    if getattr(sd_model, "is_zimage_engine", False) or type(sd_model).__name__ == "ZImage" or any(hasattr(sd_model, attr) for attr in ("zimage_variant", "is_zimage_omni", "is_zimage_turbo")):
        return "unknown"
    return None


_ZIMAGE_VARIANT_OVERRIDES: Mapping[str, VariantCapabilityOverride] = MappingProxyType(
    {
        "turbo": VariantCapabilityOverride(
            add_capabilities=frozenset({"distilled_cfg1"}),
            remove_capabilities=frozenset({"multi_reference"}),
            max_references=0,
        ),
        "base": VariantCapabilityOverride(
            remove_capabilities=frozenset({"multi_reference", "distilled_cfg1"}),
            max_references=0,
        ),
        "omni": VariantCapabilityOverride(
            add_capabilities=frozenset({"multi_reference"}),
            remove_capabilities=frozenset({"distilled_cfg1"}),
            max_references=4,
        ),
        "edit": VariantCapabilityOverride(
            add_capabilities=frozenset({"multi_reference"}),
            remove_capabilities=frozenset({"distilled_cfg1"}),
            max_references=4,
        ),
        "unknown": VariantCapabilityOverride(
            remove_capabilities=frozenset({"multi_reference", "distilled_cfg1"}),
            max_references=0,
        ),
    }
)


def register_extended_dit_capabilities() -> tuple[DiTCapability, ...]:
    """Idempotently register ``zimage``, ``ernie``, ``fibo``, ``fibo1``, ``sd3``,
    ``flux1_tools``, and ``flux1_diffusers`` in ``dit_registry``."""

    primary = (
        DiTCapability(
            name="zimage",
            dit_cls_name="ZImageTransformer2DModel",
            model_type_name="NextDiT",
            engine_label="Z-Image",
            sensitive_prefixes=("x_embedder.", "t_embedder.", "cap_embedder.", "final_layer.", "clip_text_pooled_proj.", "time_text_embed.", "x_pad_token", "cap_pad_token", "siglip_embedder.", "siglip_pad_token"),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.zimage_diffusers", "is_zimage_state_dict"),
            block_linear_filter=_wfilter(_ZIMAGE_PREFIXES),
            fp8_rowwise=True,
            int8_convrot_filter=_wfilter(_ZIMAGE_PREFIXES, _ZIMAGE_INT8),
            **_diffusers("backend.nn.zimage_diffusers", "zimage", "z-image/diffusers", single_prefix="zimage"),
            **_compile("layers", "Z-Image per-block", "is_zimage_engine", cls_name="ZImage"),
            spectrum_required_attrs=("zimage_final_input", "final_layer", "t_embedder", "compute_zimage_final"),
            spectrum_capture_attr="zimage_final_input",
            spectrum_fast_forward=_lazy("backend.nn.zimage_diffusers", "fast_forward_zimage"),
            workflow_advice=zimage_workflow_advice,
            capabilities=frozenset({"multi_reference", "control_blocks", "distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="zit",
            max_references=4,
            supports_control_blocks=True,
            attention_backends=_STD_ATTN,
            quant_formats=("bf16", "fp8", "scaled_fp8", "int8_convrot", "svdq_w4a4", "gguf"),
            structured_advice=_zimage_structured_advice,
            lora_key_map=_lazy("backend.nn.zimage_diffusers", "zimage_lora_key_map"),
            variant_resolver=_zimage_variant_from_model,
            variant_overrides=_ZIMAGE_VARIANT_OVERRIDES,
        ),
        DiTCapability(
            name="ernie",
            dit_cls_name="ErnieImageTransformer2DModel",
            model_type_name="ErnieImageModel",
            engine_label="ERNIE-Image",
            sensitive_prefixes=("x_embedder.", "text_proj.", "time_proj.", "time_embedding.", "adaLN_modulation.", "final_norm.", "final_linear."),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.ernie_diffusers", "is_ernie_state_dict"),
            block_linear_filter=_wfilter("layers."),
            fp8_rowwise=True,
            int8_convrot_filter=_wfilter("layers.", _ERNIE_INT8),
            **_diffusers("backend.nn.ernie_diffusers", "ernie", "ernie-image/diffusers"),
            **_compile("layers", "ERNIE-Image per-block", "is_ernie_engine", cls_name="ErnieImage"),
            spectrum_required_attrs=("final_norm", "final_linear", "time_proj", "time_embedding", "layers"),
            spectrum_capture_attr="final_norm",
            spectrum_fast_forward=_lazy("backend.nn.ernie_diffusers", "fast_forward_ernie"),
            workflow_advice=ernie_workflow_advice,
            capabilities=frozenset({"distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="ernie",
            attention_backends=_STD_ATTN,
            quant_formats=_DIT_QUANTS,
            structured_advice=_ernie_structured_advice,
            lora_key_map=_lazy("backend.nn.ernie_diffusers", "ernie_lora_key_map"),
        ),
        DiTCapability(
            name="fibo",
            dit_cls_name="BriaFibo2Transformer2DModel",
            model_type_name="Fibo2Transformer",
            engine_label="Bria Fibo 2.0",
            sensitive_prefixes=("x_embedder.", "t_embedder.", "final_layer.", "perceiver.latent_queries", "perceiver.norm_out."),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.fibo", "is_fibo_state_dict"),
            block_linear_filter=_wfilter(_FIBO2_PREFIXES),
            fp8_rowwise=True,
            int8_convrot_filter=_wfilter(_FIBO2_PREFIXES, _FIBO2_INT8),
            **_diffusers("backend.nn.fibo", "fibo", "fibo-2.0/diffusers", single_mod="backend.nn.fibo2", single_prefix="fibo2"),
            **_compile("layers", "Fibo-2.0 per-block", "is_fibo_engine", cls_name="Fibo2", reason_label="Bria Fibo 2.0"),
            spectrum_required_attrs=("fibo_final_input", "final_layer", "t_embedder", "compute_fibo_final"),
            spectrum_capture_attr="fibo_final_input",
            spectrum_fast_forward=_lazy("backend.nn.fibo2", "fast_forward_fibo2"),
            workflow_advice=fibo_workflow_advice,
            capabilities=frozenset({"multi_reference", "structured_layout", "distilled_cfg1", "per_block_compile", "spectrum"}),
            preset_arch="fibo",
            max_references=5,
            reference_slot_format="image_{i}",
            attention_backends=_STD_ATTN,
            quant_formats=_DIT_QUANTS,
            structured_advice=_fibo_structured_advice,
            lora_key_map=_lazy("backend.nn.fibo", "fibo_lora_key_map"),
        ),
        DiTCapability(
            name="fibo1",
            dit_cls_name="BriaFiboTransformer2DModel",
            model_type_name="Fibo1Transformer",
            engine_label="Bria FIBO",
            sensitive_prefixes=("x_embedder.", "time_embed.", "norm_out.", "proj_out.", "context_embedder."),
            sensitive_module_types=("RMSNorm",),
            matches_state_dict=_lazy("backend.nn.fibo1", "is_fibo1_state_dict"),
            block_linear_filter=_wfilter(_FIBO1_PREFIXES, exclude=".norm"),
            fp8_rowwise=True,
            **_diffusers("backend.nn.fibo1", "fibo1", "fibo/diffusers"),
            matches_engine=lambda model: bool(getattr(model, "is_fibo1_engine", False)),
            workflow_advice=fibo1_workflow_advice,
            capabilities=frozenset({"structured_layout", "multi_reference", "distilled_cfg1"}),
            max_references=4,
            attention_backends=_STD_ATTN,
            quant_formats=("bf16", "fp8", "scaled_fp8", "gguf"),
            structured_advice=_fibo1_structured_advice,
            lora_key_map=_lazy("backend.nn.fibo", "fibo_lora_key_map"),
        ),
        DiTCapability(
            name="sd3",
            dit_cls_name="SD3Transformer2DModel",
            model_type_name="MMDiTX",
            engine_label="Stable Diffusion 3",
            sensitive_prefixes=("x_embedder.", "t_embedder.", "y_embedder.", "context_embedder.", "final_layer.", "pos_embed"),
            sensitive_module_types=("RMSNorm", "LayerNorm"),
            matches_state_dict=_lazy("backend.nn.sd3", "is_sd3_state_dict"),
            block_linear_filter=_wfilter("joint_blocks.", exclude=".ln_"),
            fp8_rowwise=True,
            **_diffusers("backend.nn.sd3", "sd3", "stable-diffusion-v3/diffusers", single_prefix="sd3"),
            matches_engine=lambda model: bool(getattr(model, "is_sd3_engine", False)),
            workflow_advice=sd3_workflow_advice,
            capabilities=frozenset({"distilled_cfg1"}),
            preset_arch="sd3",
            attention_backends=_STD_ATTN,
            quant_formats=("bf16", "fp16", "fp8", "scaled_fp8", "gguf"),
            structured_advice=_sd3_structured_advice,
            lora_key_map=_lazy("backend.nn.sd3", "sd3_lora_key_map"),
        ),
    )
    aux = (
        DiTCapability(name="flux1_tools", dit_cls_name="Flux1ToolsAdvice", model_type_name="Flux1ToolsAdvice", engine_label="FLUX.1 Tools", workflow_advice=flux_tools_workflow_advice),
        DiTCapability(
            name="flux1_diffusers",
            dit_cls_name="FluxTransformer2DModel (Diffusers layout)",
            model_type_name="FluxTransformer2DModel (Diffusers layout)",
            engine_label="FLUX.1",
            **_diffusers("backend.nn.flux1_diffusers", "flux1", "flux-1/diffusers"),
            **_FLUX_SPECTRUM,
        ),
    )
    for cap in (*primary, *aux):
        register_dit_capability(cap)
    return primary


register_extended_dit_capabilities()

# endregion
