import importlib
import json
import logging
import os.path
import re
from functools import partial
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine

import torch
import yaml
from transformers.modeling_utils import no_init_weights

import backend.args
from backend import memory_management, utils
from backend.diffusion_engine.anima import Anima
from backend.diffusion_engine.chroma import Chroma
from backend.diffusion_engine.ernie import ErnieImage
from backend.diffusion_engine.fibo import Fibo2
from backend.diffusion_engine.fibo1 import Fibo1
from backend.diffusion_engine.flux import Flux
from backend.diffusion_engine.flux2 import Flux2
from backend.diffusion_engine.flux2_dev import Flux2Dev
from backend.diffusion_engine.flux3 import Flux3
from backend.diffusion_engine.krea import Krea2
from backend.diffusion_engine.lumina import Lumina2
from backend.diffusion_engine.moss_image import MOSSImage
from backend.diffusion_engine.mugen import Mugen
from backend.diffusion_engine.pid import PiD
from backend.diffusion_engine.qwen import QwenImage
from backend.diffusion_engine.qwen21 import QwenImage21
from backend.diffusion_engine.sd15 import StableDiffusion
from backend.diffusion_engine.sd35 import StableDiffusion3
from backend.diffusion_engine.sdxl import StableDiffusionXL, StableDiffusionXLRefiner
from backend.diffusion_engine.wan import Wan
from backend.diffusion_engine.zimage import ZImage
from backend.logging import setup_logger
from backend.operations import using_forge_operations
from backend.state_dict import (
    convert_clip_openclip_to_transformers,
    convert_clip_transformers_to_openclip,
    convert_quantization,
    detect_quantization,
    load_state_dict,
    state_dict_prefix_replace,
    try_filter_state_dict,
)
from backend.utils import (
    beautiful_print_gguf_state_dict_statics,
    load_torch_file,
    read_arbitrary_config,
)
from modules_forge.packages.comfy.utils import convert_diffusers_mmdit
from remi.ui.errors import UnusableModel
from remi.ui.sentence import Sentence

possible_models: tuple["ForgeDiffusionEngine"] = (StableDiffusion, StableDiffusionXLRefiner, StableDiffusionXL, Mugen, Chroma, Flux, Flux2, Flux2Dev, Flux3, Wan, QwenImage, QwenImage21, Krea2, Lumina2, ZImage, Anima, ErnieImage, PiD, MOSSImage, Fibo2, Fibo1, StableDiffusion3)

logger = logging.getLogger("loader")
setup_logger(logger)

HF = os.path.join(os.path.dirname(__file__), "huggingface")

_QWEN_VL_PREFIX_MAP = {
    "model.language_model.": "model.",
    "language_model.": "model.",
    "model.visual.": "visual.",
    "lm_head.": "model.lm_head.",
}

_VAE_CLASSES = frozenset({"PiDAutoVAE", "AutoencoderKL", "AutoencoderKLFlux2", "AutoencoderKLQwenImage21", "AutoencoderKLWan", "AutoencoderKLQwenImage"})

# cls_name -> (log_label, module, attr, gguf_manual_cast, ignore_start, assert_label)
_SIMPLE_TEXT_ENCODER_SPECS: dict[str, tuple[str, str, str, bool, str | None, str]] = {
    "Qwen2_5_VLForConditionalGeneration": ("Qwen2.5", "backend.nn.llm.llama", "Qwen25_7BVLI", True, "lm_head.", "Qwen 2.5"),
    "Gemma2Model": ("Gemma2", "backend.nn.llm.llama", "Gemma2_2B", False, "lm_head.", "Gemma2"),
    "SmolLM3ForCausalLM": ("SmolLM3", "backend.nn.llm.llama", "SmolLM3_3B", False, "lm_head.", "SmolLM3"),
    "Mistral3Model": ("Mistral3", "backend.nn.llm.llama", "Ministral3_3B", False, None, "Mistral3"),
    "Mistral3ForConditionalGeneration": ("Mistral3", "backend.nn.llm.mistral3_small", "Mistral3Small24B", False, None, "Mistral Small 3"),
}

# cls_name -> (module, attr) for standard UNet / DiT instantiation via cls(**unet_config)
_DIT_SPECS: dict[str, tuple[str, str]] = {
    "UNet2DConditionModel": ("backend.nn.unet", "IntegratedUNet2DConditionModel"),
    "FluxTransformer2DModel": ("backend.nn.flux", "IntegratedFluxTransformer2DModel"),
    "Flux2Transformer2DModel": ("backend.nn.flux", "IntegratedFluxTransformer2DModel"),
    "Flux3Transformer2DModel": ("backend.nn.flux3", "Flux3"),
    "ChromaTransformer2DModel": ("backend.nn.chroma", "IntegratedChromaTransformer2DModel"),
    "WanTransformer3DModel": ("backend.nn.wan", "WanModel"),
    "QwenImageTransformer2DModel": ("backend.nn.qwen", "QwenImageTransformer2DModel"),
    "QwenImage21Transformer2DModel": ("backend.nn.qwen21", "QwenImage21Transformer2DModel"),
    "Lumina2Transformer2DModel": ("backend.nn.lumina", "NextDiT"),
    "ZImageTransformer2DModel": ("backend.nn.lumina", "NextDiT"),
    "CosmosTransformer3DModel": ("backend.nn.anima", "Anima"),
    "ErnieImageTransformer2DModel": ("backend.nn.ernie", "ErnieImageModel"),
    "PiDTransformer2DModel": ("backend.nn.pixeldit.pid", "PidNet"),
    "Krea2Transformer2DModel": ("backend.nn.krea", "SingleStreamDiT"),
    "MOSSImageTransformer": ("backend.nn.moss_image", "MOSSImage"),
    "BriaFibo2Transformer2DModel": ("backend.nn.fibo2", "Fibo2Transformer"),
    "BriaFiboTransformer2DModel": ("backend.nn.fibo1", "Fibo1Transformer"),
    "SD3Transformer2DModel": ("backend.nn.mmditx", "MMDiTX"),
}


def _import_attr(module_path: str, attr: str):
    return getattr(importlib.import_module(module_path), attr)


def _instantiate_with_ops(
    factory: Callable[[], torch.nn.Module],
    *,
    device,
    dtype,
    manual_cast_enabled: bool = False,
    sd_dtype=None,
    extra_dtype=None,
    compute_dtype=None,
    track_fp8_telemetry: bool = False,
) -> torch.nn.Module:
    with no_init_weights():
        with using_forge_operations(
            device=device,
            dtype=dtype,
            manual_cast_enabled=manual_cast_enabled,
            sd_dtype=sd_dtype,
            extra_dtype=extra_dtype,
            compute_dtype=compute_dtype,
            track_fp8_telemetry=track_fp8_telemetry,
        ):
            return factory()


_FP8_COMFY_QUANT_FORMATS = frozenset({"float8_e4m3fn", "float8_e5m2", "float8_e4m3fn_rowwise", "float8_e5m2_rowwise"})


def _record_prequantized_fp8_telemetry(state_dict: dict[str, torch.Tensor], load_device: torch.device) -> None:
    """Record FP8 execution mode for pre-quantized mixed-precision DiT checkpoints."""
    import json

    from backend.operations import _get_disabled_quants
    from backend.quant_ops import QUANT_ALGOS, dequant_fp8_mode, fp8_dtype_label, set_fp8_execution_mode

    fp8_formats: set[str] = set()
    has_native_fp8_layer = False
    disabled = _get_disabled_quants(load_device)
    is_mps = memory_management.is_device_mps(load_device)

    for key, val in state_dict.items():
        if not key.endswith(".comfy_quant"):
            continue
        conf = json.loads(val.numpy().tobytes())
        fmt = conf.get("format")
        if fmt not in _FP8_COMFY_QUANT_FORMATS:
            continue
        fp8_formats.add(fmt)
        storage_t = QUANT_ALGOS[fmt]["storage_t"]
        dequant_on_cpu = is_mps and not memory_management.supports_cast(load_device, storage_t)
        if fmt not in disabled and not conf.get("full_precision_matrix_mult", False) and not dequant_on_cpu:
            has_native_fp8_layer = True

    if not fp8_formats:
        return

    if has_native_fp8_layer:
        set_fp8_execution_mode("native_fp8")
        return

    effective_compute = torch.bfloat16 if memory_management.should_use_bf16(load_device) else torch.float32
    if all(fmt in disabled for fmt in fp8_formats):
        reason = "supports_fp8_compute is false"
    elif is_mps:
        reason = f"FP8 storage is not supported on {load_device}"
    else:
        reason = "full_precision_matrix_mult is enabled in checkpoint"
    logger.warning(
        f"Pre-quantized FP8 checkpoint ({', '.join(sorted(fp8_formats))}) running in VRAM-only dequantize-to-{fp8_dtype_label(effective_compute)} mode ({reason}); "
        "compute will not speed up. Consider int8 (ConvRot) on SM 8.0+ GPUs."
    )
    set_fp8_execution_mode(dequant_fp8_mode(effective_compute))


def _detect_component_dtype(key: str, storage_dtype: torch.dtype, state_dict, state_dict_dtype, quant_config: dict | None = None):
    if quant_config is not None:
        logger.info(f"Using {quant_config.pop('layout')} for {key}")
        return storage_dtype if state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else state_dict_dtype
    if state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2, "gguf"):
        _log = f"{state_dict_dtype}" + (" (pre-quant)" if state_dict_dtype == "gguf" else "")
        logger.info(f"Using Detected {key} Data Type: {_log}")
        if state_dict_dtype == "gguf":
            beautiful_print_gguf_state_dict_statics(state_dict)
        return state_dict_dtype
    logger.info(f"Using Default {key} Data Type: {storage_dtype}")
    return storage_dtype


def _load_vae_component(cls_name: str, config_path: str, state_dict: dict) -> torch.nn.Module:
    assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"

    if cls_name == "PiDAutoVAE":
        _dim: int = state_dict.pop("_dim")
        if _dim == 4:
            cls_name, config_path = "AutoencoderKL", os.path.join(HF, "stabilityai", "stable-diffusion-xl-base-1.0", "vae_1_0")
        elif _dim == 128:
            cls_name, config_path = "AutoencoderKLFlux2", os.path.join(HF, "black-forest-labs", "FLUX.2-klein-9B", "vae")
        elif _dim == 16:
            if "decoder.middle.0.residual.0.gamma" in state_dict:
                cls_name, config_path = "AutoencoderKLQwenImage", os.path.join(HF, "Qwen", "Qwen-Image", "vae")
            else:
                cls_name, config_path = "AutoencoderKL", os.path.join(HF, "black-forest-labs", "FLUX.1-dev", "vae")
        else:
            raise NotImplementedError

    wan_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    ignore_start: str | None = "loss."

    if cls_name == "AutoencoderKL":
        from backend.nn.vae import IntegratedAutoencoderKL as vae_cls

        config = vae_cls.load_config(config_path)
        dtype = memory_management.vae_dtype()
    elif cls_name == "AutoencoderKLFlux2":
        from backend.nn.vae import AutoencoderKLFlux2 as vae_cls

        config = vae_cls.load_config(config_path)
        if int(state_dict["decoder.conv_in.weight"].shape[0]) == 384:  # Small Decoder
            config["dch"] = 96
        dtype = memory_management.vae_dtype()
    elif cls_name == "AutoencoderKLQwenImage21":
        from backend.nn.qwen21_vae import Wan22VAE as vae_cls

        config = vae_cls.load_config(config_path)
        config.update({"dim": int(state_dict["encoder.conv1.weight"].shape[0]), "dec_dim": int(state_dict["decoder.head.0.gamma"].shape[0]), "z_dim": 64, "dim_mult": [1, 2, 4, 8, 8], "num_res_blocks": 2, "attn_scales": [], "temporal_downsample": [False, True, True, True], "dropout": 0.0, "image_channels": int(state_dict["decoder.head.2.weight"].shape[0]), "patch_size": 1, "temporal_kernel": 1})
        dtype = memory_management.vae_dtype(allowed_dtypes=wan_dtypes)
    elif cls_name == "AutoencoderKLWan" and (raw_cfg := read_arbitrary_config(config_path)).get("z_dim") == 48:  # Remi: Bria FIBO, the Wan 2.2 VAE
        from backend.nn.qwen21_diffusers import maybe_convert_qwen21_vae
        from backend.nn.qwen21_vae import Wan22VAE as vae_cls

        state_dict = maybe_convert_qwen21_vae(state_dict)
        patch = int(raw_cfg.get("patch_size", 2))
        config = {"dim": int(raw_cfg["base_dim"]), "dec_dim": int(raw_cfg["decoder_base_dim"]), "z_dim": 48, "dim_mult": list(raw_cfg["dim_mult"]), "num_res_blocks": int(raw_cfg["num_res_blocks"]), "attn_scales": list(raw_cfg["attn_scales"]), "temporal_downsample": list(raw_cfg["temperal_downsample"]), "dropout": 0.0, "image_channels": int(raw_cfg["in_channels"]) // (patch * patch), "patch_size": patch, "temporal_kernel": 3}
        dtype = memory_management.vae_dtype(allowed_dtypes=wan_dtypes)
    else:  # AutoencoderKLWan (16ch) / AutoencoderKLQwenImage
        ignore_start = None
        if "post_quant_conv.weight" in state_dict:  # 2D
            from backend.nn.wan_vae_2d import Qwen2DVAE as vae_cls

            config = {}
            dtype = memory_management.vae_dtype()
        else:
            from backend.nn.wan_vae import WanVAE as vae_cls

            config = vae_cls.load_config(config_path)
            config["image_channels"] = int(state_dict["encoder.conv1.weight"].shape[1])
            config["conv_out_channels"] = int(state_dict["decoder.head.2.weight"].shape[0])
            dtype = memory_management.vae_dtype(allowed_dtypes=wan_dtypes)

    model = _instantiate_with_ops(lambda: from_own_config(vae_cls, config), device=memory_management.cpu, dtype=dtype, extra_dtype="vae")
    load_state_dict(model, state_dict, ignore_start=ignore_start)
    return model


def _instantiate_text_encoder(factory: Callable[[dict], torch.nn.Module], config: dict, state_dict: dict, state_dict_dtype, log_label: str, *, gguf_manual_cast: bool = False):
    quant_config = detect_quantization(state_dict)
    te_dtype = memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype)
    storage_dtype = _detect_component_dtype(log_label, te_dtype, state_dict, state_dict_dtype, quant_config)
    if storage_dtype == "gguf":
        model = _instantiate_with_ops(lambda: factory(config), device=memory_management.cpu, dtype=te_dtype, manual_cast_enabled=gguf_manual_cast, extra_dtype=storage_dtype)
    else:
        model = _instantiate_with_ops(lambda: factory(config), device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config)
    return model, storage_dtype, quant_config


def _load_anima_qwen35(state_dict: dict, cls_name: str) -> torch.nn.Module:
    from backend.nn.anima_qwen35 import AnimaQwen35, normalize_qwen35_4b_state_dict

    normalized, has_release_head = normalize_qwen35_4b_state_dict(state_dict)
    quant_config = detect_quantization(normalized)
    norm_dtype = utils.weight_dtype(normalized)
    compute_dtype = memory_management.text_encoder_dtype()
    factory = lambda: AnimaQwen35(include_head=has_release_head)

    if norm_dtype == "gguf" or quant_config is not None:
        storage_dtype = _detect_component_dtype("AnimaQwen35", compute_dtype, normalized, norm_dtype, quant_config)
        is_gguf = norm_dtype == "gguf"
        model = _instantiate_with_ops(
            factory,
            device=memory_management.cpu,
            dtype=compute_dtype if is_gguf else storage_dtype,
            manual_cast_enabled=True,
            sd_dtype=None if is_gguf else norm_dtype,
            extra_dtype=storage_dtype if is_gguf else quant_config,
        )
        model.requires_grad_(False)
        expected = set(model.state_dict())
        if is_gguf:
            expected |= {f"{name}.weight" for name, module in model.named_modules() if getattr(module, "weight", True) is None}
        if missing := sorted(expected - normalized.keys()):
            template = (
                "Incomplete Qwen3.5 4B GGUF for Anima-3.8B: missing {{count}} keys ({{keys}})"
                if is_gguf
                else "Incomplete quantized Qwen3.5 4B for Anima-3.8B: missing {{count}} keys ({{keys}})"
            )
            raise UnsupportedModelError(Sentence(template, count=len(missing), keys=", ".join(missing[:5])))
        load_state_dict(model, normalized, log_name=cls_name)
        if is_gguf:
            memory_management.bake_gguf_model(model)
        model.compute_dtype = compute_dtype
        return model

    dtypes = {t.dtype for t in normalized.values() if isinstance(t, torch.Tensor)}
    # The community release mixes FP8 linears with BF16 norms/embeddings: keep each
    # tensor's own dtype via assign=True. Uniform HF safetensors respect text_encoder_dtype().
    preserve_mixed = has_release_head or len(dtypes) > 1 or norm_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    if preserve_mixed:
        model = _instantiate_with_ops(factory, device=torch.device("meta"), dtype=compute_dtype, manual_cast_enabled=True)
    else:
        storage_dtype = _detect_component_dtype("AnimaQwen35", compute_dtype, normalized, norm_dtype)
        model = _instantiate_with_ops(factory, device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=norm_dtype)
    model.requires_grad_(False)
    expected = set(model.state_dict())
    missing, unexpected = sorted(expected - normalized.keys()), sorted(normalized.keys() - expected)
    if missing or unexpected:
        raise UnsupportedModelError(
            Sentence(
                "Not Anima-3.8B's Qwen3.5 4B: missing {{missing}}, unexpected {{unexpected}}",
                missing=", ".join(missing[:5]) or "—",
                unexpected=", ".join(unexpected[:5]) or "—",
            )
        )
    if preserve_mixed:
        model.load_state_dict(normalized, strict=True, assign=True)
        embed_dtype = model.embed_tokens.weight.dtype
        model.compute_dtype = embed_dtype if embed_dtype in (torch.bfloat16, torch.float16, torch.float32) else compute_dtype
        logger.info(f"Anima-3.8B Qwen3.5 4B: {', '.join(sorted({str(t.dtype).removeprefix('torch.') for t in normalized.values()}))} weights")
    else:
        load_state_dict(model, normalized, log_name=cls_name)
        model.compute_dtype = compute_dtype
        logger.info(f"Anima-3.8B Qwen3.5 4B (HF): storage={storage_dtype}, compute={compute_dtype}")
    return model


def _load_dit_component(guess, cls_name: str, state_dict: dict, state_dict_dtype) -> torch.nn.Module:
    assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have model state dict!"
    pre_func: Callable[[torch.nn.Module], torch.nn.Module] = lambda mdl: mdl
    unet_config = guess.unet_config.copy()

    if cls_name in ("FluxTransformer2DModel", "Flux2Transformer2DModel") and guess.nunchaku:
        from backend.nn.svdq import SVDQFluxTransformer2DModel

        model_loader = SVDQFluxTransformer2DModel
    elif cls_name == "QwenImageTransformer2DModel" and guess.nunchaku:
        unet_config.pop("filename", None)
        from backend.nn.svdq import NunchakuQwenImageTransformer2DModel

        model_loader = lambda c: NunchakuQwenImageTransformer2DModel(**c)
    else:
        if cls_name in ("Lumina2Transformer2DModel", "ZImageTransformer2DModel") and guess.nunchaku:
            unet_config.pop("filename", None)
            precision = unet_config.pop("precision")
            rank = unet_config.pop("rank")
            from backend.nn.svdq import patch_nunchaku_zimage

            pre_func = partial(patch_nunchaku_zimage, precision=precision, rank=rank)
        dit_cls = _import_attr(*_DIT_SPECS[cls_name])
        model_loader = lambda c: dit_cls(**c)

    load_device = memory_management.get_torch_device()
    offload_device = memory_management.unet_offload_device()
    state_dict_parameters = utils.calculate_parameters(state_dict)
    quant_config = "nunchaku" if guess.nunchaku else detect_quantization(state_dict, is_unet=True)
    override_dtype = backend.args.dynamic_args.forge_unet_storage_dtype

    from backend.nn.anima_quant import keep_sensitive_weights_precise, quantize_on_load, should_keep_sensitive_weights_precise, should_quantize_on_load
    from backend.quant_ops import reset_fp8_telemetry

    reset_fp8_telemetry(execution_mode=None)
    did_quantize_on_load = False
    anima_quant = backend.args.dynamic_args.anima_quant
    if should_quantize_on_load(anima_quant, cls_name, quant_config, guess.nunchaku, state_dict_dtype):
        quantize_on_load(state_dict, anima_quant, load_device)
        quant_config = detect_quantization(state_dict, is_unet=True)
        state_dict_parameters = utils.calculate_parameters(state_dict)  # counted as for a pre-quantized checkpoint
        did_quantize_on_load = True

    if guess.nunchaku:
        storage_dtype = torch.bfloat16
        logger.info(f"Using Nunchaku Model Data Type: {storage_dtype}")
    elif quant_config is not None:
        storage_dtype = torch.bfloat16
        logger.info(f"Using {quant_config.pop('layout')} for Model")
        if not did_quantize_on_load:
            _record_prequantized_fp8_telemetry(state_dict, load_device)
    elif state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2, "gguf"):
        storage_dtype = _detect_component_dtype("Model", state_dict_dtype, state_dict, state_dict_dtype)
    else:
        storage_dtype = override_dtype if override_dtype is not None else memory_management.unet_dtype(device=load_device, model_params=state_dict_parameters, supported_dtypes=guess.supported_inference_dtypes, weight_dtype=state_dict_dtype)
        kind = "Default" if storage_dtype == state_dict_dtype else "Override"
        logger.info(f"Using {kind} Model Data Type: {storage_dtype}")

    computation_dtype = storage_dtype if guess.nunchaku else memory_management.inference_cast(weight_dtype=storage_dtype, inference_device=load_device, supported_dtypes=guess.supported_inference_dtypes)

    if storage_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and not memory_management.supports_cast(load_device, storage_dtype):
        logger.warning(f"{storage_dtype} storage is not supported on {load_device}; falling back to {computation_dtype}")
        storage_dtype = computation_dtype

    backend.args.dynamic_args.ops = None
    is_gguf = storage_dtype == "gguf"
    initial_device = memory_management.unet_initial_load_device(parameters=state_dict_parameters, dtype=computation_dtype if is_gguf else storage_dtype)
    model = _instantiate_with_ops(
        lambda: model_loader(unet_config),
        device=initial_device,
        dtype=computation_dtype if is_gguf else storage_dtype,
        manual_cast_enabled=False if is_gguf else (storage_dtype != computation_dtype),
        sd_dtype=None if is_gguf else state_dict_dtype,
        extra_dtype=storage_dtype if is_gguf else quant_config,
        compute_dtype=computation_dtype,
        track_fp8_telemetry=True,
    )

    model = pre_func(model)
    if should_keep_sensitive_weights_precise(cls_name, storage_dtype, state_dict_dtype):
        # On-the-fly FP8 storage: keep the registered DiT's embedders,
        # modulation, final layer and norms at full precision.
        from backend.nn.dit_registry import capability_for_dit_cls

        kept = keep_sensitive_weights_precise(model, computation_dtype)
        cap = capability_for_dit_cls(cls_name)
        label = cap.engine_label if cap is not None else "DiT"
        logger.info(f"{label}: kept {kept} precision-sensitive parameters in {computation_dtype}")
    if getattr(model, "anima_v2_connector", None) is not None:
        # Remi: a connector loaded with missing (zero-filled) weights would silently
        # do nothing; a quantized 3.8B that dropped it is refused instead
        from backend.nn.anima_connector import connector_state_keys

        expected = connector_state_keys(unet_config["semantic_connector"])
        if missing := sorted(expected - state_dict.keys()):
            raise UnsupportedModelError(
                Sentence(
                    "Anima-3.8B checkpoint without its semantic connector weights: missing {{count}} ({{keys}}...)",
                    count=len(missing),
                    keys=", ".join(missing[:3]),
                )
            )
    load_state_dict(model, state_dict)

    model.config = unet_config
    model.storage_dtype = storage_dtype
    model.computation_dtype = computation_dtype
    model.load_device = load_device
    model.initial_device = initial_device
    model.offload_device = offload_device
    return model


def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
    config_path = os.path.join(repo_path, component_name)

    if component_name in ("feature_extractor", "safety_checker"):
        return None

    if lib_name in ("transformers", "diffusers"):
        if component_name == "scheduler":
            return _import_attr(lib_name, cls_name).from_pretrained(config_path)
        if component_name.startswith("tokenizer"):
            from backend.huggingface import ensure_tokenizer

            comp = _import_attr(lib_name, cls_name).from_pretrained(ensure_tokenizer(config_path))
            comp._eventual_warn_about_too_long_sequence = lambda *args, **kwargs: None
            return comp

        if cls_name in _VAE_CLASSES:
            return _load_vae_component(cls_name, config_path, state_dict)

        state_dict_dtype = utils.weight_dtype(state_dict) if isinstance(state_dict, dict) else None

        # region Text Encoder

        if component_name.startswith("text_encoder") and cls_name in ("CLIPTextModel", "CLIPTextModelWithProjection"):
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have CLIP state dict!"
            from transformers import CLIPTextConfig, CLIPTextModel

            from backend.nn.clip import IntegratedCLIP

            config = CLIPTextConfig.from_pretrained(config_path)
            model = _instantiate_with_ops(lambda: IntegratedCLIP(CLIPTextModel, config, add_text_projection=True), device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), manual_cast_enabled=True, sd_dtype=state_dict_dtype)
            load_state_dict(model, state_dict, ignore_errors=["transformer.text_projection.weight", "transformer.text_model.embeddings.position_ids", "logit_scale"], log_name=cls_name)
            return model

        if spec := _SIMPLE_TEXT_ENCODER_SPECS.get(cls_name):
            log_label, mod_path, attr, gguf_mc, ignore_start, assert_label = spec
            assert isinstance(state_dict, dict) and len(state_dict) > 16, f"You do not have {assert_label} state dict!"
            model, _, _ = _instantiate_text_encoder(_import_attr(mod_path, attr), read_arbitrary_config(config_path), state_dict, state_dict_dtype, log_label, gguf_manual_cast=gguf_mc)
            load_state_dict(model, state_dict, log_name=cls_name, ignore_start=ignore_start)
            return model

        if cls_name == "AnimaQwen35":  # Remi: Anima-3.8B's second text encoder (no config folder)
            return _load_anima_qwen35(state_dict, cls_name)

        if cls_name in ("Qwen3Model", "Qwen3ForCausalLM", "Qwen3VLModel", "Qwen3VLForConditionalGeneration"):
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen3 state dict!"
            config = read_arbitrary_config(config_path)
            if cls_name == "Qwen3VLModel":
                QTE = partial(_import_attr("backend.nn.llm.llama", "Qwen3VL"), model_type="qwen3vl_4b")
            elif cls_name == "Qwen3VLForConditionalGeneration":
                QTE = partial(_import_attr("backend.nn.llm.llama", "Qwen3VL"), model_type="qwen3vl_8b")
            else:
                qwen_attr = {4096: "Qwen3_8B", 2560: "Qwen3_4B"}.get(config["hidden_size"], "Qwen3_06B")
                QTE = _import_attr("backend.nn.llm.llama", qwen_attr)
            model, storage_dtype, quant_config = _instantiate_text_encoder(QTE, config, state_dict, state_dict_dtype, "Qwen3", gguf_manual_cast=False)
            if cls_name.startswith("Qwen3VL"):
                if storage_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and quant_config is None:
                    precise_dtype = memory_management.text_encoder_dtype()
                    for module in model.modules():
                        keep_module = isinstance(module, (torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.Conv3d)) or type(module).__name__ == "RMSNorm"
                        for param_name, param in list(module.named_parameters(recurse=False)):
                            if param.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and (keep_module or param_name == "bias"):
                                setattr(module, param_name, torch.nn.Parameter(param.detach().to(precise_dtype), requires_grad=False))
                state_dict = state_dict_prefix_replace(state_dict, _QWEN_VL_PREFIX_MAP)
            load_state_dict(model, state_dict, log_name=cls_name, ignore_start="lm_head.")
            return model

        if cls_name == "Qwen3_5Model":
            from backend.nn.moss_encoder_adapter import (
                MOSS_TEXT_DIM,
                QWEN35_STUDENT_SPECS,
                Qwen35Student,
                detect_qwen35_hidden_size,
                extract_adapter_from_state_dict,
                validate_qwen35_adapter_pair,
            )

            adapter_raw = extract_adapter_from_state_dict(state_dict) if isinstance(state_dict, dict) else None
            if adapter_raw is not None:
                state_dict_dtype = utils.weight_dtype(state_dict)
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen3.5 state dict!"
            config = read_arbitrary_config(config_path)
            hidden_size = detect_qwen35_hidden_size(state_dict) or MOSS_TEXT_DIM
            if hidden_size in QWEN35_STUDENT_SPECS:
                spec = QWEN35_STUDENT_SPECS[hidden_size]
                projection = validate_qwen35_adapter_pair(hidden_size, adapter_raw, num_layers=spec.num_hidden_layers)
                model, storage_dtype, quant_config = _instantiate_text_encoder(
                    partial(Qwen35Student, hidden_size=hidden_size),
                    config,
                    state_dict,
                    state_dict_dtype,
                    f"Qwen3.5-{spec.name}",
                    gguf_manual_cast=True,
                )
                if quant_config is None and storage_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    te_dtype = memory_management.text_encoder_dtype()
                    for mod_name, mod in model.named_modules():
                        if isinstance(mod, (torch.nn.Embedding, torch.nn.Conv1d)) or "norm" in mod_name.lower():
                            mod.to(dtype=te_dtype)
                    for param_name, param in model.named_parameters():
                        if param_name.endswith(("A_log", "dt_bias")):
                            param.data = param.data.to(dtype=te_dtype)
                state_dict = state_dict_prefix_replace(state_dict, _QWEN_VL_PREFIX_MAP)
                load_state_dict(model, state_dict, log_name=cls_name, ignore_start=["mtp", "model.lm_head", "visual"])
                if storage_dtype == "gguf":
                    memory_management.bake_gguf_model(model)
                model.has_vision = False
                model.moss_encoder_adapter = projection
                logger.info(
                    "MOSS-Image smaller text encoder active: Qwen3.5-%s (%sd -> 4096d, taps=%s, sink=%s)",
                    spec.name,
                    hidden_size,
                    list(projection.taps),
                    projection.has_sink,
                )
                return model

            validate_qwen35_adapter_pair(hidden_size, adapter_raw, num_layers=32)
            model, storage_dtype, _ = _instantiate_text_encoder(_import_attr("backend.nn.llm.llama", "Qwen35_9B"), config, state_dict, state_dict_dtype, "Qwen3.5", gguf_manual_cast=True)
            state_dict = state_dict_prefix_replace(state_dict, _QWEN_VL_PREFIX_MAP)
            has_vision = any(k.startswith("visual.") for k in state_dict)
            load_state_dict(model, state_dict, log_name=cls_name, ignore_start=["mtp", "model.lm_head"])
            if storage_dtype == "gguf":
                memory_management.bake_gguf_model(model)
            model.has_vision = has_vision
            return model

        if cls_name in ("T5EncoderModel", "UMT5EncoderModel"):
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have T5 state dict!"
            if filename := state_dict.get("transformer.filename", None):
                if memory_management.is_device_cpu(memory_management.text_encoder_device()):
                    raise SystemError("Nunchaku T5XXL does not support CPU!")
                from backend.nn.svdq import SVDQ_AVAILABLE, SVDQT5

                if not SVDQ_AVAILABLE:
                    raise UnsupportedModelError(Sentence("{{name}}: the Nunchaku (AWQ INT4) T5 needs the nunchaku package; {{hint}}", name=os.path.basename(filename), hint=nunchaku_install_hint()))
                logger.info("Using Nunchaku T5XXL")
                return SVDQT5(filename)
            from backend.nn.t5 import IntegratedT5

            model, _, _ = _instantiate_text_encoder(IntegratedT5, read_arbitrary_config(config_path), state_dict, state_dict_dtype, "T5XXL", gguf_manual_cast=False)
            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=["transformer.encoder.embed_tokens.weight", "logit_scale"])
            return model

        # region UNet / DiT

        if cls_name in _DIT_SPECS:
            return _load_dit_component(guess, cls_name, state_dict, state_dict_dtype)

    logger.warning(f'Skipping "{component_name}" ({lib_name}.{cls_name})')
    return None


def _copy_prefixed(sd: dict[str, torch.Tensor], insert_prefix: str, asd: dict[str, torch.Tensor], *, exclude: tuple[str, ...] = (), only_prefix: str | None = None) -> None:
    for k, v in asd.items():
        if k in exclude or (only_prefix is not None and not k.startswith(only_prefix)):
            continue
        sd[insert_prefix + k] = v


def _replace_prefixed(sd: dict[str, torch.Tensor], delete_prefix: str, insert_prefix: str, asd: dict[str, torch.Tensor], *, key_fn: Callable[[str], str | None] | None = None, value_override=None) -> None:
    """Drop existing keys under ``delete_prefix`` in ``sd`` and insert remapped entries from ``asd``."""

    for k in [k for k in sd if k.startswith(delete_prefix)]:
        del sd[k]
    for k, v in asd.items():
        mapped = k if key_fn is None else key_fn(k)
        if mapped is not None:
            sd[insert_prefix + mapped] = v if value_override is None else value_override


def _merge_clip_override(sd: dict[str, torch.Tensor], asd: dict[str, torch.Tensor], model_type: str, clip_keys: dict[str, str], target_prefixes: dict[str, str | None], *, expected_dim: int, is_clip_g: bool) -> None:
    for clip_key, old_prefix in clip_keys.items():
        if clip_key not in asd or asd[clip_key].shape[0] != expected_dim:
            continue
        new_prefix = target_prefixes[model_type]
        if new_prefix is None:
            continue
        if is_clip_g and model_type == "sd3":  # Remi: SD3 keeps CLIP-G in the transformers layout
            if "resblocks" in clip_key:
                raise ValueError("Stable Diffusion 3 needs CLIP-G in the transformers layout (text_model.*), not OpenCLIP's resblocks")
            for k, v in asd.items():
                if k.startswith(old_prefix):
                    sd[new_prefix + k[len(old_prefix) :]] = v
        elif is_clip_g and "resblocks" not in clip_key:
            asd = convert_clip_transformers_to_openclip(asd, old_prefix, new_prefix, 32)
            sd.update(asd)
        elif not is_clip_g and "resblocks" in clip_key:
            asd = convert_clip_openclip_to_transformers(asd, old_prefix, new_prefix, 12)
            sd.update(asd)
        elif old_prefix == "":
            for k, v in asd.items():
                sd[new_prefix + k] = v
        else:
            for k, v in asd.items():
                sd[k.replace(old_prefix, new_prefix)] = v


def replace_state_dict(sd: dict[str, torch.Tensor], asd: dict[str, torch.Tensor], metadata: dict, guess, path: os.PathLike):
    vae_key_prefix = guess.vae_key_prefix[0]
    text_encoder_key_prefix = guess.text_encoder_key_prefix[0]

    if str(path).lower().endswith(".gguf"):
        from backend.loader_gguf import gguf_remapping

        asd = gguf_remapping(asd, metadata)

    from backend.nn.anima_diffusers import is_diffusers_anima_text_conditioner, normalize_diffusers_vae_sd, prefix_anima_adapter_key
    from backend.nn.anima_qwen35 import is_qwen35_4b_state_dict, qwen35_4b_needed_key
    from backend.nn.llm.mistral3_small import is_mistral3_small_state_dict, normalize_mistral3_small_key
    from modules_forge.packages.huggingface_guess.detection import count_blocks

    asd = normalize_diffusers_vae_sd(asd, convert_sd_vae=True, unwrap_quant_conv=True)

    #   Anima-3.8B's v1 progressive adapter (Remi): the quality anchor of the DiT's connector
    from backend.nn.anima_connector import progressive_adapter_keys

    if (adapter := progressive_adapter_keys(asd, metadata)) is not None:
        unet_prefix = guess.unet_key_prefix[0]
        if any(k.startswith(f"{unet_prefix}anima_v2_connector.") for k in sd):
            logger.warning(f"{os.path.basename(os.fspath(path))} (the Anima-3.8B v1 adapter) is ignored: this checkpoint bundles its own Semantic Connector v2")
            return sd
        depth = count_blocks(sd, f"{unet_prefix}blocks." + "{}.")
        if depth != 52:
            logger.warning(f"{os.path.basename(os.fspath(path))} was trained with the 52-block Anima-3.8B (v1), not this {depth}-block model")
        sd.update({f"{unet_prefix}{k}": v for k, v in adapter.items()})
        return sd

    #   diffusers Anima text_conditioner (LLMAdapter standalone file)
    if is_diffusers_anima_text_conditioner(asd):
        unet_prefix = guess.unet_key_prefix[0]
        for k, v in asd.items():
            sd[f"{unet_prefix}{prefix_anima_adapter_key(k)}"] = v
        return sd

    #   sd / sdxl / wan                  # wan
    if "decoder.conv_in.weight" in asd or "decoder.middle.0.residual.0.gamma" in asd:
        _replace_prefixed(sd, vae_key_prefix, vae_key_prefix, asd)

    ##  identify model type
    flux_test_key = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
    flux_test_key_weight = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.weight"
    svdq_test_key = "model.diffusion_model.single_transformer_blocks.0.mlp_fc1.qweight"
    legacy_test_key = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"

    model_type = "-"
    if legacy_test_key in sd:
        match sd[legacy_test_key].shape[1]:
            case 768:
                model_type = "sd1"
            case 1280:
                model_type = "xlrf"  # sdxl refiner model
            case 2048:
                model_type = "sdxl"
    elif flux_test_key in sd or flux_test_key_weight in sd or svdq_test_key in sd:
        model_type = "flux"
    elif "model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight" in sd:
        model_type = "sd3"  # Remi: Stable Diffusion 3 / 3.5

    ##  prefixes used by various model types for CLIP-L
    prefix_L = {
        "-": None,
        "sd1": "cond_stage_model.transformer.",
        "xlrf": None,
        "sdxl": "conditioner.embedders.0.transformer.",
        "flux": "text_encoders.clip_l.transformer.",
        "sd3": "text_encoders.clip_l.transformer.",
    }
    ##  prefixes used by various model types for CLIP-G
    prefix_G = {
        "-": None,
        "sd1": None,
        "xlrf": "conditioner.embedders.0.model.transformer.",
        "sdxl": "conditioner.embedders.1.model.transformer.",
        "flux": None,
        "sd3": "text_encoders.clip_g.transformer.",
    }

    ##  VAE format 0 (extracted from model, could be sd1/sdxl)
    if "first_stage_model.decoder.conv_in.weight" in asd:
        if model_type in ("sd1", "xlrf", "sdxl"):
            assert asd["first_stage_model.decoder.conv_in.weight"].shape[1] == 4
            for k, v in asd.items():
                sd[k] = v
        elif model_type == "sd3" and asd["first_stage_model.decoder.conv_in.weight"].shape[1] == 16:
            for k, v in asd.items():
                if k.startswith("first_stage_model."):
                    sd[k] = v

    ##  CLIP-G & CLIP-L
    _merge_clip_override(
        sd,
        asd,
        model_type,
        {
            "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.bias": "conditioner.embedders.1.model.transformer.",
            "text_encoders.clip_g.transformer.text_model.encoder.layers.0.layer_norm1.bias": "text_encoders.clip_g.transformer.",
            "text_model.encoder.layers.0.layer_norm1.bias": "",
            "transformer.resblocks.0.ln_1.bias": "transformer.",
        },
        prefix_G,
        expected_dim=1280,
        is_clip_g=True,
    )
    _merge_clip_override(
        sd,
        asd,
        model_type,
        {
            "cond_stage_model.transformer.text_model.encoder.layers.0.layer_norm1.bias": "cond_stage_model.transformer.",
            "conditioner.embedders.0.transformer.text_model.encoder.layers.0.layer_norm1.bias": "conditioner.embedders.0.transformer.",
            "text_encoders.clip_l.transformer.text_model.encoder.layers.0.layer_norm1.bias": "text_encoders.clip_l.transformer.",
            "text_model.encoder.layers.0.layer_norm1.bias": "",
            "transformer.resblocks.0.ln_1.bias": "transformer.",
        },
        prefix_L,
        expected_dim=768,
        is_clip_g=False,
    )

    if "encoder.block.0.layer.0.SelfAttention.k.weight" in asd:
        _key = "umt5xxl" if asd["shared.weight"].size(0) == 256384 else "t5xxl"
        _replace_prefixed(sd, f"{text_encoder_key_prefix}{_key}.", f"{text_encoder_key_prefix}{_key}.transformer.", asd, key_fn=lambda k: None if k == "spiece_model" else k)

    elif "encoder.block.0.layer.0.SelfAttention.k.qweight" in asd:
        _replace_prefixed(sd, f"{text_encoder_key_prefix}t5xxl.", f"{text_encoder_key_prefix}t5xxl.transformer.", asd, value_override=True)
        sd[f"{text_encoder_key_prefix}t5xxl.transformer.filename"] = str(path)

    is_qwen35_9b = False
    is_qwen3vl = False
    is_moss_model = "MOSS-Image" in getattr(guess, "huggingface_repo", "")
    if is_moss_model:
        from backend.nn.moss_encoder_adapter import (
            is_moss_encoder_adapter,
            is_qwen35_student_state_dict,
            normalize_qwen35_student_key,
            pack_adapter_state_dict,
            preserve_adapter_entries,
        )

        te_target = f"{text_encoder_key_prefix}qwen35_9b.transformer."
        if is_moss_encoder_adapter(asd, metadata):
            for k in list(preserve_adapter_entries(sd, te_target)):
                del sd[k]
            packed = pack_adapter_state_dict(asd, metadata, source_path=os.fspath(path) if path is not None else None)
            for k, v in packed.items():
                sd[f"{te_target}{k}"] = v
            return sd
        if is_qwen35_student_state_dict(asd):
            kept_adapter = preserve_adapter_entries(sd, te_target)
            _replace_prefixed(sd, f"{text_encoder_key_prefix}qwen35_9b.", te_target, asd, key_fn=normalize_qwen35_student_key)
            sd.update(kept_adapter)
            is_qwen35_9b = True

    if not is_qwen35_9b and is_qwen35_4b_state_dict(asd):
        # Remi: Anima-3.8B's Qwen3.5 4B (release safetensors, HF Qwen/Qwen3.5-4B, or GGUF)
        _replace_prefixed(sd, f"{text_encoder_key_prefix}qwen35_4b.", f"{text_encoder_key_prefix}qwen35_4b.transformer.", asd, key_fn=lambda k: k if qwen35_4b_needed_key(k) else None)

    elif not is_qwen35_9b and any(f"{prefix}layers.0.linear_attn.A_log" in asd and f"{prefix}layers.0.input_layernorm.weight" in asd for prefix in ("model.language_model.", "language_model.")):
        # Qwen3.5-9B (Comfy-Org/HF "model.language_model.*" or OpenMOSS/Unsloth "language_model.*")
        from backend.nn.moss_diffusers import normalize_qwen35_9b_key
        from backend.nn.moss_encoder_adapter import preserve_adapter_entries

        prefix = "model.language_model." if "model.language_model.layers.0.input_layernorm.weight" in asd else "language_model."
        assert asd[f"{prefix}layers.0.input_layernorm.weight"].shape[0] == 4096
        is_qwen35_9b = True
        te_target = f"{text_encoder_key_prefix}qwen35_9b.transformer."
        kept_adapter = preserve_adapter_entries(sd, te_target)
        _replace_prefixed(sd, f"{text_encoder_key_prefix}qwen35_9b.", te_target, asd, key_fn=normalize_qwen35_9b_key)
        sd.update(kept_adapter)

    elif "model.layers.0.post_feedforward_layernorm.weight" in asd:
        assert "model.layers.0.self_attn.q_norm.weight" not in asd
        _copy_prefixed(sd, f"{text_encoder_key_prefix}gemma2_2b.", asd, exclude=("spiece_model",))

    elif "model.visual.deepstack_merger_list.0.norm.weight" in asd or "visual.deepstack_merger_list.0.norm.weight" in asd:
        # Qwen3-VL 4B/8B (Comfy-Org/HF "model.language_model.*" + "model.visual.*" or official Krea-2/Unsloth "language_model.*" + "visual.*")
        from backend.nn.krea_diffusers import normalize_qwen3vl_key

        merger_w = asd.get("model.visual.merger.linear_fc2.weight", asd.get("visual.merger.linear_fc2.weight"))
        size: int = 4 if merger_w is not None and merger_w.shape[0] == 2560 else 8
        is_qwen3vl = True
        _replace_prefixed(sd, f"{text_encoder_key_prefix}qwen3vl_{size}b.", f"{text_encoder_key_prefix}qwen3vl_{size}b.transformer.", asd, key_fn=normalize_qwen3vl_key)

    elif "model.layers.0.self_attn.k_proj.bias" in asd:
        assert asd["model.layers.0.self_attn.k_proj.bias"].shape[0] == 512
        _copy_prefixed(sd, f"{text_encoder_key_prefix}qwen25_7b.", asd)

    elif ("model.layers.0.post_attention_layernorm.weight" in asd and "model.layers.0.self_attn.q_norm.weight" in asd) or ("layers.0.post_attention_layernorm.weight" in asd and "layers.0.self_attn.q_norm.weight" in asd and "layers.0.linear_attn.A_log" not in asd):
        bare = "model.layers.0.post_attention_layernorm.weight" not in asd
        weight: torch.Tensor = asd["layers.0.post_attention_layernorm.weight" if bare else "model.layers.0.post_attention_layernorm.weight"]
        size_s: str = {1024: "06b", 2560: "4b"}.get(weight.shape[0], "8b")
        key_fn = (lambda k: k if k.startswith(("model.", "lm_head.")) else f"model.{k}") if bare else None
        _replace_prefixed(sd, f"{text_encoder_key_prefix}qwen3_{size_s}.", f"{text_encoder_key_prefix}qwen3_{size_s}.transformer.", asd, key_fn=key_fn)

    elif is_mistral3_small_state_dict(asd):
        # Remi: FLUX.2 [dev]'s Mistral Small 3.x (Comfy-Org repacks, Diffusers / HF layouts); only layers 0..29 are read
        _replace_prefixed(sd, f"{text_encoder_key_prefix}mistral3_24b.", f"{text_encoder_key_prefix}mistral3_24b.transformer.", asd, key_fn=normalize_mistral3_small_key)

    elif guess.huggingface_repo == "briaai/FIBO" and any(k.endswith("layers.0.post_attention_layernorm.weight") for k in asd):
        # Remi: Bria FIBO's SmolLM3-3B (a transformers / Diffusers text_encoder, "model." prefixed or bare)
        _replace_prefixed(sd, f"{text_encoder_key_prefix}smollm3_3b.", f"{text_encoder_key_prefix}smollm3_3b.transformer.", asd, key_fn=lambda k: k if k.startswith(("model.", "lm_head.")) else f"model.{k}")

    elif "model.layers.0.post_attention_layernorm.weight" in asd:
        assert asd["model.layers.0.post_attention_layernorm.weight"].shape[0] == 3072
        _copy_prefixed(sd, f"{text_encoder_key_prefix}ministral3_3b.transformer.", asd, only_prefix="model")

    if not is_qwen35_9b and not is_qwen3vl and "visual.merger.linear_fc2.weight" in asd:
        _copy_prefixed(sd, f"{text_encoder_key_prefix}qwen35_9b.transformer.model.", asd, only_prefix="visual.")
    elif not is_qwen35_9b and not is_qwen3vl and "visual.blocks.0.attn.proj.weight" in asd:
        _copy_prefixed(sd, f"{text_encoder_key_prefix}qwen25_7b.", asd)

    return sd


def preprocess_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith(("model.diffusion_model.", "net.")) for k in sd.keys()):
        sd = {f"model.diffusion_model.{k}": v for k, v in sd.items()}

    return sd


def process_anima(dit: dict[str, torch.Tensor], enc: dict[str, torch.Tensor], keep_in_dit: bool = False):
    # move LLMAdapter from transformer to text_encoder
    # (Remi: copy it with ``keep_in_dit``: Anima-3.8B's connector runs it at every step)

    keys = list(dit.keys())
    for k in keys:
        if k.startswith("llm_adapter"):
            value = dit[k] if keep_in_dit else dit.pop(k)
            # A GGUF DiT quantizes the adapter too; dequantize it (it is small)
            # so the text encoder is not switched to GGUF ops just for it.
            if hasattr(value, "dequantize_as_pytorch_parameter"):
                if keep_in_dit:
                    # Baking rewrites a GGUF tensor in place (its scales in the computation
                    # dtype of the moment): the DiT's copy must stay as stored
                    value = value.copy_with_data(value.data.clone())
                value = value.dequantize_as_pytorch_parameter()
            enc[k] = value


def from_own_config(cls, config: dict):
    """``cls.from_config`` without the config's ``_class_name``: for a name other than ``cls`` diffusers
    looks the class up in ``diffusers``, which imports its module, here inside ``using_forge_operations``.
    That module's ``nn.Conv3d`` subclasses (diffusers' ``WanCausalConv3d``) were then defined on Forge's
    Conv3d, which skips weight initialisation: every later diffusers Wan VAE had uninitialised weights."""
    return cls.from_config({k: v for k, v in config.items() if k != "_class_name"})


def refuse_anima_without_adapter(enc: dict[str, torch.Tensor], path) -> None:
    """Anima's DiT is Cosmos-Predict2's, so a DiT file without the LLM adapter (in it or in a selected
    module) is either Cosmos-Predict2 itself (ROADMAP.md) or an Anima DiT saved apart from its adapter;
    without it the text encoder's adapter would run uninitialized."""
    if not any(k.startswith("llm_adapter") for k in enc):
        raise UnsupportedModelError(
            Sentence(
                "{{name}}: no Anima LLM adapter in this DiT or the selected modules. "
                "Cosmos-Predict2 checkpoints are not supported yet (see ROADMAP.md); for an Anima DiT saved without its adapter, "
                "also select its LLM adapter (text_conditioner) file",
                name=os.path.basename(os.path.normpath(os.fspath(path))),
            )
        )


def process_pid(state_dict: dict[str, torch.Tensor]):
    pixel_dim = next(v for k, v in state_dict.items() if k.endswith("pixel_embedder.proj.weight")).shape[0]
    marker = ".adaLN_modulation.0."

    out = {}
    for k, v in state_dict.items():
        if k.startswith("_repa_projector") or k.startswith("net_ema."):
            continue
        if k.startswith("core."):
            k = k[len("core.") :]
        elif k.startswith("net."):
            k = k[len("net.") :]
        if "pixel_blocks." in k and marker in k:
            p2 = v.shape[0] // (6 * pixel_dim)
            trail = v.shape[1:]
            vv = v.view(p2, 6, pixel_dim, *trail)
            base, suffix = k.split(marker)
            out[f"{base}.adaLN_modulation_msa.{suffix}"] = vv[:, 0:3].reshape(3 * p2 * pixel_dim, *trail).contiguous()
            out[f"{base}.adaLN_modulation_mlp.{suffix}"] = vv[:, 3:6].reshape(3 * p2 * pixel_dim, *trail).contiguous()
        else:
            out[k] = v

    state_dict.clear()
    state_dict.update(out)


class UnsupportedModelError(UnusableModel):
    """A checkpoint this WebUI recognises but cannot run: said plainly, instead of a
    KeyError from whichever converter the keys happen to resemble. A ValueError
    (UnusableModel's base): every route answers it 422 with this message."""


_UNSUPPORTED_LAYOUTS: tuple[tuple[str, str], ...] = ()  # (key suffix, family name) of recognised layouts no loader runs


def _tensor_dim(tensor, axis: int) -> int | None:
    shape = getattr(tensor, "shape", None)  # a GGUF ParameterGGUF reports its logical shape
    try:
        return int(shape[axis])
    except (TypeError, IndexError, ValueError):
        return None


def _layout_prefix(sd, suffix: str) -> str | None:
    """The key prefix under which ``suffix`` is a whole key path (``model.diffusion_model.``, ``net.`` or none)."""
    return next((key[: -len(suffix)] for key in sd if key == suffix or key.endswith("." + suffix)), None)


_WAN_UNSUPPORTED_MARKERS = (("vace_", "Wan VACE"), ("control_adapter.", "Wan Fun Camera"), ("pose_patch_embedding.", "Wan Animate"), ("audio_injector.", "Wan S2V"), ("music_injector.", "Wan-Dancer"))


def _unsupported_wan_variant(sd) -> str | None:
    """The Wan variants the Wan 2.1 / 2.2 detection would read as plain text- or image-to-video
    (ROADMAP.md): VACE and Fun Camera by their extra blocks, the 5B family by its 48-channel
    latent, Fun Control by an input that is neither text- (16) nor image-to-video (36); Animate,
    S2V and Wan-Dancer by their pose / face, audio and music encoders."""
    prefix = _layout_prefix(sd, "head.modulation")
    if prefix is None:
        return None
    for marker, name in _WAN_UNSUPPORTED_MARKERS:
        if any(key.startswith(prefix + marker) for key in sd):
            return name
    head = _tensor_dim(sd.get(prefix + "head.head.weight"), 0)
    if head is not None and head // 4 == 48:
        return "Wan 2.2 TI2V-5B"
    in_dim = _tensor_dim(sd.get(prefix + "patch_embedding.weight"), 1)
    return "Wan Fun Control" if in_dim is not None and in_dim not in (16, 36) else None


_FLUX_STYLE_TEXT_WIDTHS = {3584: "LongCat-Image", 2048: "Ovis-Image"}  # txt_in input width: Qwen2.5-VL-7B, Ovis 2.5


def _unsupported_flux_variant(sd) -> str | None:
    """FLUX.1-layout DiTs with another text encoder than T5-XXL (ROADMAP.md), told by the width of
    `txt_in`: the detection reads them as FLUX.1 and pairs them with CLIP-L + T5. FLUX.2 and Chroma
    have keys of their own; Chroma1-Radiance (pixel space) would be read as Chroma."""
    prefix = _layout_prefix(sd, "double_blocks.0.img_attn.qkv.weight")
    if prefix is None or prefix + "double_stream_modulation_img.lin.weight" in sd:
        return None
    if any(key.startswith(prefix + "nerf_") for key in sd):
        return "Chroma1-Radiance"  # Chroma's blocks on pixels: nerf_* decoder in place of img_in
    if any(key.startswith(prefix + "distilled_guidance_layer") for key in sd):
        return None
    # only the known widths: a quantized txt_in (NF4, packed) reports another width for FLUX.1 itself
    return _FLUX_STYLE_TEXT_WIDTHS.get(_tensor_dim(sd.get(prefix + "txt_in.weight"), 1))


_QWEN_IMAGE_STYLE_TEXT_WIDTHS = {2560: "Mage-Flow"}  # txt_norm width: Qwen3-VL-4B (Qwen-Image's Qwen2.5-VL-7B: 3584)


def _unsupported_qwen_image_variant(sd) -> str | None:
    """Qwen-Image-layout DiTs the detection reads as Qwen-Image (ROADMAP.md): Qwen-Image-Layered by its
    extra timestep embedding, Mage-Flow by the width of its text input (the 1-D ``txt_norm``, never packed)."""
    prefix = _layout_prefix(sd, "txt_norm.weight")
    if prefix is None or prefix + "img_in.weight" not in sd or any(key.startswith(prefix + "double_blocks.") for key in sd):
        return None
    if prefix + "time_text_embed.addition_t_embedding.weight" in sd:
        return "Qwen-Image-Layered"
    return _QWEN_IMAGE_STYLE_TEXT_WIDTHS.get(_tensor_dim(sd.get(prefix + "txt_norm.weight"), 0))


def _unsupported_lumina_variant(sd) -> str | None:
    """NewBie-Image: the Lumina 2 DiT the detection reads as Neta Lumina, plus a pooled Jina CLIP projection (ROADMAP.md)."""
    prefix = _layout_prefix(sd, "cap_embedder.1.weight")
    return "NewBie-Image" if prefix is not None and any(key.startswith(prefix + "clip_text_pooled_proj.") for key in sd) else None


def _unsupported_cosmos_variant(sd) -> str | None:
    """Cosmos-Predict2 files the Anima detection stopped on with a bare assertion, by their patch embedding
    (Anima: 2048 wide, 68 inputs): the 14B (5120 wide) and Video2World (72 inputs: a conditioning channel).
    The 2B Text2Image is refused later for its missing LLM adapter (refuse_anima_without_adapter)."""
    prefix = _layout_prefix(sd, "blocks.0.mlp.layer1.weight")
    if prefix is None or any(key.startswith(prefix + "llm_adapter.") for key in sd):
        return None
    x_embedder = sd.get(prefix + "x_embedder.proj.1.weight")
    return "Cosmos-Predict2" if _tensor_dim(x_embedder, 0) == 5120 or _tensor_dim(x_embedder, 1) == 72 else None


def _unsupported_zimage_variant(sd) -> str | None:
    """Ming-Image 0.1 / 0.2 Design: Z-Image's DiT (3840 wide) without its ``cap_pad_token`` and ``x_pad_token`` (it pads
    with masked zeros, ``alignment_padding_mode: zero_masked``). Checked on the Hub, 2026-12: every Z-Image DiT carries
    both tokens (Tongyi-MAI's, Comfy-Org's bf16 / int8 / nvfp4, Nunchaku SVDQ, GGUF, fp8 and fine-tunes); inclusionAI's
    and Comfy-Org's Ming Design files carry neither. Ming's Layer DiT keeps both, so only its metadata tells it."""
    prefix = _layout_prefix(sd, "cap_embedder.1.weight")
    if prefix is None or _tensor_dim(sd[prefix + "cap_embedder.1.weight"], 0) != 3840:
        return None
    return None if prefix + "cap_pad_token" in sd or prefix + "x_pad_token" in sd else "Ming-Image"


# value of ComfyUI's `config` metadata ({"transformer": {"image_model" / "model_type": ...}}) -> model
_UNSUPPORTED_CONFIG_MARKERS = {"ming_image": "Ming-Image", "animate2": "Wan Animate 2"}


def _parse_json_meta(metadata: dict | None, key: str) -> dict:
    if not isinstance(metadata, dict):
        return {}
    try:
        parsed = json.loads(metadata.get(key) or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _unsupported_marked_model(metadata) -> str | None:
    """Models whose weights match a family Remi runs key for key (Ming-Image: a Z-Image DiT in the Diffusers
    layout; Wan Animate 2: Wan 2.1 I2V 14B), told by what the file says it is: ComfyUI's ``config``
    metadata or a GGUF's ``general.name``. A copy saved without either still loads as that family."""
    if not isinstance(metadata, dict):
        return None
    transformer = _parse_json_meta(metadata, "config").get("transformer")
    if isinstance(transformer, dict):
        for key in ("image_model", "model_type"):
            if (name := _UNSUPPORTED_CONFIG_MARKERS.get(str(transformer.get(key)))) is not None:
                return name
    return "Ming-Image" if re.search(r"(?<![a-z0-9])ming[-_ ]?image", str(metadata.get("general.name") or ""), re.IGNORECASE) else None


# (key path, model): layouts no detection matches (they failed with "Failed to recognize model..."), named
# instead (ROADMAP.md); drop a row when its model is supported. A row goes before any whose key it shares (Boogu-Image
# extends OmniGen2's keys; LTX-2 and Sana have PixArt's adaln_single).
_UNRECOGNISED_LAYOUTS: tuple[tuple[str, str], ...] = (
    ("p_embedder.pooled_embedder.linear_1.weight", "HiDream-I1 / HiDream-E1"),
    ("llm_cond_proj.weight", "Ideogram 4"),
    ("adaln_t_table", "MiniMax-H3"),
    ("double_stream_layers.0.img_attn_norm.weight", "Boogu-Image"),
    ("ref_image_patch_embedder.weight", "OmniGen2"),
    ("txt_in.input_embedder.weight", "HunyuanImage 2.1 / HunyuanVideo"),
    ("pooled_text_embeddings.in_layer.weight", "Kandinsky 5"),
    ("audio_adaln_single.linear.weight", "LTX-2"),
    ("caption_norm.weight", "Sana"),
    ("adaln_single.linear.weight", "PixArt-Sigma"),
    ("cond_seq_linear.weight", "AuraFlow"),
    ("redux_down.weight", "FLUX.1 Redux"),
)


def _unrecognised_layout(sd) -> str | None:
    return next((name for suffix, name in _UNRECOGNISED_LAYOUTS if _layout_prefix(sd, suffix) is not None), None)


def refuse_unsupported_layouts(sd, path, metadata=None) -> None:
    file_name = os.path.basename(os.fspath(path))
    for suffix, model in _UNSUPPORTED_LAYOUTS:
        if any(key == suffix or key.endswith("." + suffix) for key in sd):
            raise UnsupportedModelError(Sentence("{{name}}: {{model}} checkpoints are not supported yet", name=file_name, model=model))
    model = (
        _unsupported_wan_variant(sd)
        or _unsupported_flux_variant(sd)
        or _unsupported_qwen_image_variant(sd)
        or _unsupported_lumina_variant(sd)
        or _unsupported_cosmos_variant(sd)
        or _unsupported_zimage_variant(sd)
        or _unsupported_marked_model(metadata)
        or _unrecognised_layout(sd)
    )
    if model is not None:
        raise UnsupportedModelError(Sentence("{{name}}: {{model}} checkpoints are not supported yet (see ROADMAP.md)", name=file_name, model=model))
    refuse_broken_anima_gguf(sd, path)


def refuse_broken_anima_gguf(sd, path) -> None:
    """An Anima GGUF whose quantized tensors are twice as wide as the model (vanes430's
    Anima-2.9B GGUFs: the converter quantized the bf16 bytes as numbers) holds no usable
    weights; say so instead of a size mismatch in the text encoder."""
    embed = next((key for key in sd if key == "llm_adapter.embed.weight" or key.endswith(".llm_adapter.embed.weight")), None)
    if embed is None or getattr(sd[embed], "gguf_cls", None) is None:
        return
    norm = sd.get(embed.removesuffix("embed.weight") + "norm.weight")
    if norm is not None and len(norm.shape) == 1 and len(sd[embed].shape) == 2 and sd[embed].shape[1] == 2 * norm.shape[0]:
        raise UnsupportedModelError(
            Sentence(
                "{{name}}: a broken GGUF conversion (every quantized tensor is twice as wide as the model: the bf16 bytes were quantized as numbers); use another GGUF of this model or its safetensors",
                name=os.path.basename(os.fspath(path)),
            )
        )


def nunchaku_install_hint() -> str:
    """What gets nunchaku installed for this PyTorch: "relaunch with --nunchaku" unless the launcher
    has no wheel for it (a cu126 PyTorch, where --nunchaku skips pip and a forced cu13.0 wheel
    cannot import), when it is the launcher's own explanation of what to change."""
    import sys

    try:
        from modules.launch_utils import _torch_version, nunchaku_wheel_problem, nvidia_driver_major

        version, cuda = _torch_version()
        problem = nunchaku_wheel_problem(cuda, version.rsplit(".", 1)[0], f"cp{sys.version_info.major}{sys.version_info.minor}", nvidia_driver_major())
    except Exception:  # noqa: BLE001 - the hint must never hide the refusal itself
        problem = None
    return problem or "relaunch with --nunchaku"


def refuse_unusable_svdq(path, metadata: dict | None, *, flux_engine: bool = False) -> None:
    """An SVDQuant (Nunchaku) checkpoint this install or GPU cannot run, said before any kernel does:
    without the package the loader failed on ``None.from_pretrained`` / ``No module named 'nunchaku'``,
    and an FP4 file on a GPU without FP4 kernels (anything but RTX 50, sm_120) left a sticky
    ``CUDA error: unspecified launch failure`` that broke every later job until a restart."""
    name = os.path.basename(os.fspath(path))
    try:
        from nunchaku.utils import get_precision
    except Exception as e:  # noqa: BLE001 - ImportError, or the extension failing to load
        raise UnsupportedModelError(Sentence("{{name}}: SVDQuant (Nunchaku) checkpoints need the nunchaku package ({{error}}); {{hint}}", name=name, error=f"{type(e).__name__}: {e}", hint=nunchaku_install_hint())) from None
    if not torch.cuda.is_available():
        raise UnsupportedModelError(Sentence("{{name}}: SVDQuant (Nunchaku) checkpoints need an NVIDIA GPU", name=name))
    config = _parse_json_meta(metadata, "quantization_config")
    dtype = str((config.get("weight") or {}).get("dtype") or "") if isinstance(config.get("weight"), dict) else ""
    # Nunchaku ships FP4 kernels for sm_120 / sm_121 only (get_precision() says "fp4" there)
    if "fp4" in dtype and get_precision() != "fp4":
        raise UnsupportedModelError(Sentence("{{name}}: an SVDQuant FP4 checkpoint cannot run on this GPU ({{gpu}}): FP4 files need an RTX 50-series GPU; use the INT4 file (svdq-int4_...)", name=name, gpu=torch.cuda.get_device_name()))
    # Nunchaku's C++ Flux engine refuses INT4 on sm_120 / sm_121 ("Please use "fp4" quantization for
    # Blackwell GPUs"), which reached the user as an internal server error; Z-Image / Qwen-Image INT4 run there
    if flux_engine and dtype == "int4" and get_precision() == "fp4":
        raise UnsupportedModelError(
            Sentence("{{name}}: an SVDQuant INT4 Flux checkpoint cannot run on this GPU ({{gpu}}): Nunchaku's Flux engine needs the FP4 file (svdq-fp4_...) on RTX 50-series GPUs", name=name, gpu=torch.cuda.get_device_name())
        )


def refuse_unsupported_diffusers_dir(path) -> None:
    """A Diffusers folder no loader claimed: name its pipeline instead of failing to open a directory."""
    from backend.nn.anima_diffusers import _read_json
    from backend.nn.zimage_diffusers import unsupported_zimage_dir_name

    root = os.fspath(path)
    name = os.path.basename(os.path.normpath(root))
    if (model_name := unsupported_zimage_dir_name(root)) is not None:
        raise UnsupportedModelError(Sentence("{{name}}: {{model}} checkpoints are not supported yet (see ROADMAP.md)", name=name, model=model_name))
    index = _read_json(os.path.join(root, "model_index.json"))
    if index is None:
        return
    pipeline = index.get("_class_name") or "unknown"
    raise UnsupportedModelError(Sentence("{{name}}: Diffusers pipeline {{pipeline}} is not supported", name=name, pipeline=pipeline))


def _load_single_file(path: os.PathLike):
    """Load a single-file checkpoint once, falling back to Diffusers MMDiT conversion without re-reading disk."""
    import huggingface_guess

    raw_sd, metadata = load_torch_file(path, return_metadata=True)
    refuse_unsupported_layouts(raw_sd, path, metadata)
    raw_sd, metadata = convert_quantization(raw_sd, metadata)
    try:
        sd = preprocess_state_dict(raw_sd)
        return sd, metadata, huggingface_guess.guess(sd)
    except ModuleNotFoundError:
        pass

    if (sd := convert_diffusers_mmdit(raw_sd, "")) is None:
        raise ModuleNotFoundError("Failed to recognize model...")
    # Standalone Anima Diffusers transformer file inside a Diffusers repo: pick up sibling text_conditioner.
    if "blocks.0.mlp.layer1.weight" in sd and not any(k.startswith("llm_adapter.") for k in sd):
        sibling = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.fspath(path)))), "text_conditioner")
        if os.path.isdir(sibling):
            from backend.nn.anima_diffusers import _load_component_sd, prefix_anima_adapter_key

            cond_sd, _ = _load_component_sd(sibling)
            for k, v in cond_sd.items():
                sd[prefix_anima_adapter_key(k)] = v
    sd = preprocess_state_dict(sd)
    return sd, metadata, huggingface_guess.guess(sd)


def _load_diffusers_dir(path: os.PathLike):
    import huggingface_guess

    from backend.nn.dit_registry import load_diffusers_checkpoint_dir

    sd, metadata = load_diffusers_checkpoint_dir(path)
    refuse_unsupported_layouts(sd, os.path.normpath(os.fspath(path)), metadata)  # a folder of a refused model with a supported one's keys
    sd, metadata = convert_quantization(sd, metadata)
    guess = huggingface_guess.guess(sd)
    if metadata and metadata.get("qwen21_dynamic_shifting") == "false":
        guess.sampling_settings = dict(guess.sampling_settings)
        guess.sampling_settings["use_dynamic_shifting"] = False
    return sd, metadata, guess


def _additional_key_filter(path: os.PathLike, guess):
    """For Anima checkpoints, skip unused vision/MTP/layer-31-MLP shards when loading
    sharded HuggingFace ``Qwen/Qwen3.5-4B`` (keeps MOSS-Image's 9B vision weights intact)."""

    if "Anima" not in guess.huggingface_repo:
        return None
    from backend.nn.anima_diffusers import _read_json, find_sharded_index
    from backend.nn.anima_qwen35 import qwen35_4b_needed_key

    index_path = find_sharded_index(path)
    if index_path is None:
        return None
    index = _read_json(index_path)
    weight_map = index.get("weight_map") if index else None
    if isinstance(weight_map, dict) and any(k.endswith("layers.0.linear_attn.A_log") for k in weight_map):
        return qwen35_4b_needed_key
    return None


def split_state_dict(path: os.PathLike, additional_state_dicts: list[os.PathLike] = None):
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir
    from backend.nn.model_capabilities import ensure_ext_capabilities_loaded

    ensure_ext_capabilities_loaded()

    try:
        if is_diffusers_checkpoint_dir(path):
            sd, metadata, guess = _load_diffusers_dir(path)
        elif os.path.isdir(path):
            refuse_unsupported_diffusers_dir(path)
            raise UnsupportedModelError(Sentence("{{name}}: not a model folder this WebUI can load", name=os.path.basename(os.path.normpath(os.fspath(path)))))
        else:
            sd, metadata, guess = _load_single_file(path)
    finally:
        memory_management.soft_empty_cache()

    if getattr(guess, "nunchaku", False):
        repo = str(getattr(guess, "huggingface_repo", "") or "")
        refuse_unusable_svdq(path, metadata, flux_engine=not ("Z-Image" in repo or "Qwen" in repo))
    if getattr(guess, "nunchaku", False) and ("Z-Image" in guess.huggingface_repo or "Qwen" in guess.huggingface_repo):
        from nunchaku.utils import get_precision_from_quantization_config

        quantization_config = _parse_json_meta(metadata, "quantization_config")
        guess.unet_config.update(
            {
                "precision": get_precision_from_quantization_config(quantization_config),
                "rank": quantization_config.get("rank", 32),
            }
        )

    mark_qwen_edit_2511_from_metadata(guess, metadata)

    if isinstance(additional_state_dicts, list):
        for asd in additional_state_dicts:
            _asd, _meta = load_torch_file(asd, return_metadata=True, key_filter=_additional_key_filter(asd, guess))
            _asd, _meta = convert_quantization(_asd, _meta)
            sd = replace_state_dict(sd, _asd, _meta, guess, asd)
            del _asd

    guess.clip_target = guess.clip_target(sd)
    if "Anima" in guess.huggingface_repo and any(k.startswith(f"{guess.text_encoder_key_prefix[0]}qwen35_4b.") for k in sd):
        guess.clip_target["qwen35_4b.transformer"] = "text_encoder_2"  # Remi: Anima-3.8B's Qwen3.5 4B
    guess.model_type = guess.model_type(sd)
    guess.ztsnr = "ztsnr" in sd

    sd = guess.process_vae_state_dict(sd)

    state_dict = {guess.unet_target: try_filter_state_dict(sd, guess.unet_key_prefix), guess.vae_target: try_filter_state_dict(sd, guess.vae_key_prefix)}

    sd = guess.process_clip_state_dict(sd)

    for k, v in guess.clip_target.items():
        state_dict[v] = try_filter_state_dict(sd, [k + "."])

    state_dict["ignore"] = sd

    if "Anima" in guess.huggingface_repo:
        from backend.nn.anima_connector import connector_config

        # Remi: Anima-3.8B (a Semantic Connector v2 bundle) keeps its LLM adapter in the DiT too
        if connector := connector_config(state_dict["transformer"], metadata=metadata):
            guess.unet_config["semantic_connector"] = connector
        process_anima(state_dict["transformer"], state_dict["text_encoder"], keep_in_dit=connector is not None)
        refuse_anima_without_adapter(state_dict["text_encoder"], path)
    if "Z-Image" in guess.huggingface_repo:  # Remi: Turbo / Base / Omni / Edit share one repo config
        from backend.nn.zimage_variant import detect_zimage_variant

        guess.zimage_variant = detect_zimage_variant(state_dict["transformer"], path=path, metadata=metadata)
        meta = metadata or {}
        guess.zimage_siglip_dirs = (meta["zimage_siglip_dir"], meta["zimage_siglip_processor_dir"]) if meta.get("zimage_siglip_dir") else None
    if guess.huggingface_repo == "briaai/FIBO":  # Remi: FIBO / Fibo-lite / Fibo-Edit share one layout
        from backend.nn.fibo1 import detect_fibo1_variant, fibo1_max_references

        guess.fibo1_variant = detect_fibo1_variant(path, metadata, state_dict["transformer"])
        guess.fibo1_max_references = fibo1_max_references(path, metadata, state_dict["transformer"])
    if guess.huggingface_repo == "stabilityai/stable-diffusion-3.5-large":  # Remi: the four SD3 releases share one config
        from backend.nn.sd3 import detect_sd3_variant

        guess.sd3_variant = detect_sd3_variant(guess.unet_config, path=path, metadata=metadata)
    if "PiD" in guess.huggingface_repo:
        process_pid(state_dict["transformer"])
        state_dict["vae"]["_dim"] = guess.unet_config["lq_latent_channels"]

    print_dict = {k: len(v) for k, v in state_dict.items()}
    logger.debug(f"StateDict Keys: {print_dict}")

    del state_dict["ignore"]

    return state_dict, guess


_FIRST_QWEN_EDIT = re.compile(r"qwen ?image ?edit(?! ?(?:\d{4}|plus))")


def is_first_qwen_image_edit(path: os.PathLike) -> bool:
    """The first Qwen-Image-Edit (``qwen_image_edit_bf16``, ``Qwen_Image_Edit-Q4_K_M.gguf``, a
    ``QwenImageEditPipeline`` folder) rather than Edit 2509 / 2511 / a merge of those (Remi)."""
    from backend.nn.anima_diffusers import _read_json

    root = os.fspath(path)
    if os.path.isdir(root) and (index := _read_json(os.path.join(root, "model_index.json"))) is not None:
        return index.get("_class_name") == "QwenImageEditPipeline"
    return bool(_FIRST_QWEN_EDIT.search(re.sub(r"[-_. ]+", " ", os.path.basename(os.path.normpath(root)).lower())))


def mark_qwen_edit_2511_from_metadata(guess, metadata) -> bool:
    """Qwen-Image-Edit-2511 saved with its diffusers config in the safetensors metadata ("zero_cond_t": true in
    "config", as Nunchaku SVDQ files carry it): references at timestep 0 whatever the file is called (Remi)."""
    from backend.nn.qwen import TIMESTEP_ZERO

    if getattr(guess, "huggingface_repo", None) != "Qwen/Qwen-Image" or not isinstance(metadata, dict):
        return False
    for key in ("config", "quantization_config"):
        if _parse_json_meta(metadata, key).get("zero_cond_t"):
            guess.unet_config["default_ref_method"] = TIMESTEP_ZERO
            return True
    return False


def _set_qwen_edit_ref_method(path: os.PathLike, guess) -> None:
    """Qwen-Image-Edit-2511: the marker key (ComfyUI / GGUF / ComfyUI-saved merges), ``zero_cond_t`` in the
    metadata's config (Nunchaku, ``mark_qwen_edit_2511_from_metadata``) or, for files without either (lightx2v FP8
    and Lightning merges), "2511" in an edit checkpoint's file name (Remi). The first
    Qwen-Image-Edit is prompted without "Picture N:" labels for one image (``dynamic_args.qwen_edit_single``)."""
    from backend.nn.qwen import TIMESTEP_ZERO
    from backend.nn.qwen_image_diffusers import EDIT_PIPELINE_CLASSES, pipeline_class

    if os.path.isdir(path) and (cls := pipeline_class(path)) is not None:  # a Diffusers folder: its pipeline says, not its name
        backend.args.dynamic_args.edit = cls in EDIT_PIPELINE_CLASSES
        if guess.unet_config.get("default_ref_method") != TIMESTEP_ZERO:
            backend.args.dynamic_args.qwen_edit_single = cls == "QwenImageEditPipeline"
            return
    backend.args.dynamic_args.qwen_edit_single = backend.args.dynamic_args.edit and guess.unet_config.get("default_ref_method") != TIMESTEP_ZERO and is_first_qwen_image_edit(path)
    if guess.unet_config.get("default_ref_method") == TIMESTEP_ZERO:
        backend.args.dynamic_args.edit = True  # only the edit model carries the marker (Rapid-AIO merges have no "edit" in the name)
    elif backend.args.dynamic_args.edit and "2511" in os.path.basename(os.path.normpath(os.fspath(path))):
        guess.unet_config["default_ref_method"] = TIMESTEP_ZERO
    else:
        return
    logger.info("Qwen-Image-Edit-2511: reference latents at timestep 0")


_REPO_DYNAMIC_FLAGS = (
    ("qwen21", ("Qwen-Image-2.1",)),
    ("klein", ("klein", "FLUX.2-dev")),  # Remi: the FLUX.2 schedule for [dev] too
    ("wan", ("Wan",)),
    ("pid", ("PiD",)),
    ("anima", ("Anima",)),
    ("krea2", ("Krea-2",)),
    ("moss", ("MOSS-Image",)),
    ("flux3", ("FLUX.3",)),
    ("fibo", ("Fibo-2.0",)),
)


@torch.inference_mode()
def forge_loader(sd: os.PathLike, additional_state_dicts: list[os.PathLike] = None) -> "ForgeDiffusionEngine":
    state_dicts, estimated_config = split_state_dict(sd, additional_state_dicts=additional_state_dicts)
    repo_name: str = estimated_config.huggingface_repo

    backend.args.dynamic_args.reset()
    sd_lower = str(sd).lower()
    backend.args.dynamic_args.kontext = "kontext" in sd_lower
    backend.args.dynamic_args.edit = "qwen" in sd_lower and "edit" in sd_lower
    backend.args.dynamic_args.qwen_edit_single = False
    if repo_name == "Qwen/Qwen-Image":  # Remi: Qwen-Image-Edit-2511 embeds its reference latents at timestep 0
        _set_qwen_edit_ref_method(sd, estimated_config)
    for flag, needles in _REPO_DYNAMIC_FLAGS:
        setattr(backend.args.dynamic_args, flag, any(needle in repo_name for needle in needles))
    backend.args.dynamic_args.nunchaku = getattr(estimated_config, "nunchaku", False)
    backend.args.dynamic_args.zimage_omni = getattr(estimated_config, "zimage_variant", None) in ("omni", "edit")
    backend.args.dynamic_args.sd3 = repo_name == "stabilityai/stable-diffusion-3.5-large"
    backend.args.dynamic_args.fibo1_edit = getattr(estimated_config, "fibo1_variant", None) in ("edit", "edit-turbo")
    if "Fibo-2.0" in repo_name:  # Dev and Edit Turbo share one layout: the file or folder name tells them apart
        from backend.nn.fibo2 import is_fibo2_turbo_path

        estimated_config.unet_config["is_edit_turbo"] = is_fibo2_turbo_path(sd)

    if "xl" in repo_name and "rectified" in str(sd).lower():
        estimated_config.sampling_settings["RF"] = True

    if getattr(estimated_config, "nunchaku", False):
        estimated_config.unet_config["filename"] = str(sd)

    from diffusers import DiffusionPipeline

    local_path = os.path.join(HF, repo_name)
    config: dict = DiffusionPipeline.load_config(local_path)

    huggingface_components = {}
    for component_name, v in config.items():
        if isinstance(v, list) and len(v) == 2:
            lib_name, cls_name = v
            component_sd = state_dicts.pop(component_name, None)
            if not component_sd and component_name in getattr(estimated_config, "optional_components", ()):
                continue  # Remi: e.g. SD3 without T5-XXL
            component = load_huggingface_component(estimated_config, component_name, lib_name, cls_name, local_path, component_sd)
            if component_sd is not None:
                del component_sd
            if component is not None:
                huggingface_components[component_name] = component

    if "Anima" in repo_name and (qwen35 := state_dicts.pop("text_encoder_2", None)):
        # Remi: Anima-3.8B's Qwen3.5 4B, chosen with the other modules (not in Anima's model_index)
        huggingface_components["text_encoder_2"] = load_huggingface_component(estimated_config, "text_encoder_2", "transformers", "AnimaQwen35", local_path, qwen35)

    del state_dicts

    config_filename = os.path.splitext(sd)[0] + ".yaml"
    yaml_pred_type = None

    if os.path.isfile(config_filename):
        with open(config_filename, "r", encoding="utf-8") as stream:
            parsed_yaml = yaml.safe_load(stream)
        yaml_config: dict[str, dict] = parsed_yaml if isinstance(parsed_yaml, dict) else {}

        _params: dict[str, dict] = yaml_config.get("model", {}).get("params", {})
        _pred_type: str = _params.get("parameterization", "") or _params.get("denoiser_config", {}).get("params", {}).get("scaling_config", {}).get("target", "")

        if _pred_type == "v" or _pred_type.endswith(".VScaling"):
            yaml_pred_type = "v_prediction"
        else:
            yaml_pred_type = None

    PRED_TYPES = {
        "EPS": "epsilon",
        "V_PREDICTION": "v_prediction",
        "FLUX": "const",
        "FLOW": "const",
    }

    if "prediction_type" in getattr(huggingface_components.get("scheduler", None), "config", {}):
        if yaml_pred_type:
            huggingface_components["scheduler"].config.prediction_type = yaml_pred_type
        elif estimated_config.model_type.name in PRED_TYPES:
            huggingface_components["scheduler"].config.prediction_type = PRED_TYPES[estimated_config.model_type.name]

    for M in possible_models:
        if any(type(estimated_config) is x for x in M.matched_guesses):
            return M(estimated_config=estimated_config, huggingface_components=huggingface_components)

    raise ModuleNotFoundError("Failed to recognize model...")
