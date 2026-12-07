# reference: https://github.com/Comfy-Org/ComfyUI/blob/v0.38.0/comfy/supported_models.py

from enum import Enum

import torch

from . import diffusers_convert, latent, utils

_DTYPES_BF16_FP32 = [torch.bfloat16, torch.float32]
_DTYPES_BF16_FP16_FP32 = [torch.bfloat16, torch.float16, torch.float32]
_DTYPES_FP16_BF16_FP32 = [torch.float16, torch.bfloat16, torch.float32]


def _has_t5xxl(state_dict: dict, pref: str) -> bool:
    return f"{pref}t5xxl.transformer.encoder.final_layer_norm.weight" in state_dict or f"{pref}t5xxl.transformer.encoder.final_layer_norm.qweight" in state_dict


def _gemma2_clip_target(self, state_dict: dict):
    pref = self.text_encoder_key_prefix[0]
    if f"{pref}gemma2_2b.transformer.model.embed_tokens.weight" in state_dict:
        state_dict.pop(f"{pref}gemma2_2b.logit_scale", None)
        state_dict.pop(f"{pref}spiece_model", None)
        return {"gemma2_2b.transformer": "text_encoder"}
    return {"gemma2_2b": "text_encoder"}


class ModelType(Enum):
    EPS = 1
    V_PREDICTION = 2
    FLUX = 3
    FLOW = 4


class BASE:
    huggingface_repo = None
    unet_config = {}
    unet_extra_config = {
        "num_heads": -1,
        "num_head_channels": 64,
    }

    required_keys = {}

    clip_prefix = []
    clip_vision_prefix = None
    noise_aug_config = None
    sampling_settings = {}
    latent_format = latent.LatentFormat
    vae_key_prefix = ["first_stage_model."]
    text_encoder_key_prefix = ["cond_stage_model."]
    supported_inference_dtypes = _DTYPES_FP16_BF16_FP32

    memory_usage_factor = 2.0

    manual_cast_dtype = None
    unet_target = "unet"
    vae_target = "vae"

    @classmethod
    def matches(cls, unet_config, state_dict=None):
        for k, v in cls.unet_config.items():
            if k not in unet_config or v != unet_config[k]:
                return False
        if state_dict is not None:
            for k in cls.required_keys:
                if k not in state_dict:
                    return False
        return True

    def model_type(self, state_dict):
        return ModelType.FLOW

    def clip_target(self, state_dict: dict):
        return {}

    def inpaint_model(self):
        return False

    def __init__(self, unet_config):
        self.unet_config = unet_config.copy()
        self.nunchaku: bool = self.unet_config.pop("nunchaku", False)
        self.sampling_settings = self.sampling_settings.copy()
        self.latent_format = self.latent_format()
        self.unet_config.update(self.unet_extra_config)

    def process_clip_state_dict(self, state_dict):
        return utils.state_dict_prefix_replace(state_dict, {k: "" for k in self.text_encoder_key_prefix}, filter_keys=True)

    def process_unet_state_dict(self, state_dict):
        return state_dict

    def process_vae_state_dict(self, state_dict):
        return state_dict

    def process_clip_state_dict_for_saving(self, state_dict):
        return utils.state_dict_prefix_replace(state_dict, {"": self.text_encoder_key_prefix[0]})

    def process_clip_vision_state_dict_for_saving(self, state_dict):
        replace_prefix = {"": self.clip_vision_prefix} if self.clip_vision_prefix is not None else {}
        return utils.state_dict_prefix_replace(state_dict, replace_prefix)

    def process_unet_state_dict_for_saving(self, state_dict):
        return utils.state_dict_prefix_replace(state_dict, {"": "model.diffusion_model."})

    def process_vae_state_dict_for_saving(self, state_dict):
        return utils.state_dict_prefix_replace(state_dict, {"": self.vae_key_prefix[0]})


class _DiTBase(BASE):
    """Shared defaults for modern Flow/Flux transformer architectures."""

    unet_extra_config = {}
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]
    unet_target = "transformer"
    supported_inference_dtypes = _DTYPES_BF16_FP32
    _model_type = ModelType.FLOW
    _clip_target_map: dict[str, str] | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "_model_type" in cls.__dict__:
            mt = cls._model_type
            cls.model_type = lambda self, state_dict, _mt=mt: _mt
        if "_clip_target_map" in cls.__dict__ and cls._clip_target_map is not None:
            cm = cls._clip_target_map
            cls.clip_target = lambda self, state_dict=None, _cm=cm: dict(_cm)

    def model_type(self, state_dict):
        return ModelType.FLOW

    def clip_target(self, state_dict=None):
        return dict(self._clip_target_map) if self._clip_target_map is not None else {}


class SD15(BASE):
    huggingface_repo = "runwayml/stable-diffusion-v1-5"
    unet_config = {"context_dim": 768, "model_channels": 320, "use_linear_in_transformer": False, "adm_in_channels": None}
    unet_extra_config = {"num_heads": 8, "num_head_channels": -1}
    latent_format = latent.SD15
    memory_usage_factor = 1.0

    def inpaint_model(self):
        return self.unet_config.get("in_channels", -1) > 4

    def model_type(self, state_dict):
        return ModelType.EPS

    def process_clip_state_dict(self, state_dict):
        for x in list(state_dict.keys()):
            if x.startswith("cond_stage_model.transformer.") and not x.startswith("cond_stage_model.transformer.text_model."):
                state_dict[x.replace("cond_stage_model.transformer.", "cond_stage_model.transformer.text_model.")] = state_dict.pop(x)

        pos_key = "cond_stage_model.transformer.text_model.embeddings.position_ids"
        if pos_key in state_dict and state_dict[pos_key].dtype == torch.float32:
            state_dict[pos_key] = state_dict[pos_key].round()

        return utils.state_dict_prefix_replace(state_dict, {"cond_stage_model.": "clip_l."}, filter_keys=True)

    def process_clip_state_dict_for_saving(self, state_dict):
        for p in ("clip_l.transformer.text_projection.weight", "clip_l.logit_scale"):
            state_dict.pop(p, None)
        return utils.state_dict_prefix_replace(state_dict, {"clip_l.": "cond_stage_model."})

    def clip_target(self, state_dict: dict):
        return {"clip_l": "text_encoder"}


class SDXLRefiner(BASE):
    huggingface_repo = "stabilityai/stable-diffusion-xl-refiner-1.0"
    unet_config = {"model_channels": 384, "use_linear_in_transformer": True, "context_dim": 1280, "adm_in_channels": 2560, "transformer_depth": [0, 0, 4, 4, 4, 4, 0, 0]}
    latent_format = latent.SDXL
    memory_usage_factor = 1.0

    def model_type(self, state_dict: dict):
        return ModelType.EPS

    def process_clip_state_dict(self, state_dict):
        state_dict = utils.state_dict_prefix_replace(state_dict, {"conditioner.embedders.0.model.": "clip_g."}, filter_keys=True)
        return utils.clip_text_transformers_convert(state_dict, "clip_g.", "clip_g.transformer.")

    def process_clip_state_dict_for_saving(self, state_dict):
        state_dict_g = diffusers_convert.convert_text_enc_state_dict_v20(state_dict, "clip_g")
        state_dict_g.pop("clip_g.transformer.text_model.embeddings.position_ids", None)
        return utils.state_dict_prefix_replace(state_dict_g, {"clip_g": "conditioner.embedders.0.model"})

    def clip_target(self, state_dict: dict):
        return {"clip_g": "text_encoder"}


class SDXL(BASE):
    huggingface_repo = "stabilityai/stable-diffusion-xl-base-1.0"
    unet_config = {"model_channels": 320, "out_channels": 4, "use_linear_in_transformer": True, "transformer_depth": [0, 0, 2, 2, 10, 10], "context_dim": 2048, "adm_in_channels": 2816}
    latent_format = latent.SDXL
    memory_usage_factor = 0.8

    def inpaint_model(self):
        return self.unet_config.get("in_channels", -1) > 4

    def model_type(self, state_dict: dict):
        return ModelType.V_PREDICTION if "v_pred" in state_dict else ModelType.EPS

    def process_clip_state_dict(self, state_dict):
        replace_prefix = {
            "conditioner.embedders.0.transformer.text_model": "clip_l.transformer.text_model",
            "conditioner.embedders.1.model.": "clip_g.",
        }
        state_dict = utils.state_dict_prefix_replace(state_dict, replace_prefix, filter_keys=True)
        return utils.clip_text_transformers_convert(state_dict, "clip_g.", "clip_g.transformer.")

    def process_clip_state_dict_for_saving(self, state_dict):
        state_dict_g = diffusers_convert.convert_text_enc_state_dict_v20(state_dict, "clip_g")
        for k, v in state_dict.items():
            if k.startswith("clip_l"):
                state_dict_g[k] = v

        state_dict_g["clip_l.transformer.text_model.embeddings.position_ids"] = torch.arange(77).expand((1, -1))
        for p in ("clip_l.transformer.text_projection.weight", "clip_l.logit_scale"):
            state_dict_g.pop(p, None)

        return utils.state_dict_prefix_replace(state_dict_g, {"clip_g": "conditioner.embedders.1.model", "clip_l": "conditioner.embedders.0"})

    def clip_target(self, state_dict: dict):
        return {"clip_l": "text_encoder", "clip_g": "text_encoder_2"}


class Mugen(SDXL):
    huggingface_repo = "CabalResearch/Mugen"
    unet_config = dict(SDXL.unet_config, out_channels=32)
    sampling_settings = {"shift": 12.0}
    latent_format = latent.SDXL_Flux2
    vae_key_prefix = ["vae.", "first_stage_model."]

    def inpaint_model(self):
        return False

    def model_type(self, state_dict):
        return ModelType.FLOW


class Flux(_DiTBase):
    huggingface_repo = "black-forest-labs/FLUX.1-dev"
    unet_config = {"image_model": "flux", "guidance_embed": True}
    latent_format = latent.Flux
    memory_usage_factor = 3.1
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    _model_type = ModelType.FLUX

    def inpaint_model(self):
        # Remi: FLUX.1 Fill [dev] takes the masked image and the mask next to the noise (96 input channels)
        return self.unet_config.get("in_channels", 16) > 2 * self.unet_config.get("out_channels", 16)

    def clip_target(self, state_dict=None):
        if self._clip_target_map is not None:
            return dict(self._clip_target_map)
        result = {}
        pref = self.text_encoder_key_prefix[0]
        if f"{pref}clip_l.transformer.text_model.final_layer_norm.weight" in state_dict:
            result["clip_l"] = "text_encoder"
        if _has_t5xxl(state_dict, pref):
            result["t5xxl"] = "text_encoder_2"
        return result


class FluxSchnell(Flux):
    huggingface_repo = "black-forest-labs/FLUX.1-schnell"
    unet_config = {"image_model": "flux", "guidance_embed": False}
    sampling_settings = {"multiplier": 1.0, "shift": 1.0}
    supported_inference_dtypes = _DTYPES_BF16_FP32
    _model_type = ModelType.FLOW


class _Flux2Base(Flux):
    sampling_settings = {"shift": 2.02}
    latent_format = latent.Flux2


class Flux2K4B(_Flux2Base):
    huggingface_repo = "black-forest-labs/FLUX.2-klein-4B"
    unet_config = {"image_model": "flux2", "hidden_size": 3072}
    memory_usage_factor = 14.6  # 3.1 * (2 * 2) * (3072 / 2604)
    _clip_target_map = {"qwen3_4b.transformer": "text_encoder"}


class Flux2K9B(_Flux2Base):
    huggingface_repo = "black-forest-labs/FLUX.2-klein-9B"
    unet_config = {"image_model": "flux2", "hidden_size": 4096}
    memory_usage_factor = 19.5  # 3.1 * (2 * 2) * (4096 / 2604)
    _clip_target_map = {"qwen3_8b.transformer": "text_encoder"}


class Flux2Dev(_Flux2Base):
    """FLUX.2 [dev] (Remi): 32B guidance-distilled transformer (8 double / 48 single blocks, 6144 wide),
    Mistral Small 3.x text encoder, FLUX.2 VAE. The guidance embedder tells it apart from [klein]."""

    huggingface_repo = "black-forest-labs/FLUX.2-dev"
    unet_config = {"image_model": "flux2", "guidance_embed": True}
    memory_usage_factor = 29.3  # 3.1 * (2 * 2) * (6144 / 2604)
    _clip_target_map = {"mistral3_24b.transformer": "text_encoder"}


class Chroma(FluxSchnell):
    huggingface_repo = "Chroma"
    unet_config = {"image_model": "chroma"}
    sampling_settings = {"multiplier": 1.0}
    memory_usage_factor = 3.2
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    text_encoder_key_prefix = ["text_encoders.", "cond_stage_model."]

    def clip_target(self, state_dict: dict):
        for pref in self.text_encoder_key_prefix:
            if _has_t5xxl(state_dict, pref):
                return {"t5xxl": "text_encoder"}

    def process_vae_state_dict(self, state_dict):
        return utils.state_dict_prefix_replace(state_dict, {"first_stage_model.": "vae."})


class Lumina2(_DiTBase):
    huggingface_repo = "neta-art/Neta-Lumina"
    unet_config = {"image_model": "lumina2", "dim": 2304}
    sampling_settings = {"multiplier": 1.0, "shift": 6.0}
    memory_usage_factor = 1.4
    latent_format = latent.Flux
    clip_target = _gemma2_clip_target


class ZImage(Lumina2):
    huggingface_repo = "Tongyi-MAI/Z-Image-Turbo"
    unet_config = {"image_model": "lumina2", "dim": 3840}
    sampling_settings = {"multiplier": 1.0, "shift": 3.0}
    memory_usage_factor = 2.8
    _clip_target_map = {"qwen3_4b.transformer": "text_encoder"}
    clip_target = _DiTBase.clip_target

    def __init__(self, unet_config):
        super().__init__(unet_config)
        if self.unet_config.pop("allow_fp16", False):
            self.supported_inference_dtypes = ZImage.supported_inference_dtypes.copy()
            self.supported_inference_dtypes.insert(1, torch.float16)


class Anima(_DiTBase):
    huggingface_repo = "circlestone-labs/Anima"
    unet_config = {"image_model": "anima"}
    sampling_settings = {"multiplier": 1.0, "shift": 3.0}
    latent_format = latent.Wan21
    memory_usage_factor = 1.32
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    _clip_target_map = {"qwen3_06b.transformer": "text_encoder"}


class WAN21_T2V(_DiTBase):
    huggingface_repo = "Wan-AI/Wan2.1-T2V-14B"
    unet_config = {"image_model": "wan2.1", "model_type": "t2v"}
    sampling_settings = {"shift": 8.0}
    latent_format = latent.Wan21
    memory_usage_factor = 0.9
    supported_inference_dtypes = _DTYPES_FP16_BF16_FP32
    _clip_target_map = {"umt5xxl": "text_encoder"}

    def __init__(self, unet_config):
        super().__init__(unet_config)
        self.memory_usage_factor = self.unet_config.get("dim", 2000) / 2000


class WAN21_I2V(WAN21_T2V):
    huggingface_repo = "Wan-AI/Wan2.1-I2V-14B"
    unet_config = {"image_model": "wan2.1", "model_type": "i2v", "in_dim": 36}


class QwenImage(_DiTBase):
    huggingface_repo = "Qwen/Qwen-Image"
    unet_config = {"image_model": "qwen_image"}
    sampling_settings = {"multiplier": 1.0, "shift": 1.15}
    memory_usage_factor = 1.8
    latent_format = latent.Wan21
    _model_type = ModelType.FLUX

    def clip_target(self, state_dict: dict):
        pref = self.text_encoder_key_prefix[0]
        if f"{pref}qwen25_7b.transformer.model.embed_tokens.weight" in state_dict:
            state_dict.pop(f"{pref}qwen25_7b.logit_scale", None)
            return {"qwen25_7b.transformer": "text_encoder"}
        return {"qwen25_7b": "text_encoder"}


class QwenImage21(_DiTBase):
    huggingface_repo = "Qwen/Qwen-Image-2.1"
    unet_config = {"image_model": "qwen_image21"}
    sampling_settings = {"multiplier": 1.0, "shift": 0.69}
    memory_usage_factor = 6.0
    latent_format = latent.QwenImage21
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    _model_type = ModelType.FLUX
    _clip_target_map = {"qwen3vl_8b.transformer": "text_encoder"}


class MOSSImage(_DiTBase):
    huggingface_repo = "OpenMOSS-Team/MOSS-Image-SFT"
    unet_config = {"image_model": "moss_image"}
    sampling_settings = {"multiplier": 1.0, "shift": 5.0}
    memory_usage_factor = 14.6
    latent_format = latent.Flux2
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    _clip_target_map = {"qwen35_9b.transformer": "text_encoder"}


class Flux3Klein(_DiTBase):
    """FLUX.3 Image Klein (Remi): 5.6B flow transformer, Qwen3-VL-4B text, FLUX.2 VAE."""

    huggingface_repo = "black-forest-labs/FLUX.3-Image-Klein"
    unet_config = {"image_model": "flux3"}
    sampling_settings = {"shift": 1.93586}  # mu = ln(6.93): the reference constant timestep shift
    latent_format = latent.Flux2
    memory_usage_factor = 14.6
    _model_type = ModelType.FLUX
    _clip_target_map = {"qwen3vl_4b.transformer": "text_encoder"}


class Fibo2(_DiTBase):
    """Bria Fibo 2.0 (Remi): 8.1B Dev & 4-step Edit Turbo, Qwen3-VL-4B text, FLUX.2 VAE (CC BY-NC 4.0)."""

    huggingface_repo = "briaai/Fibo-2.0-dev"
    unet_config = {"image_model": "fibo2"}
    sampling_settings = {"shift": 1.15}  # mu of the reference exponential time shift at 1024x1024 (as ComfyUI samples it)
    latent_format = latent.Flux2
    memory_usage_factor = 17.0
    _model_type = ModelType.FLUX
    _clip_target_map = {"qwen3vl_4b.transformer": "text_encoder"}


class Fibo1(_DiTBase):
    """Bria FIBO (v1, Remi): 8B, SmolLM3-3B text, Wan 2.2 VAE (z48); JSON captions (CC BY-NC 4.0)."""

    huggingface_repo = "briaai/FIBO"
    unet_config = {"image_model": "fibo1"}
    sampling_settings = {"multiplier": 1.0, "shift": 1.15}  # exponential time shift at 1024x1024; other sizes set their own
    latent_format = latent.Fibo1
    memory_usage_factor = 4.2  # FLUX.1's 3.1 per token, at 48 channels per 16x16 pixels instead of 64 per 16x16
    _model_type = ModelType.FLUX
    _clip_target_map = {"smollm3_3b.transformer": "text_encoder"}


class SD3(_DiTBase):
    """Stable Diffusion 3 / 3.5 (Remi): SD3 Medium, 3.5 Medium (MMDiT-X), 3.5 Large and Large Turbo
    (Stability AI Community License); CLIP-L + CLIP-G + optional T5-XXL. Upstream dropped it in
    850b242e8 as out of scope; the logic is in backend/nn/sd3.py."""

    huggingface_repo = "stabilityai/stable-diffusion-3.5-large"
    unet_config = {"image_model": "mmdit"}
    sampling_settings = {"shift": 3.0}
    latent_format = latent.SD3
    memory_usage_factor = 1.6
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    vae_key_prefix = ["first_stage_model."]
    optional_components = ("text_encoder", "text_encoder_2", "text_encoder_3")  # T5-XXL may be left out; the engine names a missing CLIP

    def clip_target(self, state_dict: dict):
        result = {}
        pref = self.text_encoder_key_prefix[0]
        if f"{pref}clip_l.transformer.text_model.final_layer_norm.weight" in state_dict:
            result["clip_l"] = "text_encoder"
        if f"{pref}clip_g.transformer.text_model.final_layer_norm.weight" in state_dict:
            result["clip_g"] = "text_encoder_2"
        if _has_t5xxl(state_dict, pref):
            result["t5xxl"] = "text_encoder_3"
        return result


class Krea2(_DiTBase):
    huggingface_repo = "krea/Krea-2-Raw"
    unet_config = {"image_model": "krea2"}
    sampling_settings = {"multiplier": 1.0, "shift": 1.15}
    memory_usage_factor = 2.2
    latent_format = latent.Wan21
    supported_inference_dtypes = _DTYPES_BF16_FP16_FP32
    _model_type = ModelType.FLUX
    _clip_target_map = {"qwen3vl_4b.transformer": "text_encoder"}


class ErnieImage(_DiTBase):
    huggingface_repo = "baidu/ERNIE-Image"
    unet_config = {"image_model": "ernie"}
    sampling_settings = {"multiplier": 1000.0, "shift": 3.0}
    memory_usage_factor = 10.0
    latent_format = latent.Flux2
    _clip_target_map = {"ministral3_3b.transformer": "text_encoder"}


class PiD(_DiTBase):
    huggingface_repo = "nvidia/PiD"
    unet_config = {"image_model": "pid"}
    sampling_settings = {"shift": 1.5}
    memory_usage_factor = 0.04
    latent_format = latent.RGB
    clip_target = _gemma2_clip_target


models = [
    SD15,
    SDXL,
    Mugen,
    SDXLRefiner,
    Flux,
    FluxSchnell,
    Flux2Dev,
    Flux2K4B,
    Flux2K9B,
    Chroma,
    Lumina2,
    ZImage,
    Anima,
    WAN21_T2V,
    WAN21_I2V,
    QwenImage,
    QwenImage21,
    MOSSImage,
    Krea2,
    Flux3Klein,
    Fibo2,
    Fibo1,
    ErnieImage,
    PiD,
    SD3,
]
