import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.clip import CLIP
    from backend.patcher.unet import UnetPatcher
    from backend.patcher.vae import VAE
    from modules_forge.packages.huggingface_guess.model_list import BASE

import torch
from safetensors.torch import save_file

from backend import memory_management, utils
from backend.args import dynamic_args
from backend.misc.image_resize import resize_reference
from backend.modules.k_prediction import PredictionDiscreteFlow, PredictionFlux
from backend.patcher.clip import CLIP as _CLIP
from backend.patcher.unet import UnetPatcher as _UnetPatcher
from backend.patcher.vae import VAE as _VAE


class ForgeObjects:
    def __init__(self, unet, clip, vae, clipvision):
        self.unet: "UnetPatcher" = unet
        self.clip: "CLIP" = clip
        self.vae: "VAE" = vae
        self.clipvision = clipvision

    def shallow_copy(self):
        return ForgeObjects(self.unet, self.clip, self.vae, self.clipvision)


class ForgeDiffusionEngine:
    matched_guesses = []
    _primary_text_engine_attr: str = ""
    _ui_prompt_min_tokens: int = 999

    def __init__(self, estimated_config: "BASE", huggingface_components: dict[str, "torch.nn.Module"]):
        huggingface_components["vae"].latent_format = estimated_config.latent_format

        self.model_config: "BASE" = estimated_config
        self.is_inpaint: bool = estimated_config.inpaint_model()

        self.forge_objects: "ForgeObjects" = None
        self.forge_objects_original: "ForgeObjects" = None
        self.forge_objects_after_applying_lora: "ForgeObjects" = None

        self.current_lora_hash = str([])

        self.tiling_enabled = False
        self.use_distilled_cfg_scale = False
        self.use_shift = False
        self.is_sd1 = False
        self.is_sdxl = False
        self.is_wan = False  # affects the usage of WanVAE (B, C, T, H, W)

        self.ini_latent: "torch.Tensor | None" = None  # image from img2img input
        self.ref_latents: list["torch.Tensor"] = []  # images from ImageStitch

    def _attach_forge_objects(self, unet: "UnetPatcher", clip: "CLIP", vae: "VAE", clipvision=None) -> "UnetPatcher":
        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=clipvision)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()
        return unet

    def _init_single_encoder(
        self,
        estimated_config: "BASE",
        huggingface_components: dict[str, "torch.nn.Module"],
        *,
        clip_key: str,
        text_engine_cls,
        text_engine_attr: str | None = None,
        text_engine_kwargs: dict | None = None,
        vae_kwargs: dict | None = None,
    ) -> "UnetPatcher":
        attr = text_engine_attr or self._primary_text_engine_attr
        clip = _CLIP(model_dict={clip_key: huggingface_components["text_encoder"]}, tokenizer_dict={clip_key: huggingface_components["tokenizer"]})
        vae = _VAE(model=huggingface_components["vae"], **(vae_kwargs or {}))
        unet = _UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=self._get_predictor(), config=estimated_config)
        engine = text_engine_cls(
            text_encoder=getattr(clip.cond_stage_model, clip_key),
            tokenizer=getattr(clip.tokenizer, clip_key),
            **(text_engine_kwargs or {}),
        )
        setattr(self, attr, engine)
        return self._attach_forge_objects(unet=unet, clip=clip, vae=vae)

    def _get_predictor(self) -> PredictionDiscreteFlow | PredictionFlux:
        if self.model_config.model_type.name == "FLOW":
            return PredictionDiscreteFlow(self.model_config)
        else:
            return PredictionFlux(self.model_config)

    def set_clip_skip(self, clip_skip):
        pass

    def get_first_stage_encoding(self, x):
        return x

    def get_learned_conditioning(self, prompt: list[str]):
        raise NotImplementedError

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        if not self._primary_text_engine_attr:
            raise NotImplementedError
        token_count = len(getattr(self, self._primary_text_engine_attr).tokenize(prompt))
        return token_count, max(self._ui_prompt_min_tokens, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor, *, multiple: int = -1):
        if multiple < 1:
            return self._encode_first_stage(x)

        reference = resize_reference(x[:1], multiple)
        if dynamic_args.is_referencing:
            self.store_reference(self._encode_first_stage(reference).cpu())
            return

        samples = self._encode_first_stage(x)
        latent = samples[:1].clone() if reference.shape[-2:] == x.shape[-2:] else self._encode_first_stage(reference)
        self.store_reference(latent.cpu())
        return samples

    def _encode_first_stage(self, x: torch.Tensor):
        if self.is_wan:  # otherwise image batch turns into video...
            samples: list[torch.Tensor] = []
            for i in range(x.size(0)):
                start_image = x[i : i + 1].movedim(1, -1).mul(0.5).add(0.5)
                sample = self.forge_objects.vae.encode(start_image)
                sample = self.forge_objects.vae.first_stage_model.process_in(sample)
                samples.append(sample)
            return torch.cat(samples, dim=0).to(x)
        else:
            start_image = x.movedim(1, -1).mul(0.5).add(0.5)
            sample = self.forge_objects.vae.encode(start_image)
            sample = self.forge_objects.vae.first_stage_model.process_in(sample)
            return sample.to(x)

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor, *, target_device=None):
        sample = self.forge_objects.vae.first_stage_model.process_out(x)
        sample = self.forge_objects.vae.decode(sample).movedim(-1, (2 if self.is_wan else 1)).mul_(2.0).sub_(1.0)
        return sample.to(device=x.device if target_device is None else target_device, dtype=x.dtype)

    def is_webui_legacy_model(self):
        return self.is_sd1 or self.is_sdxl

    @property
    def first_stage_model(self):
        try:
            return self.forge_objects.vae.first_stage_model
        except Exception:
            return None

    @property
    def cond_stage_model(self):
        try:
            return self.forge_objects.clip.cond_stage_model
        except Exception:
            return None

    def _get_references(self) -> list[torch.Tensor]:
        """Reference images/latents in order: ``ini_latent`` first (if set), then ``ref_latents``."""

        refs = [*self.ref_latents]
        if self.ini_latent is not None:
            refs.insert(0, self.ini_latent)
        return refs

    def _consume_references(self) -> list[torch.Tensor]:
        refs = self._get_references()
        self.ini_latent = None
        return refs

    def _encode_first_stage_pixel_ref(self, x: torch.Tensor, do_ref: bool):
        if do_ref:
            self.store_reference(x[:1].movedim(1, -1).mul(0.5).add(0.5).cpu())
        if not dynamic_args.is_referencing:
            return ForgeDiffusionEngine.encode_first_stage(self, x)

    @staticmethod
    def _vision_cache_key(images: list[torch.Tensor]) -> tuple:
        """Stable blake2b content digest for reference image lists."""

        key = []
        for img in images:
            cpu_bytes = img.detach().cpu().contiguous()
            view = cpu_bytes.to(torch.uint8) if cpu_bytes.dtype == torch.bool else cpu_bytes.view(torch.uint8)
            digest = hashlib.blake2b(view.numpy(), digest_size=16).digest()
            key.append((tuple(img.shape), img.dtype, digest))
        return tuple(key)

    def _cached_reference_encode(self, cache_attr: str, cache_key: tuple, compute):
        cached = getattr(self, cache_attr, None)
        if cached is not None and cached[0] == cache_key:
            return cached[1:]
        values = compute()
        setattr(self, cache_attr, (cache_key, *values))
        return values

    def _reset_reference_state(self, *, cache_attr: str | None = None, clear_dit_caches: bool = False) -> None:
        if cache_attr is not None:
            setattr(self, cache_attr, None)
        dynamic_args.ref_latents.clear()
        if clear_dit_caches:
            self._clear_dit_caches()

    def _sync_latent_references(self, prompt, enabled: bool, *, refs_fn=None) -> None:
        if getattr(prompt, "is_negative_prompt", False):
            return
        if enabled:
            dynamic_args.ref_latents = refs_fn() if refs_fn is not None else self._get_references()
            self.ini_latent = None
        else:
            dynamic_args.ref_latents.clear()

    def _prepare_conditioning_references(self, prompt, enabled: bool, *, refs_fn=None, cache_attr: str | None = None, on_clear=None) -> tuple[bool, list[torch.Tensor]]:
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        is_neg = bool(getattr(prompt, "is_negative_prompt", False))
        refs = (refs_fn() if refs_fn is not None else self._get_references()) if enabled else []
        if refs:
            if not is_neg:
                self.ini_latent = None
            return is_neg, refs
        if not is_neg:
            self.ini_latent = None
            self._reset_reference_state(cache_attr=cache_attr)
            if on_clear is not None:
                on_clear()
        return is_neg, []

    def _clear_dit_caches(self) -> None:
        dit = getattr(getattr(getattr(self, "forge_objects", None), "unet", None), "model", None)
        dit = getattr(dit, "diffusion_model", None)
        if callable(clear := getattr(dit, "clear_caches", None)):
            clear()

    def clear_references(self):
        # called by ImageStitch
        self.ref_latents.clear()
        memory_management.soft_empty_cache()

    def store_reference(self, reference: torch.Tensor):
        if dynamic_args.is_referencing:
            self.ref_latents.append(reference)
        else:
            self.ini_latent = reference

    def set_shift(self, shift: float, *args, **kwargs):
        if not self.use_shift:
            return
        self.forge_objects.unet.model.predictor.set_parameters(shift=shift)
        memory_management.logger.debug(f"Shift: {shift}")

    def save_unet(self, filename: str) -> str:
        sd = utils.get_state_dict_after_quant(self.forge_objects.unet.model.diffusion_model)
        save_file(sd, filename)
        return filename

    def save_checkpoint(self, filename: str) -> str:
        sd = {}

        sd.update(self.model_config.process_unet_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.unet.model.diffusion_model)))
        sd.update(self.model_config.process_clip_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.clip.cond_stage_model)))
        sd.update(self.model_config.process_vae_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.vae.first_stage_model)))

        save_file(sd, filename)
        return filename
