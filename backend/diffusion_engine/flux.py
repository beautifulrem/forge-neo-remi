from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.nn import flux_tools
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.flux_engine import T5XXLEngine
from backend.text_processing.sd_engine import ClipEngine


class Flux(ForgeDiffusionEngine):
    matched_guesses = [model_list.Flux, model_list.FluxSchnell]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"clip_l": huggingface_components["text_encoder"], "t5xxl": huggingface_components["text_encoder_2"]}, tokenizer_dict={"clip_l": huggingface_components["tokenizer"], "t5xxl": huggingface_components["tokenizer_2"]})

        vae = VAE(model=huggingface_components["vae"])

        self.use_distilled_cfg_scale = "schnell" not in estimated_config.huggingface_repo
        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine_l = ClipEngine(
            text_encoder=clip.cond_stage_model.clip_l,
            tokenizer=clip.tokenizer.clip_l,
            embedding_dir=dynamic_args.embedding_dir,
            embedding_key="clip_l",
            embedding_expected_shape=768,
            text_projection=False,
            minimal_clip_skip=1,
            clip_skip=1,
            return_pooled=True,
            final_layer_norm=True,
        )

        self.text_processing_engine_t5 = T5XXLEngine(
            text_encoder=clip.cond_stage_model.t5xxl,
            tokenizer=clip.tokenizer.t5xxl,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

    def set_clip_skip(self, clip_skip):
        self.text_processing_engine_l.clip_skip = clip_skip

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        _, pooled_l = self.text_processing_engine_l(prompt)
        cond_t5 = self.text_processing_engine_t5(prompt)
        cond = dict(crossattn=cond_t5, vector=pooled_l)

        if self.use_distilled_cfg_scale:
            distilled_cfg_scale = getattr(prompt, "distilled_cfg_scale", 3.0) or 3.0
            cond["guidance"] = torch.FloatTensor([distilled_cfg_scale] * len(prompt))
            memory_management.logger.debug(f"Distilled CFG Scale: {distilled_cfg_scale}")

        if not prompt.is_negative_prompt:
            if not dynamic_args.kontext:
                dynamic_args.ref_latents.clear()
            else:
                _references = [*self.ref_latents]
                if self.ini_latent is not None:
                    _references.insert(0, self.ini_latent)
                    self.ini_latent = None
                dynamic_args.ref_latents = _references.copy()

        return cond

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_t5.tokenize(prompt))
        return token_count, max(255, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return super().encode_first_stage(x, multiple=16 if dynamic_args.kontext else 0)

    # region FLUX.1 Fill / Depth / Canny (Remi; backend/nn/flux_tools.py)

    def flux_extra_channels(self) -> int:
        """Latent channels the transformer takes after the noise, LoRAs included: 0, 16 (Depth / Canny) or 80 (Fill)."""
        return flux_tools.extra_channels(self.forge_objects.unet)

    @torch.inference_mode()
    def fill_concat_conditioning(self, source: torch.Tensor, mask: "torch.Tensor | None", latent: torch.Tensor) -> torch.Tensor:
        """FLUX.1 Fill's concat conditioning: the masked image's latent and the 8 x 8-folded mask."""
        return flux_tools.fill_conditioning(lambda x: self._encode_first_stage(x).float(), source, mask, latent)

    @torch.inference_mode()
    def control_latent(self, image: torch.Tensor) -> torch.Tensor:
        """A Depth / Canny control image (B, 3, H, W in [0, 1]) as the latent the model concatenates."""
        return self._encode_first_stage(image.float() * 2.0 - 1.0).float()

    def fit_concat_condition(self, x: torch.Tensor, image_cond):
        """The concat condition for this call (sampling_function): ``image_cond`` fitted to ``x``, a
        default when none fits, or ``(image_cond, is_inpaint)`` unchanged for plain FLUX.1."""
        channels = self.flux_extra_channels()
        if channels == 0:
            return image_cond, self.is_inpaint
        process_in = self.forge_objects.vae.first_stage_model.process_in
        cond, defaulted = flux_tools.fit_condition(image_cond, x, channels, lambda: flux_tools.default_condition(x, channels, process_in))
        if getattr(self, "_flux_tools_logged", None) != (channels, defaulted):
            self._flux_tools_logged = (channels, defaulted)
            memory_management.logger.info(f"FLUX.1 tools: {channels} extra input channels ({'default' if defaulted else 'given'} {'image + mask' if channels == flux_tools.FILL_CHANNELS else 'control image'})")
        if defaulted and not getattr(self, "_flux_tools_warned", False):
            self._flux_tools_warned = True
            what = "an image and mask (img2img inpaint)" if channels == flux_tools.FILL_CHANNELS else 'a control image (a ControlNet unit with a depth or canny preprocessor and Model "None")'
            memory_management.logger.warning(f"FLUX.1 tools: this model takes {what}; none was given, so it runs without one")
        return cond, True

    # endregion
