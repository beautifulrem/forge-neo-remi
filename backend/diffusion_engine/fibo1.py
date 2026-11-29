"""Bria FIBO (v1, 8B) diffusion engine: SmolLM3-3B text encoder (every hidden state), the Wan 2.2
VAE (48 channels, 16x) and the pipeline's resolution-dependent time shift. Text-to-image and
img2img; it takes VGL JSON captions (JSON Builder, PUP) as written. CC BY-NC 4.0 (non-commercial).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.nn.fibo import FIBO_COMMERCIAL_USE, FIBO_LICENSE, FIBO_LICENSE_NOTICE
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.fibo1_engine import Fibo1TextEngine

# the scheduler's dynamic shift: mu from the image's token count, 0.5 at 256 tokens to 1.15 at 4096
FIBO1_SHIFT = (256, 0.5, 4096, 1.15)


def fibo1_shift(width: int, height: int) -> float:
    base_len, base_shift, max_len, max_shift = FIBO1_SHIFT
    seq_len = (int(width) // 16) * (int(height) // 16)
    return base_shift + (max_shift - base_shift) * (seq_len - base_len) / (max_len - base_len)


class Fibo1(ForgeDiffusionEngine):
    """Bria FIBO (v1). License: CC BY-NC 4.0 (non-commercial use without a commercial license from Bria)."""

    matched_guesses = [model_list.Fibo1]
    is_fibo1_engine = True
    license = FIBO_LICENSE
    commercial_use = FIBO_COMMERCIAL_USE
    license_notice = FIBO_LICENSE_NOTICE

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        from backend.nn.dit_capabilities_ext import register_extended_dit_capabilities

        register_extended_dit_capabilities()

        clip = CLIP(model_dict={"smollm3_3b": huggingface_components["text_encoder"]}, tokenizer_dict={"smollm3_3b": huggingface_components["tokenizer"]})
        vae = VAE(model=huggingface_components["vae"], is_fibo1=True)
        k_predictor = self._get_predictor()
        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine = Fibo1TextEngine(text_encoder=clip.cond_stage_model.smollm3_3b, tokenizer=clip.tokenizer.smollm3_3b)

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

    def set_shift(self, shift: float, width: int, height: int, *args, **kwargs):
        shift = fibo1_shift(width, height)
        self.forge_objects.unet.model.predictor.set_parameters(shift=shift)
        memory_management.logger.debug(f"Shift: {shift}")

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine(prompt)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine.tokenize(prompt))
        return token_count, max(3000, token_count)
