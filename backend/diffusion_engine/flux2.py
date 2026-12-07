from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.text_processing.klein_engine import Qwen3_4B_8B_Engine
from modules.shared import opts


class Flux2(ForgeDiffusionEngine):
    matched_guesses = [model_list.Flux2K4B, model_list.Flux2K9B]
    _primary_text_engine_attr = "text_processing_engine_qwen"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="qwen3", text_engine_cls=Qwen3_4B_8B_Engine, vae_kwargs={"is_flux2": True})

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        if not prompt.is_negative_prompt:
            if opts.klein_do_reference:
                dynamic_args.ref_latents = self._consume_references()
            else:
                dynamic_args.ref_latents.clear()
        return self.text_processing_engine_qwen(prompt)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return super().encode_first_stage(x, multiple=16 if opts.klein_do_reference else 0)
