"""FLUX.2 [dev] (Remi): the 32B guidance-distilled FLUX.2 transformer with the
Mistral Small 3.x text encoder and the FLUX.2 VAE. Reference images go in the
way FLUX.2 [klein] takes them (``[Klein] Enable Reference``)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.text_processing.flux2_dev_engine import Mistral3SmallEngine
from modules.shared import opts

DEFAULT_GUIDANCE = 4.0
"""diffusers ``Flux2Pipeline.__call__`` ``guidance_scale`` default."""


class Flux2Dev(ForgeDiffusionEngine):
    matched_guesses = [model_list.Flux2Dev]
    _primary_text_engine_attr = "text_processing_engine_mistral"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self.use_distilled_cfg_scale = True
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="mistral3", text_engine_cls=Mistral3SmallEngine, vae_kwargs={"is_flux2": True})

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        if not prompt.is_negative_prompt:
            if opts.klein_do_reference:
                dynamic_args.ref_latents = self._consume_references()
            else:
                dynamic_args.ref_latents.clear()
        guidance = float(getattr(prompt, "distilled_cfg_scale", DEFAULT_GUIDANCE) or DEFAULT_GUIDANCE)
        memory_management.logger.debug(f"Distilled CFG Scale: {guidance}")
        return [{"crossattn": cond, "guidance": torch.tensor(guidance)} for cond in self.text_processing_engine_mistral(prompt)]

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return super().encode_first_stage(x, multiple=16 if opts.klein_do_reference else 0)
