from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.text_processing.flux3_engine import Flux3TextEngine
from modules.shared import opts


class Flux3(ForgeDiffusionEngine):
    """FLUX.3 Image Klein: Qwen3-VL-4B text, FLUX.2 VAE, multi-reference editing.

    The base checkpoint samples with classifier-free guidance (~50 steps, CFG
    ~3.5); the step-distilled flow-map checkpoint (``is_flux3_distilled``)
    samples at CFG 1 in ~16 steps and embeds each step's target time."""

    matched_guesses = [model_list.Flux3Klein]
    _primary_text_engine_attr = "text_processing_engine_qwen"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="qwen3vl_4b", text_engine_cls=Flux3TextEngine, vae_kwargs={"is_flux2": True})
        self.is_flux3_engine = True
        self.is_flux3_distilled = bool(getattr(huggingface_components["transformer"], "flow_map", False))

    def references(self) -> list[torch.Tensor]:
        """The img2img input (first) and the ImageStitch images, as reference latents."""

        return self._get_references()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        self._sync_latent_references(prompt, bool(opts.flux3_do_reference), refs_fn=self.references)
        return self.text_processing_engine_qwen(prompt)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return super().encode_first_stage(x, multiple=16 if opts.flux3_do_reference else 0)
