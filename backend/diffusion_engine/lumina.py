import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.text_processing.lumina2_engine import Gemma22BEngine


class Lumina2(ForgeDiffusionEngine):
    matched_guesses = [model_list.Lumina2]
    _primary_text_engine_attr = "text_processing_engine_gemma"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="gemma2", text_engine_cls=Gemma22BEngine)
        self.use_shift = True

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine_gemma(prompt)
