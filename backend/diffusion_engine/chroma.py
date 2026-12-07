import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.text_processing.flux_engine import T5XXLEngine


class Chroma(ForgeDiffusionEngine):
    matched_guesses = [model_list.Chroma]
    _primary_text_engine_attr = "text_processing_engine_t5"
    _ui_prompt_min_tokens = 255

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="t5xxl", text_engine_cls=T5XXLEngine, text_engine_kwargs={"is_chroma": True})

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine_t5(prompt)
