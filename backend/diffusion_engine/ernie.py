from collections import OrderedDict

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.text_processing.ernie_engine import Ministral3Engine

_COND_CACHE_MAX = 8


class ErnieImage(ForgeDiffusionEngine):
    """ERNIE-Image (8B Apache-2.0) engine on ``ErnieImageModel`` + Ministral-3 + FLUX.2 VAE."""

    matched_guesses = [model_list.ErnieImage]
    is_ernie_engine = True
    license = "Apache-2.0"
    _primary_text_engine_attr = "text_processing_engine_ministral"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="ministral3", text_engine_cls=Ministral3Engine, vae_kwargs={"is_flux2": True})
        self.use_shift = True
        self._cond_cache: OrderedDict[tuple[str, ...], list[torch.Tensor]] = OrderedDict()

    def clear_references(self):
        self._cond_cache.clear()
        super().clear_references()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        key = tuple(str(line) for line in prompt)
        cached = self._cond_cache.get(key)
        if cached is not None:
            self._cond_cache.move_to_end(key)
            return list(cached)
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        result = self.text_processing_engine_ministral(prompt)
        self._cond_cache[key] = list(result)
        while len(self._cond_cache) > _COND_CACHE_MAX:
            self._cond_cache.popitem(last=False)
        return result
