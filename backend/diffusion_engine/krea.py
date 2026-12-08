from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.misc.image_resize import resize_reference
from backend.nn import krea2_edit
from backend.text_processing.engines import Qwen3VL4BEngine
from modules.shared import opts


class Krea2(ForgeDiffusionEngine):
    matched_guesses = [model_list.Krea2]
    _primary_text_engine_attr = "text_processing_engine_qwen"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="qwen3vl_4b", text_engine_cls=Qwen3VL4BEngine, vae_kwargs={"is_wan": True})
        self.is_wan = True
        self.is_krea2_engine = True
        self._vision_cache: tuple[tuple, list[torch.Tensor], list[torch.Tensor]] | None = None

    def clear_references(self):
        krea2_edit.clear_fitted()
        self._reset_reference_state(cache_attr="_vision_cache")
        super().clear_references()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        _, refs = self._prepare_conditioning_references(prompt, bool(opts.krea2_do_reference), cache_attr="_vision_cache")
        if refs:
            return self.get_learned_conditioning_with_image(prompt, refs, target=self._target_px(prompt))
        return self.text_processing_engine_qwen(prompt)

    @staticmethod
    def _target_px(prompt) -> tuple[int, int] | None:
        """The (height, width) in pixels the conditioning is for (base or Hires. fix pass), on the latent grid."""
        width, height = getattr(prompt, "width", None), getattr(prompt, "height", None)
        if not width or not height:
            return None
        return (max(16, int(height) // 8 * 8), max(16, int(width) // 8 * 8))

    @torch.inference_mode()
    def get_learned_conditioning_with_image(self, prompt: list[str], images: list[torch.Tensor], target: tuple[int, int] | None = None):
        edit = krea2_edit.current()
        content_key = self._vision_cache_key(images)
        cache_key = (content_key, edit.fit, edit.grounding_px, target, getattr(opts, "reference_max_side", 0) if target is None else None)

        encoded = False

        def _encode():
            nonlocal encoded
            encoded = True
            pairs = [self.encode_vision(image, target=target, fit=edit.fit, grounding_px=edit.grounding_px) for image in images]
            return [v for v, _ in pairs], [r.squeeze(2) for _, r in pairs]

        images_vl, ref_latents = self._cached_reference_encode("_vision_cache", cache_key, _encode)
        if encoded and (patcher := getattr(getattr(getattr(self, "forge_objects", None), "clip", None), "patcher", None)) is not None:
            # Ensure Qwen3-VL stays on GPU if VAE reference encoding offloaded it under tight VRAM.
            from backend import memory_management

            memory_management.load_model_gpu(patcher)
        dynamic_args.ref_latents = ref_latents.copy()
        if target is not None:
            # latent grid of the target: the VAE downscales 8x
            krea2_edit.remember_fitted((content_key, edit.fit), (target[0] // 8, target[1] // 8), dynamic_args.ref_latents)
        else:
            krea2_edit.clear_fitted()
        dynamic_args.last_extra_generation_params.update(edit.infotext(len(images)))
        return self.text_processing_engine_qwen(prompt, images=images_vl)

    @torch.inference_mode()
    def encode_vision(self, image: torch.Tensor, target: tuple[int, int] | None = None, fit: str = krea2_edit.DEFAULT_FIT, grounding_px: int = krea2_edit.DEFAULT_GROUNDING_PX) -> tuple[torch.Tensor, torch.Tensor]:
        """The image Qwen3-VL sees (longest side capped at ``grounding_px``) and the reference latent:
        fitted to ``target`` (height, width px) in pixel space (Krea 2 Edit ``fit`` / ``crop``), or, with
        no target, scaled to the "Maximum Side Length for Reference Images"."""
        samples = image.movedim(-1, 1)  # b, c, h, w
        if samples.shape[1] == 1:
            samples = samples.expand(-1, 3, -1, -1)
        samples = samples[:, :3]

        _vision = krea2_edit.grounding_resize(samples, grounding_px).movedim(1, -1)

        s = krea2_edit.fit_pixels(samples, target[0], target[1], fit) if target is not None else resize_reference(samples)
        sample = self.forge_objects.vae.encode(s.movedim(1, -1)[:, :, :, :3])
        _latent = self.forge_objects.vae.first_stage_model.process_in(sample)

        return (_vision, _latent)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return self._encode_first_stage_pixel_ref(x, bool(opts.krea2_do_reference))
