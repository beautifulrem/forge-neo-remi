from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.misc.image_resize import resize_reference
from backend.nn import moss_control
from backend.text_processing.engines import Qwen359BEngine
from modules.shared import opts

REFERENCE_METHODS = {
    "ai-toolkit": ("index_timestep_zero_isolated", True, True),
    "Moss-Image-Edit": ("index_timestep_zero_text_start", False, True),
    "Vision Only": (None, True, False),
}


class MOSSImage(ForgeDiffusionEngine):
    is_moss_engine = True
    matched_guesses = [model_list.MOSSImage]
    _primary_text_engine_attr = "text_processing_engine_qwen"

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self._init_single_encoder(estimated_config, huggingface_components, clip_key="qwen35_9b", text_engine_cls=Qwen359BEngine, vae_kwargs={"is_flux2": True})
        self.use_shift = True
        self._last_vision_images: list[torch.Tensor] = []

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        if not prompt.is_negative_prompt:
            self._last_vision_images = []
            _references = self._consume_references()
            if (mode := opts.moss_do_reference) in REFERENCE_METHODS and bool(_references):
                return self.get_learned_conditioning_with_image(prompt, _references, *REFERENCE_METHODS[mode])
            dynamic_args.ref_latents.clear()
            dynamic_args.moss_reference_method = None
            dynamic_args.moss_ref_kv = None
            dynamic_args.moss_kv_cache = True
            dynamic_args.moss_ref_strength = 1.0
        elif bool(getattr(opts, "moss_negative_vision", False)) and getattr(self, "_last_vision_images", None):
            memory_management.load_model_gpu(self.forge_objects.clip.patcher)
            return self.text_processing_engine_qwen(prompt, images=self._last_vision_images)

        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine_qwen(prompt)

    @torch.inference_mode()
    def get_learned_conditioning_with_image(
        self,
        prompt: list[str],
        images: list[torch.Tensor],
        method: str | None,
        vision: bool,
        use_latents: bool = True,
    ):
        if vision:
            te = getattr(getattr(self.forge_objects.clip, "cond_stage_model", None), "qwen35_9b", None)
            if te is not None and not getattr(te, "has_vision", True):
                if (adapter := getattr(te, "moss_encoder_adapter", None)) is not None:
                    raise ValueError(
                        f"MOSS-Image '{opts.moss_do_reference}' reference mode needs Qwen3.5-9B vision weights, but the active "
                        f"Qwen3.5-{adapter.student_name} smaller-encoder adapter is text-only. Switch [Moss-Image] "
                        f"Reference Method to 'Moss-Image-Edit' (latent-only) or load Qwen3.5-9B with vision weights."
                    )
                raise ValueError(
                    f"MOSS-Image '{opts.moss_do_reference}' reference mode needs Qwen3.5-9B vision weights (e.g. OpenMOSS/Comfy-Org "
                    "Qwen3.5-9B or a matching mmproj GGUF). Load vision weights or switch [Moss-Image] Reference Method "
                    "to 'Moss-Image-Edit' (which does not use the vision tower)."
                )
        # Encode references with the VAE before moving Qwen3.5-9B (~12-14 GB) onto the GPU so
        # VAE encode never competes with or evicts the text encoder on 16-24 GB GPUs.
        images_vl, ref_latents = [], []
        for image in images:
            if use_latents:
                v, r = self.encode_vision(image)
                if vision:
                    images_vl.append(v)
                ref_latents.append(r)
            elif vision:
                images_vl.append(self._resize_vision_image(image))

        dynamic_args.moss_reference_method = method if use_latents else None
        dynamic_args.ref_latents = ref_latents.copy()
        dynamic_args.moss_ref_kv = None
        dynamic_args.moss_kv_cache = bool(getattr(opts, "moss_kv_cache", True))
        try:
            ref_strength = float(getattr(opts, "moss_ref_strength", 1.0))
        except (TypeError, ValueError):
            ref_strength = 1.0
        dynamic_args.moss_ref_strength = max(0.0, ref_strength)
        self._last_vision_images = list(images_vl)
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine_qwen(prompt, images=images_vl)

    def clear_references(self):
        dynamic_args.moss_ref_kv = None
        dynamic_args.moss_reference_method = None
        dynamic_args.moss_kv_cache = True
        dynamic_args.moss_ref_strength = 1.0
        self._last_vision_images = []
        super().clear_references()

    @staticmethod
    def _vision_size_px() -> int:
        try:
            px = int(getattr(opts, "moss_vision_size", 384) or 384)
        except (TypeError, ValueError):
            px = 384
        return max(256, min(1024, px))

    def _resize_vision_image(self, image: torch.Tensor) -> torch.Tensor:
        samples = image.movedim(-1, 1)
        if samples.shape[1] == 1:
            samples = samples.expand(-1, 3, -1, -1)
        return resize_reference(samples, 1, self._vision_size_px()).movedim(1, -1)[:, :, :, :3]

    @torch.inference_mode()
    def encode_vision(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        samples = image.movedim(-1, 1)
        if samples.shape[1] == 1:
            samples = samples.expand(-1, 3, -1, -1)

        _vision = resize_reference(samples, 1, self._vision_size_px()).movedim(1, -1)[:, :, :, :3]

        s = resize_reference(samples)
        sample = self.forge_objects.vae.encode(s.movedim(1, -1)[:, :, :, :3])
        _latent = self.forge_objects.vae.first_stage_model.process_in(sample)

        channels = self.model_config.latent_format.latent_channels
        if _latent.shape[1] < channels:
            _latent = torch.nn.functional.pad(_latent, (0, 0, 0, 0, 0, channels - _latent.shape[1]))

        return (_vision, _latent)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        return self._encode_first_stage_pixel_ref(x, opts.moss_do_reference in REFERENCE_METHODS)

    def moss_extra_channels(self) -> int:
        """Extra latent input channels on MOSS ``video_embedder`` (``0`` or ``256`` for Color/Depth control)."""
        return moss_control.extra_channels(self.forge_objects.unet)

    @torch.inference_mode()
    def control_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Encode a ControlNet image ``(B, 3, H, W)`` in ``[0, 1]`` into MOSS's 128-ch scaled latent space."""
        samples = image.float()
        if samples.shape[1] == 1:
            samples = samples.expand(-1, 3, -1, -1)
        sample = self.forge_objects.vae.encode(samples.movedim(1, -1)[:, :, :, :3])
        latent = self.forge_objects.vae.first_stage_model.process_in(sample)
        channels = self.model_config.latent_format.latent_channels
        if latent.shape[1] < channels:
            latent = torch.nn.functional.pad(latent, (0, 0, 0, 0, 0, channels - latent.shape[1]))
        return latent.float()

    def fit_concat_condition(self, x: torch.Tensor, image_cond):
        """Assemble MOSS Color/Depth concat channels (ComfyUI PR #17206) when ``video_embedder`` is widened."""
        channels = self.moss_extra_channels()
        if channels == 0:
            return image_cond, self.is_inpaint
        unet = self.forge_objects.unet
        slots = unet.model_options.get("transformer_options", {}).get(moss_control.CONCAT_SLOTS_KEY)
        cond, defaulted = moss_control.assemble_concat_condition(
            slots,
            x,
            channels=channels,
            step_percent=moss_control.current_step_percent(),
            fallback=image_cond if torch.is_tensor(image_cond) else None,
        )
        if getattr(self, "_moss_control_logged", None) != (channels, defaulted):
            self._moss_control_logged = (channels, defaulted)
            memory_management.logger.info(f"MOSS-Image control: {channels} extra input channels ({'zero/inactive' if defaulted else 'active color/depth'} concat)")
        return cond, True
