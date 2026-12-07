import torch
from huggingface_guess import latent, model_list

from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.misc.context_windows import IndexListContextHandler
from backend.nn.vae import AutoencoderKLFlux2, IntegratedAutoencoderKL
from backend.nn.wan_vae import WanVAE
from backend.text_processing.pid_engine import Gemma22BITEngine
from modules.shared import opts


class PiD(ForgeDiffusionEngine):
    matched_guesses = [model_list.PiD]
    _primary_text_engine_attr = "text_processing_engine_gemma"
    _ui_prompt_min_tokens = 300

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        ae: torch.nn.Module = huggingface_components["vae"]
        if is_wan := type(ae) is WanVAE:
            ae.latent_format = latent.Wan21()
        if is_flux2 := type(ae) is AutoencoderKLFlux2:
            ae.latent_format = latent.Flux2()
        if type(ae) is IntegratedAutoencoderKL:
            if ae.embed_dim == 4:
                ae.latent_format = latent.SDXL()
            if ae.embed_dim == 16:
                ae.latent_format = latent.Flux()

        self._init_single_encoder(estimated_config, huggingface_components, clip_key="gemma2", text_engine_cls=Gemma22BITEngine, text_engine_attr="text_processing_engine_gemma", vae_kwargs={"is_wan": is_wan, "is_flux2": is_flux2})
        self.use_shift = True
        dynamic_args.context_handler = IndexListContextHandler()

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        return self.text_processing_engine_gemma(prompt)

    @torch.inference_mode()
    def _validate(self, x: torch.Tensor):
        _, _, h, w = x.shape
        if h * w < 512 * 512:
            memory_management.logger.warning(f"Input Resolution ({w}x{h}) is too small, this may cause discoloration/artifacts...")
        if h * w > 2048 * 2048:
            memory_management.logger.warning(f"Input Resolution ({w}x{h}) is too large, this may cause discoloration/artifacts...")
        step: int = getattr(opts, "res_step", 64)
        h, w = round(h / step) * step, round(w / step) * step
        return torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear")

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        start_image = self._validate(x[:1]).movedim(1, -1).mul_(0.5).add_(0.5)
        sample = self.forge_objects.vae.encode(start_image)
        sample = self.forge_objects.vae.first_stage_model.process_in(sample).squeeze(2)
        dynamic_args.lq_latent[0] = sample.detach().clone()

        return sample

    @torch.inference_mode()
    def decode_first_stage(self, x):
        return x
