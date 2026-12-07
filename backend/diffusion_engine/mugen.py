from huggingface_guess import model_list

from backend.diffusion_engine.sdxl import StableDiffusionXL
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE


class Mugen(StableDiffusionXL):
    matched_guesses = [model_list.Mugen]

    def _build_vae(self, huggingface_components):
        return VAE(model=huggingface_components["vae"], is_mugen=True)

    def _build_unet(self, estimated_config, huggingface_components):
        k_predictor = self._get_predictor()
        self.use_shift = True
        return UnetPatcher.from_model(model=huggingface_components["unet"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)
