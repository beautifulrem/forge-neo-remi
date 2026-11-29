from backend import memory_management
from backend.patcher.unet import UnetPatcher
from modules import scripts
from remi import ui


class NeverOOMForForge(scripts.Script):
    sorting_priority = 18

    def title(self):
        return "Never OOM Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def params(self, is_img2img):
        return ui.Section(
            self.title(),
            ui.Toggle("unet_enabled", False, label="Enabled for UNet (always offload)"),
            ui.Toggle("vae_enabled", False, label="Enabled for VAE (always tiled)"),
        )

    def setup(self, p, unet_enabled: bool, vae_enabled: bool):

        if unet_enabled:
            memory_management.logger.info("[NeverOOM] Enabled for UNet (always offload)")
        if vae_enabled:
            memory_management.logger.info("[NeverOOM] Enabled for VAE (always tiled)")

        # The switch the loaded UNet was loaded under: a global, while each tab
        # (txt2img, img2img; the API shares them) has its own script instance
        unet_changed = memory_management.UNET_ALWAYS_OFFLOAD != unet_enabled
        memory_management.UNET_ALWAYS_OFFLOAD = unet_enabled
        memory_management.VAE_ALWAYS_TILED = vae_enabled

        if unet_changed:
            idx = None

            for i, loaded_models in enumerate(memory_management.current_loaded_models):
                if isinstance(loaded_models.model, UnetPatcher):
                    idx = i
                    break

            if idx is not None:
                mdl: memory_management.LoadedModel = memory_management.current_loaded_models.pop(idx)
                mdl.model_unload()
                del mdl
