"""Remi: FLUX.1 Depth / Canny [dev] (full models, or FLUX.1 [dev] with the Depth / Canny LoRA) take their
control image through a ControlNet unit whose Model is "None": the unit's preprocessor (depth, canny, or
"None" for a ready map) makes the control image, and this patcher hands its VAE latent to the sampler as
the concat condition (``UnetPatcher.extra_concat_condition``; backend/nn/flux_tools.py). There is no
separate control model: the control image is an input of the transformer itself."""

from __future__ import annotations

import torch

from backend.nn import flux_tools
from modules_forge.supported_controlnet import ControlModelPatcher

MODEL_LABEL = "FLUX.1 Depth / Canny (built in)"


def takes_control_unit(sd_model) -> bool:
    """A FLUX.1 engine other than Fill: a Depth / Canny model, or FLUX.1 [dev] that a control LoRA may widen
    later (LoRAs are applied after the units are set up, so the channel count is checked at sampling)."""
    if not callable(getattr(sd_model, "flux_extra_channels", None)):
        return False
    try:
        return sd_model.flux_extra_channels() != flux_tools.FILL_CHANNELS
    except Exception:  # noqa: BLE001
        return False


class FluxConcatControlPatcher(ControlModelPatcher):
    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        from lib_controlnet.logging import logger

        sd_model = process.sd_model
        channels = sd_model.flux_extra_channels()
        unit = kwargs.get("unit")
        comment = getattr(process, "comment", None)
        if channels != flux_tools.CONTROL_CHANNELS:
            # The unit does not run: no traceback (the script runner would log one and carry on), its
            # "ControlNet N" leaves the infotext, and the note reaches the UI and the API job's warnings
            note = 'A ControlNet unit with Model "None" gives FLUX.1 Depth / Canny their control image, but the loaded model takes none: load FLUX.1-Depth-dev / FLUX.1-Canny-dev, or add the FLUX.1-Depth-dev-lora / FLUX.1-Canny-dev-lora LoRA to the prompt, or pick a ControlNet model.'
            if callable(comment):
                comment(note)
            if (index := getattr(unit, "_idx", None)) is not None:
                from lib_controlnet.infotext import Infotext

                process.extra_generation_params.pop(Infotext.unit_prefix(index), None)
            logger.warning(note)
            return
        if not isinstance(cond, torch.Tensor):
            raise ValueError("FLUX.1 Depth / Canny need an image from the unit's preprocessor")
        if unit is not None and (float(unit.weight) != 1.0 or float(unit.guidance_start) != 0.0 or float(unit.guidance_end) != 1.0):
            note = "FLUX.1 Depth / Canny: the control image is an input of the model, so the unit's Control Weight and Starting / Ending Control Step have no effect."
            if callable(comment):
                comment(note)
        latent = sd_model.control_latent(cond[:, :3])
        unet = sd_model.forge_objects.unet.clone()
        unet.extra_concat_condition = latent
        sd_model.forge_objects.unet = unet
        logger.info(f"FLUX.1 control image: {tuple(cond.shape[-2:])} -> latent {tuple(latent.shape)}, img_in takes {channels} extra channels")
