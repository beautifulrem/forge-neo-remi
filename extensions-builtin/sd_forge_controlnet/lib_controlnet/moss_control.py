"""Remi: MOSS-Image spatial control through ControlNet units with Model "None".

- When a Color/Depth concat control LoRA (``moss_image_color_depth_control``) is
  active via ``<lora:...>`` (widening ``video_embedder`` from 128 to 384 channels),
  Depth preprocessors feed the Depth slot and Color / ``None`` preprocessors feed
  the Color slot; two units drive Color + Depth simultaneously with independent
  weights and guidance step windows.
- When standard 128-channel MOSS is active (e.g. with a ``thedeoxen`` Canny /
  Depth / Pose / Normal / Lineart / Scribble / Segmentation Control LoRA), the
  preprocessed control map is encoded with MOSS's VAE and attached as a scoped
  MOSS Control Reference Latent for the sampling pass.
"""

from __future__ import annotations

from backend.nn import moss_control
from modules_forge.supported_controlnet import ControlModelPatcher

MODEL_LABEL = "MOSS-Image Control (built in)"


def takes_control_unit(sd_model) -> bool:
    """True when ``sd_model`` is a MOSS-Image diffusion engine."""

    return bool(getattr(sd_model, "is_moss_engine", False)) and callable(getattr(sd_model, "control_latent", None))


class MossControlPatcher(ControlModelPatcher):
    def __init__(self) -> None:
        super().__init__()
        self._preprocessor_name: str | None = None

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        self._preprocessor_name = getattr(getattr(params, "preprocessor", None), "name", None)

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        unit = kwargs.get("unit")
        weight = float(getattr(unit, "weight", self.strength)) if unit is not None else float(self.strength)
        start = float(getattr(unit, "guidance_start", self.start_percent)) if unit is not None else float(self.start_percent)
        end = float(getattr(unit, "guidance_end", self.end_percent)) if unit is not None else float(self.end_percent)
        preproc = self._preprocessor_name or getattr(unit, "module", None)
        moss_control.attach_moss_control_unit(
            process,
            cond,
            strength=weight,
            start_percent=start,
            end_percent=end,
            preprocessor_name=preproc,
        )
