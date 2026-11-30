"""Remi: FLUX.1 Depth / Canny [dev] (and FLUX.1 [dev] with their LoRAs) take the control image of a
ControlNet unit whose Model is "None": the unit runs its preprocessor, then hands the image's latent to the
sampler as the concat condition (``extra_concat_condition``) on a cloned unet."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import remi_port_harness as harness
import torch

EXTENSION = Path(__file__).resolve().parents[1]
SCRIPT = EXTENSION / "scripts" / "controlnet.py"


@pytest.fixture(scope="module")
def cn():
    from remi.testing import webui_state

    with webui_state():
        import modules_forge.supported_preprocessor  # noqa: F401 - None and canny

        yield harness.load_script(SCRIPT, "controlnet_flux1_under_test")


class FakeUnet:
    def __init__(self):
        self.extra_concat_condition = None

    def clone(self):
        n = FakeUnet()
        n.extra_concat_condition = self.extra_concat_condition
        return n


def flux_engine(channels):
    unet = FakeUnet()
    encoded = []

    def control_latent(image):
        encoded.append(image)
        return torch.full((image.shape[0], 16, image.shape[2] // 8, image.shape[3] // 8), 0.25)

    return SimpleNamespace(flux_extra_channels=lambda: channels, control_latent=control_latent, forge_objects=SimpleNamespace(unet=unet), encoded=encoded, is_sdxl=False)


def test_model_none_units_route_to_the_flux_patcher_only_for_flux1_control(cn):
    from lib_controlnet import flux_tools

    assert flux_tools.takes_control_unit(flux_engine(16)) and flux_tools.takes_control_unit(flux_engine(0))  # a LoRA may widen [dev] later
    assert not flux_tools.takes_control_unit(flux_engine(80))  # Fill takes the img2img mask, not a unit
    assert not flux_tools.takes_control_unit(SimpleNamespace())  # SD, SDXL, other DiTs keep "select a model"


def test_the_patcher_sets_the_control_latent_on_a_cloned_unet(cn):
    from lib_controlnet import flux_tools

    engine = flux_engine(16)
    original = engine.forge_objects.unet
    notes = []
    p = SimpleNamespace(sd_model=engine, comment=notes.append)
    cond = torch.rand(2, 3, 64, 48)
    unit = SimpleNamespace(weight=1.0, guidance_start=0.0, guidance_end=1.0)
    flux_tools.FluxConcatControlPatcher().process_before_every_sampling(p, cond, None, unit=unit)
    assert engine.forge_objects.unet is not original and original.extra_concat_condition is None
    assert engine.forge_objects.unet.extra_concat_condition.shape == (2, 16, 8, 6)
    assert torch.equal(engine.encoded[0], cond) and notes == []

    flux_tools.FluxConcatControlPatcher().process_before_every_sampling(p, cond, None, unit=SimpleNamespace(weight=0.5, guidance_start=0.0, guidance_end=1.0))
    assert len(notes) == 1 and "no effect" in notes[0]


def test_the_patcher_refuses_a_model_without_control_channels(cn):
    from lib_controlnet import flux_tools

    notes = []
    engine = flux_engine(0)
    original = engine.forge_objects.unet
    p = SimpleNamespace(sd_model=engine, comment=notes.append, extra_generation_params={"ControlNet 0": "Module: canny, Model: None", "ControlNet 1": "kept"})
    unit = SimpleNamespace(_idx=0, weight=1.0, guidance_start=0.0, guidance_end=1.0)
    flux_tools.FluxConcatControlPatcher().process_before_every_sampling(p, torch.rand(1, 3, 16, 16), None, unit=unit)  # no exception
    assert len(notes) == 1 and "takes none" in notes[0] and "Depth-dev-lora" in notes[0]  # the UI and the API job's warnings
    assert p.extra_generation_params == {"ControlNet 1": "kept"}  # the unit did not run: not in the infotext
    assert engine.forge_objects.unet is original and engine.encoded == []


def test_a_canny_unit_with_model_none_runs_its_preprocessor_into_the_flux_patcher(cn, monkeypatch):
    from lib_controlnet import flux_tools, global_state
    from lib_controlnet.external_code import ControlNetUnit

    engine = flux_engine(16)
    script = cn.ControlNetForForgeOfficial()
    image = np.zeros((64, 64, 3), np.uint8)
    image[16:48, 16:48] = 255
    monkeypatch.setattr(script, "get_input_data", lambda p, unit, preprocessor, h, w: ([(image, None)], cn.external_code.resize_mode_from_value(unit.resize_mode)))
    p = SimpleNamespace(sd_model=engine, width=64, height=64, batch_size=1, seed=1, extra_result_images=[], comment=lambda note: None)
    monkeypatch.setattr(cn, "set_numpy_seed", lambda p: 1)
    assert "canny" in global_state.get_all_preprocessor_names()
    unit = ControlNetUnit(enabled=True, module="canny", model="None", image=None, processor_res=64, threshold_a=100, threshold_b=200, save_detected_map=False)
    params = cn.ControlNetCachedParameters()
    script.process_unit_after_click_generate(p, unit, params)
    assert isinstance(params.model, flux_tools.FluxConcatControlPatcher)
    assert params.control_cond.shape == (1, 3, 64, 64) and params.control_cond.max() == 1.0  # white edges

    script.process_unit_before_every_sampling(p, unit, params)
    assert engine.forge_objects.unet.extra_concat_condition.shape == (1, 16, 8, 8)

    # FLUX.1 [dev] without a control LoRA: the unit is set up (the LoRA is only applied later), then turned
    # down at sampling, and its "ControlNet 0" written by process() leaves the infotext
    from lib_controlnet.infotext import Infotext

    plain, notes = flux_engine(0), []
    p2 = SimpleNamespace(sd_model=plain, width=64, height=64, batch_size=1, seed=1, extra_result_images=[], comment=notes.append, extra_generation_params={})
    Infotext.write_infotext([unit], p2)
    unit._idx = 0
    assert "ControlNet 0" in p2.extra_generation_params
    params2 = cn.ControlNetCachedParameters()
    script.process_unit_after_click_generate(p2, unit, params2)
    script.process_unit_before_every_sampling(p2, unit, params2)
    assert "ControlNet 0" not in p2.extra_generation_params and len(notes) == 1 and plain.forge_objects.unet.extra_concat_condition is None

    sd15 = SimpleNamespace(is_sdxl=False)
    p.sd_model = sd15
    with pytest.raises(AssertionError, match="not selected any control model"):
        script.process_unit_after_click_generate(p, unit, cn.ControlNetCachedParameters())
