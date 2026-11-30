"""inpaint_only / inpaint_global_harmonious mark the masked pixels -1 (lllyasviel's inpaint
ControlNet); xinsir's union ControlNet ("repaint") takes them black, and on -1 it gave NaN in fp16
(the masked area came out black). A union ControlNet gets the masked pixels as 0; others keep -1."""

from types import SimpleNamespace

import pytest
import torch

from modules_forge import supported_controlnet


@pytest.mark.parametrize("union", [True, False])
def test_masked_pixels_reach_a_union_controlnet_black(monkeypatch, union):
    seen = {}
    monkeypatch.setattr(supported_controlnet, "apply_controlnet_advanced", lambda unet, controlnet, image_bchw, **kw: seen.setdefault("image", image_bchw) is not None and unet)
    model = SimpleNamespace(control_model=SimpleNamespace(control_add_embedding=object() if union else None))
    patcher = supported_controlnet.ControlNetPatcher(model)
    process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet="unet")))
    cond = torch.full((1, 3, 4, 4), 0.5)
    cond[..., :2, :2] = -1.0
    patcher.process_before_every_sampling(process, cond, None, control_type=[7])
    assert float(seen["image"].min()) == (0.0 if union else -1.0)
    assert float(cond.min()) == -1.0  # the unit's cached control is not changed
