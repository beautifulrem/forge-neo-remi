"""Nunchaku (SVDQuant) models: SVDQ Flux and Qwen-Image compose LoRAs themselves (a ``loras`` list on
the diffusion model); SVDQ Z-Image has no LoRA path. A LoRA on it is reported as not applied, and a
generation without LoRAs does not touch the missing list (it raised AttributeError on every model load)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="module")
def webui():
    from remi.testing import webui_state

    with webui_state() as state:
        yield state


@pytest.fixture
def networks(webui, monkeypatch):
    import networks

    monkeypatch.setattr(networks.dynamic_args, "nunchaku", True)
    return networks


def patcher(diffusion_model):
    return SimpleNamespace(model=SimpleNamespace(diffusion_model=diffusion_model))


def test_svdq_flux_and_qwen_take_the_lora(networks):
    unet = patcher(SimpleNamespace(loras=[]))
    out, _clip = networks.load_lora_for_models(unet, "clip", {}, 0.8, 1.0, filename="/loras/a.safetensors")
    assert out.model.diffusion_model.loras == [("/loras/a.safetensors", 0.8)]


def test_svdq_zimage_reports_the_lora_as_not_applied(networks):
    class NunchakuZImage2DModel:
        pass

    with pytest.raises(networks.LoraNotApplied, match="Nunchaku"):
        networks.load_lora_for_models(patcher(NunchakuZImage2DModel()), "clip", {}, 1.0, 1.0, filename="/loras/a.safetensors")


def test_no_lora_on_svdq_zimage_is_not_an_error(networks, monkeypatch):
    unet = patcher(SimpleNamespace())  # no ``loras``
    model = SimpleNamespace(current_lora_hash="something-else")
    model.forge_objects_original = SimpleNamespace(unet=unet, clip="clip")
    model.forge_objects = SimpleNamespace(unet=unet, clip="clip", shallow_copy=lambda: SimpleNamespace(unet=unet, clip="clip"))
    monkeypatch.setattr(networks.sd_models.model_data, "get_sd_model", lambda: model)
    monkeypatch.setattr(networks, "failed_networks", {})
    monkeypatch.setattr(networks, "loaded_networks", [])

    assert networks.load_networks([], [], []) == {}
