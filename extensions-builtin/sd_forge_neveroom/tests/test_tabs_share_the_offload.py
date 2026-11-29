"""The UNet offload switch is one global (memory_management), but the WebUI
builds one script instance per tab (txt2img and img2img runners, which the
API shares): whether the loaded UNet must be reloaded is read from that
global, not from the instance's own last value."""

from pathlib import Path

import pytest
import remi_port_harness as harness

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "forge_never_oom.py"


@pytest.fixture(scope="module")
def never_oom():
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(SCRIPT, "never_oom_tabs_under_test")


class _UnetPatcher:
    pass


class _Loaded:
    def __init__(self, model):
        self.model = model
        self.unloaded = False

    def model_unload(self):
        self.unloaded = True


@pytest.fixture
def memory(never_oom, monkeypatch):
    memory = never_oom.memory_management
    monkeypatch.setattr(memory, "UNET_ALWAYS_OFFLOAD", False, raising=False)
    monkeypatch.setattr(memory, "VAE_ALWAYS_TILED", False, raising=False)
    monkeypatch.setattr(memory, "current_loaded_models", [])
    monkeypatch.setattr(never_oom, "UnetPatcher", _UnetPatcher)  # a real one needs a model
    return memory


def _generate(never_oom, memory, script, unet_enabled):
    """One generation on ``script``'s tab with the UNet loaded as before;
    whether setup unloaded it (it then loads again under the new switch)."""

    loaded = _Loaded(_UnetPatcher())
    memory.current_loaded_models[:] = [loaded]
    script.setup(None, unet_enabled, False)
    assert memory.UNET_ALWAYS_OFFLOAD is unet_enabled
    return loaded.unloaded and loaded not in memory.current_loaded_models


def test_switching_tabs_reloads_the_unet_when_the_switch_differs(never_oom, memory):
    txt2img, img2img = never_oom.NeverOOMForForge(), never_oom.NeverOOMForForge()
    assert _generate(never_oom, memory, txt2img, True)  # offload on: reload offloaded
    # img2img with it off: the UNet still sits offloaded from txt2img
    assert _generate(never_oom, memory, img2img, False)
    assert not _generate(never_oom, memory, img2img, False)  # unchanged: kept
    assert _generate(never_oom, memory, txt2img, True)  # txt2img's own last value was already True
    assert not _generate(never_oom, memory, img2img, True)  # loaded offloaded already: kept
