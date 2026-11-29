"""The per-block presets of the DiT families registered on demand by
``backend.nn.dit_capabilities_ext``: every registered preset offered once by
the panel, each installed only on its engine, and the Z-Image and ERNIE-Image
layers traced by real Dynamo (CPU, a counting backend instead of Inductor) on
tiny nets with more layers than Dynamo's default recompile limit, matching
the eager output. (The Bria Fibo 2.0 net is being replaced; its compile test
lives with it.)"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch._dynamo
from torch._dynamo.testing import CompileCounter

sys.argv = sys.argv[:1]
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anima_block_compile import _COMPILED_BLOCKS_KEY, _FAILED_KEY, AnimaBlockCompileManager, _block_list  # noqa: E402

from backend import memory_management, operations  # noqa: E402
from backend.args import dynamic_args  # noqa: E402
from backend.nn.dit_registry import capability_for_compile_preset, per_block_compile_presets  # noqa: E402
from remi.testing import extended_dit_capabilities  # noqa: E402

SCRIPT = ROOT / "scripts" / "compile.py"
SPEC = importlib.util.spec_from_file_location("forge_compile_ext_presets_under_test", SCRIPT)
compile_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compile_script)

_LAYERS = 10  # more than Dynamo's default recompile limit (8): one graph per layer would fall back

# preset -> the engine's flag
_EXT_PRESETS = {
    "Z-Image per-block": "is_zimage_engine",
    "ERNIE-Image per-block": "is_ernie_engine",
    "Fibo-2.0 per-block": "is_fibo_engine",
}


@pytest.fixture(autouse=True)
def _registered():
    with extended_dit_capabilities():
        yield


def test_every_registered_per_block_preset_is_offered_once_with_help():
    presets = compile_script.PRESETS
    registered = per_block_compile_presets()
    for name in _EXT_PRESETS:
        assert name in registered
    assert tuple(compile_script._PER_BLOCK_PRESETS) == registered
    for name in registered:
        assert presets.count(name) == 1, name
        assert f"- **{name}:**" in compile_script.PRESET_HELP, name
    assert len(set(presets)) == len(presets)
    assert presets[:2] == ("Automatic", "Disable")
    assert presets[2 : 2 + len(registered)] == registered


class _Process:
    def __init__(self, kmodel, flag=None):
        unet = SimpleNamespace(model=kmodel)
        self.sd_model = SimpleNamespace(forge_objects=SimpleNamespace(unet=unet), **({flag: True} if flag else {}))
        self.extra_generation_params = {}


def _script():
    # __init__ only sets global dynamo options; keep them untouched for other tests.
    return compile_script.TorchCompileForForge.__new__(compile_script.TorchCompileForForge)


@pytest.mark.parametrize("preset", list(_EXT_PRESETS))
def test_ext_per_block_preset_installs_only_on_its_engine(preset):
    flag = _EXT_PRESETS[preset]
    cap = capability_for_compile_preset(preset)
    attr = cap.block_attr
    kmodel = SimpleNamespace(diffusion_model=SimpleNamespace(**{attr: torch.nn.ModuleList([torch.nn.Identity()])}), apply_model=lambda value: value)
    script = _script()

    other = _Process(kmodel, "is_anima_engine")
    script.process_batch(other, preset)
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert other.extra_generation_params["Torch compile"] == cap.non_matching_engine_reason
    assert cap.non_matching_engine_reason.startswith(f"{preset} ignored: non-")

    script.process_batch(_Process(kmodel, flag), preset)
    assert AnimaBlockCompileManager.is_installed(kmodel)
    assert getattr(kmodel, compile_script._COMPILE_CONFIG_KEY) == preset

    later = _Process(kmodel, flag)
    script.process_batch(later, "Automatic")
    assert AnimaBlockCompileManager.is_installed(kmodel)
    assert later.extra_generation_params == {}

    script.process_batch(_Process(kmodel, flag), "Disable")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert getattr(kmodel, compile_script._COMPILE_CONFIG_KEY, None) is None


def test_an_unknown_preset_compiles_nothing():
    kmodel = SimpleNamespace(diffusion_model=SimpleNamespace(), apply_model=lambda value: value)
    _script().process_batch(_Process(kmodel), "no-such-preset")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert getattr(kmodel, compile_script._COMPILE_CONFIG_KEY, None) is None


# region Real Dynamo on tiny nets


def _randomize(model):
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return model.eval()


def _forge_ops():
    return operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True)


def _zimage():
    from backend.nn.lumina import NextDiT

    dim, heads = 32, 2
    head_dim = dim // heads
    with _forge_ops():
        model = NextDiT(
            patch_size=2,
            in_channels=4,
            dim=dim,
            n_layers=_LAYERS,
            n_refiner_layers=1,
            n_heads=heads,
            multiple_of=8,
            ffn_dim_multiplier=2.0,
            qk_norm=True,
            cap_feat_dim=16,
            axes_dims=(head_dim // 4, head_dim // 2 - head_dim // 4, head_dim // 2),
            z_image_modulation=True,
        )
    return _randomize(model)


def _ernie():
    from backend.nn.ernie import ErnieImageModel

    hidden, heads = 32, 2
    head_dim = hidden // heads
    a0 = head_dim // 4
    a1 = (head_dim - a0) // 2
    with _forge_ops():
        model = ErnieImageModel(
            hidden_size=hidden,
            num_attention_heads=heads,
            num_layers=_LAYERS,
            ffn_hidden_size=hidden * 2,
            in_channels=8,
            out_channels=8,
            patch_size=1,
            text_in_dim=16,
            rope_theta=256,
            rope_axes_dim=(a0, a1, head_dim - a0 - a1),
        )
    return _randomize(model)


def _inputs(name, seed, batch=2, size=8):
    generator = torch.Generator().manual_seed(seed)
    channels = 4 if name == "zimage" else 8
    x = torch.randn(batch, channels, size, size, generator=generator)
    t = torch.rand(batch, generator=generator)
    if name == "ernie":
        t = t * 1000
    return x, t, torch.randn(batch, 5, 16, generator=generator)


_NETS = {"zimage": ("Z-Image per-block", _zimage), "ernie": ("ERNIE-Image per-block", _ernie)}


class _CountingBackend(CompileCounter):
    """Counts compiled frames (``frame_count``) and runs of compiled graphs (``runs``)."""

    def __init__(self):
        super().__init__()
        self.runs = 0

    def __call__(self, gm, example_inputs):
        forward = super().__call__(gm, example_inputs)

        def run(*args):
            self.runs += 1
            return forward(*args)

        return run


class _KModel:
    def __init__(self, diffusion_model):
        self.diffusion_model = diffusion_model

    def apply_model(self, x, t, context, transformer_options=None):
        return self.diffusion_model(x, t, context, transformer_options={} if transformer_options is None else transformer_options)


@pytest.fixture
def _dynamo(monkeypatch):
    torch._dynamo.reset()
    # platform.mac_ver() (attention's upcast check on macOS) stats a file,
    # which Dynamo cannot trace: pin it so the graph is the same everywhere.
    mac_version = memory_management.mac_version()
    with patch.object(memory_management, "mac_version", lambda: mac_version):
        monkeypatch.setattr(dynamic_args, "zimage", False, raising=False)
        monkeypatch.setattr(dynamic_args, "ref_latents", [], raising=False)
        yield
    torch._dynamo.reset()


@pytest.mark.parametrize("name", list(_NETS))
def test_compiled_layers_match_eager(name, _dynamo):
    preset, build = _NETS[name]
    model = build()
    blocks = getattr(model, capability_for_compile_preset(preset).block_attr)
    assert _block_list(model) is blocks and len(blocks) == _LAYERS

    kmodel = _KModel(model)
    backend = _CountingBackend()
    fallbacks = []
    # The preset's own config (scripts/compile.py), with a counting backend instead of Inductor.
    config = {**compile_script.block_compile_config(compile_script.skip_torch_compile_dict), "backend": backend}
    AnimaBlockCompileManager.install(kmodel, config, on_fallback=fallbacks.append)

    with torch.inference_mode():
        for step, (batch, size) in enumerate(((2, 8), (2, 8), (1, 8), (2, 12))):
            x, t, context = _inputs(name, step, batch, size)
            eager = model(x, t, context, transformer_options={})
            runs = backend.runs
            compiled = kmodel.apply_model(x, t, context, transformer_options={"block_index": -1})
            torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-5)
            assert backend.runs - runs == _LAYERS, (name, step)  # every layer ran one compiled graph: no graph breaks

    assert fallbacks == []
    assert not getattr(kmodel, _FAILED_KEY, False)
    assert AnimaBlockCompileManager.fallback_reason(kmodel) is None
    assert len(getattr(kmodel, _COMPILED_BLOCKS_KEY)) == _LAYERS
    assert 0 < backend.frame_count <= 8  # the layers share their graphs: no per-layer recompiles
    assert all(type(block).__name__ != "OptimizedModule" for block in blocks)  # originals restored


# endregion
