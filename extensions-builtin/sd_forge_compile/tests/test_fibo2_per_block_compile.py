"""The "Fibo-2.0 per-block" preset on a tiny released-layout Bria Fibo 2.0 net
(``backend.nn.fibo2.Fibo2Transformer``): its ``layers`` (plain and injection
blocks) traced by real Dynamo on the CPU with a counting backend instead of
Inductor, matching the eager output with and without images to edit."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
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
from backend.nn.dit_registry import capability_for_compile_preset  # noqa: E402
from remi.testing import extended_dit_capabilities  # noqa: E402

SCRIPT = ROOT / "scripts" / "compile.py"
SPEC = importlib.util.spec_from_file_location("forge_compile_fibo2_under_test", SCRIPT)
compile_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compile_script)

PRESET = "Fibo-2.0 per-block"
_LAYERS = 10  # more than Dynamo's default recompile limit (8): one graph per layer would fall back
_INJECTION = (2, 6)


@pytest.fixture(autouse=True)
def _registered():
    with extended_dit_capabilities():
        yield


def _fibo2():
    from backend.nn.fibo2 import Fibo2Transformer

    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        model = Fibo2Transformer(in_channels=16, dim=128, n_heads=1, n_layers=_LAYERS, n_refiner_layers=1, injection_layers=_INJECTION, cap_feat_dim=16, perceiver_layers=1, max_gist_tokens=8, ffn_dim=64)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return model.eval()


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

    def apply_model(self, x, t, context, transformer_options=None, **kwargs):
        return self.diffusion_model(x, t, context, transformer_options={} if transformer_options is None else transformer_options, **kwargs)


@pytest.fixture
def _dynamo(monkeypatch):
    torch._dynamo.reset()
    mac_version = memory_management.mac_version()
    with patch.object(memory_management, "mac_version", lambda: mac_version):
        monkeypatch.setattr(dynamic_args, "ref_latents", [], raising=False)
        yield
    torch._dynamo.reset()


def test_preset_compiles_the_released_layers(_dynamo):
    cap = capability_for_compile_preset(PRESET)
    assert cap is not None and cap.name == "fibo" and cap.block_attr == "layers"
    model = _fibo2()
    assert _block_list(model) is model.layers and len(model.layers) == _LAYERS
    assert cap.block_linear_filter("layers.0.attention.qkv.weight") and cap.block_linear_filter("perceiver.layers.0.ffn.w13.weight")
    assert cap.int8_convrot_filter("layers.2.cross_attention.to_kv.weight") and not cap.int8_convrot_filter("x_embedder.weight")
    assert "perceiver.latent_queries" in cap.sensitive_prefixes and "t_embedder." in cap.sensitive_prefixes

    kmodel = _KModel(model)
    backend = _CountingBackend()
    fallbacks = []
    config = {**compile_script.block_compile_config(compile_script.skip_torch_compile_dict), "backend": backend}
    AnimaBlockCompileManager.install(kmodel, config, on_fallback=fallbacks.append)

    generator = torch.Generator().manual_seed(1)
    with torch.inference_mode():
        for step, (batch, size, refs) in enumerate(((2, 4, 0), (2, 4, 0), (1, 4, 0), (2, 4, 1))):
            x = torch.randn(batch, 16, size, size, generator=generator)
            t = torch.rand(batch, generator=generator)
            context = torch.randn(batch, 6, 16 * (1 + len(_INJECTION)), generator=generator)
            ref_latents = [torch.randn(1, 16, 2, 2, generator=generator) for _ in range(refs)]
            eager = model(x, t, context, ref_latents=ref_latents, transformer_options={})
            runs = backend.runs
            compiled = kmodel.apply_model(x, t, context, transformer_options={"block_index": -1}, ref_latents=ref_latents)
            torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-5)
            assert backend.runs - runs == _LAYERS, step  # every layer ran one compiled graph: no graph breaks

    assert fallbacks == []
    assert not getattr(kmodel, _FAILED_KEY, False)
    assert AnimaBlockCompileManager.fallback_reason(kmodel) is None
    assert len(getattr(kmodel, _COMPILED_BLOCKS_KEY)) == _LAYERS
    assert 0 < backend.frame_count <= 8  # plain and injection layers share their graphs
    assert all(type(block).__name__ != "OptimizedModule" for block in model.layers)
