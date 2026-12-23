"""Regression tests for VAE decode GPU round-trip and single-chunk staging elimination."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from backend.diffusion_engine.base import ForgeDiffusionEngine
from backend.patcher.vae import VAE
from remi.testing import webui_state


def _make_stub_vae(output_device: torch.device) -> VAE:
    vae = object.__new__(VAE)
    vae.device = output_device
    vae.output_device = output_device
    vae.patcher = object()
    return vae


def test_run_batched_single_chunk_returns_output_without_extra_copy(monkeypatch):
    from backend import memory_management

    monkeypatch.setattr(memory_management, "load_models_gpu", lambda *a, **kw: None)
    monkeypatch.setattr(memory_management, "get_free_memory", lambda _dev: 1024 * 1024 * 1024)

    vae = _make_stub_vae(torch.device("cpu"))
    chunk_out = torch.randn(1, 3, 1, 16, 16, dtype=torch.float32)
    res = vae._run_batched(torch.randn(1, 16, 1, 2, 2), 1024.0, lambda _c: chunk_out, "oom")
    assert res is chunk_out
    assert res.dtype == torch.float32

    # Non-float32 chunk_fn output must still normalize to float32 on output_device.
    chunk_bf16 = chunk_out.to(torch.bfloat16)
    res_bf16 = vae._run_batched(torch.randn(1, 16, 1, 2, 2), 1024.0, lambda _c: chunk_bf16, "oom")
    assert res_bf16.dtype == torch.float32
    assert torch.equal(res_bf16, chunk_bf16.float())


def test_run_batched_multi_chunk_preserves_batch_order_and_oom_fallback(monkeypatch):
    from backend import memory_management

    monkeypatch.setattr(memory_management, "load_models_gpu", lambda *a, **kw: None)
    monkeypatch.setattr(memory_management, "get_free_memory", lambda _dev: 2048)

    vae = _make_stub_vae(torch.device("cpu"))
    batch = torch.arange(5, dtype=torch.float32).view(5, 1, 1, 1).expand(5, 3, 2, 2).clone()
    calls: list[int] = []

    def chunk_fn(c: torch.Tensor) -> torch.Tensor:
        calls.append(c.shape[0])
        return c * 2.0

    res = vae._run_batched(batch, 1024.0, chunk_fn, "oom")
    assert calls == [2, 2, 1]
    assert torch.equal(res, batch * 2.0)

    emptied: list[bool] = []
    monkeypatch.setattr(memory_management, "is_oom", lambda exc: isinstance(exc, MemoryError))
    monkeypatch.setattr(memory_management, "soft_empty_cache", lambda: emptied.append(True))
    res_oom = vae._run_batched(batch, 1024.0, lambda _c: (_ for _ in ()).throw(MemoryError("oom")), "oom")
    assert res_oom is None
    assert emptied == [True]


def test_decode_first_stage_target_device_avoids_roundtrip_and_preserves_dtype():
    engine = object.__new__(ForgeDiffusionEngine)
    engine.is_wan = True
    decoded_cpu = torch.linspace(0.0, 1.0, 1 * 1 * 8 * 8 * 3, dtype=torch.float32).view(1, 1, 8, 8, 3)

    class _StubFirstStage:
        def process_out(self, x):
            return x

    class _StubVae:
        first_stage_model = _StubFirstStage()

        def decode(self, _x):
            return decoded_cpu.clone()

    engine.forge_objects = SimpleNamespace(vae=_StubVae())

    x_bf16 = torch.zeros(1, 16, 1, 1, 1, dtype=torch.bfloat16)
    out = engine.decode_first_stage(x_bf16, target_device=torch.device("cpu"))
    assert out.device.type == "cpu"
    assert out.dtype == torch.bfloat16
    expected = decoded_cpu.clone().movedim(-1, 2).mul_(2.0).sub_(1.0).to(dtype=torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))

    x_fp32 = torch.zeros(1, 16, 1, 1, 1, dtype=torch.float32)
    out_default = engine.decode_first_stage(x_fp32)
    assert out_default.device == x_fp32.device and out_default.dtype == torch.float32

    if torch.backends.mps.is_available():
        x_mps = torch.zeros(1, 16, 1, 1, 1, device="mps", dtype=torch.float32)
        out_cpu = engine.decode_first_stage(x_mps, target_device=torch.device("cpu"))
        assert out_cpu.device.type == "cpu"
        assert out_cpu.dtype == torch.float32
        out_mps = engine.decode_first_stage(x_mps)
        assert out_mps.device.type == "mps"
        assert torch.equal(out_cpu, out_mps.cpu())


def test_decode_latent_batch_threads_target_device_and_handles_legacy_mocks(monkeypatch):
    seen: list[tuple[torch.device | None, bool]] = []

    class _NewModel:
        def decode_first_stage(self, x, *, target_device=None):
            seen.append((target_device, True))
            return torch.zeros(1, 3, 4, 4, device=target_device or x.device, dtype=x.dtype)

    class _LegacyModel:
        def decode_first_stage(self, x):
            seen.append((None, False))
            return torch.zeros(1, 3, 4, 4, device=x.device, dtype=x.dtype)

    with webui_state(), monkeypatch.context() as mp:
        from modules import processing, sd_samplers_common, shared

        mp.setattr(shared, "state", SimpleNamespace(interrupted=False), raising=False)
        mp.setitem(sd_samplers_common.opts.data, "sd_vae_decode_method", "Full")
        batch = torch.zeros(1, 4, 1, 1, dtype=torch.float32)

        out_new = processing.decode_latent_batch(_NewModel(), batch, target_device=torch.device("cpu"))
        assert len(out_new) == 1 and out_new[0].device.type == "cpu"
        assert seen[-1] == (torch.device("cpu"), True)

        out_legacy = processing.decode_latent_batch(_LegacyModel(), batch, target_device=torch.device("cpu"))
        assert len(out_legacy) == 1 and out_legacy[0].device.type == "cpu"
        assert seen[-1] == (None, False)

        mp.setattr(processing, "decode_first_stage", lambda _m, x: torch.ones(1, 3, 4, 4, dtype=x.dtype))
        out_patched = processing.decode_latent_batch(_NewModel(), batch, target_device=torch.device("cpu"))
        assert len(out_patched) == 1 and torch.equal(out_patched[0], torch.ones(3, 4, 4))
