"""JoyCaption picks the device it can run on (CUDA, Apple MPS, CPU) and a dtype
that device runs natively; 4/8-bit loading is CUDA-only."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location("jc_model_under_test", Path(__file__).resolve().parents[1] / "joycaption_lib" / "model.py")
jcm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jcm)


class _FakeModel:
    def __init__(self, kwargs):
        self.kwargs = kwargs

    def eval(self):
        return self


def _fake_transformers(seen):
    def from_pretrained(_path, **kwargs):
        seen.update(kwargs)
        return _FakeModel(kwargs)

    return types.SimpleNamespace(
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda _path: object()),
        LlavaForConditionalGeneration=types.SimpleNamespace(from_pretrained=from_pretrained),
    )


@pytest.fixture
def engine(monkeypatch):
    def make(*, cuda=False, mps=False, bf16_native=True, macos14=True):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: bf16_native or including_emulation)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda major, minor: macos14)
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
        seen = {}
        monkeypatch.setattr(jcm, "_lazy_imports", lambda: (torch, _fake_transformers(seen)))
        monkeypatch.setattr(jcm, "ensure_model_downloaded", lambda _print: Path("/nowhere"))
        return jcm.JoyCaptionEngine(), seen

    return make


@pytest.mark.parametrize(
    ("flags", "device", "dtype", "device_map"),
    [
        ({"cuda": True}, "cuda", torch.bfloat16, {"": 0}),
        ({"cuda": True, "bf16_native": False}, "cuda", torch.bfloat16, {"": 0}),  # T4 / V100: emulated bf16, as before
        ({"mps": True}, "mps", torch.bfloat16, {"": "mps"}),
        ({"mps": True, "macos14": False}, "mps", torch.float16, {"": "mps"}),
        ({}, "cpu", torch.bfloat16, {"": "cpu"}),
    ],
)
def test_full_precision_loads_on_the_available_device(engine, flags, device, dtype, device_map):
    eng, seen = engine(**flags)
    assert eng.device == device
    eng.load("bf16", progress_print=lambda *_: None)
    assert seen["dtype"] is dtype
    assert seen["device_map"] == device_map
    assert eng.input_dtype is dtype
    eng.unload()
    assert eng.input_dtype is None


@pytest.mark.parametrize("quant", ["int8", "nf4"])
def test_bitsandbytes_loading_outside_cuda_says_why(engine, quant):
    eng, _ = engine(mps=True)
    with pytest.raises(RuntimeError, match="NVIDIA"):
        eng.load(quant, progress_print=lambda *_: None)
    assert not eng.is_loaded() or eng.loaded_quant != quant
