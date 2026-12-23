"""Regression tests for direct eager CUDA comfy-kitchen dispatch in Anima."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from backend.nn import anima


class _FakeRegistry:
    def __init__(self, cuda_mod, *, priority=None, capabilities=None, disabled=None, min_cc=None, cc=(8, 9)):
        self._backends = {"cuda": cuda_mod, "eager": SimpleNamespace()}
        self._priority = list(priority or ["ascend", "cuda", "triton", "eager"])
        self._capabilities = capabilities or {
            "cuda": {"adaln", "rms_rope_split_half"},
            "eager": {"adaln", "rms_rope_split_half"},
        }
        self._disabled = set(disabled or ())
        self._thread_local = threading.local()
        self._min_cc = min_cc
        self._compute_capability = cc

    def is_available(self, name: str) -> bool:
        return name in self._backends and name not in self._disabled

    def get_constraints(self, backend_name: str, func_name: str):
        if backend_name == "cuda" and self._min_cc is not None:
            return SimpleNamespace(min_compute_capability=self._min_cc)
        return SimpleNamespace(min_compute_capability=None)


class _TensorSub(torch.Tensor):
    pass


def test_direct_backend_selection_and_guards(monkeypatch):
    fake_cuda = SimpleNamespace(
        adaln=lambda x, s, sh, eps: x,
        rms_rope_split_half=lambda q, k, f, qs, ks, eps: (q, k),
        _C=SimpleNamespace(rms_rope=object()),
    )
    reg = _FakeRegistry(fake_cuda)
    monkeypatch.setattr(anima, "ck", SimpleNamespace(registry=reg))

    with torch.no_grad():
        assert anima._direct_cuda_ck_backend("adaln") is fake_cuda
        assert anima._direct_cuda_ck_backend("rms_rope_split_half") is fake_cuda

        monkeypatch.setenv("REMI_CK_DIRECT_DISPATCH", "0")
        assert anima._direct_cuda_ck_backend("adaln") is None
        monkeypatch.delenv("REMI_CK_DIRECT_DISPATCH", raising=False)

        with torch.enable_grad():
            assert anima._direct_cuda_ck_backend("adaln") is None

        reg._thread_local.backend_override = "eager"
        assert anima._direct_cuda_ck_backend("adaln") is None
        reg._thread_local.backend_override = None

        reg._disabled.add("cuda")
        assert anima._direct_cuda_ck_backend("adaln") is None
        reg._disabled.remove("cuda")

        reg._priority = ["eager", "cuda"]
        assert anima._direct_cuda_ck_backend("adaln") is None
        reg._priority = ["ascend", "cuda", "triton", "eager"]

        reg._min_cc = (9, 0)
        assert anima._direct_cuda_ck_backend("adaln") is None
        reg._min_cc = (8, 0)
        assert anima._direct_cuda_ck_backend("adaln") is fake_cuda

        # Missing internal registry attributes degrade cleanly to None.
        monkeypatch.setattr(anima, "ck", SimpleNamespace(registry=SimpleNamespace()))
        assert anima._direct_cuda_ck_backend("adaln") is None


def test_non_cuda_and_subclass_fall_back():
    with torch.no_grad():
        x = torch.randn(1, 4, 128, dtype=torch.bfloat16)
        s = torch.randn(1, 1, 128, dtype=torch.bfloat16)
        assert anima._try_direct_cuda_adaln(x, s, s, 1e-6) is None

        sub = x.as_subclass(_TensorSub)
        assert anima._try_direct_cuda_adaln(sub, s, s, 1e-6) is None

        q = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
        freqs = torch.randn(1, 4, 1, 32, 2, 2, dtype=torch.float32)
        qs = torch.ones(64, dtype=torch.bfloat16)
        assert anima._try_direct_cuda_rms_rope_split_half(q, k, freqs, qs, qs, 1e-6) is None
        assert anima._cuda_rms_rope_shapes_valid(q, k, freqs, qs, qs) is True
        assert anima._cuda_rms_rope_shapes_valid(q[..., :48], k[..., :48], torch.randn(1, 4, 1, 24, 2, 2), torch.ones(48), torch.ones(48)) is False
        assert anima._cuda_rms_rope_shapes_valid(q, k[:, :2], freqs, qs, qs) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_direct_dispatch_bitwise_matches_ck(monkeypatch):
    dev = torch.device("cuda")
    torch.manual_seed(5)
    with torch.no_grad():
        x = torch.randn(1, 1, 16, 16, 256, device=dev, dtype=torch.bfloat16)
        scale = torch.randn(1, 1, 1, 1, 256, device=dev, dtype=torch.bfloat16)
        shift = torch.randn(1, 1, 1, 1, 256, device=dev, dtype=torch.bfloat16)
        ln = torch.nn.LayerNorm(256, elementwise_affine=False, eps=1e-6)
        monkeypatch.setenv("REMI_CK_DIRECT_DISPATCH", "0")
        y_ref = anima._fn(x, ln, scale, shift)
        monkeypatch.setenv("REMI_CK_DIRECT_DISPATCH", "1")
        y_fast = anima._fn(x, ln, scale, shift)
        assert torch.equal(y_fast.view(torch.int16), y_ref.view(torch.int16))

        q = torch.randn(1, 64, 4, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, 64, 4, 128, device=dev, dtype=torch.bfloat16)
        freqs = torch.randn(1, 64, 1, 64, 2, 2, device=dev, dtype=torch.float32)
        qs = torch.randn(128, device=dev, dtype=torch.bfloat16)
        ks = torch.randn(128, device=dev, dtype=torch.bfloat16)
        rq, rk = anima.ck.rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)
        res = anima._try_direct_cuda_rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)
        if anima._direct_cuda_ck_backend("rms_rope_split_half") is not None:
            assert res is not None
            assert torch.equal(res[0].view(torch.int16), rq.view(torch.int16))
            assert torch.equal(res[1].view(torch.int16), rk.view(torch.int16))
