"""``backend.nn.svdq_deterministic``: the same seed gives the same SVDQuant image.

Nunchaku's W4A4 kernels sum the low-rank down projection across thread blocks with fp32 atomics, so
``lora_act`` (and every image after the next 4-bit quantization) changes from run to run: on an L40S
the same Z-Image seed differed by a mean 14.9/255 through Nunchaku's own ZImagePipeline, and the
fused qkv layer's ``lora_act`` differed in 90028 of 139264 entries between two calls on one input.
The stand-in kernels here keep that property (a packed layout, run-to-run noise on the sums) on CPU.
"""

import sys
import types

import pytest
import torch

from backend.nn import svdq_deterministic as det

RANK = 16
PAD = 256


def _slab_permutation(rank: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randperm(PAD * rank, generator=g)


class FakeKernels:
    """Packs [rows, rank] in 256-row slabs, each permuted (like the mma fragment layout), and adds
    order noise to sums that are not exact (as the atomics do)."""

    def __init__(self):
        self.noisy = True
        self.calls = 0

    def _pack(self, product: torch.Tensor) -> torch.Tensor:
        rows, rank = product.shape
        perm = _slab_permutation(rank)
        return product.reshape(rows // PAD, PAD * rank)[:, perm].reshape(rows, rank).contiguous()

    def _noise(self, product: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if not self.noisy:
            return product
        g = torch.Generator().manual_seed(self.calls)
        jitter = (torch.rand(product.shape, generator=g) - 0.5) * 1e-5 * product.abs().clamp_min(1)
        return product + torch.where(product == product.round(), torch.zeros_like(jitter), jitter)

    def quantize(self, input, output=None, oscales=None, lora_down=None, lora_act_out=None, smooth=None, act_unsigned=False, fuse_glu=False, fp4=False, pad_size=256, glu_chunk=False):
        rows = -(-input.shape[0] // pad_size) * pad_size
        if fuse_glu:
            up, gate = input.chunk(2, dim=-1) if glu_chunk else (input[:, 0::2], input[:, 1::2])
            input = (up.float() * torch.nn.functional.silu(gate.float())).to(input.dtype)
        product = torch.zeros(rows, lora_down.shape[1], dtype=torch.float32)
        product[: input.shape[0]] = input.float() @ lora_down.float()
        quantized = torch.zeros(rows, input.shape[1] // 2, dtype=torch.uint8)
        return quantized, torch.ones(input.shape[1] // 64, rows), self._pack(self._noise(product))

    def gemm(self, act, wgt, out=None, qout=None, ascales=None, wscales=None, oscales=None, lora_act_in=None, lora_up=None, lora_down=None, lora_act_out=None, bias=None, smooth_factor=None, fp4=False, alpha=None, wcscales=None):
        hidden = torch.nn.functional.gelu(act.float() @ wgt.float().t()).to(torch.bfloat16)
        if out is not None:
            out.copy_(hidden[: out.shape[0]])
        if lora_act_out is not None:
            lora_act_out.copy_(self._pack(self._noise(hidden.float() @ lora_down.float())))


@pytest.fixture
def kernels(monkeypatch):
    fake = FakeKernels()
    det._ORDER.clear()
    # packed lora_down is [in, rank]; unpacked is [rank, in]
    monkeypatch.setattr(det, "_ops", lambda: (fake.quantize, lambda w, down: w.t().contiguous(), lambda w, down: w.t().contiguous()))
    yield fake
    det._ORDER.clear()


def _truth(x, lora_down, rows):
    product = torch.zeros(rows, lora_down.shape[1])
    product[: x.shape[0]] = x.float() @ lora_down.float()
    return FakeKernels()._pack(product)


def test_the_stand_in_kernel_is_not_repeatable(kernels):
    x = torch.randn(300, 128).to(torch.bfloat16)
    down = torch.randn(128, RANK).to(torch.bfloat16)
    assert not torch.equal(kernels.quantize(x, lora_down=down)[2], kernels.quantize(x, lora_down=down)[2])


def test_the_packed_layout_is_read_from_the_kernel(kernels):
    order = det.lora_act_order(512, RANK, False, torch.bfloat16, torch.device("cpu"))
    product = torch.arange(512 * RANK, dtype=torch.float32).view(512, RANK)
    assert torch.equal(product.view(-1)[order].view(512, RANK), FakeKernels()._pack(product))
    # learnt once at 8192 rows; shorter buffers are its prefix
    assert det._ORDER[(RANK, False, torch.bfloat16, "cpu")].numel() == 8192 * RANK
    assert det.lora_act_order(1 << 17, RANK, False, torch.bfloat16, torch.device("cpu")) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rank", [256, 272, 416, 1056])
def test_the_layout_is_read_at_ranks_past_256(kernels, dtype, rank):
    # a Qwen-Image qkv layer with a rank-64 LoRA is 32 + 3 x 64 = 224; two such LoRAs make 416. One code
    # ``row * rank + r`` lost r past 256 in bf16 (8-bit mantissa) and overflowed fp16 from rank 256: the
    # generation failed with "not a permutation"
    order = det.lora_act_order(512, rank, False, dtype, torch.device("cpu"))
    product = torch.arange(512 * rank, dtype=torch.float64).view(512, rank)
    assert torch.equal(product.view(-1)[order].view(512, rank), FakeKernels()._pack(product))
    x = torch.randn(300, 64).to(dtype)
    down = torch.randn(64, rank).to(dtype)
    quantize = det.repeatable_quantize(kernels.quantize, lambda: True)
    first = quantize(x, lora_down=down, smooth=None, fp4=False, pad_size=256)[2]
    assert torch.equal(first, quantize(x, lora_down=down, smooth=None, fp4=False, pad_size=256)[2])
    assert torch.allclose(first, _truth(x, down, first.shape[0]), rtol=1e-4, atol=1e-3)


def test_quantize_is_repeatable_and_keeps_the_kernel_layout(kernels):
    quantize = det.repeatable_quantize(kernels.quantize, lambda: True)
    x = torch.randn(4096 + 77, 256).to(torch.bfloat16)
    down = torch.randn(256, RANK).to(torch.bfloat16)
    first = quantize(x, lora_down=down, smooth=None, fp4=False, pad_size=256)[2]
    second = quantize(x, lora_down=down, smooth=None, fp4=False, pad_size=256)[2]
    assert torch.equal(first, second)
    assert torch.allclose(first, _truth(x, down, first.shape[0]), rtol=1e-5, atol=1e-4)


def test_off_the_kernel_result_is_returned_untouched(kernels):
    quantize = det.repeatable_quantize(kernels.quantize, lambda: False)
    x = torch.randn(256, 128).to(torch.bfloat16)
    down = torch.randn(128, RANK).to(torch.bfloat16)
    assert not torch.equal(quantize(x, lora_down=down)[2], quantize(x, lora_down=down)[2])


@pytest.mark.parametrize("glu_chunk", [False, True])
def test_a_fused_swiglu_projects_up_times_silu_gate(kernels, glu_chunk):
    quantize = det.repeatable_quantize(kernels.quantize, lambda: True)
    x = torch.randn(256, 256).to(torch.bfloat16)
    down = torch.randn(128, RANK).to(torch.bfloat16)
    first = quantize(x, lora_down=down, fuse_glu=True, glu_chunk=glu_chunk)[2]
    assert torch.equal(first, quantize(x, lora_down=down, fuse_glu=True, glu_chunk=glu_chunk)[2])
    up, gate = x.chunk(2, dim=-1) if glu_chunk else (x[:, 0::2], x[:, 1::2])
    # silu(gate) rounded to bf16 before the product, as the kernel does: unrounded, one entry in a few
    # random draws fell outside the tolerance (the test failed about one run in five)
    glu = (up.float() * torch.nn.functional.silu(gate.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert torch.allclose(first, _truth(glu, down, 256), rtol=1e-2, atol=1e-1)
    # the other layout is a different activation
    other = (x[:, 0::2], x[:, 1::2]) if glu_chunk else x.chunk(2, dim=-1)
    wrong = (other[0].float() * torch.nn.functional.silu(other[1].float())).to(torch.bfloat16)
    assert not torch.allclose(first, _truth(wrong, down, 256), rtol=1e-2, atol=1e-1)


def test_the_fused_mlp_epilogue_is_recomputed_from_its_activation(kernels):
    gemm = det.repeatable_gemm(kernels.gemm, lambda: True)
    act = torch.randn(512, 64).to(torch.bfloat16)
    wgt = torch.randn(96, 64).to(torch.bfloat16)
    down = torch.randn(96, RANK).to(torch.bfloat16)
    up = torch.randn(96, RANK).to(torch.bfloat16)
    results = []
    for _ in range(2):
        lora_act_out = torch.empty(512, RANK)
        gemm(act=act, wgt=wgt, qout=torch.empty(512, 48, dtype=torch.uint8), oscales=torch.empty(1, 512), lora_up=up, lora_down=down, lora_act_out=lora_act_out)
        results.append(lora_act_out)
    assert torch.equal(results[0], results[1])
    hidden = torch.nn.functional.gelu(act.float() @ wgt.float().t()).to(torch.bfloat16)
    assert torch.allclose(results[0], _truth(hidden, down, 512), rtol=1e-4, atol=1e-3)
    # a GEMM without the next layer's low-rank output passes through
    out = torch.empty(512, 96, dtype=torch.bfloat16)
    gemm(act=act, wgt=wgt, out=out)
    assert torch.equal(out, hidden)


def test_install_wraps_every_module_that_imported_the_kernels(monkeypatch):
    kernels = FakeKernels()
    fake = types.SimpleNamespace(quantize=kernels.quantize, gemm=kernels.gemm)  # one bound method each
    quantize_mod = types.ModuleType("nunchaku.ops.quantize")
    quantize_mod.svdq_quantize_w4a4_act_fuse_lora_cuda = fake.quantize
    gemm_mod = types.ModuleType("nunchaku.ops.gemm")
    gemm_mod.svdq_gemm_w4a4_cuda = fake.gemm
    ops = types.ModuleType("nunchaku.ops")
    ops.quantize, ops.gemm = quantize_mod, gemm_mod
    user = types.ModuleType("nunchaku.models.transformers.transformer_zimage")
    user.svdq_quantize_w4a4_act_fuse_lora_cuda = fake.quantize
    remi = types.ModuleType("backend.nn.fake_svdq_user")
    remi.svdq_gemm_w4a4_cuda = fake.gemm
    other = types.ModuleType("somebody_else")
    other.svdq_gemm_w4a4_cuda = fake.gemm
    for name, module in (("nunchaku", types.ModuleType("nunchaku")), ("nunchaku.ops", ops), ("nunchaku.ops.quantize", quantize_mod), ("nunchaku.ops.gemm", gemm_mod), (user.__name__, user), (remi.__name__, remi), (other.__name__, other)):
        monkeypatch.setitem(sys.modules, name, module)
    det.install(lambda: True)
    det.install(lambda: True)  # twice: still one layer of wrapping
    for module, name, stock in ((quantize_mod, "svdq_quantize_w4a4_act_fuse_lora_cuda", fake.quantize), (user, "svdq_quantize_w4a4_act_fuse_lora_cuda", fake.quantize), (gemm_mod, "svdq_gemm_w4a4_cuda", fake.gemm), (remi, "svdq_gemm_w4a4_cuda", fake.gemm)):
        wrapped = getattr(module, name)
        assert wrapped is not stock and wrapped.__wrapped__ is stock
    assert other.svdq_gemm_w4a4_cuda is fake.gemm


def test_the_setting_is_auto_by_default():
    from modules import shared_options

    option = shared_options.options_templates["svdq_repeatable"]
    assert option.default == "Auto"
    assert option.component_args["choices"] == ["Auto", "On", "Off"]
    assert option.section[0] == "svdq"
