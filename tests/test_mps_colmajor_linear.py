"""Regression tests for resident MPS BF16 column-major Linear layout and 2D FFN flatten."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from backend.nn import _mps_kernels
from backend.nn.anima import Block
from backend.operations import using_forge_operations
from backend.patcher.base import ModelPatcher

MPS_ONLY = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


class _ToyAnima(nn.Module):
    def __init__(self, blocks: list[nn.Module]):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)


@MPS_ONLY
def test_colmajor_conversion_idempotent_skips_small_and_preserves_bitwise_block():
    dev = torch.device("mps")
    torch.manual_seed(8)
    with using_forge_operations(dtype=torch.bfloat16, manual_cast_enabled=False):
        blk = Block(x_dim=2048, context_dim=1024, num_heads=16, mlp_ratio=4.0, adaln_lora_dim=256).to(dev, dtype=torch.bfloat16).eval()
    model = _ToyAnima([blk])

    x = torch.randn(1, 1, 8, 8, 2048, device=dev, dtype=torch.bfloat16)
    emb = torch.randn(1, 1, 2048, device=dev, dtype=torch.bfloat16)
    adaln = torch.randn(1, 1, 6144, device=dev, dtype=torch.bfloat16)
    ctx = torch.randn(1, 32, 1024, device=dev, dtype=torch.bfloat16)
    rope = torch.randn(1, 64, 1, 64, 2, 2, device=dev, dtype=torch.float32)

    with torch.no_grad():
        y_ref = blk(x, emb, ctx, rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=adaln)
        torch.mps.synchronize()
        alloc_before = torch.mps.current_allocated_memory()
        n1 = _mps_kernels.prepare_mps_colmajor_linears(model)
        alloc_after = torch.mps.current_allocated_memory()
        n2 = _mps_kernels.prepare_mps_colmajor_linears(model)
        y_cm = blk(x, emb, ctx, rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=adaln)

    assert n1 == 8
    assert n2 == 0
    assert blk.self_attn.q_proj.weight.stride() == (1, 2048)
    assert blk.mlp.layer1.weight.stride() == (1, 8192)
    assert blk.mlp.layer2.weight.stride() == (1, 2048)
    assert blk.cross_attn.k_proj.weight.is_contiguous()
    assert abs(alloc_after - alloc_before) <= 4 * 1024 * 1024
    assert torch.equal(y_cm.view(torch.int16), y_ref.view(torch.int16))


@MPS_ONLY
def test_colmajor_skips_aliased_storage_views_weight_function_grad_and_kill_switch(monkeypatch):
    dev = torch.device("mps")
    l1 = nn.Linear(64, 64, bias=False, device=dev, dtype=torch.bfloat16)
    l2 = nn.Linear(64, 64, bias=False, device=dev, dtype=torch.bfloat16)
    l2.weight = nn.Parameter(l1.weight.detach().view(64, 64))
    l3 = nn.Linear(64, 64, bias=False, device=dev, dtype=torch.bfloat16)
    big = torch.randn(128, 64, device=dev, dtype=torch.bfloat16)
    l3.weight = nn.Parameter(big[:64])
    l4 = nn.Linear(64, 64, bias=False, device=dev, dtype=torch.bfloat16)
    l4.weight_function = [lambda w: w]
    l5 = nn.Linear(64, 64, bias=False, device=dev, dtype=torch.bfloat16)
    model = _ToyAnima([l1, l2, l3, l4, l5])

    monkeypatch.setenv("REMI_MPS_COLMAJOR_LINEAR", "0")
    with torch.no_grad():
        assert _mps_kernels.prepare_mps_colmajor_linears(model, min_dim=64) == 0
    monkeypatch.delenv("REMI_MPS_COLMAJOR_LINEAR", raising=False)

    with torch.enable_grad():
        assert _mps_kernels.prepare_mps_colmajor_linears(model, min_dim=64) == 0

    with torch.no_grad():
        assert _mps_kernels.prepare_mps_colmajor_linears(model, min_dim=64) == 1
    assert l1.weight.is_contiguous() and l2.weight.is_contiguous()
    assert l1.weight.untyped_storage().data_ptr() == l2.weight.untyped_storage().data_ptr()
    assert l3.weight.is_contiguous() and l4.weight.is_contiguous()
    assert l5.weight.stride() == (1, 64)


@MPS_ONLY
def test_model_patcher_lora_patch_unpatch_reload_lifecycle():
    dev = torch.device("mps")
    cpu = torch.device("cpu")
    torch.manual_seed(18)
    with using_forge_operations(dtype=torch.bfloat16, manual_cast_enabled=False):
        lin = nn.Linear(64, 64, bias=False, device=cpu, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.normal_(0.0, 0.05)
    orig_w = lin.weight.detach().clone()
    model = _ToyAnima([lin])
    x = torch.randn(2, 16, 64, device=dev, dtype=torch.bfloat16)

    patcher = ModelPatcher(model, load_device=dev, offload_device=cpu)
    patcher.load(dev, full_load=True)
    with torch.no_grad():
        y_orig_ref = lin(x).clone()
        assert _mps_kernels.prepare_mps_colmajor_linears(model, min_dim=64) == 1
        assert lin.weight.stride() == (1, 64)
        assert torch.equal(lin(x).view(torch.int16), y_orig_ref.view(torch.int16))

    patcher.unpatch_model(cpu, unpatch_weights=True)
    delta = torch.randn(64, 64, device=cpu, dtype=torch.bfloat16) * 0.1
    patcher.add_patches({"blocks.0.weight": ("diff", (delta,))}, strength_patch=1.0, online_mode=False)
    patcher.load(dev, full_load=True)
    with torch.no_grad():
        y_patched_ref = torch.nn.functional.linear(x, (orig_w + delta).to(dev))
        _mps_kernels.prepare_mps_colmajor_linears(model, min_dim=64)
        assert lin.weight.stride() == (1, 64)
        assert torch.equal(lin(x).view(torch.int16), y_patched_ref.view(torch.int16))

    patcher.patches.clear()
    patcher.unpatch_model(cpu, unpatch_weights=True)
    assert torch.equal(lin.weight.detach().cpu().view(torch.int16), orig_w.view(torch.int16))
    patcher.load(dev, full_load=True)
    with torch.no_grad():
        _mps_kernels.prepare_mps_colmajor_linears(model, min_dim=64)
        assert lin.weight.stride() == (1, 64)
        assert torch.equal(lin(x).view(torch.int16), y_orig_ref.view(torch.int16))
    patcher.unpatch_model(cpu, unpatch_weights=True)


@MPS_ONLY
def test_gpt2_ffn_2d_flatten_bitwise_exact_and_preserves_submodule_hooks():
    from backend.nn.anima import GPT2FeedForward

    dev = torch.device("mps")
    torch.manual_seed(802)
    with using_forge_operations(dtype=torch.bfloat16, manual_cast_enabled=False):
        mlp = GPT2FeedForward(256, 1024).to(dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        mlp.layer1.weight.normal_(0.0, 0.02)
        mlp.layer2.weight.normal_(0.0, 0.02)
        mlp.layer1.weight.data = mlp.layer1.weight.data.t().contiguous().t()
        mlp.layer2.weight.data = mlp.layer2.weight.data.t().contiguous().t()

    x5 = torch.randn(1, 1, 16, 16, 256, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y_2d = mlp(x5)
        seen_shapes = []
        h = mlp.layer1.register_forward_pre_hook(lambda _m, inp: seen_shapes.append(tuple(inp[0].shape)))
        y_5d = mlp(x5)
        h.remove()

    assert seen_shapes == [(1, 1, 16, 16, 256)]
    assert y_2d.shape == (1, 1, 16, 16, 256)
    assert torch.equal(y_2d.view(torch.int16), y_5d.view(torch.int16))
