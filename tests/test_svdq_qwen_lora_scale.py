"""SVDQuant Qwen-Image runtime LoRA: a q / k / v LoRA gets its full alpha / rank scale.

``_fuse_qkv_lora`` stacks the q, k and v down weights into one A of 3 x the rank, and
``compose_loras_v2`` scaled every part by ``alpha / A.shape[0]``: the attention q / k / v layers got a
third of the LoRA. On the INT4 L4, block 0 of Qwen-Image with the Lightning 4-step LoRA composed this way
changed to_qkv and add_qkv_proj by exactly 1/3 of ``scale * B @ A @ x`` (projection 0.333 in both) while
every other layer changed by 1.000. With three different alphas no alpha was applied at all.
"""

import importlib
import sys
import types

import pytest
import torch
from safetensors.torch import save_file


class LowRank(torch.nn.Module):
    """An SVDQ linear's low-rank branch, kept unpacked ([rank, in] / [out, rank])."""

    def __init__(self, in_features: int, out_features: int, rank: int, generator: torch.Generator):
        super().__init__()
        self.in_features, self.out_features, self.rank = in_features, out_features, rank
        self.proj_down = torch.nn.Parameter(torch.randn(rank, in_features, generator=generator))
        self.proj_up = torch.nn.Parameter(torch.randn(out_features, rank, generator=generator))

    def delta(self, base: int) -> torch.Tensor:
        """The weight the appended LoRA ranks add, ``up[:, base:] @ down[base:]``."""
        return self.proj_up.data[:, base:] @ self.proj_down.data[base:]


@pytest.fixture
def qwen_lora(monkeypatch):
    converter = types.ModuleType("nunchaku.lora.flux.nunchaku_converter")
    converter.pack_lowrank_weight = lambda w, down: w
    converter.unpack_lowrank_weight = lambda w, down: w
    converter.reorder_adanorm_lora_up = lambda w, splits: w
    for name in ("nunchaku", "nunchaku.lora", "nunchaku.lora.flux"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "nunchaku.lora.flux.nunchaku_converter", converter)
    monkeypatch.delitem(sys.modules, "backend.nn._qwen_lora", raising=False)
    yield importlib.import_module("backend.nn._qwen_lora")
    sys.modules.pop("backend.nn._qwen_lora", None)


def build(generator):
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.to_qkv = LowRank(8, 3 * 6, 4, generator)
    block.attn.add_qkv_proj = LowRank(8, 3 * 6, 4, generator)
    block.attn.to_add_out = LowRank(6, 8, 4, generator)
    model = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList([block])
    return model, block


def lora_file(tmp_path, generator, alphas, rank=2):
    sd, parts = {}, {}
    for name, alpha in zip(("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"), alphas):
        cin, cout = (6, 8) if name == "to_add_out" else (8, 6)
        a, b = torch.randn(rank, cin, generator=generator), torch.randn(cout, rank, generator=generator)
        sd[f"transformer_blocks.0.attn.{name}.lora_down.weight"] = a
        sd[f"transformer_blocks.0.attn.{name}.lora_up.weight"] = b
        if alpha is not None:
            sd[f"transformer_blocks.0.attn.{name}.alpha"] = torch.tensor(float(alpha))
        parts[name] = (b @ a) * ((alpha if alpha is not None else rank) / rank)
    path = tmp_path / "lora.safetensors"
    save_file(sd, str(path))
    return str(path), parts


@pytest.mark.parametrize(
    "alphas",
    [
        pytest.param((1,) * 7, id="alpha-1-rank-2"),
        pytest.param((1, 2, 4, 1, 1, 1, 1), id="q-k-v-alphas-differ"),
        pytest.param((None,) * 7, id="no-alpha"),
    ],
)
def test_each_qkv_part_gets_its_alpha_over_rank(qwen_lora, tmp_path, alphas):
    g = torch.Generator().manual_seed(0)
    model, block = build(g)
    path, parts = lora_file(tmp_path, g, alphas)

    qwen_lora.compose_loras_v2(model, [(path, 0.5)])

    expect_qkv = 0.5 * torch.cat([parts["to_q"], parts["to_k"], parts["to_v"]])
    expect_add = 0.5 * torch.cat([parts["add_q_proj"], parts["add_k_proj"], parts["add_v_proj"]])
    torch.testing.assert_close(block.attn.to_qkv.delta(4), expect_qkv)
    torch.testing.assert_close(block.attn.add_qkv_proj.delta(4), expect_add)
    torch.testing.assert_close(block.attn.to_add_out.delta(4), 0.5 * parts["to_add_out"])
    assert block.attn.to_qkv.rank == 4 + 3 * 2


def test_two_loras_stack_and_reset(qwen_lora, tmp_path):
    g = torch.Generator().manual_seed(1)
    model, block = build(g)
    down = block.attn.to_qkv.proj_down.data.clone()
    path, parts = lora_file(tmp_path, g, (1,) * 7)

    qwen_lora.compose_loras_v2(model, [(path, 0.25), (path, 0.75)])
    expect = torch.cat([parts["to_q"], parts["to_k"], parts["to_v"]])
    torch.testing.assert_close(block.attn.to_qkv.delta(4), expect)

    qwen_lora.reset_lora_v2(model)
    torch.testing.assert_close(block.attn.to_qkv.proj_down.data, down)
