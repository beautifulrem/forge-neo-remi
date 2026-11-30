"""SVDQuant Flux on Nunchaku's Python transformer (backend/nn/svdq_flux_python.py), so "Repeatable results"
reaches Flux: the engine choice, and the pieces the Python transformer lacks and Remi adds (LoRA tensors under
the C++ engine's names assigned to the Python modules, the adaLN side branch, ControlNet residuals, low-rank
padding for CPU offload). The kernels themselves run on a GPU only; see test_svdq_repeatable.py for the
repeatable low-rank sums."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from backend.nn import svdq_flux_python as P

# region Nunchaku's low-rank packing (nunchaku/lora/flux/nunchaku_converter.py, Apache-2.0), as reference


def pack(weight: torch.Tensor, down: bool) -> torch.Tensor:
    lane_k, n_pack, k_pack, n_lanes, k_lanes = 2, 2, 2, 8, 4
    frag_n, frag_k = n_pack * n_lanes, k_pack * k_lanes * lane_k
    if down:
        r, c = weight.shape
        weight = weight.view(r // frag_n, frag_n, c // frag_k, frag_k).permute(2, 0, 1, 3)
        c_frags, r_frags = c // frag_k, r // frag_n
    else:
        c, r = weight.shape
        weight = weight.view(c // frag_n, frag_n, r // frag_k, frag_k).permute(0, 2, 1, 3)
        c_frags, r_frags = c // frag_n, r // frag_k
    weight = weight.reshape(c_frags, r_frags, n_pack, n_lanes, k_pack, k_lanes, lane_k)
    return weight.permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(c, r)


def unpack(weight: torch.Tensor, down: bool) -> torch.Tensor:
    c, r = weight.shape
    lane_k, n_pack, k_pack, n_lanes, k_lanes = 2, 2, 2, 8, 4
    frag_n, frag_k = n_pack * n_lanes, k_pack * k_lanes * lane_k
    c_frags, r_frags = (c // frag_k, r // frag_n) if down else (c // frag_n, r // frag_k)
    weight = weight.view(c_frags, r_frags, n_lanes, k_lanes, n_pack, k_pack, lane_k).permute(0, 1, 4, 2, 5, 3, 6).contiguous().view(c_frags, r_frags, frag_n, frag_k)
    return weight.permute(1, 2, 0, 3).contiguous().view(r, c) if down else weight.permute(0, 2, 1, 3).contiguous().view(c, r)


# endregion


@pytest.mark.parametrize("down", [True, False])
def test_padding_a_packed_branch_equals_packing_the_padded_one(down):
    g = torch.Generator().manual_seed(0)
    plain = torch.randn((32, 64) if down else (48, 32), generator=g).to(torch.bfloat16)  # down (rank, in), up (out, rank)
    padded_plain = torch.cat([plain, torch.zeros(16, 64, dtype=plain.dtype)], dim=0) if down else torch.cat([plain, torch.zeros(48, 16, dtype=plain.dtype)], dim=1)
    packed = pack(plain, down)
    assert torch.equal(unpack(packed, down), plain)  # the reference round-trips
    assert torch.equal(P.pad_packed_rank(packed, 48), pack(padded_plain, down))
    assert P.pad_packed_rank(packed, 32) is packed
    with pytest.raises(ValueError):
        P.pad_packed_rank(packed, 24)


def test_equalising_ranks_pads_with_zeros_and_keeps_every_output():
    g = torch.Generator().manual_seed(1)

    def w4a4(rank):
        m = nn.Module()
        m.qweight = nn.Parameter(torch.zeros(48, 32, dtype=torch.int8), requires_grad=False)
        m.proj_down = nn.Parameter(pack(torch.randn(rank, 64, generator=g).to(torch.bfloat16), True), requires_grad=False)
        m.proj_up = nn.Parameter(pack(torch.randn(48, rank, generator=g).to(torch.bfloat16), False), requires_grad=False)
        m.rank = rank
        return m

    def awq(rank):
        m = nn.Module()
        m.qweight, m.wzeros, m.wscales = (nn.Parameter(torch.zeros(1), requires_grad=False) for _ in range(3))
        m.wscales = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False)
        m.in_features, m.out_features = 64, 96
        P.set_side_branch(m, down=torch.randn(rank, 64, generator=g), up=torch.randn(96, rank, generator=g))
        return m

    blocks = []
    for rank in (32, 48, 32):
        block = nn.Module()
        block.qkv = w4a4(rank)
        block.norm = awq(rank // 2)
        blocks.append(block)

    def product(m):
        return unpack(m.proj_up.data, False).float() @ unpack(m.proj_down.data, True).float()

    before = [(product(b.qkv), b.norm.lora_up.float() @ b.norm.lora_down.float()) for b in blocks]
    assert P.equalise_ranks(blocks) == 4  # two W4A4 layers to 48, two side branches to 24
    for block, (qkv, norm) in zip(blocks, before):
        assert block.qkv.proj_down.shape == (64, 48) and block.qkv.proj_up.shape == (48, 48) and block.qkv.rank == 48
        assert block.norm.lora_down.shape == (24, 64) and block.norm.lora_up.shape == (96, 24)
        assert torch.equal(product(block.qkv), qkv)
        assert torch.equal(block.norm.lora_up.float() @ block.norm.lora_down.float(), norm)


def test_controlnet_residuals_follow_the_cpp_engines_interval():
    samples = [torch.full((1,), float(i)) for i in range(2)]
    # FluxModel.cpp: interval = ceil(layers / samples), index = layer / interval
    assert [int(P.controlnet_sample(samples, layer, 19)) for layer in (0, 9, 10, 18)] == [0, 0, 1, 1]
    assert [int(P.controlnet_sample(samples[:1], layer, 38)) for layer in (0, 37)] == [0, 0]
    assert P.controlnet_sample(None, 0, 19) is None and P.controlnet_sample([], 0, 19) is None


def test_the_base_low_rank_state_is_built_as_the_cpp_engine_builds_it():
    sd = {
        "x_embedder.weight": torch.zeros(3072, 64),
        "transformer_blocks.0.qkv_proj.qweight": torch.zeros(9216, 1536, dtype=torch.int8),
        "transformer_blocks.0.qkv_proj.lora_down": torch.ones(3072, 32),
        "transformer_blocks.0.qkv_proj.lora_up": torch.ones(9216, 32),
        "transformer_blocks.0.qkv_proj.bias": torch.ones(9216),
        "transformer_blocks.0.qkv_proj.wscales": torch.ones(48, 9216),
        "transformer_blocks.0.norm1.linear.qweight": torch.zeros(4608, 1536, dtype=torch.int32),
    }
    base = P.v1_base_state_dict(sd)
    assert "x_embedder.weight" not in base and "transformer_blocks.0.qkv_proj.wscales" not in base
    assert base["transformer_blocks.0.qkv_proj.qweight"].is_meta
    assert base["transformer_blocks.0.qkv_proj.lora_down"] is sd["transformer_blocks.0.qkv_proj.lora_down"]
    assert base["transformer_blocks.0.qkv_proj.bias"] is sd["transformer_blocks.0.qkv_proj.bias"]
    # the AWQ modulation layer has no branch in the file: an empty one, which the converter skips
    assert base["transformer_blocks.0.norm1.linear.lora_down"].shape == (0, 3072)
    assert base["transformer_blocks.0.norm1.linear.lora_up"].shape == (4608, 0)


class FakeW4A4(nn.Module):
    def __init__(self, features=64, rank=32):
        super().__init__()
        self.qweight = nn.Parameter(torch.zeros(features, features // 2, dtype=torch.int8), requires_grad=False)
        self.proj_down = nn.Parameter(torch.zeros(features, rank, dtype=torch.bfloat16), requires_grad=False)
        self.proj_up = nn.Parameter(torch.zeros(features, rank, dtype=torch.bfloat16), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(features, dtype=torch.bfloat16), requires_grad=False)
        self.rank = rank


class FakeAWQ(nn.Module):
    def __init__(self, in_features=64, out_features=96):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.qweight = nn.Parameter(torch.zeros(1, dtype=torch.int32), requires_grad=False)
        self.wscales = nn.Parameter(torch.zeros(1, out_features, dtype=torch.bfloat16), requires_grad=False)
        self.wzeros = nn.Parameter(torch.zeros(1, out_features, dtype=torch.bfloat16), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16), requires_grad=False)


def fake_flux():
    block = nn.Module()
    block.attn = nn.Module()
    block.attn.to_qkv = FakeW4A4()
    block.norm1 = nn.Module()
    block.norm1.linear = FakeAWQ()
    model = nn.Module()
    model.transformer_blocks = nn.ModuleList([block])
    return model


def rename(sd):
    # the part of Nunchaku's convert_flux_state_dict these keys take
    return {k.replace(".qkv_proj.", ".attn.to_qkv.").replace(".lora_down", ".proj_down").replace(".lora_up", ".proj_up"): v for k, v in sd.items()}


def test_lora_tensors_under_the_cpp_names_reach_the_python_modules():
    model = fake_flux()
    qkv, norm = model.transformer_blocks[0].attn.to_qkv, model.transformer_blocks[0].norm1.linear
    P.set_side_branch(norm, down=torch.zeros(0, 64), up=torch.zeros(96, 0))
    bias = qkv.bias
    sd = {
        "transformer_blocks.0.qkv_proj.lora_down": torch.ones(64, 48),
        "transformer_blocks.0.qkv_proj.lora_up": torch.full((64, 48), 2.0),
        "transformer_blocks.0.qkv_proj.bias": torch.full((64,), 3.0),
        "transformer_blocks.0.norm1.linear.lora_down": torch.ones(16, 64),
        "transformer_blocks.0.norm1.linear.lora_up": torch.ones(96, 16),
        "transformer_blocks.0.nope.lora_down": torch.ones(1, 1),
    }
    missing = P.load_block_tensors(model, sd, rename)
    assert missing == ["transformer_blocks.0.nope.proj_down"]
    # a LoRA widens the W4A4 branch: replaced, rank follows, dtype kept
    assert qkv.proj_down.shape == (64, 48) and qkv.rank == 48 and qkv.proj_down.dtype == torch.bfloat16 and float(qkv.proj_up[0, 0]) == 2.0
    assert qkv.bias is bias and float(bias[0]) == 3.0  # a vector is copied in place
    assert norm.lora_down.shape == (16, 64) and norm.lora_up.shape == (96, 16)
    x = torch.ones(2, 64)
    assert torch.equal(P.side_branch(norm, x), torch.full((2, 96), 64.0 * 16, dtype=torch.bfloat16))
    # the base (rank 0) clears the side branch again
    P.load_block_tensors(model, {"transformer_blocks.0.norm1.linear.lora_down": torch.zeros(0, 64), "transformer_blocks.0.norm1.linear.lora_up": torch.zeros(4608, 0)}, rename)
    assert norm.lora_down.shape == (0, 64) and norm.lora_up.shape == (96, 0) and P.side_branch(norm, x) is None


# region Engine choice


class FakeCpp(nn.Module):
    loads: list = []

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

    @classmethod
    def from_pretrained(cls, filename, offload=False):
        cls.loads.append(("cpp", filename, offload))
        return cls()

    def set_attention_impl(self, impl):
        self.attention = impl


class FakePython(nn.Module):
    loads: list = []

    def __init__(self, offload):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.offload = offload

    @classmethod
    def load(cls, filename, **kwargs):
        cls.loads.append(("python", filename, kwargs["offload"]))
        return cls(kwargs["offload"])


@pytest.fixture
def engines(webui, monkeypatch):
    from backend import memory_management
    from backend.nn import svdq
    from modules import shared

    FakeCpp.loads, FakePython.loads = [], []
    monkeypatch.setattr(svdq, "NunchakuFluxTransformer2dModel", FakeCpp)
    monkeypatch.setattr(svdq, "apply_cache_on_transformer", lambda transformer, residual_diff_threshold: transformer)
    monkeypatch.setattr(P, "AVAILABLE", True)
    monkeypatch.setattr(P, "PythonFluxTransformer", FakePython, raising=False)
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: torch.device("cpu"))
    for key, value in {"svdq_repeatable": "On", "svdq_cpu_offload": True, "svdq_use_pin_memory": False, "svdq_num_blocks_on_gpu": 1, "svdq_cache_threshold": 0.0, "svdq_attention": "flashattn2"}.items():
        monkeypatch.setitem(shared.opts.data, key, value)
    return types.SimpleNamespace(svdq=svdq, opts=shared.opts)


def test_repeatable_results_on_load_flux_on_the_python_transformer(engines):
    model = engines.svdq.SVDQFluxTransformer2DModel({"filename": "svdq-int4_r32-flux.1-dev.safetensors", "guidance_embed": True})
    # the C++ engine's GEMMs are out of reach of the repeatable low-rank sums: with the setting On, Flux runs the Python one
    assert isinstance(model.model, FakePython) and model.python_engine and FakeCpp.loads == []
    assert FakePython.loads == [("python", "svdq-int4_r32-flux.1-dev.safetensors", True)]
    assert model.offload is True  # its offloaded blocks stay with their manager: .to leaves the model alone
    assert model.to(torch.device("cpu")) is model


def test_switching_the_setting_changes_the_engine_at_the_next_step(engines, monkeypatch):
    model = engines.svdq.SVDQFluxTransformer2DModel({"filename": "f.safetensors", "guidance_embed": True})
    model._sync_engine()
    assert len(FakePython.loads) == 1  # unchanged: nothing reloads
    monkeypatch.setitem(engines.opts.data, "svdq_repeatable", "Off")
    model._sync_engine()
    assert isinstance(model.model, FakeCpp) and not model.python_engine and model.offload is False
    assert FakeCpp.loads == [("cpp", "f.safetensors", True)]
    monkeypatch.setitem(engines.opts.data, "svdq_repeatable", "On")
    model._sync_engine()
    assert isinstance(model.model, FakePython) and len(FakePython.loads) == 2


@pytest.mark.parametrize(
    "setting, offload, pinned, python, infotext",
    [
        ("On", True, False, True, "Python (repeatable)"),
        ("On", False, False, True, "Python (repeatable)"),
        # Auto: repeatable where it costs little. Offloaded from pinned memory the Python transformer is the faster
        # engine (L4, INT4, 1024²: 836 vs 1277 ms a step); elsewhere the C++ engine is (689 vs 807 ms resident)
        ("Auto", True, True, True, "Python (repeatable)"),
        ("Auto", True, False, False, "C++ engine"),
        ("Auto", False, True, False, "C++ engine"),
        ("Auto", False, False, False, "C++ engine"),
        ("Off", True, True, False, "C++ engine"),
        (True, True, True, True, "Python (repeatable)"),  # an on/off value from the earlier build of the setting reads as Auto
        (True, True, False, False, "C++ engine"),
        (False, True, True, False, "C++ engine"),
        ("nonsense", True, False, False, "C++ engine"),
    ],
)
def test_the_setting_picks_the_flux_engine_and_the_infotext_names_it(engines, monkeypatch, setting, offload, pinned, python, infotext):
    monkeypatch.setitem(engines.opts.data, "svdq_repeatable", setting)
    monkeypatch.setitem(engines.opts.data, "svdq_cpu_offload", offload)
    monkeypatch.setitem(engines.opts.data, "svdq_use_pin_memory", pinned)
    model = engines.svdq.SVDQFluxTransformer2DModel({"filename": "f.safetensors", "guidance_embed": True})
    assert model.python_engine is python and isinstance(model.model, FakePython if python else FakeCpp)
    assert model.svdq_infotext() == {"Nunchaku": infotext}


@pytest.mark.parametrize("setting, mode, infotext", [("Auto", "Auto", "Python (repeatable)"), ("On", "On", "Python (repeatable)"), ("Off", "Off", "Python"), (True, "Auto", "Python (repeatable)"), (False, "Off", "Python")])
def test_qwen_image_and_z_image_repeat_unless_the_setting_is_off(engines, monkeypatch, setting, mode, infotext):
    monkeypatch.setitem(engines.opts.data, "svdq_repeatable", setting)
    assert engines.svdq.repeatable_mode() == mode
    # the Qwen-Image / Z-Image models run Nunchaku's kernels from Python: the mixin's entry
    assert engines.svdq.NunchakuModelMixin.svdq_infotext(None) == {"Nunchaku": infotext}


def test_the_infotext_names_the_svdq_engine_of_the_loaded_model(engines, monkeypatch):
    from modules import processing

    model = engines.svdq.SVDQFluxTransformer2DModel({"filename": "f.safetensors", "guidance_embed": True})
    sd_model = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=model))))
    assert processing.svdq_infotext(sd_model) == {"Nunchaku": "Python (repeatable)"}
    monkeypatch.setitem(engines.opts.data, "svdq_repeatable", "Auto")
    assert processing.svdq_infotext(sd_model) == {"Nunchaku": "C++ engine"}
    model._sync_engine()  # the first step loads the engine the infotext named
    assert isinstance(model.model, FakeCpp)
    # turning Use Pinned Memory on with CPU offload: Auto moves Flux to the Python transformer at the next step
    monkeypatch.setitem(engines.opts.data, "svdq_use_pin_memory", True)
    assert processing.svdq_infotext(sd_model) == {"Nunchaku": "Python (repeatable)"}
    model._sync_engine()
    assert isinstance(model.model, FakePython) and FakePython.loads[-1][0] == "python"
    other = types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=nn.Linear(1, 1)))))
    assert processing.svdq_infotext(other) == {}
    assert processing.svdq_infotext(types.SimpleNamespace()) == {}


def test_without_the_python_transformer_flux_stays_on_the_cpp_engine(engines, monkeypatch):
    monkeypatch.setattr(P, "AVAILABLE", False)
    model = engines.svdq.SVDQFluxTransformer2DModel({"filename": "f.safetensors", "guidance_embed": True})
    assert isinstance(model.model, FakeCpp) and FakePython.loads == []


# endregion


@pytest.mark.parametrize("value", ["C++ engine", "Python (repeatable)", "Python"])
def test_the_engine_names_stay_unquoted_in_the_infotext(value):
    from modules.infotext_utils import quote

    assert quote(value) == value
