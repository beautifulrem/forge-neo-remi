"""Low VRAM (Remi): the split between resident and streamed layers does not change the output.

A resident layer's LoRA is merged once (``ModelPatcher.patch_weight_to_device``: in
``lora_compute_dtype``, rounded to the storage dtype); a streamed layer merges it each time it runs
(``LowVramPatch`` through ``weights_manual_cast``). The streamed merge used to run in the compute dtype
without the rounding, so the same LoRA gave a different image at every ``--lowvram`` split: on a tiny
FLUX.1 DiT, max |diff| 2.3e-2 (bf16 storage) and 0.10-0.15 (fp8 storage). Without a LoRA both paths were
already the same computation."""

from __future__ import annotations

import pytest
import torch

from backend import operations
from backend.args import dynamic_args

CFG = {
    "in_channels": 16, "out_channels": 16, "vec_in_dim": 32, "context_in_dim": 64, "hidden_size": 256, "mlp_ratio": 4.0, "num_heads": 2,
    "depth": 2, "depth_single_blocks": 2, "axes_dim": [16, 56, 56], "theta": 10000, "patch_size": 2, "qkv_bias": True, "guidance_embed": True,
}  # fmt: skip
COMPUTE = torch.bfloat16


@pytest.fixture(autouse=True)
def _clean_dynamic_args(monkeypatch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    for flag in ("kontext", "edit", "qwen21", "nunchaku", "klein", "wan", "pid", "anima", "krea2", "moss", "flux3", "fibo", "zimage_omni"):
        monkeypatch.setattr(dynamic_args, flag, False)


def _dit(storage):
    from backend.nn.flux import IntegratedFluxTransformer2DModel

    # as backend/loader.py builds a DiT: storage dtype, manual cast when it is not the compute dtype
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=storage, manual_cast_enabled=storage != COMPUTE):
        dit = IntegratedFluxTransformer2DModel(**CFG).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in dit.parameters():
            p.copy_((torch.randn(p.shape, generator=gen) * 0.05).to(p.dtype))
    return dit


def _lora(dit, with_bias=False):
    from modules_forge.packages.comfy.weight_adapter.lora import LoRAAdapter

    gen = torch.Generator().manual_seed(2)
    patches = {}
    for name, m in dit.named_modules():
        if isinstance(m, torch.nn.Linear) and "blocks" in name:
            o, i = m.weight.shape
            patches[f"{name}.weight"] = LoRAAdapter(set(), (torch.randn(o, 4, generator=gen) * 0.1, torch.randn(4, i, generator=gen) * 0.1, None, None, None, None))
            if with_bias and m.bias is not None:
                patches[f"{name}.bias"] = ("diff", (torch.randn(o, generator=gen) * 0.1,))
    return patches


def _forward(dit):
    gen = torch.Generator().manual_seed(1)
    x, ctx, y = torch.randn(1, 16, 16, 16, generator=gen), torch.randn(1, 8, 64, generator=gen), torch.randn(1, 32, generator=gen)
    t, g = torch.tensor([0.5]), torch.tensor([3.5])
    with torch.no_grad():
        return dit(*(v.to(COMPUTE) for v in (x, t, ctx)), y=y.to(COMPUTE), guidance=g.to(COMPUTE)).float()


def _patcher(storage, lora, **kw):
    from backend.patcher.base import ModelPatcher

    dit = _dit(storage)
    patcher = ModelPatcher(dit, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    if lora:
        patcher.add_patches(_lora(dit, **kw), 0.8)
    return patcher


def _size(patcher):
    return sum(p.numel() * p.element_size() for p in patcher.model.parameters())


def _run(storage, lora, fraction, **kw):
    patcher = _patcher(storage, lora, **kw)
    with torch.no_grad():
        if fraction is None:
            patcher.load(torch.device("cpu"), full_load=True)
        else:
            patcher.load(torch.device("cpu"), lowvram_model_memory=int(_size(patcher) * fraction))
    streamed = sum(1 for m in patcher.model.modules() if hasattr(m, "prev_parameters_manual_cast") and m.weight_function)
    return _forward(patcher.model), streamed


@pytest.mark.parametrize("storage", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
@pytest.mark.parametrize("lora", [False, True], ids=["no-lora", "lora"])
def test_the_lowvram_split_does_not_change_the_output(storage, lora):
    full, _ = _run(storage, lora, None)
    for fraction in (0.9, 0.6, 0.3):
        out, streamed = _run(storage, lora, fraction)
        assert not lora or streamed > 0  # the split streams LoRA layers
        assert torch.equal(out, full), f"split {fraction}: max |diff| {float((out - full).abs().max()):.3e}"


def test_a_bias_lora_on_a_streamed_layer_matches_the_resident_merge():
    full, _ = _run(torch.float8_e4m3fn, True, None, with_bias=True)
    out, streamed = _run(torch.float8_e4m3fn, True, 0.3, with_bias=True)
    assert streamed > 0
    assert torch.equal(out, full)


def test_a_partially_unloaded_layer_keeps_the_resident_output():
    # Forge frees VRAM for the VAE by streaming resident layers (ModelPatcher.partially_unload): their
    # LoRA moves from the baked weight to a LowVramPatch, the output must not move with it
    patcher = _patcher(torch.float8_e4m3fn, True)
    with torch.no_grad():
        patcher.load(torch.device("cpu"), full_load=True)
        before = _forward(patcher.model)
        patcher.model.model_offload_buffer_memory = 0
        patcher.partially_unload(torch.device("cpu"), memory_to_free=_size(patcher) // 2)
    assert any(isinstance(f, __import__("backend.patcher.base", fromlist=["LowVramPatch"]).LowVramPatch) for m in patcher.model.modules() for f in getattr(m, "weight_function", []))
    assert torch.equal(_forward(patcher.model), before)


def test_quantized_and_gguf_weights_keep_the_compute_dtype_merge():
    from backend.patcher.base import LowVramPatch, _lowvram_storage_dtype

    patcher = _patcher(torch.bfloat16, True)
    key = next(iter(patcher.patches))
    assert _lowvram_storage_dtype(patcher.model, key) == torch.bfloat16

    class GGUFLike(torch.nn.Parameter):
        pass

    module, name = key.rsplit(".", 1)
    layer = patcher.model.get_submodule(module)
    setattr(layer, name, GGUFLike(getattr(layer, name).data, requires_grad=False))
    assert _lowvram_storage_dtype(patcher.model, key) is None
    # a weight handed over in another dtype (a dequantized one) merges as upstream did
    patch = LowVramPatch(key, patcher.patches, torch.float8_e4m3fn)
    weight = torch.zeros(layer.weight.shape, dtype=torch.bfloat16)
    assert patch(weight).dtype == torch.bfloat16
