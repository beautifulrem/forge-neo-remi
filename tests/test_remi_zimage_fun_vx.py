"""Z-Image-Turbo-Fun-Controlnet-Union in the layout alibaba-pai releases (VideoX-Fun
``control_layers`` / ``control_noise_refiner`` / ``control_all_x_embedder``): 1.0 (plain refiner)
and 2.x (zero-gated refiner)."""

from __future__ import annotations

import pytest
import torch

from backend import operations
from backend.nn.dit_control_patch import DiTControlNetUnionPatcher, ZImageFunVXControlNet, ZImageFunVXPatch, detect_dit_control_family
from backend.nn.lumina import NextDiT

DIM, HEADS, HIDDEN = 32, 2, 64


def _tiny_nextdit() -> NextDiT:
    torch.manual_seed(1)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        m = NextDiT(patch_size=2, in_channels=4, dim=DIM, n_layers=4, n_refiner_layers=2, n_heads=HEADS, multiple_of=8, ffn_dim_multiplier=2.0, qk_norm=True, cap_feat_dim=16, axes_dims=(4, 6, 6), z_image_modulation=True).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0.0, 0.04)
    return m


def _block(prefix: str, sd: dict, *, before: bool, after: bool) -> None:
    g = torch.Generator().manual_seed(len(sd))
    r = lambda *s: torch.randn(*s, generator=g) * 0.05  # noqa: E731
    for n in ("to_q", "to_k", "to_v"):
        sd[f"{prefix}.attention.{n}.weight"] = r(DIM, DIM)
    sd[f"{prefix}.attention.to_out.0.weight"] = r(DIM, DIM)
    sd[f"{prefix}.attention.norm_q.weight"] = torch.ones(DIM // HEADS)
    sd[f"{prefix}.attention.norm_k.weight"] = torch.ones(DIM // HEADS)
    for n in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
        sd[f"{prefix}.{n}.weight"] = torch.ones(DIM)
    sd[f"{prefix}.feed_forward.w1.weight"] = r(HIDDEN, DIM)
    sd[f"{prefix}.feed_forward.w3.weight"] = r(HIDDEN, DIM)
    sd[f"{prefix}.feed_forward.w2.weight"] = r(DIM, HIDDEN)
    sd[f"{prefix}.adaLN_modulation.0.weight"] = r(4 * DIM, min(DIM, 256))
    sd[f"{prefix}.adaLN_modulation.0.bias"] = r(4 * DIM)
    if before:
        sd[f"{prefix}.before_proj.weight"] = r(DIM, DIM)
        sd[f"{prefix}.before_proj.bias"] = r(DIM)
    if after:
        sd[f"{prefix}.after_proj.weight"] = r(DIM, DIM)
        sd[f"{prefix}.after_proj.bias"] = r(DIM)


def _released_sd(gated_refiner: bool, in_ch: int) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {"control_all_x_embedder.2-1.weight": torch.randn(DIM, 4 * in_ch) * 0.05, "control_all_x_embedder.2-1.bias": torch.zeros(DIM)}
    for i in range(2):
        _block(f"control_layers.{i}", sd, before=i == 0, after=True)
        _block(f"control_noise_refiner.{i}", sd, before=gated_refiner and i == 0, after=gated_refiner)
    return sd


@pytest.mark.parametrize("gated, in_ch", [(False, 4), (True, 9)])
def test_released_layout_loads_and_controls(gated, in_ch):
    sd = _released_sd(gated, in_ch)
    assert detect_dit_control_family(sd) == "zimage"
    patcher = DiTControlNetUnionPatcher.try_build_from_state_dict(sd)
    model = patcher.control_model
    assert isinstance(model, ZImageFunVXControlNet)
    assert model.refiner_gated is gated and model.control_in_dim == 4 * in_ch
    model = ZImageFunVXControlNet.from_state_dict(sd, metadata={"control_num_base_layers": "4"})
    assert model.control_layers == [0, 2]

    dit = _tiny_nextdit()
    x, t, ctx = torch.randn(1, 4, 8, 8), torch.tensor([0.6]), torch.randn(1, 6, 16)
    ctrl_lat = torch.randn(1, 4, 8, 8)
    with torch.inference_mode():
        base = dit(x, t, ctx)

    patch = ZImageFunVXPatch(model, ctrl_lat, strength=1.0)
    patch.attach(dit)
    with torch.inference_mode():
        on = dit(x, t, ctx)
    assert (on - base).abs().max().item() > 1e-3

    patch.strength = 0.0
    with torch.inference_mode():
        off = dit(x, t, ctx)
    torch.testing.assert_close(off, base)

    # the refiner hints alone change the output only for the gated (2.x) refiner
    patch.strength = 1.0
    with torch.no_grad():
        for b in model.control_layers_blocks:
            b.after_proj.weight.zero_()
            b.after_proj.bias.zero_()
    with torch.inference_mode():
        refiner_only = dit(x, t, ctx)
    assert ((refiner_only - base).abs().max().item() > 1e-4) is gated

    patch.detach()
    with torch.inference_mode():
        torch.testing.assert_close(dit(x, t, ctx), base)
