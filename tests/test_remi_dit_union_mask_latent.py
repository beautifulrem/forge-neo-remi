"""Fun ControlNet-Union inpaint: the mask channel at latent size is VideoX-Fun's (the pixel mask cut at
0.5, then ``nearest``: ``pipeline_qwenimage21_control.py`` / ``pipeline_z_image_control.py``), and the
masked image greys exactly the pixels that mask marks."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from backend.nn.dit_control_patch import Qwen21FunControlNet, ZImageFunVXControlNet, union_inpaint_inputs

LAT = 4  # latent channels in these tiny models
SCALE = 8  # pixels per latent cell


def _pixel_mask(edge: int, size: int = 64) -> torch.Tensor:
    """1 (regenerate) left of ``edge``: an edge off the 8 px grid splits latent column edge // 8."""
    m = torch.zeros(1, 1, size, size)
    m[..., :edge] = 1.0
    return m


def _videox_keep(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(1.0 - (mask >= 0.5).float(), size=(h, w), mode="nearest")


def test_zimage_mask_channel_is_videox_funs_off_the_grid():
    model = SimpleNamespace(patch_size=1, control_in_dim=2 * LAT + 1, latent_channels=LAT)
    ctrl = torch.zeros(1, LAT, 8, 8)
    mask = _pixel_mask(41)  # pixels 40..47 are latent column 5: pixel 40 masked, 41..47 kept
    tokens = ZImageFunVXControlNet.build_control_input(model, ctrl, mask=mask, masked_latent=torch.zeros_like(ctrl))
    keep = tokens[0, :, LAT].view(8, 8)
    assert torch.equal(keep, _videox_keep(mask, 8, 8)[0, 0])
    assert keep[:, 5].eq(0).all() and keep[:, 6].eq(1).all()  # bilinear read column 5 as kept


def test_qwen21_mask_channel_is_videox_funs_off_the_grid():
    model = Qwen21FunControlNet(inner_dim=32, num_attention_heads=2, attention_head_dim=16, mlp_ratio=2, control_in_dim=2 * LAT + 1, latent_channels=LAT, num_base_layers=4, control_layers=[0, 2])
    ctrl = torch.zeros(1, LAT, 8, 8)
    keep_px = 1.0 - _pixel_mask(41)  # the patch hands Qwen-Image-2.1 the keep mask
    out = model.build_control_input(ctrl, mask=keep_px, masked_latent=torch.zeros_like(ctrl))
    assert torch.equal(out[0, LAT], F.interpolate((keep_px >= 0.5).float(), size=(8, 8), mode="nearest")[0, 0])
    assert out[0, LAT, :, 5].eq(0).all()


def test_soft_mask_is_cut_at_half_in_the_channel_and_the_grey_fill():
    model = SimpleNamespace(patch_size=1, control_in_dim=2 * LAT + 1, latent_channels=LAT)
    soft = torch.full((1, 1, 64, 64), 0.6)  # mostly regenerate
    ctrl = torch.zeros(1, LAT, 8, 8)
    keep = ZImageFunVXControlNet.build_control_input(model, ctrl, mask=soft, masked_latent=torch.zeros_like(ctrl))[0, :, LAT]
    assert keep.eq(0).all()
    cond = torch.full((1, 3, 64, 64), 0.2)
    _, _, masked = union_inpaint_inputs(cond, soft)
    assert masked.eq(0.5).all()  # as the channel says: every pixel regenerated, so every pixel grey
    _, _, kept = union_inpaint_inputs(cond, torch.full((1, 1, 64, 64), 0.4))
    assert kept.eq(0.2).all()


def test_half_mask_is_regenerated_in_the_channel_and_the_fill_alike():
    model = SimpleNamespace(patch_size=1, control_in_dim=2 * LAT + 1, latent_channels=LAT)
    half = torch.full((1, 1, 64, 64), 0.5)  # VideoX-Fun: mask >= 0.5 is regenerated
    ctrl = torch.zeros(1, LAT, 8, 8)
    keep = ZImageFunVXControlNet.build_control_input(model, ctrl, mask=half, masked_latent=torch.zeros_like(ctrl))[0, :, LAT]
    assert keep.eq(0).all()
    _, _, masked = union_inpaint_inputs(torch.full((1, 3, 64, 64), 0.2), half)
    assert masked.eq(0.5).all()
