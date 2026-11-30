"""Qwen-Image-2.1's VAE is RGBA (``image_channels=4``): an RGB image is encoded as opaque.

ControlNet's inpaint_only and tile_colorfix (and any extension) encode the unit's RGB image with the
model's VAE; upstream's ``Wan22VAE.encode`` raised a conv error on three channels, the error was
logged to the console only and the unit silently did nothing."""

import torch

from backend.nn.qwen21_vae import Wan22VAE


def _vae(image_channels: int) -> Wan22VAE:
    torch.manual_seed(0)
    vae = Wan22VAE(dim=16, dec_dim=16, z_dim=4, dim_mult=[1, 1], num_res_blocks=1, temporal_downsample=[False], image_channels=image_channels).eval()
    with torch.no_grad():
        for parameter in vae.parameters():  # the layers are built uninitialised (weights come from a file)
            parameter.normal_(0.0, 0.05)
    return vae


def test_an_rgb_image_is_encoded_as_opaque_rgba():
    vae = _vae(4)
    rgb = torch.rand(1, 3, 32, 32) * 2 - 1
    with torch.no_grad():
        assert torch.equal(vae.encode(rgb), vae.encode(torch.cat([rgb, torch.ones_like(rgb[:, :1])], dim=1)))
        assert vae.encode(rgb.unsqueeze(2)).shape[2] == 1  # the video layout too


def test_an_rgb_vae_is_unchanged():
    vae = _vae(3)
    rgb = torch.rand(1, 3, 32, 32) * 2 - 1
    with torch.no_grad():
        assert vae.encode(rgb).shape == (1, 4, 8, 8)
