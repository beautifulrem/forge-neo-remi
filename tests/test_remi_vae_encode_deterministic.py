"""VAE encode (Remi): an image encodes to the same latent whatever ran before it.

``IntegratedAutoencoderKL.encode`` returned ``DiagonalGaussianDistribution.sample()``: the posterior plus
noise drawn from the unseeded global RNG. The same img2img / inpaint / FLUX.1 Fill request then gave a
different image depending on the process's RNG history (on an A100 the first FLUX.1 Fill request of a
server differed from every later one by 0.29 per pixel on average, two requests under ``--lowvram`` by 0.24).
It now returns the posterior mean, as ComfyUI does (``DiagonalGaussianRegularizer(sample=False)``)."""

from __future__ import annotations

import torch

from backend.nn.vae import DiagonalGaussianDistribution, IntegratedAutoencoderKL


def _vae(latent_channels=16):
    torch.manual_seed(0)
    vae = IntegratedAutoencoderKL(in_channels=3, out_channels=3, block_out_channels=(32, 32), layers_per_block=1, latent_channels=latent_channels, use_quant_conv=False, use_post_quant_conv=False).eval()
    with torch.no_grad():
        for p in vae.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)
    return vae


def test_an_image_encodes_to_the_same_latent_whatever_the_global_rng_did():
    vae = _vae()
    x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(1)) * 2 - 1
    with torch.no_grad():
        torch.manual_seed(123)
        a = vae.encode(x)
        torch.randn(1000)  # anything else drawing from the global RNG in between
        b = vae.encode(x)
        torch.manual_seed(7)
        c = vae.encode(x)
    assert torch.equal(a, b) and torch.equal(a, c)


def test_the_latent_is_the_posterior_mean():
    vae = _vae()
    x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(2)) * 2 - 1
    with torch.no_grad():
        moments = vae.encoder(x)
        assert torch.equal(vae.encode(x), DiagonalGaussianDistribution(moments).mode())
        assert vae.encode(x).shape[1] == 16
