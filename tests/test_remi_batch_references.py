"""Reference-conditioned DiTs at batch size 2: the engines store one reference
(the encoding of ``x[:1]``), the sampler may pass several rows (batch size,
or cond and uncond merged in one call)."""

from __future__ import annotations

import pytest
import torch

from backend import operations
from backend.args import dynamic_args


@pytest.fixture
def clean_dynamic_args():
    saved = {name: getattr(dynamic_args, name, None) for name in ("ref_latents", "edit", "lq_latent", "pid")}
    yield
    for name, value in saved.items():
        setattr(dynamic_args, name, value)


def _build(ctor):
    torch.manual_seed(0)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        model = ctor()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.02)
    return model.eval()


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_qwen_image_edit_reference_expands_to_the_batch(clean_dynamic_args, batch):
    from backend.nn.qwen import QwenImageTransformer2DModel

    model = _build(lambda: QwenImageTransformer2DModel(patch_size=2, in_channels=64, out_channels=16, num_layers=1, attention_head_dim=32, num_attention_heads=2, joint_attention_dim=64, axes_dims_rope=(4, 14, 14), image_model="qwen_image"))
    generator = torch.Generator().manual_seed(1)
    reference = torch.randn(1, 16, 1, 8, 8, generator=generator)
    x = torch.randn(1, 16, 1, 8, 8, generator=generator).expand(batch, -1, -1, -1, -1)
    context = torch.randn(1, 7, 64, generator=generator).expand(batch, -1, -1)
    dynamic_args.ref_latents = [reference]
    dynamic_args.edit = True
    with torch.inference_mode():
        out = model(x, torch.full((batch,), 0.6), context)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    for row in range(1, batch):  # identical rows, identical outputs: the reference reached every row
        torch.testing.assert_close(out[row], out[0])


@pytest.mark.parametrize("batch", [1, 2])
def test_pid_lq_latent_expands_to_the_batch(clean_dynamic_args, batch):
    from backend.nn.pixeldit.pid import PidNet

    model = _build(lambda: PidNet(lq_latent_channels=16, lq_hidden_dim=32, lq_num_res_blocks=1, lq_interval=1, sr_scale=4, latent_spatial_down_factor=8, lq_latent_unpatchify_factor=1, lq_conv_padding_mode="replicate", lq_gate_per_token=False, pit_lq_inject=True, rope_ref_h=2048, rope_ref_w=2048, in_channels=3, num_groups=2, hidden_size=64, pixel_hidden_size=16, pixel_attn_hidden_size=32, pixel_num_groups=2, patch_depth=2, pixel_depth=1, patch_size=16, txt_embed_dim=64, txt_max_length=300))
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(1, 3, 64, 64, generator=generator).expand(batch, -1, -1, -1)
    context = torch.randn(1, 7, 64, generator=generator).expand(batch, -1, -1)
    dynamic_args.lq_latent = [torch.randn(1, 16, 2, 2, generator=generator), torch.tensor([0.3])]
    dynamic_args.pid = True
    with torch.inference_mode():
        out = model(x, torch.full((batch,), 0.6), context)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    if batch > 1:
        torch.testing.assert_close(out[1], out[0])
