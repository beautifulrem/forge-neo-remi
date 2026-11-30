"""SVDQuant Qwen-Image: the adaLN scale is applied once.

The nunchaku-qwen-image files store the modulation layer with the "1 +" of ``x * (1 + scale) + shift``
already in its bias (the scale chunks of block 0's bias average 1.001 and 1.063 in the FP4 file), and
Nunchaku's own loader builds every block with ``scale_shift=0``. Remi's port built them with 1.0, so
every block scaled by ``2 + scale``: on one fixed input its transformer output was 3.5 times as far
from the bf16 model's as Nunchaku's own (relative error 0.217 against 0.062 at t = 0.2).
"""

import pytest
import torch

from backend.nn import svdq

REAL_BLOCK = svdq.NunchakuQwenImageTransformerBlock


class RecordingBlock(torch.nn.Module):
    built: list[dict] = []

    def __init__(self, **kwargs):
        super().__init__()
        RecordingBlock.built.append(kwargs)


@pytest.fixture
def model(webui, monkeypatch):
    from modules import shared

    monkeypatch.setattr(shared.opts, "svdq_cpu_offload", False, raising=False)
    monkeypatch.setattr(svdq, "NunchakuQwenImageTransformerBlock", RecordingBlock)
    RecordingBlock.built = []
    return svdq.NunchakuQwenImageTransformer2DModel(num_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, axes_dims_rope=(4, 6, 6))


def test_the_blocks_take_the_scale_as_the_file_stores_it(model):
    assert [b["scale_shift"] for b in RecordingBlock.built] == [0.0, 0.0]


def test_a_fused_modulation_bias_scales_by_one_plus_scale(model):
    torch.manual_seed(0)
    x = torch.randn(1, 5, 8)
    shift, scale, gate = torch.randn(3, 1, 8)
    # the file's layer outputs 1 + scale in the scale chunk
    params = torch.cat([shift, 1 + scale, gate], dim=-1)
    block = type("Block", (), {"scale_shift": RecordingBlock.built[0]["scale_shift"]})()

    out, g = REAL_BLOCK._modulate(block, x, params.clone())

    torch.testing.assert_close(out, x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))
    torch.testing.assert_close(g, gate.unsqueeze(1))
