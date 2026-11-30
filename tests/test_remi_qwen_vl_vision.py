"""Qwen2.5-VL's vision tower (Qwen-Image-Edit's image tokens) against transformers' with the same random weights.

The tower runs its blocks on the patches in window order; transformers puts the merged tokens back in raster
order at the end (``argsort(window_index)``), so the LLM sees image token (row, column) where its position ids
say it is."""

from __future__ import annotations

import pytest
import torch

from backend.nn.llm import qwen_vl

transformers = pytest.importorskip("transformers")
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig  # noqa: E402
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel  # noqa: E402


def _towers():
    torch.manual_seed(0)
    config = Qwen2_5_VLVisionConfig(depth=8, hidden_size=64, intermediate_size=96, num_heads=4, out_hidden_size=48, in_channels=3, patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[7, 15, 23, 31])
    config._attn_implementation = "eager"
    reference = Qwen2_5_VisionTransformerPretrainedModel(config).float().eval()
    for p in reference.parameters():
        torch.nn.init.normal_(p, std=0.05)
    remi = qwen_vl.Qwen2VLVisionTransformer(hidden_size=64, output_hidden_size=48, intermediate_size=96, num_heads=4, num_layers=8).float().eval()
    remi.load_state_dict(reference.state_dict())
    return reference, remi


@pytest.mark.parametrize("size", [(392, 392), (280, 448), (224, 224)])  # 14 x 14 merged tokens (windows of 4 x 4 do not divide it), 10 x 16, 8 x 8
def test_vision_tokens_come_out_in_raster_order(size):
    reference, remi = _towers()
    image = torch.rand(1, size[0], size[1], 3)
    pixels, grid = qwen_vl.process_qwen2vl_images(image, resample="bicubic_uint8")
    with torch.no_grad():
        expected = reference(pixels, grid_thw=grid)
        got = remi(pixels, grid)
    assert got.shape == expected.shape == (grid[0, 1] * grid[0, 2] // 4, 48)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
