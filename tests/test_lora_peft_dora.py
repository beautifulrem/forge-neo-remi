"""PEFT DoRA (``lora_magnitude_vector``) is applied as PEFT merges it:
W' = m * (W + s * B @ A) / ||W + s * B @ A||, the norm taken per output channel."""

import pytest
import torch

from backend import memory_management
from backend.patcher.base import ModelPatcher
from modules_forge.packages.comfy.lora import load_lora


class Tiny(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.layer.weight = torch.nn.Parameter(weight, requires_grad=False)


def _merge(lora, key, weight, strength=1.0):
    patcher = ModelPatcher(Tiny(weight.clone()), torch.device("cpu"), torch.device("cpu"))
    patches, remaining = load_lora(lora, {key: "layer.weight"})
    assert remaining == {}  # every key, the magnitude too, was read
    patcher.add_patches(patches, strength_patch=strength)
    return patcher.patch_weight_to_device("layer.weight", return_weight=True), patches


@pytest.mark.parametrize(
    ("key", "magnitude_key"),
    [
        # diffusers' kohya conversion: the magnitude keeps a dot before the last module name
        ("lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1_to_k", "lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1.to_k.lora_magnitude_vector"),
        ("lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1_to_k", "lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1_to_k.lora_magnitude_vector"),
    ],
)
def test_a_peft_magnitude_vector_is_applied_as_peft_merges_it(monkeypatch, key, magnitude_key):
    monkeypatch.setattr(memory_management, "lora_compute_dtype", lambda device: torch.float32)
    torch.manual_seed(0)
    weight, down, up = torch.randn(6, 5), torch.randn(2, 5), torch.randn(6, 2)
    magnitude = torch.rand(6) + 0.5
    lora = {f"{key}.lora_down.weight": down, f"{key}.lora_up.weight": up, f"{key}.alpha": torch.tensor(1.0), magnitude_key: magnitude}

    merged, patches = _merge(lora, key, weight)

    direction = weight + 0.5 * up @ down  # alpha 1 / rank 2
    expected = magnitude[:, None] * direction / direction.norm(dim=1, keepdim=True)
    assert len(patches) == 1
    assert torch.allclose(merged, expected, atol=1e-5)


def test_without_a_magnitude_the_file_is_a_plain_lora(monkeypatch):
    monkeypatch.setattr(memory_management, "lora_compute_dtype", lambda device: torch.float32)
    torch.manual_seed(0)
    weight, down, up = torch.randn(6, 5), torch.randn(2, 5), torch.randn(6, 2)
    key = "lora_unet_x_to_k"
    merged, _ = _merge({f"{key}.lora_down.weight": down, f"{key}.lora_up.weight": up, f"{key}.alpha": torch.tensor(2.0)}, key, weight)
    assert torch.allclose(merged, weight + up @ down, atol=1e-5)


def test_a_lycoris_output_axis_dora_scale_uses_the_merged_norm(monkeypatch):
    monkeypatch.setattr(memory_management, "lora_compute_dtype", lambda device: torch.float32)
    torch.manual_seed(1)
    weight, down, up = torch.randn(6, 5), torch.randn(2, 5), torch.randn(6, 2)
    scale = torch.rand(6, 1) + 0.5
    key = "lora_unet_x_to_k"
    lora = {f"{key}.lora_down.weight": down, f"{key}.lora_up.weight": up, f"{key}.alpha": torch.tensor(2.0), f"{key}.dora_scale": scale}

    merged, _ = _merge(lora, key, weight)

    direction = weight + up @ down
    assert torch.allclose(merged, scale * direction / direction.norm(dim=1, keepdim=True), atol=1e-5)
