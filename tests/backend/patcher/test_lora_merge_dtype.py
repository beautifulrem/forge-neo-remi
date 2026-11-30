import torch

from backend import memory_management
from backend.patcher.base import ModelPatcher


class Tiny(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.layer.weight = torch.nn.Parameter(weight, requires_grad=False)


def test_a_strength_zero_lora_leaves_bf16_weights_intact_on_an_fp16_compute_dtype(monkeypatch):
    # bf16 values below fp16's normal range (6.1e-5) lose bits or flush to zero in an fp16 round trip
    weight = torch.tensor([[1e-7, -3e-6, 2e-5, 0.5], [7e3, 1e-9, -4e-7, 1.0]], dtype=torch.bfloat16)
    monkeypatch.setattr(memory_management, "lora_compute_dtype", lambda device: torch.float16)
    patcher = ModelPatcher(Tiny(weight.clone()), torch.device("cpu"), torch.device("cpu"))
    patcher.add_patches({"layer.weight": ("diff", (torch.ones_like(weight),))}, strength_patch=0.0)

    merged = patcher.patch_weight_to_device("layer.weight", return_weight=True)

    assert merged.dtype == torch.bfloat16
    assert torch.equal(merged, weight)
