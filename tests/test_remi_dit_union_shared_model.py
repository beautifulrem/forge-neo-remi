"""Two Fun ControlNet-Union units naming one file run on one model (``backend/nn/dit_control_patch.py``,
``modules_forge/shared.py``): each unit loaded its own copy, two Qwen-Image-2.1 units held two
3.8B-parameter models on the GPU and a job took 235-280 s against 90 s."""

from __future__ import annotations

import os

import torch
from safetensors.torch import save_file

import modules_forge.shared as forge_shared
from backend import utils
from backend.nn import dit_control_patch as dcp


def _tiny_union_file(path) -> str:
    ctrl = dcp.Qwen21FunControlNet(inner_dim=32, num_attention_heads=2, attention_head_dim=16, mlp_ratio=2, fused_mlp=False, control_in_dim=17, latent_channels=8, num_base_layers=4, control_layers=[0, 2])
    save_file({k: v.contiguous() for k, v in ctrl.state_dict().items()}, str(path))
    return str(path)


def _loader(monkeypatch):
    reads = []
    real = utils.load_torch_file

    def counting(path, *args, **kwargs):
        reads.append(os.path.basename(str(path)))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(forge_shared.utils, "load_torch_file", counting)
    monkeypatch.setattr(forge_shared, "supported_control_models", [dcp.DiTControlNetUnionPatcher])
    return reads


def test_two_units_on_one_file_share_the_model_and_keep_their_own_settings(tmp_path, monkeypatch):
    reads = _loader(monkeypatch)
    path = _tiny_union_file(tmp_path / "Qwen-Image-2.1-Fun-Controlnet-Union.safetensors")

    first = forge_shared.try_load_supported_control_model(path)
    second = forge_shared.try_load_supported_control_model(path)

    assert isinstance(first, dcp.DiTControlNetUnionPatcher) and isinstance(second, dcp.DiTControlNetUnionPatcher)
    assert first is not second
    assert second.control_model is first.control_model  # one copy of the weights
    assert reads == ["Qwen-Image-2.1-Fun-Controlnet-Union.safetensors"]  # the file is read once
    first.strength, second.strength = 0.5, 1.0
    assert (first.strength, second.strength) == (0.5, 1.0) and first._patch is None and second._patch is None


def test_another_file_or_a_replaced_file_or_another_run_dtype_builds_its_own_model(tmp_path, monkeypatch):
    reads = _loader(monkeypatch)
    a = _tiny_union_file(tmp_path / "a.safetensors")
    b = _tiny_union_file(tmp_path / "b.safetensors")

    held = forge_shared.try_load_supported_control_model(a)
    assert forge_shared.try_load_supported_control_model(b).control_model is not held.control_model

    stat = os.stat(a)
    os.utime(a, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # replaced under the same name
    assert forge_shared.try_load_supported_control_model(a).control_model is not held.control_model

    monkeypatch.setattr(dcp, "_run_dtype", lambda: torch.float16)  # a checkpoint that runs in fp16
    assert forge_shared.try_load_supported_control_model(a).control_model is not held.control_model
    assert len(reads) == 4


def test_a_model_no_unit_holds_is_not_kept(tmp_path, monkeypatch):
    reads = _loader(monkeypatch)
    path = _tiny_union_file(tmp_path / "c.safetensors")
    forge_shared.try_load_supported_control_model(path)  # dropped: the next job reads the file again
    import gc

    gc.collect()
    forge_shared.try_load_supported_control_model(path)
    assert len(reads) == 2
    assert dcp.DiTControlNetUnionPatcher.try_reuse(None) is None
    assert dcp.DiTControlNetUnionPatcher.try_reuse(tmp_path / "missing.safetensors") is None


class _Model:
    def __init__(self):
        self.moves = []

    def to(self, device=None, **_):
        self.moves.append(str(device))
        return self


class _Patch:
    def detach(self):
        pass


def test_the_shared_model_stays_on_the_gpu_while_another_unit_is_attached(monkeypatch):
    monkeypatch.setattr(dcp.memory_management, "unet_offload_device", lambda: torch.device("cpu"))
    model = _Model()
    model.family = "qwen21"
    skipped, running = dcp.DiTControlNetUnionPatcher(model), dcp.DiTControlNetUnionPatcher(model)
    running._patch = _Patch()

    # ControlNet's error path: the skipped unit is cleaned up before the other unit samples
    skipped.process_after_every_sampling()
    assert model.moves == []

    running.process_after_every_sampling()  # the last unit attached offloads it
    assert model.moves == ["cpu"] and running._patch is None
    skipped.process_after_every_sampling()
    assert model.moves == ["cpu", "cpu"]
