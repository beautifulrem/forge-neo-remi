"""``refuse_unusable_svdq``: an SVDQuant (Nunchaku) checkpoint the install or the GPU cannot run is
refused with its name and the remedy, before a loader calls ``None.from_pretrained`` or an FP4 kernel
leaves a sticky CUDA error behind (seen on an L40S with svdq-fp4_r32-z-image-turbo)."""

import json
import sys
import types

import pytest
import torch

from backend.loader import UnsupportedModelError, refuse_unusable_svdq

INT4 = {"quantization_config": json.dumps({"method": "svdquant", "weight": {"dtype": "int4", "group_size": 64}})}
FP4 = {"quantization_config": json.dumps({"method": "svdquant", "weight": {"dtype": "fp4_e2m1_all", "group_size": 16}})}


@pytest.fixture
def nunchaku(monkeypatch):
    """A stand-in ``nunchaku.utils`` whose ``get_precision`` answers ``state['gpu']``."""
    state = {"gpu": "int4"}
    utils = types.ModuleType("nunchaku.utils")
    utils.get_precision = lambda *a, **k: state["gpu"]
    package = types.ModuleType("nunchaku")
    package.utils = utils
    monkeypatch.setitem(sys.modules, "nunchaku", package)
    monkeypatch.setitem(sys.modules, "nunchaku.utils", utils)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Test GPU")
    return state


def test_without_the_package_the_checkpoint_is_refused_with_the_flag(monkeypatch):
    import modules.launch_utils as launch_utils

    monkeypatch.setattr(launch_utils, "_torch_version", lambda: ("2.14.0", "cu130"))
    monkeypatch.setitem(sys.modules, "nunchaku", None)
    monkeypatch.setitem(sys.modules, "nunchaku.utils", None)
    with pytest.raises(UnsupportedModelError, match=r"svdq-int4_r32-flux\.1-dev\.safetensors.*--nunchaku"):
        refuse_unusable_svdq("/models/svdq-int4_r32-flux.1-dev.safetensors", INT4)


def test_without_a_wheel_for_this_torch_the_refusal_names_the_real_fix(monkeypatch):
    """On the cu126 PyTorch (driver < 580) --nunchaku skips pip: no Nunchaku wheel exists for it, and the
    cu13.0 wheel fails with ``libcudart.so.13: cannot open shared object file``. "relaunch with --nunchaku"
    would send the user round in a circle."""
    import modules.launch_utils as launch_utils

    monkeypatch.setitem(sys.modules, "nunchaku", None)
    monkeypatch.setitem(sys.modules, "nunchaku.utils", None)
    monkeypatch.setattr(launch_utils, "_torch_version", lambda: ("2.14.0", "cu126"))
    monkeypatch.setattr(launch_utils, "nvidia_driver_major", lambda: 550)
    with pytest.raises(UnsupportedModelError) as refused:
        refuse_unusable_svdq("/models/svdq-int4_r32-flux.1-dev.safetensors", INT4)
    message = str(refused.value)
    assert "CUDA 12.6" in message and "update the NVIDIA driver to 580" in message and "--reinstall-torch --nunchaku" in message
    assert not message.endswith("relaunch with --nunchaku")

    monkeypatch.setattr(launch_utils, "_torch_version", lambda: ("2.14.0", "cu130"))
    with pytest.raises(UnsupportedModelError, match=r"; relaunch with --nunchaku$"):
        refuse_unusable_svdq("/models/svdq-int4_r32-flux.1-dev.safetensors", INT4)


@pytest.mark.parametrize(("gpu", "metadata", "refused"), [("int4", INT4, False), ("fp4", FP4, False), ("int4", FP4, True), ("fp4", INT4, False), ("int4", {}, False)])
def test_fp4_files_need_a_gpu_with_fp4_kernels(nunchaku, gpu, metadata, refused):
    nunchaku["gpu"] = gpu
    if refused:
        with pytest.raises(UnsupportedModelError, match="cannot run on this GPU"):
            refuse_unusable_svdq("/models/x.safetensors", metadata)
    else:
        refuse_unusable_svdq("/models/x.safetensors", metadata)


@pytest.mark.parametrize(("flux_engine", "gpu", "refused"), [(True, "fp4", True), (True, "int4", False), (False, "fp4", False)])
def test_int4_flux_on_an_fp4_gpu_is_refused_by_name(nunchaku, flux_engine, gpu, refused):
    """On an RTX PRO 6000 (sm_120) Nunchaku's C++ Flux engine raised ``Please use "fp4" quantization for
    Blackwell GPUs`` and the job failed as an internal server error; Z-Image / Qwen-Image INT4 ran there."""
    nunchaku["gpu"] = gpu
    if refused:
        with pytest.raises(UnsupportedModelError, match=r"svdq-int4_r32-flux\.1-dev\.safetensors: an SVDQuant INT4 Flux checkpoint cannot run on this GPU.*svdq-fp4_"):
            refuse_unusable_svdq("/models/svdq-int4_r32-flux.1-dev.safetensors", INT4, flux_engine=flux_engine)
    else:
        refuse_unusable_svdq("/models/svdq-int4_r32-flux.1-dev.safetensors", INT4, flux_engine=flux_engine)


def test_svdq_t5_speaks_the_text_engine_interface(monkeypatch):
    """``SDClipModel`` reads ``num_layers`` and calls ``forward(input_ids, attention_mask, embeds=...)``
    for ``(last_hidden_state, intermediate)``, as it does for ``backend.nn.t5.T5``."""
    from transformers import T5Config, T5EncoderModel

    from backend.nn import svdq

    config = T5Config(vocab_size=32, d_model=8, d_kv=4, d_ff=16, num_layers=2, num_heads=2)
    torch.manual_seed(0)
    tiny = T5EncoderModel(config).eval()
    monkeypatch.setattr(svdq, "NunchakuT5EncoderModel", types.SimpleNamespace(from_pretrained=lambda path: tiny))

    model = svdq.SVDQT5("/models/awq-int4-flux.1-t5xxl")
    t5 = model.transformer
    tokens = torch.tensor([[3, 7, 1, 0]])
    with torch.no_grad():
        from_ids, intermediate = t5(tokens)
        from_embeds, _ = t5(None, None, embeds=t5.shared(tokens))

    assert t5.num_layers == 2
    assert intermediate is None
    assert from_ids.shape == (1, 4, 8)
    assert torch.allclose(from_ids, from_embeds)
