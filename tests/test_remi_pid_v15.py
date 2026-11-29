"""PiD v1 and v1.5 (nvidia/PiD, July 2026: ``PiD_v1pt5_res2kto4k_*``; Comfy-Org/PixelDiT
``pid_1.5_*``): detection tells the releases apart from their safetensors headers, every
released tensor lands on the model (bf16 and INT8-ConvRot files), and both builds run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from backend.args import dynamic_args

MANIFEST = json.loads((Path(__file__).resolve().parent / "fixtures" / "pid_header_manifest.json").read_text(encoding="utf-8"))
RELEASES = [name for name in MANIFEST if not name.startswith("_")]
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8, "F16": torch.float16}
CONVROT = b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'


def _state_dict(release: str) -> dict[str, torch.Tensor]:
    """Shape-only stand-ins (meta tensors) of the release's header; the INT8 files' per-layer
    ``comfy_quant`` records hold their real JSON."""

    sd = {}
    for spec, indices in MANIFEST[release]["tensors"].items():
        key, shape, dtype = spec.split(" ")
        for i in [None] if indices is None else indices:
            name = key if i is None else key.replace("{}", str(i), 1)
            if name.endswith(".comfy_quant"):
                sd[name] = torch.tensor(list(CONVROT), dtype=torch.uint8)
            else:
                sd[name] = torch.empty(json.loads(shape), dtype=DTYPES[dtype], device="meta")
    return sd


EXPECTED = {
    "v1_flux1": {"lq_hidden_dim": 512, "lq_latent_channels": 16, "latent_spatial_down_factor": 8, "lq_interval": 2},
    "v1.5_flux1": {"lq_hidden_dim": 1024, "lq_latent_channels": 16, "latent_spatial_down_factor": 8, "lq_latent_unpatchify_factor": 1},
    "v1.5_qwenimage": {"lq_hidden_dim": 1024, "lq_latent_channels": 16, "latent_spatial_down_factor": 8, "lq_latent_unpatchify_factor": 1},
    "v1.5_flux2": {"lq_hidden_dim": 1024, "lq_latent_channels": 128, "latent_spatial_down_factor": 16, "lq_latent_unpatchify_factor": 2},
    "v1.5_flux1_int8_convrot": {"lq_hidden_dim": 1024, "lq_latent_channels": 16, "latent_spatial_down_factor": 8, "lq_latent_unpatchify_factor": 1},
}
V15 = {"lq_conv_padding_mode": "replicate", "lq_gate_per_token": True, "pit_lq_inject": True, "rope_ref_h": 2048, "rope_ref_w": 2048}


def test_the_manifest_covers_v1_and_every_v15_latent_space():
    assert set(RELEASES) == set(EXPECTED)
    assert all(MANIFEST[r]["repo"] == "Comfy-Org/PixelDiT" for r in RELEASES)


@pytest.mark.parametrize("release", RELEASES)
def test_detection_routes_and_tells_the_releases_apart(release):
    import huggingface_guess
    from huggingface_guess import model_list

    from backend.diffusion_engine.pid import PiD
    from backend.state_dict import convert_quantization

    sd, _ = convert_quantization(_state_dict(release), {})
    guess = huggingface_guess.guess(sd)
    assert type(guess) is model_list.PiD and guess.unet_key_prefix == ["net."]
    assert PiD.matched_guesses == [model_list.PiD]
    config = guess.unet_config
    for key, value in EXPECTED[release].items():
        assert config[key] == value, key
    if release.startswith("v1.5"):
        assert {k: config[k] for k in V15} == V15
    else:  # v1: per-channel gates, no PiT injection, the PixelDiT defaults
        assert not any(k in config for k in V15)


@pytest.mark.parametrize("release", [r for r in RELEASES if "int8" not in r])
def test_every_released_tensor_lands_on_the_model(release):
    import huggingface_guess

    from backend.loader import process_pid
    from backend.nn.pixeldit.pid import PidNet

    sd = _state_dict(release)
    config = huggingface_guess.guess(sd).unet_config
    unet = dict(sd.items())
    process_pid(unet)
    with torch.device("meta"):
        net = PidNet(**config)
    model = {k: tuple(v.shape) for k, v in net.state_dict().items()}
    loaded = {k: tuple(v.shape) for k, v in unet.items()}
    assert sorted(set(model) - set(loaded)) == [] and sorted(set(loaded) - set(model)) == []
    assert [k for k in model if model[k] != loaded[k]] == []
    assert ("lq_proj.pit_head.weight" in model) is release.startswith("v1.5")


def test_int8_convrot_quantizes_only_linear_weights_the_bf16_file_has():
    sd = _state_dict("v1.5_flux1_int8_convrot")
    bf16 = _state_dict("v1.5_flux1")
    quantized = [k[: -len(".comfy_quant")] for k in sd if k.endswith(".comfy_quant")]
    assert quantized and all(sd[f"{q}.weight"].dtype == torch.int8 and f"{q}.weight_scale" in sd for q in quantized)
    assert all(bf16[f"{q}.weight"].ndim == 2 and bf16[f"{q}.weight"].shape == sd[f"{q}.weight"].shape for q in quantized)
    # the PiD-specific heads, gates and the pixel blocks' AdaLN (split on load) stay BF16
    assert not any("lq_proj" in q or "pit_lq_gate" in q or ("adaLN_modulation." in q and "pixel_blocks" in q) for q in quantized)
    assert {k for k in sd if not k.endswith((".comfy_quant", ".weight_scale"))} == set(bf16)


@pytest.mark.parametrize("v15", [False, True])
def test_tiny_v1_and_v15_builds_run(v15):
    from backend.nn.pixeldit.pid import PidNet

    extra = {"lq_conv_padding_mode": "replicate", "lq_gate_per_token": True, "pit_lq_inject": True, "rope_ref_h": 2048, "rope_ref_w": 2048} if v15 else {}
    torch.manual_seed(0)
    net = PidNet(lq_latent_channels=16, lq_hidden_dim=32, lq_num_res_blocks=1, lq_interval=1, sr_scale=4, latent_spatial_down_factor=8, in_channels=3, num_groups=2, hidden_size=64, pixel_hidden_size=16, pixel_attn_hidden_size=32, pixel_num_groups=2, patch_depth=2, pixel_depth=1, patch_size=16, txt_embed_dim=64, txt_max_length=300, **extra).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.05)
    assert (net.pit_lq_gate is not None) is v15
    saved = list(dynamic_args.lq_latent)
    try:
        dynamic_args.lq_latent = [torch.randn(1, 16, 2, 2), torch.tensor([0.0])]
        with torch.inference_mode():
            out = net(torch.randn(1, 3, 64, 64), torch.tensor([0.5]), torch.randn(1, 7, 64))
    finally:
        dynamic_args.lq_latent = saved
    assert out.shape == (1, 3, 64, 64) and torch.isfinite(out).all()
