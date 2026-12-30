"""Qwen-Image-Edit-2511: the reference latents are embedded at timestep 0 while the noisy latent
keeps t (ComfyUI ``index_timestep_zero``, diffusers ``zero_cond_t``). Detection reads the
``__index_timestep_zero__`` marker key, with "2511" in an edit checkpoint's file name as the
fallback for files that dropped it; Qwen-Image and Qwen-Image-Edit 2509 keep the noisy timestep."""

from __future__ import annotations

import types

import pytest
import torch

from backend import operations
from backend.args import dynamic_args
from backend.nn import qwen as qwen_nn

TINY = {"patch_size": 2, "in_channels": 64, "out_channels": 16, "num_layers": 2, "attention_head_dim": 32, "num_attention_heads": 2, "joint_attention_dim": 64, "axes_dims_rope": (4, 14, 14), "image_model": "qwen_image"}


@pytest.fixture
def clean_dynamic_args():
    saved = {name: getattr(dynamic_args, name, None) for name in ("ref_latents", "edit")}
    dynamic_args.ref_latents = []
    yield
    for name, value in saved.items():
        setattr(dynamic_args, name, value)


def _init(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=gen) * 0.05)
    return model.eval()


def _build(**extra) -> qwen_nn.QwenImageTransformer2DModel:
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        model = qwen_nn.QwenImageTransformer2DModel(**{**TINY, **extra})
    return _init(model)


def _inputs(batch: int = 2, refs: int = 1):
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(batch, 16, 1, 8, 8, generator=gen)
    context = torch.randn(batch, 7, 64, generator=gen)
    references = [torch.randn(1, 16, 1, 8, 6 + 2 * i, generator=gen) for i in range(refs)]
    return x, torch.tensor([0.7, 0.3][:batch]), context, references


def _run(model, x, t, context, references):
    dynamic_args.ref_latents = list(references)
    with torch.inference_mode():
        return model(x, t, context)


# region the block against diffusers' QwenImageTransformerBlock(zero_cond_t=True)


def test_block_matches_diffusers_zero_cond_t():
    diffusers_qwen = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage")

    dim, heads, head_dim, batch, noisy, ref, txt = 64, 2, 32, 2, 12, 10, 5
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        ours = qwen_nn.QwenImageTransformerBlock(dim=dim, num_attention_heads=heads, attention_head_dim=head_dim)
    _init(ours)
    theirs = diffusers_qwen.QwenImageTransformerBlock(dim=dim, num_attention_heads=heads, attention_head_dim=head_dim, zero_cond_t=True).eval()
    missing, unexpected = theirs.load_state_dict(ours.state_dict(), strict=False)
    assert not unexpected and not [k for k in missing if not k.endswith(("norm_q.weight", "norm_k.weight"))]
    theirs.load_state_dict(ours.state_dict())

    gen = torch.Generator().manual_seed(2)
    img = torch.randn(batch, noisy + ref, dim, generator=gen)
    txt_h = torch.randn(batch, txt, dim, generator=gen)
    temb = torch.randn(2 * batch, dim, generator=gen)  # noisy rows, then the t=0 rows
    # angle 0 everywhere: our rotary embedding is the identity, as diffusers' without one
    pe = qwen_nn.EmbedND(dim=head_dim, theta=10000, axes_dim=[4, 14, 14])(torch.zeros(batch, txt + noisy + ref, 3)).squeeze(1).unsqueeze(2)
    modulate_index = torch.tensor([[0] * noisy + [1] * ref] * batch, dtype=torch.int)

    with torch.inference_mode():
        our_txt, our_img = ours(img, txt_h, None, temb, pe, timestep_zero_index=noisy)
        their_txt, their_img = theirs(img, txt_h, None, temb, None, None, modulate_index=modulate_index)
    torch.testing.assert_close(our_img, their_img, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(our_txt, their_txt, rtol=1e-4, atol=1e-5)


def test_block_without_index_is_unchanged():
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        block = qwen_nn.QwenImageTransformerBlock(dim=64, num_attention_heads=2, attention_head_dim=32)
    _init(block)
    gen = torch.Generator().manual_seed(3)
    img, txt, temb = torch.randn(2, 9, 64, generator=gen), torch.randn(2, 4, 64, generator=gen), torch.randn(2, 64, generator=gen)
    pe = qwen_nn.EmbedND(dim=32, theta=10000, axes_dim=[4, 14, 14])(torch.randn(2, 13, 3, generator=gen)).squeeze(1).unsqueeze(2)
    with torch.inference_mode():
        txt_out, img_out = block(img, txt, None, temb, pe)
        # the same t in both halves with the split at any index: the plain modulation
        txt_split, img_split = block(img, txt, None, torch.cat([temb, temb]), pe, timestep_zero_index=5)
    torch.testing.assert_close(img_split, img_out)
    torch.testing.assert_close(txt_split, txt_out)


def test_nunchaku_modulation_splits_like_the_bf16_block():
    from backend.nn import svdq

    gen = torch.Generator().manual_seed(4)
    x, mod = torch.randn(2, 9, 8, generator=gen), torch.randn(4, 24, generator=gen)
    fake = types.SimpleNamespace(scale_shift=1.0)
    out, (g0, g1) = svdq.NunchakuQwenImageTransformerBlock._modulate(fake, x, mod.clone(), 5)
    shift, scale, gate = mod.chunk(3, dim=-1)
    expected = torch.cat((x[:, :5] * (scale[:2] + 1).unsqueeze(1) + shift[:2].unsqueeze(1), x[:, 5:] * (scale[2:] + 1).unsqueeze(1) + shift[2:].unsqueeze(1)), dim=1)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(g0, gate[:2].unsqueeze(1))
    torch.testing.assert_close(g1, gate[2:].unsqueeze(1))


# endregion

# region the whole DiT


def test_marker_buffer_loads_without_unexpected_keys():
    model = _build(default_ref_method=qwen_nn.TIMESTEP_ZERO)
    sd = dict(model.state_dict())
    assert sd[qwen_nn.TIMESTEP_ZERO_MARKER].shape == (0,)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    assert qwen_nn.TIMESTEP_ZERO_MARKER not in _build().state_dict()  # 2509 / Qwen-Image: no marker


def test_2511_file_without_marker_reports_nothing_missing():
    # lightx2v's merged 2511 files carry no marker; "2511" in the name selects the method instead
    model = _build(default_ref_method=qwen_nn.TIMESTEP_ZERO)
    sd = {k: v for k, v in model.state_dict().items() if k != qwen_nn.TIMESTEP_ZERO_MARKER}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    assert qwen_nn.TIMESTEP_ZERO_MARKER not in sd  # the caller's dict is left alone


@pytest.mark.parametrize("refs", [1, 3])
def test_references_take_timestep_zero(clean_dynamic_args, monkeypatch, refs):
    model = _build(default_ref_method=qwen_nn.TIMESTEP_ZERO)
    x, t, context, references = _inputs(refs=refs)
    seen = {}
    original = model.time_text_embed.forward

    def spy(timestep, hidden_states):
        seen["t"] = timestep.clone()
        return original(timestep, hidden_states)

    monkeypatch.setattr(model.time_text_embed, "forward", spy)
    calls = []
    block_forward = type(model.transformer_blocks[0]).forward
    monkeypatch.setattr(type(model.transformer_blocks[0]), "forward", lambda self, *a, **k: calls.append(k.get("timestep_zero_index")) or block_forward(self, *a, **k))

    out = _run(model, x, t, context, references)
    assert out.shape == x.shape and torch.isfinite(out).all()
    torch.testing.assert_close(seen["t"], torch.cat([t, torch.zeros_like(t)]))
    assert calls == [16] * len(model.transformer_blocks)  # 8x8 latent at patch 2: the 16 noisy tokens come first


def test_zero_differs_from_noisy_only_with_references(clean_dynamic_args):
    zero, noisy = _build(default_ref_method=qwen_nn.TIMESTEP_ZERO), _build()
    x, t, context, references = _inputs()
    out_zero, out_noisy = _run(zero, x, t, context, references), _run(noisy, x, t, context, references)
    assert (out_zero - out_noisy).abs().max() > 1e-4
    # txt2img (no reference): the 2511 marker changes nothing
    torch.testing.assert_close(_run(zero, x, t, context, []), _run(noisy, x, t, context, []))


def test_replace_patch_passes_the_split(clean_dynamic_args):
    model = _build(default_ref_method=qwen_nn.TIMESTEP_ZERO)
    x, t, context, references = _inputs()
    plain = _run(model, x, t, context, references)
    replace = {("double_block", i): (lambda args, extra: extra["original_block"](args)) for i in range(len(model.transformer_blocks))}
    dynamic_args.ref_latents = list(references)
    with torch.inference_mode():
        patched = model(x, t, context, transformer_options={"patches_replace": {"dit": replace}})
    torch.testing.assert_close(patched, plain)


@pytest.mark.parametrize(
    "choice, default, expected",
    [
        ("Auto", "index", "index"),
        ("Auto", qwen_nn.TIMESTEP_ZERO, qwen_nn.TIMESTEP_ZERO),
        ("Noisy (2509)", qwen_nn.TIMESTEP_ZERO, "index"),
        ("Zero (2511)", "index", qwen_nn.TIMESTEP_ZERO),
    ],
)
def test_setting_overrides_the_detected_method(monkeypatch, choice, default, expected):
    from modules import shared

    monkeypatch.setattr(shared, "opts", types.SimpleNamespace(qwen_edit_ref_timestep=choice), raising=False)
    assert qwen_nn.resolve_ref_method(default) == expected


def test_setting_choices_match_the_backend():
    import ast
    import re
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "modules" / "shared_options.py").read_text(encoding="utf-8")
    line = next(ln for ln in source.splitlines() if '"qwen_edit_ref_timestep"' in ln)
    assert ast.literal_eval(re.search(r'\{"choices": (\(.*?\))\}', line).group(1)) == qwen_nn.REF_TIMESTEP_CHOICES


def test_noisy_setting_reproduces_2509_on_a_2511_model(clean_dynamic_args, monkeypatch):
    from modules import shared

    zero, noisy = _build(default_ref_method=qwen_nn.TIMESTEP_ZERO), _build()
    x, t, context, references = _inputs()
    monkeypatch.setattr(shared, "opts", types.SimpleNamespace(qwen_edit_ref_timestep="Noisy (2509)"), raising=False)
    torch.testing.assert_close(_run(zero, x, t, context, references), _run(noisy, x, t, context, references))


# endregion

# region detection


def _tiny_sd(marker: bool, prefix: str = "") -> dict[str, torch.Tensor]:
    model = _build(joint_attention_dim=3584, default_ref_method=qwen_nn.TIMESTEP_ZERO if marker else "index")
    return {f"{prefix}{k}": v for k, v in model.state_dict().items()}


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize("marker", [True, False])
def test_detection_reads_the_marker(prefix, marker):
    import huggingface_guess

    from backend.loader import preprocess_state_dict

    guess = huggingface_guess.guess(preprocess_state_dict(_tiny_sd(marker, prefix)))
    assert guess.huggingface_repo == "Qwen/Qwen-Image"
    assert guess.unet_config.get("default_ref_method") == ("index_timestep_zero" if marker else None)


def test_gguf_marker_reaches_the_model(tmp_path):
    """unsloth's GGUF conversions keep the empty marker: it is detected and loads into the buffer."""
    gguf = pytest.importorskip("gguf")
    import huggingface_guess
    from transformers.modeling_utils import no_init_weights

    from backend.loader import preprocess_state_dict
    from backend.state_dict import load_state_dict
    from backend.utils import load_torch_file

    path = tmp_path / "qwen-image-edit-2511-Q8_0.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen_image")
    for key, value in _tiny_sd(marker=True).items():
        writer.add_tensor(key, value.float().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sd = preprocess_state_dict(load_torch_file(str(path)))
    guess = huggingface_guess.guess(sd)
    assert guess.unet_config["default_ref_method"] == qwen_nn.TIMESTEP_ZERO
    config = {**TINY, "joint_attention_dim": 3584, **{k: v for k, v in guess.unet_config.items() if k not in ("in_channels", "num_layers")}}
    with no_init_weights(), operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False, extra_dtype="gguf"):
        model = qwen_nn.QwenImageTransformer2DModel(**config)
    load_state_dict(model, {k.removeprefix("model.diffusion_model."): v for k, v in sd.items()})
    assert tuple(getattr(model, qwen_nn.TIMESTEP_ZERO_MARKER).shape) == (0,)
    assert not any(p.is_meta for p in model.parameters())


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(
    "sd",
    [
        pytest.param(
            {"txt_norm.weight": torch.empty(3584), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="missing_img_in",
        ),
        pytest.param(
            {"txt_norm.weight": torch.empty(3584), "img_in.weight": torch.empty(64), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="1d_img_in",
        ),
        pytest.param(
            {"txt_norm.weight": torch.empty(3584), "img_in.weight": object(), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="malformed_img_in",
        ),
        pytest.param(
            {"txt_norm.weight": object(), "img_in.weight": torch.empty(3072, 64), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="malformed_txt_norm",
        ),
        pytest.param(
            {"txt_norm.weight": torch.tensor(1.0), "img_in.weight": torch.empty(3072, 64), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="0d_txt_norm",
        ),
        pytest.param(
            {"txt_norm.weight": torch.empty(4096), "img_in.weight": torch.empty(3072, 64), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="unknown_txt_norm_width_4096",
        ),
        pytest.param(
            {"txt_norm.weight": torch.empty(2560), "img_in.weight": torch.empty(3072, 64), "transformer_blocks.0.attn.to_q.weight": torch.empty(64, 64)},
            id="unknown_txt_norm_width_2560",
        ),
        pytest.param(
            {"txt_norm.weight": torch.empty(3584), "img_in.weight": torch.empty(3072, 64)},
            id="zero_transformer_blocks",
        ),
    ],
)
def test_qwen_image_detection_rejects_incomplete_or_mismatched_state_dicts(prefix, sd):
    from huggingface_guess import detection

    prefixed = {f"{prefix}{k}": v for k, v in sd.items()}
    assert detection.detect_unet_config(prefixed, prefix) is None


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_qwen_image_detection_accepts_svdq_state_dict(prefix):
    from huggingface_guess import detection

    sd = {
        f"{prefix}txt_norm.weight": torch.empty(3584),
        f"{prefix}img_in.weight": torch.empty(3072, 64),
        f"{prefix}transformer_blocks.0.attn.to_qkv.qweight": torch.empty(64, 64, dtype=torch.int8),
    }
    cfg = detection.detect_unet_config(sd, prefix)
    assert cfg == {"nunchaku": True, "image_model": "qwen_image", "in_channels": 64, "num_layers": 1}


@pytest.mark.parametrize(
    "name, marker, edit, expected_method, expected_edit",
    [
        ("qwen_image_edit_2511_bf16.safetensors", True, True, qwen_nn.TIMESTEP_ZERO, True),
        ("Qwen-Rapid-AIO-SFW-v23.safetensors", True, False, qwen_nn.TIMESTEP_ZERO, True),  # a ComfyUI-saved 2511 merge
        ("qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors", False, True, qwen_nn.TIMESTEP_ZERO, True),  # lightx2v: no marker
        ("qwen_image_edit_2509_fp8_e4m3fn.safetensors", False, True, None, True),
        ("qwen_image_bf16.safetensors", False, False, None, False),
        ("qwen_image_2512_bf16.safetensors", False, False, None, False),
        ("my_2511_folder/qwen_image_edit_2509.safetensors", False, True, None, True),  # the file's own name decides
    ],
)
def test_loader_sets_the_method(clean_dynamic_args, name, marker, edit, expected_method, expected_edit):
    from backend.loader import _set_qwen_edit_ref_method

    guess = types.SimpleNamespace(unet_config={"default_ref_method": qwen_nn.TIMESTEP_ZERO} if marker else {})
    dynamic_args.edit = edit
    _set_qwen_edit_ref_method(f"/models/Stable-diffusion/{name}", guess)
    assert guess.unet_config.get("default_ref_method") == expected_method
    assert dynamic_args.edit is expected_edit


@pytest.mark.parametrize("per_row", [True, False])
def test_lightx2v_scaled_fp8_applies_its_weight_scale(per_row):
    # lightx2v's qwen_image_edit_2511_fp8_e4m3fn_scaled_* files: FP8 weight + BF16 weight_scale, no metadata
    from backend import operations_mixed_precision as omp
    from backend.state_dict import convert_quantization, detect_quantization

    torch.manual_seed(0)
    w = torch.randn(128, 256)
    scale = (w.abs().amax(dim=1, keepdim=True) if per_row else w.abs().amax().reshape(1)) / 448.0
    stem = "transformer_blocks.0.attn.to_q"
    sd = {
        f"{stem}.weight": (w / scale).to(torch.float8_e4m3fn),
        f"{stem}.weight_scale": scale.to(torch.bfloat16),
        f"{stem}.bias": torch.zeros(128, dtype=torch.bfloat16),
        "img_in.weight": torch.randn(8, 4, dtype=torch.bfloat16),
    }
    expected = sd[f"{stem}.weight"].float() * sd[f"{stem}.weight_scale"].float()
    sd, _ = convert_quantization(sd, {})
    assert detect_quantization(sd, is_unet=True)["mixed_ops"] is True
    assert "img_in.comfy_quant" not in sd

    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True, disabled=[])
    layer = ops.Linear(256, 128, bias=True, dtype=torch.bfloat16)
    missing, unexpected = layer.load_state_dict({k.removeprefix(f"{stem}."): v for k, v in sd.items() if k.startswith(stem)}, strict=False)
    assert not missing and not unexpected
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(layer(x).float(), x.float() @ expected.T, rtol=2e-2, atol=2e-1)


def test_unscaled_fp8_and_unquantized_scales_are_left_alone():
    from backend.state_dict import convert_quantization

    sd = {"a.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn), "b.weight": torch.zeros(4, 4), "b.weight_scale": torch.ones(4, 1)}
    out, _ = convert_quantization(dict(sd), {})
    assert not any(k.endswith(".comfy_quant") for k in out)  # FP8 without a scale, or a scale beside a non-FP8 weight


# endregion

# region a Nunchaku 2511 file found by its metadata

QUANT = '{"method": "svdquant", "weight": {"dtype": "int4", "scale_dtype": null, "group_size": 64}, "activation": {"dtype": "int4", "scale_dtype": null, "group_size": 64}, "rank": 128}'
CONFIG_2511 = '{"_class_name": "QwenImageTransformer2DModel", "_diffusers_version": "0.36.0.dev0", "num_layers": 60, "patch_size": 2, "zero_cond_t": true}'
CONFIG_2509 = '{"_class_name": "QwenImageTransformer2DModel", "_diffusers_version": "0.34.0.dev0", "num_layers": 60, "patch_size": 2}'


@pytest.mark.parametrize(
    "metadata, repo, expected",
    [
        ({"config": CONFIG_2511, "quantization_config": QUANT, "model_class": "NunchakuQwenImageTransformer2DModel"}, "Qwen/Qwen-Image", True),  # QuantFunc's 2511
        ({"config": CONFIG_2509, "quantization_config": QUANT, "model_class": "NunchakuQwenImageTransformer2DModel"}, "Qwen/Qwen-Image", False),  # nunchaku-ai's 2509
        ({"config": "not json"}, "Qwen/Qwen-Image", False),
        (None, "Qwen/Qwen-Image", False),
        ({"config": CONFIG_2511}, "Qwen/Qwen-Image-2.1", False),
    ],
)
def test_2511_from_safetensors_metadata(metadata, repo, expected):
    from backend.loader import mark_qwen_edit_2511_from_metadata

    guess = types.SimpleNamespace(huggingface_repo=repo, unet_config={})
    assert mark_qwen_edit_2511_from_metadata(guess, metadata) is expected
    assert guess.unet_config.get("default_ref_method") == (qwen_nn.TIMESTEP_ZERO if expected else None)


def test_renamed_nunchaku_2511_is_an_edit_model_at_timestep_zero(clean_dynamic_args):
    """A Nunchaku 2511 file renamed without "2511" (or "edit") still embeds its references at timestep 0."""
    from backend.loader import _set_qwen_edit_ref_method, mark_qwen_edit_2511_from_metadata

    guess = types.SimpleNamespace(huggingface_repo="Qwen/Qwen-Image", unet_config={})
    mark_qwen_edit_2511_from_metadata(guess, {"config": CONFIG_2511, "quantization_config": QUANT})
    dynamic_args.edit = False  # forge_loader: no "edit" in the name
    _set_qwen_edit_ref_method("/models/Stable-diffusion/svdq_int4_balance.safetensors", guess)
    assert guess.unet_config["default_ref_method"] == qwen_nn.TIMESTEP_ZERO
    assert dynamic_args.edit is True


def test_split_state_dict_reads_the_metadata():
    import inspect

    from backend import loader

    assert "mark_qwen_edit_2511_from_metadata(guess, metadata)" in inspect.getsource(loader.split_state_dict)


# endregion
