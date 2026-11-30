"""Qwen-Image-Edit 2509 / 2511 against the reference, diffusers' QwenImageEditPlusPipeline (and the first
Qwen-Image-Edit against QwenImageEditPipeline): the text encoder's tokens, 3D rope positions and pixel values
for 1 and 3 reference images, and the DiT's rope positions for references of any size."""

from __future__ import annotations

import math
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend import operations
from backend.args import dynamic_args
from backend.nn import qwen as qwen_nn

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "backend" / "huggingface" / "Qwen" / "Qwen-Image" / "tokenizer"
PAD, VISION_START = 151655, 151652
PROMPT = "The woman in Picture 1 stands in front of the bakery in Picture 3, holding the teapot from Picture 2."
PLUS_TEMPLATE = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text"
    " instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original"
    " input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
PREPROCESSOR = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711], "max_pixels": 12845056, "min_pixels": 3136, "merge_size": 2, "patch_size": 14, "resample": 3, "rescale_factor": 1 / 255, "temporal_patch_size": 2}


def _images() -> list[Image.Image]:
    """Three photos-like images of different aspect ratios (smooth gradients plus noise, as resampling differs on both)."""
    gen = np.random.default_rng(0)
    out = []
    for h, w in ((640, 480), (500, 700), (720, 1280)):
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.stack([xx / w, yy / h, (xx + yy) / (w + h)], -1) * 200
        out.append(Image.fromarray(np.clip(base + gen.normal(0, 25, (h, w, 3)), 0, 255).astype(np.uint8)))
    return out


def _tensor(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)[None]


def _calculate_dimensions(target_area, ratio):  # diffusers pipeline_qwenimage_edit_plus
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


@pytest.fixture(scope="module")
def processor():
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(str(TOKENIZER))
    return transformers.Qwen2VLImageProcessorFast(**PREPROCESSOR), tokenizer


def _reference(processor, images, prompt=PROMPT, single=False):
    image_processor, tokenizer = processor
    if single:  # QwenImageEditPipeline: one image at 1024x1024's area, the template's own vision block
        w, h = _calculate_dimensions(1024 * 1024, images[0].width / images[0].height)
        cond = [images[0].resize((w, h), Image.LANCZOS)]
        text = PLUS_TEMPLATE.format("<|vision_start|><|image_pad|><|vision_end|>" + prompt)
    else:
        cond = []
        for im in images:
            w, h = _calculate_dimensions(384 * 384, im.width / im.height)
            cond.append(im.resize((w, h), Image.LANCZOS))
        text = PLUS_TEMPLATE.format("".join(f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(images))) + prompt)
    # Qwen2VLProcessor: each <|image_pad|> expanded to the image's merged patch count
    inputs = dict(image_processor(images=cond, return_tensors="pt"))
    ids, grids = [], iter(inputs["image_grid_thw"].tolist())
    for token in tokenizer(text)["input_ids"]:
        ids += [token] * (math.prod(next(grids)) // 4 if token == PAD else 1)
    inputs["input_ids"] = torch.tensor([ids])
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2, tokens_per_second=2), image_token_id=PAD, video_token_id=151656, vision_start_token_id=VISION_START)
    position_ids, _ = Qwen2_5_VLModel.get_rope_index(types.SimpleNamespace(config=config), inputs["input_ids"], inputs["image_grid_thw"], None, None, inputs["attention_mask"])
    return inputs, position_ids[:, 0]


class _Encoder:
    def __init__(self):
        self.chunks = []

    def encode_token_weights(self, chunk):
        self.chunks.append(chunk)
        return (torch.zeros(1, len(chunk[0]), 4),)


class _Capture(torch.nn.Module):
    def forward(self, x, *args, position_ids=None, embeds=None, **kwargs):
        self.position_ids = position_ids
        return (embeds,)


def _remi(processor, monkeypatch, images, prompt=PROMPT):
    """Runs QwenImage.get_learned_conditioning_with_image with the real tokenizer and engine; returns the token
    ids (images expanded to their pad tokens), the 3D position ids, the pixel values and the VAE inputs."""
    from backend.diffusion_engine import qwen as qwen_engine
    from backend.nn.llm import llama
    from backend.text_processing import qwen_image_engine
    from modules import shared

    monkeypatch.setattr(shared, "opts", types.SimpleNamespace(reference_max_side=1024, qwen_edit_prompt_format="Auto"), raising=False)
    encoder = _Encoder()
    monkeypatch.setattr(qwen_image_engine, "SDClipModel", lambda *a, **k: encoder)
    engine = qwen_image_engine.Qwen25VL7BEngine(text_encoder=None, tokenizer=processor[1])
    vae_inputs = []
    vae = types.SimpleNamespace(encode=lambda x: vae_inputs.append(x) or torch.zeros(1, 16, 1, 1), first_stage_model=types.SimpleNamespace(process_in=lambda s: s))
    model = qwen_engine.QwenImage.__new__(qwen_engine.QwenImage)
    model.text_processing_engine_qwen = engine
    model.forge_objects = types.SimpleNamespace(vae=vae)
    model.get_learned_conditioning_with_image([prompt], [_tensor(im) for im in images])
    dynamic_args.ref_latents = []

    stub = llama.Qwen25_7BVLI.__new__(llama.Qwen25_7BVLI)
    torch.nn.Module.__init__(stub)
    stub.model = _Capture()
    stub.visual = lambda image, grid: image  # preprocess_embed's pixel values, before the vision tower
    ids, infos, pixels = [], [], []
    for token in encoder.chunks[0][0]:
        if isinstance(token[0], dict):
            values, grid = llama.Qwen25_7BVLI.preprocess_embed(stub, token[0], torch.device("cpu"))
            n = int(grid[0][1] * grid[0][2]) // 4
            infos.append({"type": "image", "index": len(ids), "size": n, "extra": grid})
            pixels.append(values)
            ids += [PAD] * n
        else:
            ids.append(int(token[0]))
    llama.Qwen25_7BVLI.forward(stub, None, embeds=torch.zeros(1, len(ids), 4), embeds_info=infos)
    return ids, stub.model.position_ids, pixels, vae_inputs


@pytest.fixture
def clean_edit_args():
    saved = {name: getattr(dynamic_args, name) for name in ("ref_latents", "edit", "qwen_edit_single")}
    yield
    for name, value in saved.items():
        setattr(dynamic_args, name, value)


# region the text encoder's input against QwenImageEditPlusPipeline


@pytest.mark.parametrize("count", [1, 3])
def test_tokens_and_positions_match_edit_plus(processor, monkeypatch, clean_edit_args, count):
    dynamic_args.qwen_edit_single = False
    images = _images()[:count]
    inputs, position_ids = _reference(processor, images)
    ids, positions, _, _ = _remi(processor, monkeypatch, images)
    assert ids == inputs["input_ids"][0].tolist()
    assert ids.count(PAD) == int((inputs["image_grid_thw"].prod(-1) // 4).sum())
    torch.testing.assert_close(positions.long(), position_ids.long())


@pytest.mark.parametrize("count", [1, 3])
def test_pixel_values_match_the_qwen2vl_processor(processor, monkeypatch, clean_edit_args, count):
    dynamic_args.qwen_edit_single = False
    images = _images()[:count]
    inputs, _ = _reference(processor, images)
    _, _, pixels, _ = _remi(processor, monkeypatch, images)
    expected = torch.split(inputs["pixel_values"], inputs["image_grid_thw"].prod(-1).tolist())
    for ours, theirs in zip(pixels, expected, strict=True):
        assert ours.shape == theirs.shape
        # the same 8-bit Lanczos then bicubic antialias resize; torch's and torchvision's uint8 kernels round apart
        assert (ours - theirs).abs().mean() < 2e-3


def test_vae_sees_the_references_at_1024_area(processor, monkeypatch, clean_edit_args):
    dynamic_args.qwen_edit_single = False
    images = _images()
    _, _, _, vae_inputs = _remi(processor, monkeypatch, images)
    for im, x in zip(images, vae_inputs, strict=True):
        w, h = _calculate_dimensions(1024 * 1024, im.width / im.height)
        assert tuple(x.shape[1:3]) == (h, w)
        expected = torch.from_numpy(np.asarray(im.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0)
        torch.testing.assert_close(x[0], expected)


def test_first_edit_single_image_matches_edit_pipeline(processor, monkeypatch, clean_edit_args):
    dynamic_args.qwen_edit_single = True
    images = _images()[:1]
    inputs, position_ids = _reference(processor, images, single=True)
    ids, positions, _, _ = _remi(processor, monkeypatch, images)
    assert ids == inputs["input_ids"][0].tolist()
    torch.testing.assert_close(positions.long(), position_ids.long())


def test_first_edit_with_several_images_uses_picture_labels(processor, monkeypatch, clean_edit_args):
    dynamic_args.qwen_edit_single = True
    images = _images()
    inputs, _ = _reference(processor, images)
    ids, _, _, _ = _remi(processor, monkeypatch, images)
    assert ids == inputs["input_ids"][0].tolist()


@pytest.mark.parametrize(
    "choice, single, count, expected",
    [("Auto", False, 1, False), ("Auto", True, 1, True), ("Auto", True, 2, False), ("Picture N (2509, 2511)", True, 1, False), ("Single image (Qwen-Image-Edit)", False, 1, True), ("Single image (Qwen-Image-Edit)", False, 3, False)],
)
def test_prompt_format_setting(monkeypatch, clean_edit_args, choice, single, count, expected):
    from backend.diffusion_engine.qwen import single_image_prompt
    from modules import shared

    monkeypatch.setattr(shared, "opts", types.SimpleNamespace(qwen_edit_prompt_format=choice), raising=False)
    dynamic_args.qwen_edit_single = single
    assert single_image_prompt(count) is expected


def test_prompt_format_choices_match_the_backend():
    import ast
    import re

    from backend.diffusion_engine.qwen import PROMPT_FORMAT_CHOICES

    source = (ROOT / "modules" / "shared_options.py").read_text(encoding="utf-8")
    line = next(ln for ln in source.splitlines() if '"qwen_edit_prompt_format"' in ln)
    assert ast.literal_eval(re.search(r'\{"choices": (\(.*?\))\}', line).group(1)) == PROMPT_FORMAT_CHOICES


@pytest.mark.parametrize(
    "name, expected",
    [
        ("qwen_image_edit_bf16.safetensors", True),
        ("qwen_image_edit_fp8_e4m3fn.safetensors", True),
        ("Qwen_Image_Edit-Q4_K_M.gguf", True),
        ("Qwen-Image-Edit-Lightning-8steps-V1.0-bf16.safetensors", True),
        ("qwen_image_edit_2509_fp8_e4m3fn.safetensors", False),
        ("Qwen-Image-Edit-2509-Q8_0.gguf", False),
        ("qwen_image_edit_2511_bf16.safetensors", False),
        ("Qwen-Image-Edit-Plus-fp8.safetensors", False),
        ("qwen_image_bf16.safetensors", False),
    ],
)
def test_first_edit_detection(name, expected):
    from backend.loader import is_first_qwen_image_edit

    assert is_first_qwen_image_edit(f"/models/Stable-diffusion/{name}") is expected


@pytest.mark.parametrize("pipeline, expected", [("QwenImageEditPipeline", True), ("QwenImageEditPlusPipeline", False)])
def test_first_edit_detection_reads_a_diffusers_folder(tmp_path, pipeline, expected):
    import json

    from backend.loader import is_first_qwen_image_edit

    folder = tmp_path / "Qwen-Image-Edit"
    folder.mkdir()
    (folder / "model_index.json").write_text(json.dumps({"_class_name": pipeline}), encoding="utf-8")
    assert is_first_qwen_image_edit(folder) is expected


# endregion

# region the DiT's rope positions against diffusers' QwenEmbedRope

TINY = {"patch_size": 2, "in_channels": 64, "out_channels": 16, "num_layers": 2, "attention_head_dim": 32, "num_attention_heads": 2, "joint_attention_dim": 64, "axes_dims_rope": (4, 14, 14)}


def _pack(lat):
    b, c, h, w = lat.shape
    return lat.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


def _unpack(x, h, w):
    return x.view(x.shape[0], h // 2, w // 2, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(x.shape[0], 16, h, w)


@pytest.mark.parametrize("zero", [False, True])
@pytest.mark.parametrize("noisy", [(8, 8), (10, 6)])
@pytest.mark.parametrize("refs", [[], [(8, 8), (8, 8), (8, 8)], [(8, 12), (6, 6), (10, 8)], [(16, 16)], [(14, 10)]])
def test_dit_matches_diffusers(clean_edit_args, zero, noisy, refs):
    """Odd latent sides (10x6 latent -> 5x3 patches) and references larger than the noisy latent take diffusers'
    positions: rows centred as i - (h - h // 2), text after the largest image, references included."""
    pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel

    torch.manual_seed(0)
    reference = QwenImageTransformer2DModel(**TINY, zero_cond_t=zero).eval()
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in reference.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.25)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        ours = qwen_nn.QwenImageTransformer2DModel(**TINY, image_model="qwen_image", default_ref_method=qwen_nn.TIMESTEP_ZERO if zero else "index")
    sd = reference.state_dict()
    if zero:
        sd[qwen_nn.TIMESTEP_ZERO_MARKER] = torch.tensor([])
    missing, unexpected = ours.load_state_dict(sd, strict=False)
    assert not missing and not unexpected
    ours.eval()

    h, w = noisy
    x = torch.randn(1, 16, h, w, generator=gen)
    latents = [torch.randn(1, 16, a, b, generator=gen) for a, b in refs]
    context = torch.randn(1, 9, 64, generator=gen)
    t = torch.tensor([0.6])
    with torch.no_grad():
        hidden = torch.cat([_pack(x), *[_pack(q) for q in latents]], dim=1)
        shapes = [[(1, h // 2, w // 2), *[(1, a // 2, b // 2) for a, b in refs]]]
        expected = reference(hidden_states=hidden, encoder_hidden_states=context, encoder_hidden_states_mask=torch.ones(1, 9), timestep=t, img_shapes=shapes, return_dict=False)[0]
        expected = _unpack(expected[:, : (h // 2) * (w // 2)], h, w)
        dynamic_args.ref_latents = [q.unsqueeze(2) for q in latents]
        actual = ours(x.unsqueeze(2), t, context)[:, :, 0]
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


# endregion


def test_nunchaku_embeds_references_as_the_bf16_model():
    """The Nunchaku DiT calls the bf16 model's embed_references (it kept the old positions and no batch broadcast)."""
    from backend.nn import svdq

    class Embedded(Exception):
        pass

    calls = []

    def embed(x, hidden_states, img_ids, timestep, kwargs):
        calls.append((x, timestep))
        raise Embedded

    fake = types.SimpleNamespace(offload=False, process_img=lambda x: (torch.zeros(1, 16, 64), torch.zeros(1, 16, 3), x.shape), embed_references=embed)
    x, t = torch.zeros(1, 16, 1, 8, 8), torch.tensor([0.5])
    with pytest.raises(Embedded):
        svdq.NunchakuQwenImageTransformer2DModel.forward(fake, x, t, torch.zeros(1, 9, 64))
    assert calls and calls[0][0] is x and calls[0][1] is t
