"""Z-Image variants: Turbo / Base / Omni / Edit detection, Omni reference conditioning (numeric parity with
diffusers' ``ZImageTransformer2DModel`` omni mode, the reference ``ZImageOmniPipeline`` runs), the Omni prompt
layout, reference routing through the engine, the ``zimage_do_reference`` setting and per-variant advice."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from backend import operations
from backend.args import dynamic_args
from backend.nn import zimage_variant as zv
from backend.nn.lumina import NextDiT
from backend.nn.zimage_diffusers import convert_diffusers_zimage_transformer, load_zimage_diffusers_dir, zimage_workflow_advice

DIM, HEADS, AXES, CAP_DIM, SIG_DIM = 1024, 8, (32, 48, 48), 16, 24  # dim 1024: diffusers' t_embedder mid size is fixed at 1024


@pytest.fixture(autouse=True)
def _clean_dynamic_args():
    yield
    dynamic_args.zimage = False
    dynamic_args.zimage_omni = False
    dynamic_args.zimage_segments = None
    dynamic_args.zimage_siglip = None
    dynamic_args.ref_latents.clear()


def _diffusers_model(siglip: bool):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel

    torch.manual_seed(0)
    model = ZImageTransformer2DModel(
        in_channels=4,
        dim=DIM,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=HEADS,
        n_kv_heads=HEADS,
        cap_feat_dim=CAP_DIM,
        siglip_feat_dim=SIG_DIM if siglip else None,
        axes_dims=list(AXES),
        axes_lens=[1536, 512, 512],
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)
    return model


def _forge_model(diffusers_model, siglip: bool) -> NextDiT:
    sd = convert_diffusers_zimage_transformer(diffusers_model.state_dict())
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        model = NextDiT(
            patch_size=2,
            in_channels=4,
            dim=DIM,
            n_layers=1,
            n_refiner_layers=1,
            n_heads=HEADS,
            n_kv_heads=HEADS,
            multiple_of=2,
            ffn_dim_multiplier=8.0 / 3.0,
            qk_norm=True,
            cap_feat_dim=CAP_DIM,
            axes_dims=AXES,
            axes_lens=(1536, 512, 512),
            rope_theta=256.0,
            z_image_modulation=True,
            time_scale=1000.0,
            pad_tokens_multiple=32,
            siglip_feat_dim=SIG_DIM if siglip else None,
        ).eval()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return model


SEGMENTS = (3, 2, 2)  # head, between images, tail (any lengths: the model only splits by them)


def _segments(context_row: torch.Tensor, num_refs: int) -> list[torch.Tensor]:
    lengths = NextDiT.omni_segment_lengths(context_row.shape[0], num_refs, SEGMENTS)
    return list(context_row.split(lengths))


@pytest.mark.parametrize("siglip", [False, True])
@pytest.mark.parametrize("ref_shapes", [[], [(6, 4)], [(6, 4), (10, 8)]])
def test_forward_omni_matches_diffusers(siglip, ref_shapes):
    ref_model = _diffusers_model(siglip)
    model = _forge_model(ref_model, siglip)

    torch.manual_seed(1)
    bsz, sigma = 2, torch.tensor([0.7, 0.7])
    x = torch.randn(bsz, 4, 4, 6)  # 6 target tokens, not a multiple of 32
    refs = [torch.randn(1, 4, h, w) for h, w in ref_shapes]
    n = len(refs)
    prompt_len = 7
    total = prompt_len + (SEGMENTS[0] + SEGMENTS[1] * (n - 1) + SEGMENTS[2] if n else 0)
    context = torch.randn(bsz, total, CAP_DIM)
    sig = [torch.randn(3 + j, 2 + j, SIG_DIM) for j in range(n)] if siglip else None

    with torch.inference_mode():
        if n:
            ours = model.forward_omni(x, sigma, context, refs, sig, SEGMENTS)
            dynamic_args.zimage, dynamic_args.ref_latents, dynamic_args.zimage_segments, dynamic_args.zimage_siglip = True, list(refs), SEGMENTS, sig
            via_forward = model(x, sigma, context)  # the sampler's call reads the references from dynamic_args
            torch.testing.assert_close(via_forward, ours)
            out = ref_model(
                x=[[r[0].unsqueeze(1) for r in refs] + [x[i].unsqueeze(1)] for i in range(bsz)],
                t=1.0 - sigma,
                cap_feats=[_segments(context[i], n) for i in range(bsz)],
                siglip_feats=[[*sig, None] for _ in range(bsz)] if siglip else [None] * bsz,
                image_noise_mask=[[0] * n + [1] for _ in range(bsz)],
                return_dict=False,
            )[0]
        else:
            ours = model(x, sigma, context)
            out = ref_model(x=[x[i].unsqueeze(1) for i in range(bsz)], t=1.0 - sigma, cap_feats=[context[i] for i in range(bsz)], return_dict=False)[0]
    expected = -torch.stack([o.squeeze(1) for o in out])
    assert ours.shape == x.shape
    torch.testing.assert_close(ours, expected, atol=1e-4, rtol=1e-4)
    if n:  # the references change the prediction
        with torch.inference_mode():
            dynamic_args.zimage = False
            plain = model(x, sigma, context[:, :prompt_len])
        assert not torch.allclose(plain, ours, atol=1e-3)


def test_no_reference_output_unchanged_for_lumina2_and_zimage():
    """Lumina2 shares ``NextDiT``: the reference path never runs without references or Z-Image modulation."""

    torch.manual_seed(0)
    for z_mod in (False, True):
        with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
            m = NextDiT(patch_size=2, in_channels=4, dim=32, n_layers=1, n_refiner_layers=1, n_heads=2, multiple_of=8, ffn_dim_multiplier=2.0, qk_norm=True, cap_feat_dim=16, axes_dims=(4, 6, 6), z_image_modulation=z_mod, pad_tokens_multiple=32 if z_mod else None).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0.0, 0.03)
        x, ctx = torch.randn(1, 4, 8, 8), torch.randn(1, 5, 16)
        with torch.inference_mode():
            base = m(x, torch.tensor([0.5]), ctx)
            dynamic_args.zimage, dynamic_args.ref_latents = True, [torch.randn(1, 4, 8, 8)]
            dynamic_args.zimage_segments = SEGMENTS
            flagged = m(x, torch.tensor([0.5]), torch.cat([ctx, torch.randn(1, 7, 16)], dim=1)) if z_mod else m(x, torch.tensor([0.5]), ctx)
            dynamic_args.zimage = False
            dynamic_args.ref_latents.clear()
            again = m(x, torch.tensor([0.5]), ctx)
        assert torch.equal(base, again)
        if not z_mod:
            assert torch.equal(base, flagged)  # Lumina2 never reads Z-Image references


# region text side


class _FakeTokenizer:
    """Stands in for Qwen3's tokenizer: one token per character, special tokens count as one."""

    SPECIALS = ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>")

    def tokenize(self, text: str) -> list[str]:
        out, i = [], 0
        while i < len(text):
            special = next((s for s in self.SPECIALS if text.startswith(s, i)), None)
            out.append(special or text[i])
            i += len(special) if special else 1
        return out


def test_encode_omni_segments_match_zimage_omni_pipeline():
    from diffusers.pipelines.z_image.pipeline_z_image_omni import ZImageOmniPipeline

    from backend.text_processing.z_image_engine import Qwen34BEngine, omni_prompt_segments

    captured = {}

    class _Tok:
        def __call__(self, texts, **_kw):
            captured["texts"] = list(texts)
            raise StopIteration

    pipe = SimpleNamespace(tokenizer=_Tok(), text_encoder=None, _execution_device="cpu")
    for n in (1, 2, 3):
        with pytest.raises(StopIteration):
            ZImageOmniPipeline._encode_prompt(pipe, "a red fox", num_condition_images=n)
        assert omni_prompt_segments("a red fox", n) == captured["texts"]

    tok = _FakeTokenizer()
    engine = Qwen34BEngine.__new__(Qwen34BEngine)
    engine._encode_text = lambda text: torch.full((len(tok.tokenize(text)), 4), float(len(text)))
    dynamic_args.zimage_segments = None
    zs = engine.encode_omni(["a red fox", "blurry"], 2)
    head, mid, tail = dynamic_args.zimage_segments
    for z, prompt in zip(zs, ["a red fox", "blurry"], strict=True):
        lengths = NextDiT.omni_segment_lengths(z.shape[0], 2, dynamic_args.zimage_segments)
        assert lengths == [len(tok.tokenize(s)) for s in omni_prompt_segments(prompt, 2)]
    assert (head, mid, tail) == (len(tok.tokenize("<|im_start|>user\n<|vision_start|>")), 2, 2)


# endregion

# region variant detection


def _sd(*, siglip=False, x_pad=None):
    sd = {"model.diffusion_model.cap_embedder.1.weight": torch.zeros(3840, 2560), "model.diffusion_model.layers.0.adaLN_modulation.0.weight": torch.zeros(4, 256)}
    if siglip:
        sd["model.diffusion_model.siglip_embedder.1.weight"] = torch.zeros(3840, 1152)
    if x_pad is not None:
        sd["model.diffusion_model.x_pad_token"] = x_pad
    return sd


def _official(variant: str, dtype=torch.bfloat16, noise=0.0) -> torch.Tensor:
    torch.manual_seed(3)
    token = torch.randn(1, 3840) * 0.1
    token[0, :32] = torch.tensor(zv._X_PAD_SIGNATURES[variant])
    return (token + noise * torch.randn_like(token)).to(dtype)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"sd": _sd(siglip=True), "path": "Z-Image-Omni-Base.safetensors"}, "omni"),
        ({"sd": _sd(siglip=True), "path": "z_image_edit_bf16.safetensors"}, "edit"),
        ({"sd": _sd(siglip=True), "path": "z_image_turbo.safetensors"}, "omni"),  # weights beat the name
        ({"sd": _sd(), "path": "x.safetensors", "metadata": {"zimage_variant": "base"}}, "base"),
        ({"sd": _sd(), "path": "z_image_turbo_bf16.safetensors"}, "turbo"),
        ({"sd": _sd(), "path": "moodyZIT_v3.safetensors"}, "turbo"),
        ({"sd": _sd(), "path": "zimage-base-finetune.safetensors"}, "base"),
        ({"sd": _sd(), "path": "z-image-edit-preview.safetensors"}, zv.UNKNOWN),  # filename alone cannot claim edit without SigLIP or metadata
        ({"sd": _sd(), "path": "z-image-omni-preview.safetensors"}, zv.UNKNOWN),
        ({"sd": _sd(x_pad=_official("base")), "path": "z-image-edit-preview.safetensors"}, "base"),  # x_pad_token still identifies Base
        ({"sd": _sd(), "path": "x.safetensors", "metadata": {"zimage_variant": "omni"}}, "omni"),  # explicit metadata allowed
        ({"sd": _sd(), "path": "x.safetensors", "metadata": {"zimage_variant": "edit"}}, "edit"),
        ({"sd": _sd(x_pad=_official("base")), "path": "z_image_bf16.safetensors"}, "base"),  # Comfy-Org/Z-Image's name
        ({"sd": _sd(x_pad=_official("turbo", torch.float32, 0.002)), "path": "mymix_v2.safetensors"}, "turbo"),
        ({"sd": _sd(x_pad=torch.zeros(1, 3840, dtype=torch.int8)), "path": "mymix_v2.safetensors"}, zv.UNKNOWN),  # quantized/non-float x_pad_token
        ({"sd": _sd(x_pad=torch.randn(1, 3840)), "path": "mymix_v2.safetensors"}, zv.UNKNOWN),
        ({"sd": _sd(), "path": "mymix_v2.safetensors"}, zv.UNKNOWN),
    ],
)
def test_detect_variant_single_files(kwargs, expected):
    assert zv.detect_zimage_variant(kwargs["sd"], path=kwargs["path"], metadata=kwargs.get("metadata")) == expected


def test_unet_config_detects_the_siglip_branch():
    from modules_forge.packages.huggingface_guess.detection import detect_unet_config

    sd = {
        "cap_embedder.1.weight": torch.zeros(3840, 2560),
        "noise_refiner.0.attention.k_norm.weight": torch.zeros(128),
        "layers.0.attention.qkv.weight": torch.zeros(3 * 3840, 3840),
        "layers.0.ffn_norm1.weight": torch.zeros(3840),
        "cap_pad_token": torch.zeros(1, 3840),
        "x_embedder.weight": torch.zeros(3840, 64),
    }
    assert "siglip_feat_dim" not in detect_unet_config(sd, "")
    sd["siglip_embedder.1.weight"] = torch.zeros(3840, 1152)
    config = detect_unet_config(sd, "")
    assert config["z_image_modulation"] is True and config["siglip_feat_dim"] == 1152


def _pipeline_dir(tmp_path, name, *, shift=None, siglip=False, cls="ZImagePipeline"):
    from safetensors.torch import save_file

    root = tmp_path / name
    (root / "transformer").mkdir(parents=True)
    index = {"_class_name": cls, "transformer": ["diffusers", "ZImageTransformer2DModel"]}
    config = {"_class_name": "ZImageTransformer2DModel", "siglip_feat_dim": 1152 if siglip else None}
    weights = {"all_x_embedder.2-1.weight": torch.zeros(8, 16), "layers.0.attention.to_q.weight": torch.zeros(8, 8)}
    if siglip:
        index["siglip"] = ["transformers", "Siglip2VisionModel"]
        weights["siglip_embedder.1.weight"] = torch.zeros(8, 1152)
        (root / "siglip").mkdir()
        (root / "siglip" / "config.json").write_text("{}", encoding="utf-8")
        (root / "siglip_processor").mkdir()
        (root / "siglip_processor" / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    if shift is not None:
        (root / "scheduler").mkdir()
        (root / "scheduler" / "scheduler_config.json").write_text(json.dumps({"shift": shift}), encoding="utf-8")
    (root / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    (root / "transformer" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    return root


def test_detect_variant_diffusers_folders(tmp_path):
    # Tongyi-MAI/Z-Image and Z-Image-Turbo: both ZImagePipeline; scheduler shift 6.0 vs 3.0
    _, meta = load_zimage_diffusers_dir(_pipeline_dir(tmp_path, "Z-Image", shift=6.0))
    assert meta["zimage_variant"] == "base" and "zimage_siglip_dir" not in meta
    _, meta = load_zimage_diffusers_dir(_pipeline_dir(tmp_path, "Z-Image-Turbo", shift=3.0))
    assert meta["zimage_variant"] == "turbo"
    root = _pipeline_dir(tmp_path, "Z-Image-Omni-Base", siglip=True, cls="ZImageOmniPipeline")
    sd, meta = load_zimage_diffusers_dir(root)
    assert meta["zimage_variant"] == "omni"
    assert meta["zimage_siglip_dir"] == str(root / "siglip") and meta["zimage_siglip_processor_dir"] == str(root / "siglip_processor")
    assert zv.detect_zimage_variant(sd, path=root, metadata=meta) == "omni"
    _, meta = load_zimage_diffusers_dir(_pipeline_dir(tmp_path, "Z-Image-Edit", siglip=True))
    assert meta["zimage_variant"] == "edit"
    _, meta = load_zimage_diffusers_dir(_pipeline_dir(tmp_path, "unknown"))
    assert "zimage_variant" not in meta


# endregion

# region engine routing


class _FakeVAE:
    def encode(self, image):
        return image.movedim(-1, 1)[:, :1].repeat(1, 4, 1, 1)[:, :, ::8, ::8]

    first_stage_model = SimpleNamespace(process_in=lambda s: s * 2.0)


def _engine(variant: str, monkeypatch, *, do_reference=True):
    from backend import memory_management
    from backend.diffusion_engine.zimage import ZImage
    from modules import shared

    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *_a, **_k: None)
    monkeypatch.setattr(shared, "opts", SimpleNamespace(zimage_do_reference=do_reference, reference_max_side=0), raising=False)
    eng = ZImage.__new__(ZImage)
    eng.ini_latent, eng.ref_latents, eng.is_wan = None, [], False
    eng.forge_objects = SimpleNamespace(clip=SimpleNamespace(patcher=object()), vae=_FakeVAE(), unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=None)))
    eng._init_variant(SimpleNamespace(zimage_variant=variant, zimage_siglip_dirs=None))
    calls = []

    class _Text:
        def __call__(self, prompts):
            calls.append(("plain", list(prompts)))
            return [torch.zeros(5, 16)]

        def encode_omni(self, prompts, n):
            calls.append(("omni", list(prompts), n))
            dynamic_args.zimage_segments = SEGMENTS
            return [torch.zeros(5 + 3 + 2 * (n - 1) + 2, 16)]

    eng.text_processing_engine_qwen = _Text()
    return eng, calls


class _Prompt(list):
    is_negative_prompt = False


class _Negative(list):
    is_negative_prompt = True


@pytest.mark.parametrize("variant", ["turbo", "base", "unknown"])
def test_turbo_and_base_never_take_references(variant, monkeypatch):
    eng, calls = _engine(variant, monkeypatch)
    if variant == "unknown":
        assert eng.zimage_variant == "unknown" and eng.is_zimage_turbo is False and eng.is_zimage_omni is False
    dynamic_args.zimage_omni = variant in zv.REFERENCE_VARIANTS
    assert dynamic_args.can_reference() is False  # Image Stitch attaches nothing
    image = torch.rand(1, 3, 64, 64) * 2 - 1
    latent = eng.encode_first_stage(image)  # img2img init image: an ordinary latent, not a reference
    assert latent is not None and eng.ini_latent is None and eng.ref_latents == []
    eng.get_learned_conditioning(_Prompt(["a cat"]))
    assert calls == [("plain", ["a cat"])]
    assert dynamic_args.zimage is False and dynamic_args.ref_latents == []


@pytest.mark.parametrize("variant", ["omni", "edit"])
def test_omni_references_reach_the_model(variant, monkeypatch):
    eng, calls = _engine(variant, monkeypatch)
    dynamic_args.zimage_omni = True
    assert dynamic_args.can_reference() is True

    init = torch.rand(1, 3, 64, 48) * 2 - 1
    assert eng.encode_first_stage(init) is not None  # img2img: kept as reference 1, still encoded as the init latent
    dynamic_args.is_referencing = True
    try:
        assert eng.encode_first_stage(torch.rand(1, 3, 32, 32) * 2 - 1) is None  # Image Stitch reference 2
    finally:
        dynamic_args.is_referencing = False

    eng.get_learned_conditioning(_Negative(["blurry"]))  # the negative prompt is encoded first, in the same layout
    eng.get_learned_conditioning(_Prompt(["make it night"]))
    assert calls == [("omni", ["blurry"], 2), ("omni", ["make it night"], 2)]
    assert dynamic_args.zimage is True and len(dynamic_args.ref_latents) == 2
    assert [tuple(r.shape[-2:]) for r in dynamic_args.ref_latents] == [(8, 6), (4, 4)]
    assert dynamic_args.zimage_siglip is None  # no SigLIP2 encoder next to this checkpoint
    assert eng.ini_latent is None  # consumed by the positive prompt

    # the sampler's forward call picks the references up
    seen = {}
    model = SimpleNamespace(z_image_modulation=True)

    def fake_forward_omni(x, timesteps, context, refs, siglip, segments, transformer_options=None):
        seen.update(refs=refs, segments=segments)
        return x

    model.forward_omni = fake_forward_omni
    NextDiT.forward(_bind(model), torch.zeros(1, 4, 8, 8), torch.tensor([0.5]), torch.zeros(1, 12, 16))
    assert len(seen["refs"]) == 2 and seen["segments"] == SEGMENTS


def _bind(stub):
    """A ``NextDiT`` shell around ``stub`` that runs only the reference routing in ``forward``."""

    shell = NextDiT.__new__(NextDiT)
    torch.nn.Module.__init__(shell)
    shell.patch_size, shell.time_scale, shell.clip_text_pooled_proj = 2, 1000.0, None
    shell.t_embedder = lambda t, dtype: t
    shell.z_image_modulation = stub.z_image_modulation
    shell.forward_omni = stub.forward_omni
    return shell


def test_reference_setting_off_keeps_img2img(monkeypatch):
    eng, calls = _engine("omni", monkeypatch, do_reference=False)
    dynamic_args.zimage_omni = True
    eng.encode_first_stage(torch.rand(1, 3, 64, 64) * 2 - 1)
    assert eng.ini_latent is None
    eng.get_learned_conditioning(_Prompt(["a cat"]))
    assert calls == [("plain", ["a cat"])] and dynamic_args.zimage is False


def test_reference_setting_registered_and_clears_references():
    from modules import initialize_util, shared_options

    info = shared_options.options_templates["zimage_do_reference"]
    assert info.default is True and "Z-Image" in info.label
    registered = {}
    shared = SimpleNamespace(opts=SimpleNamespace(onchange=lambda key, fn: registered.setdefault(key, fn)))
    import sys

    monkey = sys.modules["modules.shared"]
    old = getattr(monkey, "opts", None)
    monkey.opts = shared.opts
    try:
        initialize_util.configure_opts_onchange()
    finally:
        monkey.opts = old
    assert registered["zimage_do_reference"] is initialize_util.clear_references


# endregion

# region advice


def _p(variant, steps, cfg, *, name="model.safetensors", loras=(), refs=0, siglip=None):
    model = SimpleNamespace(is_zimage_engine=True, zimage_variant=variant, sd_checkpoint_info=SimpleNamespace(name=name), ref_latents=[torch.zeros(1)] * refs, ini_latent=None, zimage_siglip_available=siglip)
    prompt = "a castle " + " ".join(f"<lora:{n}:1>" for n in loras)
    return SimpleNamespace(sd_model=model, prompt=prompt, steps=steps, cfg_scale=cfg)


def test_advice_follows_the_detected_variant():
    assert any("Z-Image-Turbo" in n for n in zimage_workflow_advice(_p("turbo", 30, 4.0)))
    assert zimage_workflow_advice(_p("turbo", 9, 1.0)) == []
    base = zimage_workflow_advice(_p("base", 9, 1.0))
    assert len(base) == 1 and "Z-Image Base" in base[0] and "Shift 6.0" in base[0]
    assert zimage_workflow_advice(_p("base", 30, 4.0)) == []
    # a Base checkpoint whose name says nothing is no longer advised as Turbo
    assert not any("Turbo detected" in n for n in zimage_workflow_advice(_p("base", 30, 4.0, name="z_image_bf16.safetensors")))
    # Base + a Turbo distill LoRA samples like Turbo
    assert zimage_workflow_advice(_p("base", 9, 1.0, loras=["z_image_turbo_distill_patch_lora_bf16"])) == []
    omni = zimage_workflow_advice(_p("omni", 8, 1.0))
    assert any("Z-Image-Omni" in n for n in omni)
    opts_off = SimpleNamespace(zimage_do_reference=False)
    assert any("Enable Reference is off" in n for n in zimage_workflow_advice(_p("edit", 50, 4.0, refs=1), opts=opts_off))
    assert any("SigLIP2" in n for n in zimage_workflow_advice(_p("omni", 50, 4.0, siglip=False), opts=SimpleNamespace(zimage_do_reference=True)))
    assert not any("reference" in n.lower() for n in zimage_workflow_advice(_p("base", 30, 4.0, refs=1), opts=opts_off))
    assert zimage_workflow_advice(_p("unknown", 30, 4.0)) == []
    assert zimage_workflow_advice(_p("unknown", 8, 1.0)) == []


def test_structured_advice_patch_applies_variant_sampling():
    from backend.nn.dit_capabilities_ext import _zimage_structured_advice

    items = _zimage_structured_advice(_p("base", 9, 1.0))
    assert items[0].code == "zimage.base_low_steps"
    assert items[0].patch == {"sampler.steps": {"value": 30}, "cfg_scale": {"value": 4.0}, "distilled_cfg_scale": {"value": 6.0}}
    items = _zimage_structured_advice(_p("turbo", 30, 4.0))
    assert items[0].patch == {"sampler.steps": {"value": 9}, "cfg_scale": {"value": 1.0}}  # the zit preset keeps its own Shift
    items = _zimage_structured_advice(_p("omni", 8, 1.0))
    assert items[0].code == "zimage.omni_low_steps" and items[0].patch == {"sampler.steps": {"value": 50}, "cfg_scale": {"value": 4.0}}
    items = _zimage_structured_advice(_p("edit", 50, 4.0, refs=1), opts=SimpleNamespace(zimage_do_reference=False))
    assert items[0].code == "zimage.ref_disabled" and items[0].patch == {"__options__": {"zimage_do_reference": True}}


# endregion


# region loader


def _zimage_single_file(path, *, siglip=False, x_pad=None):
    import safetensors.torch

    sd = {
        "cap_embedder.0.weight": torch.ones(2560),
        "cap_embedder.1.weight": torch.zeros(3840, 2560),
        "noise_refiner.0.attention.k_norm.weight": torch.ones(128),
        "layers.0.attention.qkv.weight": torch.zeros(1, 3840),
        "layers.0.ffn_norm1.weight": torch.ones(3840),
        "layers.1.ffn_norm1.weight": torch.ones(3840),
        "cap_pad_token": torch.zeros(1, 3840),
        "x_pad_token": x_pad if x_pad is not None else torch.zeros(1, 3840),
    }
    if siglip:
        sd["siglip_embedder.1.weight"] = torch.zeros(3840, 1152)
    safetensors.torch.save_file({f"model.diffusion_model.{k}": v.to(torch.bfloat16).contiguous() for k, v in sd.items()}, str(path))
    return str(path)


@pytest.mark.parametrize(
    ("name", "siglip", "x_pad", "variant"),
    [
        ("z_image_turbo_bf16.safetensors", False, None, "turbo"),
        ("z_image_bf16.safetensors", False, "base", "base"),  # Comfy-Org/Z-Image's file: no name hint, the token tells
        ("z_image_omni_base.safetensors", True, None, "omni"),
    ],
)
def test_split_state_dict_records_the_variant(tmp_path, name, siglip, x_pad, variant):
    from huggingface_guess import model_list

    from backend.loader import split_state_dict

    path = _zimage_single_file(tmp_path / name, siglip=siglip, x_pad=_official(x_pad) if x_pad else None)
    state_dicts, guess = split_state_dict(path)
    assert isinstance(guess, model_list.ZImage)
    assert guess.zimage_variant == variant and guess.zimage_siglip_dirs is None
    assert any(k.startswith("siglip_embedder.") for k in state_dicts["transformer"]) == siglip
    assert guess.unet_config.get("siglip_feat_dim") == (1152 if siglip else None)


@pytest.mark.parametrize(("variant", "can_reference"), [("turbo", False), ("base", False), ("omni", True), ("edit", True)])
def test_forge_loader_enables_references_only_for_omni_and_edit(monkeypatch, variant, can_reference):
    from huggingface_guess import model_list

    import backend.loader as loader

    guess = model_list.ZImage({"image_model": "lumina2", "dim": 3840})
    guess.model_type = guess.model_type({})
    guess.zimage_variant = variant
    seen = {}

    class _Engine:
        matched_guesses = [model_list.ZImage]

        def __init__(self, estimated_config, huggingface_components):
            seen["can_reference"] = dynamic_args.can_reference()

    monkeypatch.setattr(loader, "split_state_dict", lambda sd, additional_state_dicts=None: ({}, guess))
    monkeypatch.setattr(loader, "load_huggingface_component", lambda *a: "component")
    monkeypatch.setattr(loader, "possible_models", (_Engine,))
    loader.forge_loader(f"/models/z_image_{variant}.safetensors")
    assert seen == {"can_reference": can_reference}


# endregion


def test_siglip_features_match_zimage_omni_pipeline(tmp_path, monkeypatch):
    """The SigLIP2 encoder shipped in an Omni pipeline folder (``siglip`` / ``siglip_processor``) is run as
    ``ZImageOmniPipeline.prepare_siglip_embeds`` runs it, and its features reach the model."""

    import numpy as np
    from diffusers.pipelines.z_image.pipeline_z_image_omni import ZImageOmniPipeline
    from PIL import Image
    from transformers import Siglip2ImageProcessorFast, Siglip2VisionConfig, Siglip2VisionModel

    from backend import memory_management

    torch.manual_seed(0)
    config = Siglip2VisionConfig(hidden_size=SIG_DIM, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, patch_size=16, num_patches=64)
    Siglip2VisionModel(config).eval().save_pretrained(tmp_path / "siglip")
    Siglip2ImageProcessorFast(patch_size=16, max_num_patches=64).save_pretrained(tmp_path / "siglip_processor")
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management, "text_encoder_offload_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management, "text_encoder_dtype", lambda *_a, **_kw: torch.float32)

    eng, _ = _engine("omni", monkeypatch)
    eng._siglip_dirs = (str(tmp_path / "siglip"), str(tmp_path / "siglip_processor"))
    pixels = torch.rand(1, 64, 96, 3)
    ours = eng._siglip_features(pixels)

    image = Image.fromarray((pixels[0] * 255).round().to(torch.uint8).numpy())
    pipe = SimpleNamespace(siglip=Siglip2VisionModel.from_pretrained(tmp_path / "siglip").eval(), siglip_processor=Siglip2ImageProcessorFast.from_pretrained(tmp_path / "siglip_processor"))
    with torch.inference_mode():
        expected = ZImageOmniPipeline.prepare_siglip_embeds(pipe, [image], batch_size=1, device="cpu", dtype=torch.float32)[0][0]
    assert ours.shape == expected.shape and ours.shape[-1] == SIG_DIM
    torch.testing.assert_close(ours, expected)
    assert np.prod(ours.shape[:2]) <= 64

    dynamic_args.zimage_omni = True
    eng.ref_latents = [pixels]
    eng.get_learned_conditioning(_Prompt(["make it night"]))
    assert dynamic_args.zimage_siglip is not None and torch.equal(dynamic_args.zimage_siglip[0], ours)
    assert eng.zimage_siglip_available is True


def test_the_reference_option_keys_the_conditioning_cache(monkeypatch):
    """An override that skips the onchange (API ``override_settings``, X/Y/Z) still re-encodes an Omni prompt."""
    from backend.nn.model_capabilities import CONDITIONING_SETTINGS, conditioning_settings
    from remi.testing import webui_state

    assert CONDITIONING_SETTINGS["zit"] == ("zimage_do_reference",)
    assert conditioning_settings("z-image", lambda k: f"v:{k}") == (("zimage_do_reference", "v:zimage_do_reference"),)

    with webui_state() as state:
        from modules import processing
        from modules.processing import StableDiffusionProcessing

        monkeypatch.setattr(processing, "opts", state.opts)
        p = SimpleNamespace(width=1024, height=1024, distilled_cfg_scale=3.5)
        keys = {}
        for omni in (False, True):
            monkeypatch.setattr(dynamic_args, "zimage_omni", omni, raising=False)
            for value in (True, False):
                state.opts.data["zimage_do_reference"] = value
                keys[omni, value] = StableDiffusionProcessing.cached_params(p, ["edit the photo"], 4, {}, None)
        assert keys[True, True] != keys[True, False]
        assert keys[False, True] == keys[False, False]


def test_forward_omni_caches_text_siglip_and_rope_across_steps(monkeypatch):
    ref_model = _diffusers_model(True)
    model = _forge_model(ref_model, True)
    torch.manual_seed(2)
    x, refs = torch.randn(2, 4, 4, 6), [torch.randn(1, 4, 6, 4), torch.randn(1, 4, 10, 8)]
    context = torch.randn(2, 7 + SEGMENTS[0] + SEGMENTS[1] + SEGMENTS[2], CAP_DIM)
    sig = [torch.randn(3, 2, SIG_DIM), torch.randn(4, 3, SIG_DIM)]

    calls = {"cap": 0, "sig": 0, "rope": 0}
    for name, module in (("cap", model.cap_embedder), ("sig", model.siglip_embedder), ("rope", model.rope_embedder)):
        real = module.forward
        monkeypatch.setattr(module, "forward", lambda *a, _real=real, _name=name, **k: calls.__setitem__(_name, calls[_name] + 1) or _real(*a, **k))

    steps = (torch.tensor([0.9, 0.9]), torch.tensor([0.4, 0.4]))
    with torch.inference_mode():
        cached = [model.forward_omni(x, s, context, refs, sig, SEGMENTS) for s in steps]
    assert calls == {"cap": 1, "sig": len(sig), "rope": 3}, "the second step must reuse the refined caption, SigLIP tokens and RoPE tables"
    with torch.inference_mode():
        fresh = []
        for s in steps:
            model.clear_caches()
            fresh.append(model.forward_omni(x, s, context, refs, sig, SEGMENTS))
    assert all(torch.equal(a, b) for a, b in zip(cached, fresh, strict=True))
    assert not torch.equal(cached[0], cached[1])

    # another prompt (a new context tensor) is encoded again; the bounded cache holds no more than its limit
    with torch.inference_mode():
        for _ in range(NextDiT._OMNI_CACHE_MAX + 2):
            model.forward_omni(x, steps[0], context.clone(), refs, sig, SEGMENTS)
    assert len(model._omni_cache) <= NextDiT._OMNI_CACHE_MAX


def test_forge_tokenizer_splits_omni_segments_like_the_pipeline():
    """Forge's ``SDTokenizer`` yields the ids the HF tokenizer gives ``ZImageOmniPipeline`` for every segment."""

    from pathlib import Path

    from transformers import AutoTokenizer

    from backend.text_processing._comfy import INF, SDTokenizer
    from backend.text_processing.z_image_engine import omni_prompt_segments

    folder = Path(__file__).resolve().parents[1] / "backend" / "huggingface" / "Tongyi-MAI" / "Z-Image-Turbo" / "tokenizer"
    if not (folder / "tokenizer.json").is_file():
        pytest.skip("the Qwen3 tokenizer is fetched on first launch")
    hf = AutoTokenizer.from_pretrained(str(folder))
    forge = SDTokenizer(hf, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)
    for prompt in ("a red fox", "make it (night), keep [the] fox\nsecond line: 1.5", "中文提示，保留细节"):
        for segment in omni_prompt_segments(prompt, 3):
            assert [t for t, _w in forge.tokenize_with_weights(segment, disable_weights=True)[0]] == hf([segment])["input_ids"][0]


def test_omni_pipeline_folder_reaches_the_engine_with_its_siglip_encoder(tmp_path):
    import safetensors.torch
    from huggingface_guess import model_list

    from backend.loader import split_state_dict

    root = tmp_path / "Z-Image-Omni-Base"
    single = _zimage_single_file(tmp_path / "w.safetensors", siglip=True)
    (root / "transformer").mkdir(parents=True)
    weights = {k[len("model.diffusion_model.") :]: v for k, v in safetensors.torch.load_file(single).items()}
    safetensors.torch.save_file(weights, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "ZImageTransformer2DModel", "siglip_feat_dim": 1152}), encoding="utf-8")
    (root / "model_index.json").write_text(json.dumps({"_class_name": "ZImageOmniPipeline", "transformer": ["diffusers", "ZImageTransformer2DModel"], "siglip": ["transformers", "Siglip2VisionModel"]}), encoding="utf-8")
    for sub, name in (("siglip", "config.json"), ("siglip_processor", "preprocessor_config.json")):
        (root / sub).mkdir()
        (root / sub / name).write_text("{}", encoding="utf-8")

    state_dicts, guess = split_state_dict(str(root))
    assert isinstance(guess, model_list.ZImage) and guess.zimage_variant == "omni"
    assert guess.zimage_siglip_dirs == (str(root / "siglip"), str(root / "siglip_processor"))
    assert guess.unet_config["siglip_feat_dim"] == 1152 and "siglip_embedder.1.weight" in state_dicts["transformer"]
