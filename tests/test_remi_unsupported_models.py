"""Checkpoints the WebUI recognises but cannot run fail with their name, not with a
KeyError from the converter their keys resemble. Bria Fibo 2.0, which looks like Z-Image,
now loads (tests/test_remi_fibo2.py); an unknown Diffusers pipeline is still refused by name."""

from __future__ import annotations

import json

import pytest
import safetensors.torch
import torch

from backend import loader

# a few keys of the released Fibo 2.0 layout (Comfy-Org/Fibo-2.0, diffusers BriaFibo2Transformer2DModel)
FIBO2_KEYS = ("x_embedder.weight", "noise_refiner.0.attention.qkv.weight", "noise_refiner.0.attention.norm_k.weight", "perceiver.latent_queries", "perceiver.layers.0.cross_attention.to_kv.weight", "layers.0.attention.qkv.weight")


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_released_fibo2_single_file_is_not_refused(tmp_path, prefix):
    sd = {prefix + key: torch.zeros(2, 2) for key in FIBO2_KEYS}
    loader.refuse_unsupported_layouts(sd, "fibo2_edit_turbo.safetensors")
    assert loader._UNSUPPORTED_LAYOUTS == ()


def test_unknown_diffusers_pipeline_folder_is_named(tmp_path):
    folder = tmp_path / "Some-Model"
    (folder / "transformer").mkdir(parents=True)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "SomeUnknownPipeline", "transformer": ["diffusers", "SomeUnknownTransformer2DModel"]}), encoding="utf-8")
    (folder / "transformer" / "config.json").write_text(json.dumps({"_class_name": "SomeUnknownTransformer2DModel"}), encoding="utf-8")
    safetensors.torch.save_file({"x_embedder.weight": torch.zeros(2, 2)}, str(folder / "transformer" / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(loader.UnsupportedModelError, match="Diffusers pipeline SomeUnknownPipeline is not supported"):
        loader.split_state_dict(str(folder))


def test_a_folder_without_a_pipeline_is_refused_by_name(tmp_path):
    with pytest.raises(loader.UnsupportedModelError, match="not a model folder"):
        loader.split_state_dict(str(tmp_path))


def test_other_layouts_pass_the_check():
    loader.refuse_unsupported_layouts({"noise_refiner.0.attention.norm_k.weight": None, "x_embedder.weight": None}, "z_image.safetensors")  # Z-Image


def test_a_broken_capability_extension_is_logged_not_silent(monkeypatch, caplog):
    import importlib

    from backend.nn import model_capabilities

    def broken(name, *args, **kwargs):
        if name == "backend.nn.dit_capabilities_ext":
            raise ImportError("cannot import name 'gone' from 'backend.nn.fibo'")
        return importlib.import_module(name, *args, **kwargs)

    monkeypatch.setattr(model_capabilities.importlib, "import_module", broken)
    with caplog.at_level("ERROR"):
        assert model_capabilities.ensure_ext_capabilities_loaded(force=True) is False
    assert "DiT capability extensions failed to import" in caplog.text


def test_folder_scan_registers_the_extended_families_itself(tmp_path, monkeypatch):
    """sd_models.list_models asks is_diffusers_checkpoint_dir before any script may have
    imported dit_capabilities_ext (the compile extension did, when enabled)."""

    from backend.nn import dit_registry, model_capabilities

    calls = []
    monkeypatch.setattr(model_capabilities, "ensure_ext_capabilities_loaded", lambda **_: calls.append(True) or True)
    assert dit_registry.is_diffusers_checkpoint_dir(tmp_path) is False
    assert dit_registry.diffusers_checkpoint_info(tmp_path) == (None, None)
    assert len(calls) == 2


def _wan(in_dim=16, out_dim=16, *, prefix="", i2v=False, extra=()):
    sd = {
        prefix + "head.modulation": torch.zeros(1, 2, 8),
        prefix + "head.head.weight": torch.zeros(out_dim * 4, 8),
        prefix + "patch_embedding.weight": torch.zeros(8, in_dim, 1, 2, 2),
        prefix + "blocks.0.ffn.0.weight": torch.zeros(16, 8),
    }
    if i2v:
        sd[prefix + "img_emb.proj.0.bias"] = torch.zeros(8)
    sd.update({prefix + key: torch.zeros(1) for key in extra})
    return sd


# Wan variants the detection reads as plain Wan 2.1 / 2.2 (a 14B with the wrong VAE, or the extra blocks
# dropped): refused by name until supported (ROADMAP.md)
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(
    ("sd_kwargs", "name"),
    [
        ({"in_dim": 48, "out_dim": 48}, "Wan 2.2 TI2V-5B"),
        ({"in_dim": 100, "out_dim": 48}, "Wan 2.2 TI2V-5B"),  # the 5B Fun Control / Inpaint
        ({"in_dim": 48, "i2v": True}, "Wan Fun Control"),
        ({"in_dim": 52}, "Wan Fun Control"),
        ({"extra": ("vace_blocks.0.after_proj.weight", "vace_patch_embedding.weight")}, "Wan VACE"),
        ({"in_dim": 36, "i2v": True, "extra": ("control_adapter.conv.weight",)}, "Wan Fun Camera"),
    ],
)
def test_unsupported_wan_variants_are_refused_by_name(prefix, sd_kwargs, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"wan_x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_wan(prefix=prefix, **sd_kwargs), "models/wan_x.safetensors")


@pytest.mark.parametrize("sd_kwargs", [{}, {"in_dim": 36, "i2v": True}, {"in_dim": 36}])  # T2V, I2V / FLF2V / Fun InP, 2.2 I2V
def test_supported_wan_layouts_pass(sd_kwargs):
    loader.refuse_unsupported_layouts(_wan(**sd_kwargs), "wan.safetensors")


def test_a_wan_tensor_without_a_readable_shape_is_not_refused():
    sd = _wan()
    sd["patch_embedding.weight"] = object()  # a quantized tensor whose shape is not exposed
    sd["head.head.weight"] = object()
    loader.refuse_unsupported_layouts(sd, "wan_q.gguf")


def _flux_style(width, prefix="", extra=()):
    keys = ("double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "img_in.weight", *extra)
    sd = {prefix + key: torch.zeros(1, 1) for key in keys}
    sd[prefix + "txt_in.weight"] = torch.zeros(4, width)
    return sd


# key layout and txt_in width of Comfy-Org/LongCat-Image and Comfy-Org/Ovis-Image
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(("width", "name"), [(3584, "LongCat-Image"), (2048, "Ovis-Image")])
def test_flux_style_models_with_another_text_encoder_are_refused_by_name(prefix, width, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"longcat_x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_flux_style(width, prefix), "models/longcat_x.safetensors")


@pytest.mark.parametrize(
    "sd",
    [
        _flux_style(4096),  # FLUX.1 dev / schnell / Kontext / Fill
        _flux_style(1),  # an NF4 FLUX.1 file: txt_in packed
        _flux_style(2048, extra=("distilled_guidance_layer.norms.0.scale",)),  # Chroma-like
        _flux_style(2048, extra=("double_stream_modulation_img.lin.weight",)),  # FLUX.2-like
    ],
)
def test_flux_layouts_remi_runs_pass(sd):
    loader.refuse_unsupported_layouts(sd, "flux.safetensors")


def test_a_flux_txt_in_without_a_readable_shape_is_not_refused():
    sd = _flux_style(3584)
    sd["txt_in.weight"] = object()
    loader.refuse_unsupported_layouts(sd, "flux_q.gguf")


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_chroma_radiance_is_refused_by_name(prefix):
    # lodestones/Chroma1-Radiance: Chroma's blocks and distilled guidance, nerf_* in place of img_in
    sd = _flux_style(4096, prefix, extra=("distilled_guidance_layer.norms.0.scale", "nerf_image_embedder.embedder.0.weight", "img_in_patch.weight"))
    del sd[prefix + "img_in.weight"]
    with pytest.raises(loader.UnsupportedModelError, match=r"radiance\.safetensors: Chroma1-Radiance checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(sd, "radiance.safetensors")


def test_an_anima_dit_without_its_llm_adapter_is_refused():
    # Cosmos-Predict2 2B has Anima's DiT keys and no llm_adapter
    with pytest.raises(loader.UnsupportedModelError, match=r"cosmos_predict2_2b\.safetensors: no Anima LLM adapter.*Cosmos-Predict2"):
        loader.refuse_anima_without_adapter({"qwen3_06b.transformer.model.norm.weight": None}, "models/cosmos_predict2_2b.safetensors")
    loader.refuse_anima_without_adapter({"llm_adapter.embed.weight": None}, "anima.safetensors")


# The rest of ROADMAP.md's models, checked against the headers of their released files (keys and shapes
# as in Comfy-Org's repackages unless noted).


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(
    ("extra", "name"),
    [
        (("pose_patch_embedding.weight", "face_adapter.fuser_blocks.0.linear2.weight", "motion_encoder.dec.direction.weight"), "Wan Animate"),  # wan2.2_animate_14B
        (("audio_injector.injector.0.q.weight", "casual_audio_encoder.weights", "frame_packer.proj.weight"), "Wan S2V"),  # wan2.2_s2v_14B
        (("music_injector.injector.0.q.weight", "music_encoder.0.linear1.weight", "patch_embedding_global.weight"), "Wan-Dancer"),  # Wan-AI/Wan-Dancer-14B
    ],
)
def test_wan_animate_s2v_and_dancer_are_refused_by_name(prefix, extra, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"wan_x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_wan(in_dim=36, i2v=True, prefix=prefix, extra=extra), "wan_x.safetensors")


def _qwen_image(txt_width=3584, in_channels=64, prefix="", extra=()):
    sd = {prefix + key: torch.empty(1, device="meta") for key in ("transformer_blocks.0.img_mod.1.weight", "transformer_blocks.0.attn.to_q.weight", *extra)}
    sd[prefix + "img_in.weight"] = torch.empty(3072, in_channels, device="meta")
    sd[prefix + "txt_in.weight"] = torch.empty(3072, txt_width, device="meta")
    sd[prefix + "txt_norm.weight"] = torch.empty(txt_width, device="meta")
    return sd


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(
    ("sd_kwargs", "name"),
    [
        ({"extra": ("time_text_embed.addition_t_embedding.weight",)}, "Qwen-Image-Layered"),
        ({"txt_width": 2560, "in_channels": 128}, "Mage-Flow"),  # Qwen3-VL-4B text input, FLUX.2 latents
    ],
)
def test_qwen_image_layout_models_are_refused_by_name(prefix, sd_kwargs, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"qwen_x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_qwen_image(prefix=prefix, **sd_kwargs), "qwen_x.safetensors")


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_qwen_image_and_its_edits_pass(prefix):
    loader.refuse_unsupported_layouts(_qwen_image(prefix=prefix), "qwen_image.safetensors")
    loader.refuse_unsupported_layouts(_qwen_image(prefix=prefix, extra=("__index_timestep_zero__",)), "qwen_image_edit_2511.safetensors")
    # a txt_norm in a FLUX.1-layout file is not Qwen-Image's
    flux = _flux_style(4096, prefix)
    flux[prefix + "txt_norm.weight"] = torch.empty(2560, device="meta")
    loader.refuse_unsupported_layouts(flux, "flux.safetensors")


def _lumina(cap_width=2304, extra=()):
    keys = ("cap_embedder.0.weight", "noise_refiner.0.attention.k_norm.weight", "layers.0.attention.qkv.weight", *extra)
    sd = {"model.diffusion_model." + key: torch.empty(1, device="meta") for key in keys}
    sd["model.diffusion_model.cap_embedder.1.weight"] = torch.empty(2304, cap_width, device="meta")
    return sd


def test_newbie_image_is_refused_by_name():
    # NewBie-AI/NewBie-image-Exp0.1: Lumina 2's DiT with Gemma-3-4B (2560) captions and a pooled Jina CLIP projection
    with pytest.raises(loader.UnsupportedModelError, match="NewBie-Image checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_lumina(2560, extra=("clip_text_pooled_proj.0.weight", "time_text_embed.1.weight")), "newbie.safetensors")
    loader.refuse_unsupported_layouts(_lumina(), "neta_lumina.safetensors")  # Lumina 2 / Neta Lumina / NetaYume


def _cosmos(width=2048, inputs=68, adapter=False):
    sd = {"net.blocks.0.mlp.layer1.weight": torch.empty(1, device="meta"), "net.x_embedder.proj.1.weight": torch.empty(width, inputs, device="meta")}
    if adapter:
        sd["net.llm_adapter.embed.weight"] = torch.empty(1, device="meta")
    return sd


@pytest.mark.parametrize(("width", "inputs"), [(5120, 68), (2048, 72)])  # Cosmos-Predict2 14B Text2Image, 2B Video2World
def test_cosmos_predict2_files_the_anima_detection_asserted_on_are_named(width, inputs):
    with pytest.raises(loader.UnsupportedModelError, match="Cosmos-Predict2 checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_cosmos(width, inputs), "cosmos_predict2_14B_t2i.safetensors")


def test_anima_layouts_pass_the_cosmos_check():
    loader.refuse_unsupported_layouts(_cosmos(adapter=True), "anima.safetensors")
    loader.refuse_unsupported_layouts(_cosmos(5120, 72, adapter=True), "anima_odd.safetensors")  # an adapter makes it Anima's
    loader.refuse_unsupported_layouts(_cosmos(), "anima_dit_only.safetensors")  # refused later for its missing adapter, with that reason
    loader.refuse_unsupported_layouts(_cosmos(1, 1), "anima_packed.safetensors")  # a packed (quantized) patch embedding


@pytest.mark.parametrize(
    ("metadata", "name"),
    [
        ({"config": json.dumps({"transformer": {"image_model": "ming_image"}})}, "Ming-Image"),  # Comfy-Org/Ming-Image, Abiray's GGUF
        ({"general.architecture": "lumina2", "general.name": "Ming-Image-0.2-Design"}, "Ming-Image"),  # realrebelai's GGUF
        ({"config": json.dumps({"transformer": {"model_type": "animate2"}})}, "Wan Animate 2"),  # Comfy-Org/Wan-Animate-2
    ],
)
def test_models_with_a_supported_familys_exact_keys_are_named_by_their_metadata(metadata, name):
    # Ming-Image is Z-Image's DiT key for key, Wan Animate 2 Wan 2.1 I2V 14B's
    with pytest.raises(loader.UnsupportedModelError, match=f"{name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts({"cap_embedder.1.weight": None}, "model.safetensors", metadata)


def test_the_loader_hands_the_files_metadata_to_the_check(monkeypatch):
    metadata = {"config": json.dumps({"transformer": {"image_model": "ming_image"}})}
    monkeypatch.setattr(loader, "load_torch_file", lambda *args, **kwargs: ({"cap_embedder.1.weight": torch.empty(3840, 2560, device="meta")}, metadata))
    with pytest.raises(loader.UnsupportedModelError, match=r"ming_image_0\.2_design_bf16\.safetensors: Ming-Image checkpoints are not supported yet"):
        loader.split_state_dict("ming_image_0.2_design_bf16.safetensors")


def _zimage_dit(prefix="", pads=("cap_pad_token", "x_pad_token"), width=3840):
    sd = {prefix + "cap_embedder.1.weight": torch.empty(width, 2560, device="meta"), prefix + "layers.0.adaLN_modulation.0.weight": torch.empty(1, device="meta")}
    return sd | {prefix + pad: torch.empty(1, width, device="meta") for pad in pads}


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_ming_image_design_is_named_without_its_metadata(prefix):
    # Ming-Image 0.1 / 0.2 Design (inclusionAI's Diffusers files and Comfy-Org's) is Z-Image's DiT without its two pad tokens
    with pytest.raises(loader.UnsupportedModelError, match=r"ming\.safetensors: Ming-Image checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_zimage_dit(prefix, pads=()), "ming.safetensors")


@pytest.mark.parametrize("pads", [("cap_pad_token", "x_pad_token"), ("cap_pad_token",), ("x_pad_token",)])
def test_z_image_dits_with_a_pad_token_pass(pads):
    loader.refuse_unsupported_layouts(_zimage_dit(pads=pads), "z_image_turbo_bf16.safetensors")
    loader.refuse_unsupported_layouts(_zimage_dit(pads=(), width=2304), "lumina_2.safetensors")  # Lumina 2 never had them


def _ming_folder(root):
    (root / "transformer").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"architectures": ["BailingMM2NativeForConditionalGeneration"]}), encoding="utf-8")
    config = {"_class_name": "DiffusionTransformer", "dim": 3840, "cap_feat_dim": 2560, "alignment_padding_mode": "zero_masked"}
    (root / "transformer" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = {"cap_embedder.1.weight": torch.zeros(3840, 2560, dtype=torch.bfloat16), "layers.0.adaLN_modulation.0.weight": torch.zeros(1), "all_x_embedder.2-1.weight": torch.zeros(1)}
    shard = "diffusion_pytorch_model-00001-of-00001.safetensors"
    safetensors.torch.save_file(weights, str(root / "transformer" / shard))
    index = {"metadata": {}, "weight_map": dict.fromkeys(weights, shard)}
    (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return root


def test_ming_images_diffusers_folders_are_named(tmp_path):
    # inclusionAI/Ming-Image-0.2-Design: no model_index.json; the transformer folder alone has Z-Image's keys
    root = _ming_folder(tmp_path / "Ming-Image-0.2-Design")
    with pytest.raises(loader.UnsupportedModelError, match=r"Ming-Image-0\.2-Design: Ming-Image checkpoints are not supported yet"):
        loader.split_state_dict(str(root))
    with pytest.raises(loader.UnsupportedModelError, match="transformer: Ming-Image checkpoints are not supported yet"):
        loader.split_state_dict(str(root / "transformer"))


@pytest.mark.parametrize(
    "metadata",
    [None, {}, {"config": "not json"}, {"config": json.dumps(["x"])}, {"config": json.dumps({"transformer": {"image_model": "z_image"}})}, {"general.name": "Z-Image-Turbo"}, {"general.name": "Charming Image v2"}, {"format": "pt"}],
)
def test_other_metadata_passes(metadata):
    loader.refuse_unsupported_layouts({"cap_embedder.1.weight": None}, "z_image.safetensors", metadata)


@pytest.mark.parametrize(
    ("keys", "name"),
    [
        (("p_embedder.pooled_embedder.linear_1.weight", "double_stream_blocks.0.block.ff_i.gate.weight"), "HiDream-I1 / HiDream-E1"),
        (("llm_cond_proj.weight", "embed_image_indicator.weight"), "Ideogram 4"),
        (("adaln_t_table", "video_patch_proj.weight"), "MiniMax-H3"),
        (("double_stream_layers.0.img_attn_norm.weight", "ref_image_patch_embedder.weight"), "Boogu-Image"),
        (("ref_image_patch_embedder.weight", "ref_image_refiner.0.attn.to_q.weight"), "OmniGen2"),
        (("txt_in.input_embedder.weight", "byt5_in.fc1.weight"), "HunyuanImage 2.1 / HunyuanVideo"),
        (("pooled_text_embeddings.in_layer.weight", "visual_transformer_blocks.0.cross_attention.to_key.weight"), "Kandinsky 5"),
        (("audio_adaln_single.linear.weight", "adaln_single.linear.weight"), "LTX-2"),
        (("caption_norm.weight", "adaln_single.linear.weight"), "Sana"),
        (("adaln_single.linear.weight", "caption_projection.linear_1.weight"), "PixArt-Sigma"),
        (("model.cond_seq_linear.weight", "model.register_tokens"), "AuraFlow"),
        (("redux_up.weight", "redux_down.weight"), "FLUX.1 Redux"),
    ],
)
def test_layouts_no_detection_matched_are_named(keys, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(dict.fromkeys(keys), "x.safetensors")


def test_a_key_is_matched_as_a_whole_path():
    # Z-Image's cap_embedder ends in "p_embedder", LTX-2's audio_adaln_single in "adaln_single"
    loader.refuse_unsupported_layouts(dict.fromkeys(("cap_embedder.pooled_embedder.linear_1.weight", "audio_caption_norm.weight")), "x.safetensors")


def _write_sharded_dir(root, weights, *, config=None, shards=1):
    root.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    items = list(weights.items())
    weight_map: dict[str, str] = {}
    for idx in range(shards):
        shard = f"diffusion_pytorch_model-{idx + 1:05d}-of-{shards:05d}.safetensors"
        chunk = dict(items[idx::shards]) or dict(items[:1])
        safetensors.torch.save_file(chunk, str(root / shard))
        for k in chunk:
            weight_map[k] = shard
    index = {"metadata": {}, "weight_map": weight_map}
    (root / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return root


def test_zimage_discovery_rejects_ming_image_and_newbie_folders(tmp_path):
    from backend.nn import zimage_diffusers as zd

    ming_root = _ming_folder(tmp_path / "Ming-Image-0.2-Design")
    assert zd.is_zimage_diffusers_dir(ming_root) is False
    assert zd.is_zimage_checkpoint_dir(ming_root) is False
    assert zd.is_zimage_checkpoint_dir(ming_root / "transformer") is False
    assert zd.is_sharded_zimage_transformer_dir(ming_root / "transformer") is False

    # Pipeline root declaring ZImagePipeline whose transformer/config.json has alignment_padding_mode
    ming_pipe = tmp_path / "Ming-ZImagePipeline"
    (ming_pipe / "transformer").mkdir(parents=True)
    (ming_pipe / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline", "transformer": ["diffusers", zd.DIFFUSERS_CLASS]}), encoding="utf-8")
    (ming_pipe / "transformer" / "config.json").write_text(json.dumps({"_class_name": zd.DIFFUSERS_CLASS, "alignment_padding_mode": "zero_masked"}), encoding="utf-8")
    safetensors.torch.save_file({"cap_pad_token": torch.zeros(1, 3840)}, str(ming_pipe / "transformer" / "diffusion_pytorch_model.safetensors"))
    assert zd.is_zimage_diffusers_dir(ming_pipe) is False
    assert zd.is_zimage_checkpoint_dir(ming_pipe) is False
    with pytest.raises(loader.UnsupportedModelError, match=r"Ming-ZImagePipeline: Ming-Image checkpoints are not supported yet"):
        loader.split_state_dict(str(ming_pipe))

    # Even without config.json, a pad-tokenless Ming-Image Design shard index is rejected
    ming_weights = {"all_x_embedder.2-1.weight": torch.zeros(1), "cap_embedder.1.weight": torch.zeros(3840, 2560), "layers.0.adaLN_modulation.0.weight": torch.zeros(1)}
    no_cfg = _write_sharded_dir(tmp_path / "ming_no_cfg", ming_weights)
    assert zd.is_sharded_zimage_transformer_dir(no_cfg) is False
    assert zd.is_zimage_checkpoint_dir(no_cfg) is False

    # Config with alignment_padding_mode or non-Z-Image _class_name is rejected even if pad tokens exist
    z_weights = ming_weights | {"cap_pad_token": torch.zeros(1, 3840), "x_pad_token": torch.zeros(1, 3840)}
    with_pad_mode = _write_sharded_dir(tmp_path / "ming_pad_mode", z_weights, config={"_class_name": zd.DIFFUSERS_CLASS, "alignment_padding_mode": "zero_masked"})
    assert zd.is_sharded_zimage_transformer_dir(with_pad_mode) is False
    assert zd.is_zimage_checkpoint_dir(with_pad_mode) is False

    with_other_cls = _write_sharded_dir(tmp_path / "ming_diff_transformer", z_weights, config={"_class_name": "DiffusionTransformer"})
    assert zd.is_sharded_zimage_transformer_dir(with_other_cls) is False
    assert zd.is_zimage_checkpoint_dir(with_other_cls) is False

    # Matching ZImageTransformer2DModel config still rejects Ming (no pad tokens) and NewBie (clip_text_pooled_proj.) indexes
    z_cfg = {"_class_name": zd.DIFFUSERS_CLASS}
    ming_with_z_cfg = _write_sharded_dir(tmp_path / "ming_with_z_cfg", ming_weights, config=z_cfg)
    assert zd.is_sharded_zimage_transformer_dir(ming_with_z_cfg) is False
    assert zd.is_zimage_checkpoint_dir(ming_with_z_cfg) is False
    with pytest.raises(loader.UnsupportedModelError, match=r"ming_with_z_cfg: Ming-Image checkpoints are not supported yet"):
        loader.split_state_dict(str(ming_with_z_cfg))

    newbie_weights = z_weights | {"clip_text_pooled_proj.0.weight": torch.zeros(1)}
    newbie_dir = _write_sharded_dir(tmp_path / "newbie_sharded", newbie_weights)
    assert zd.is_sharded_zimage_transformer_dir(newbie_dir) is False
    assert zd.is_zimage_checkpoint_dir(newbie_dir) is False

    newbie_with_z_cfg = _write_sharded_dir(tmp_path / "newbie_with_z_cfg", newbie_weights, config=z_cfg)
    assert zd.is_sharded_zimage_transformer_dir(newbie_with_z_cfg) is False
    assert zd.is_zimage_checkpoint_dir(newbie_with_z_cfg) is False
    with pytest.raises(loader.UnsupportedModelError, match=r"newbie_with_z_cfg: NewBie-Image checkpoints are not supported yet"):
        loader.split_state_dict(str(newbie_with_z_cfg))

    # Pipeline root with sharded Ming / NewBie transformer index is also rejected and preserves named refusal
    for label, weights, model_name in (("ming_pipe_sharded", ming_weights, "Ming-Image"), ("newbie_pipe_sharded", newbie_weights, "NewBie-Image")):
        pipe = tmp_path / label
        _write_sharded_dir(pipe / "transformer", weights, config=z_cfg)
        (pipe / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline", "transformer": ["diffusers", zd.DIFFUSERS_CLASS]}), encoding="utf-8")
        assert zd.is_zimage_diffusers_dir(pipe) is False
        assert zd.is_zimage_checkpoint_dir(pipe) is False
        with pytest.raises(loader.UnsupportedModelError, match=rf"{label}: {model_name} checkpoints are not supported yet"):
            loader.split_state_dict(str(pipe))


@pytest.mark.parametrize("prefix", ["", "transformer.", "diffusion_model.", "model.diffusion_model."])
def test_zimage_discovery_and_load_normalize_native_prefixes(tmp_path, prefix):
    from backend.nn import zimage_diffusers as zd

    # Standalone native QKV sharded Z-Image directory (including wrapped prefixes in weight_map)
    sharded = _write_sharded_dir(
        tmp_path / f"zimage_native_{prefix or 'bare'}",
        {
            f"{prefix}cap_embedder.1.weight": torch.zeros(3840, 2560),
            f"{prefix}layers.0.attention.qkv.weight": torch.zeros(12, 4),
            f"{prefix}layers.0.adaLN_modulation.0.weight": torch.zeros(1),
            f"{prefix}cap_pad_token": torch.zeros(1, 3840),
        },
    )
    assert zd.is_sharded_zimage_transformer_dir(sharded) is True
    assert zd.is_zimage_checkpoint_dir(sharded) is True
    loaded_sd, _ = zd.load_zimage_diffusers_dir(sharded)
    assert set(loaded_sd) == {
        "model.diffusion_model.cap_embedder.1.weight",
        "model.diffusion_model.layers.0.attention.qkv.weight",
        "model.diffusion_model.layers.0.adaLN_modulation.0.weight",
        "model.diffusion_model.cap_pad_token",
    }

    # Standalone single-file Z-Image transformer directory with matching config.json (no shard index)
    single_dir = tmp_path / f"zimage_single_{prefix or 'bare'}"
    single_dir.mkdir()
    (single_dir / "config.json").write_text(json.dumps({"_class_name": zd.DIFFUSERS_CLASS}), encoding="utf-8")
    safetensors.torch.save_file({f"{prefix}cap_pad_token": torch.zeros(1, 3840)}, str(single_dir / "diffusion_pytorch_model.safetensors"))
    assert zd.is_sharded_zimage_transformer_dir(single_dir) is True
    assert zd.is_zimage_checkpoint_dir(single_dir) is True

    # Full Diffusers pipeline folders for Base, Turbo, and Omni
    for name, pipeline_cls in (("Z-Image", "ZImagePipeline"), ("Z-Image-Turbo", "ZImageTurboPipeline"), ("Z-Image-Omni", "ZImageOmniPipeline")):
        pipe = tmp_path / f"{name}_{prefix or 'bare'}"
        (pipe / "transformer").mkdir(parents=True)
        (pipe / "model_index.json").write_text(json.dumps({"_class_name": pipeline_cls, "transformer": ["diffusers", zd.DIFFUSERS_CLASS]}), encoding="utf-8")
        safetensors.torch.save_file({"cap_pad_token": torch.zeros(1, 3840)}, str(pipe / "transformer" / "diffusion_pytorch_model.safetensors"))
        assert zd.is_zimage_diffusers_dir(pipe) is True
        assert zd.is_zimage_checkpoint_dir(pipe) is True


def test_model_scanner_prunes_rejected_ming_and_newbie_folders_and_shards(tmp_path, monkeypatch):
    from backend.nn import zimage_diffusers as zd
    from remi.testing import webui_state

    ckpt_root = tmp_path / "Stable-diffusion"
    ckpt_root.mkdir()

    # 1. Ming-Image-0.2-Design root (2 shards in transformer/)
    ming_root = ckpt_root / "Ming-Image-0.2-Design"
    ming_weights = {
        "cap_embedder.1.weight": torch.zeros(4, 4),
        "layers.0.adaLN_modulation.0.weight": torch.zeros(1),
        "all_x_embedder.2-1.weight": torch.zeros(1),
    }
    _write_sharded_dir(
        ming_root / "transformer",
        ming_weights,
        config={"_class_name": "DiffusionTransformer", "alignment_padding_mode": "zero_masked"},
        shards=2,
    )
    (ming_root / "config.json").write_text(json.dumps({"architectures": ["BailingMM2NativeForConditionalGeneration"]}), encoding="utf-8")

    # 2. Standalone Ming transformer directory (2 shards)
    _write_sharded_dir(
        ckpt_root / "ming_standalone_transformer",
        ming_weights,
        config={"_class_name": "DiffusionTransformer", "alignment_padding_mode": "zero_masked"},
        shards=2,
    )

    # 3. Pipeline declaring ZImagePipeline with alignment_padding_mode (2 shards)
    ming_pipe = ckpt_root / "ming_zimage_pipeline"
    _write_sharded_dir(
        ming_pipe / "transformer",
        ming_weights | {"cap_pad_token": torch.zeros(1, 4)},
        config={"_class_name": zd.DIFFUSERS_CLASS, "alignment_padding_mode": "zero_masked"},
        shards=2,
    )
    (ming_pipe / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline", "transformer": ["diffusers", zd.DIFFUSERS_CLASS]}), encoding="utf-8")

    # 4. Configless pad-tokenless Ming-Image Design sharded directory (2 shards)
    _write_sharded_dir(ckpt_root / "ming_no_cfg", ming_weights, shards=2)

    # 5. Sharded directory with DiffusionTransformer _class_name (2 shards)
    _write_sharded_dir(
        ckpt_root / "ming_diff_transformer",
        ming_weights | {"cap_pad_token": torch.zeros(1, 4)},
        config={"_class_name": "DiffusionTransformer"},
        shards=2,
    )

    # 6. NewBie-Image sharded directory with matching ZImageTransformer2DModel config (2 shards)
    _write_sharded_dir(
        ckpt_root / "newbie_sharded",
        ming_weights | {"cap_pad_token": torch.zeros(1, 4), "clip_text_pooled_proj.0.weight": torch.zeros(1)},
        config={"_class_name": zd.DIFFUSERS_CLASS},
        shards=2,
    )

    # 7. Valid Z-Image pipeline and an ordinary single-file checkpoint must still be listed
    valid_pipe = ckpt_root / "Z-Image-Valid"
    (valid_pipe / "transformer").mkdir(parents=True)
    (valid_pipe / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline", "transformer": ["diffusers", zd.DIFFUSERS_CLASS]}), encoding="utf-8")
    safetensors.torch.save_file({"cap_pad_token": torch.zeros(1, 4)}, str(valid_pipe / "transformer" / "diffusion_pytorch_model.safetensors"))
    safetensors.torch.save_file({"weight": torch.zeros(2)}, str(ckpt_root / "plain_model.safetensors"))

    with webui_state():
        from modules import sd_models
        from modules.shared import cmd_opts

        monkeypatch.setattr(sd_models, "model_path", str(ckpt_root))
        monkeypatch.setattr(cmd_opts, "ckpt_dirs", [], raising=False)
        monkeypatch.setattr(sd_models, "checkpoints_list", sd_models.OrderedDict())
        monkeypatch.setattr(sd_models, "checkpoint_aliases", sd_models.OrderedDict())
        monkeypatch.setattr(sd_models.cache, "cached_data_for_file", lambda _sub, _title, _file, fn: fn())
        monkeypatch.setattr(sd_models.hashes, "sha256_from_cache", lambda *_a, **_kw: None)

        sd_models.list_models()
        listed = {info.name for info in sd_models.checkpoints_list.values()}
        assert listed == {"Z-Image-Valid", "plain_model.safetensors"}

        # A rejected standalone sharded folder configured directly as a scan root must also be pruned
        for rejected_root in (ckpt_root / "ming_standalone_transformer", ckpt_root / "newbie_sharded"):
            monkeypatch.setattr(sd_models, "model_path", str(rejected_root))
            sd_models.list_models()
            assert sd_models.checkpoints_list == {}


@pytest.mark.parametrize("prefix", ["", "transformer.", "model.diffusion_model."])
def test_is_zimage_state_dict_rejects_ming_image_and_newbie_image(prefix):
    from backend.nn.zimage_diffusers import is_zimage_state_dict

    # Ming-Image Design: NextDiT + 3840 dim + adaLN_modulation.0 + all_x_embedder.2-1, but no pad tokens
    ming_sd = {
        f"{prefix}cap_embedder.1.weight": torch.empty(3840, 2560, device="meta"),
        f"{prefix}noise_refiner.0.attention.qkv.weight": torch.empty(1, device="meta"),
        f"{prefix}layers.0.attention.qkv.weight": torch.empty(1, device="meta"),
        f"{prefix}layers.0.adaLN_modulation.0.weight": torch.empty(1, device="meta"),
        f"{prefix}all_x_embedder.2-1.weight": torch.empty(1, device="meta"),
    }
    assert is_zimage_state_dict(ming_sd) is False

    # NewBie-Image: clip_text_pooled_proj present (rejected even if pad tokens and Z-Image keys exist)
    newbie_sd = ming_sd | {
        f"{prefix}cap_pad_token": torch.empty(1, 3840, device="meta"),
        f"{prefix}x_pad_token": torch.empty(1, 3840, device="meta"),
        f"{prefix}clip_text_pooled_proj.0.weight": torch.empty(1, device="meta"),
    }
    assert is_zimage_state_dict(newbie_sd) is False


@pytest.mark.parametrize("prefix", ["", "transformer.", "model.diffusion_model."])
@pytest.mark.parametrize("pad_key", ["cap_pad_token", "x_pad_token"])
def test_is_zimage_state_dict_accepts_base_turbo_and_omni_fixtures(prefix, pad_key):
    from backend.nn.zimage_diffusers import is_zimage_state_dict

    # Native / ComfyUI Z-Image Base & Turbo
    native_sd = {
        f"{prefix}cap_embedder.1.weight": torch.empty(3840, 2560, device="meta"),
        f"{prefix}noise_refiner.0.attention.qkv.weight": torch.empty(1, device="meta"),
        f"{prefix}layers.0.adaLN_modulation.0.weight": torch.empty(1, device="meta"),
        f"{prefix}{pad_key}": torch.empty(1, 3840, device="meta"),
    }
    assert is_zimage_state_dict(native_sd) is True

    # Diffusers single-file Z-Image Turbo / Base (split to_q + all_x_embedder.2-1)
    diffusers_sd = {
        f"{prefix}cap_embedder.1.weight": torch.empty(3840, 2560, device="meta"),
        f"{prefix}layers.0.attention.to_q.weight": torch.empty(1, device="meta"),
        f"{prefix}all_x_embedder.2-1.weight": torch.empty(1, device="meta"),
        f"{prefix}{pad_key}": torch.empty(1, 3840, device="meta"),
    }
    assert is_zimage_state_dict(diffusers_sd) is True

    # Z-Image Omni (adds siglip_embedder + siglip_pad_token)
    omni_sd = native_sd | {
        f"{prefix}siglip_embedder.1.weight": torch.empty(3840, 1152, device="meta"),
        f"{prefix}siglip_pad_token": torch.empty(1, 3840, device="meta"),
    }
    assert is_zimage_state_dict(omni_sd) is True


def _diffusers_cosmos_sd(width: int, inputs: int) -> dict[str, torch.Tensor]:
    return {
        "patch_embed.proj.weight": torch.zeros(width, inputs),
        "time_embed.t_embedder.linear_1.weight": torch.zeros(width, width),
        "transformer_blocks.0.attn1.to_q.weight": torch.zeros(width, width),
        "transformer_blocks.0.norm1.linear_1.weight": torch.zeros(64, width),
        "transformer_blocks.0.ff.net.0.proj.weight": torch.zeros(width, width),
    }


@pytest.mark.parametrize(
    ("filename", "width", "inputs"),
    [
        ("cosmos_predict2_14b_diffusers.safetensors", 5120, 68),
        ("cosmos_predict2_video2world_diffusers.safetensors", 2048, 72),
    ],
)
def test_diffusers_single_file_cosmos_predict2_is_refused_by_name(tmp_path, filename, width, inputs):
    ckpt = tmp_path / filename
    safetensors.torch.save_file(_diffusers_cosmos_sd(width, inputs), str(ckpt))
    with pytest.raises(loader.UnsupportedModelError, match=rf"{filename}: Cosmos-Predict2 checkpoints are not supported yet \(see ROADMAP\.md\)"):
        loader.split_state_dict(str(ckpt))


def test_incomplete_or_unknown_width_anima_weights_raise_module_not_found_not_assertion(tmp_path):
    import huggingface_guess

    # L_I2: partial blocks.0..5.mlp.layer1.weight without x_embedder
    partial_sd = {f"blocks.{i}.mlp.layer1.weight": torch.zeros(2048, 2048) for i in range(6)}
    with pytest.raises(ModuleNotFoundError):
        huggingface_guess.guess(partial_sd)
    partial_path = tmp_path / "partial_anima.safetensors"
    safetensors.torch.save_file(partial_sd, str(partial_path))
    with pytest.raises(ModuleNotFoundError):
        loader.split_state_dict(str(partial_path))

    # L_I3: unknown x_embedder width (1024 instead of 2048)
    unknown_width_sd = {
        "blocks.0.mlp.layer1.weight": torch.zeros(1024, 1024),
        "blocks.0.adaln_modulation_self_attn.1.weight": torch.zeros(64, 1024),
        "x_embedder.proj.1.weight": torch.zeros(1024, 68),
    }
    with pytest.raises(ModuleNotFoundError):
        huggingface_guess.guess(unknown_width_sd)
    unknown_path = tmp_path / "unknown_width_anima.safetensors"
    safetensors.torch.save_file(unknown_width_sd, str(unknown_path))
    with pytest.raises(ModuleNotFoundError):
        loader.split_state_dict(str(unknown_path))


def _write_anima_dir(root, *, with_model_index: bool):
    (root / "transformer").mkdir(parents=True)
    (root / "text_conditioner").mkdir(parents=True)
    if with_model_index:
        (root / "model_index.json").write_text(
            json.dumps({"_class_name": "AnimaPipeline", "transformer": ["diffusers", "CosmosTransformer3DModel"], "text_conditioner": ["diffusers", "AnimaTextConditioner"]}),
            encoding="utf-8",
        )
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "CosmosTransformer3DModel"}), encoding="utf-8")
    safetensors.torch.save_file({"patch_embed.proj.weight": torch.zeros(4, 4)}, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    return root


def test_cosmos_predict2_diffusers_dirs_are_pruned_and_named_while_valid_anima_passes(tmp_path, monkeypatch):
    from backend.nn import dit_registry
    from remi.testing import webui_state

    ckpt_root = tmp_path / "Stable-diffusion"
    ckpt_root.mkdir()

    # L_U6: Cosmos2TextToImagePipeline
    t2i_dir = ckpt_root / "Cosmos-Predict2-2B-Text2Image"
    _write_sharded_dir(t2i_dir / "transformer", {"patch_embed.proj.weight": torch.zeros(4, 4)}, config={"_class_name": "CosmosTransformer3DModel"}, shards=2)
    (t2i_dir / "model_index.json").write_text(json.dumps({"_class_name": "Cosmos2TextToImagePipeline", "transformer": ["diffusers", "CosmosTransformer3DModel"]}), encoding="utf-8")

    # L_U7: Cosmos2VideoToWorldPipeline
    v2w_dir = ckpt_root / "Cosmos-Predict2-2B-Video2World"
    _write_sharded_dir(v2w_dir / "transformer", {"patch_embed.proj.weight": torch.zeros(4, 4)}, config={"_class_name": "CosmosTransformer3DModel"}, shards=2)
    (v2w_dir / "model_index.json").write_text(json.dumps({"_class_name": "Cosmos2VideoToWorldPipeline", "transformer": ["diffusers", "CosmosTransformer3DModel"]}), encoding="utf-8")

    # L_U8: Standalone CosmosTransformer3DModel folder (root config.json and transformer/config.json without text_conditioner/)
    standalone_root = ckpt_root / "Cosmos-Transformer-Standalone"
    _write_sharded_dir(standalone_root, {"patch_embed.proj.weight": torch.zeros(4, 4)}, config={"_class_name": "CosmosTransformer3DModel"}, shards=2)

    standalone_nested = ckpt_root / "Cosmos-Transformer-Nested"
    _write_sharded_dir(standalone_nested / "transformer", {"patch_embed.proj.weight": torch.zeros(4, 4)}, config={"_class_name": "CosmosTransformer3DModel"}, shards=2)

    # L_S5 & L_S6: Valid Anima Diffusers directories (with and without model_index.json)
    anima_with_index = _write_anima_dir(ckpt_root / "Anima-With-Index", with_model_index=True)
    anima_without_index = _write_anima_dir(ckpt_root / "Anima-Without-Index", with_model_index=False)

    for rejected in (t2i_dir, v2w_dir, standalone_root, standalone_nested):
        assert dit_registry.is_diffusers_checkpoint_dir(rejected) is False
        assert dit_registry.is_rejected_diffusers_dir(rejected) is True
        assert dit_registry.unsupported_diffusers_dir_name(rejected) == "Cosmos-Predict2"
        with pytest.raises(loader.UnsupportedModelError, match=rf"{rejected.name}: Cosmos-Predict2 checkpoints are not supported yet \(see ROADMAP\.md\)"):
            loader.refuse_unsupported_diffusers_dir(str(rejected))
        with pytest.raises(loader.UnsupportedModelError, match=rf"{rejected.name}: Cosmos-Predict2 checkpoints are not supported yet \(see ROADMAP\.md\)"):
            loader.split_state_dict(str(rejected))

    for valid in (anima_with_index, anima_without_index):
        assert dit_registry.is_diffusers_checkpoint_dir(valid) is True
        assert dit_registry.is_rejected_diffusers_dir(valid) is False
        assert dit_registry.unsupported_diffusers_dir_name(valid) is None

    with webui_state():
        from modules import sd_models
        from modules.shared import cmd_opts

        monkeypatch.setattr(sd_models, "model_path", str(ckpt_root))
        monkeypatch.setattr(cmd_opts, "ckpt_dirs", [], raising=False)
        monkeypatch.setattr(sd_models, "checkpoints_list", sd_models.OrderedDict())
        monkeypatch.setattr(sd_models, "checkpoint_aliases", sd_models.OrderedDict())
        monkeypatch.setattr(sd_models.cache, "cached_data_for_file", lambda _sub, _title, _file, fn: fn())
        monkeypatch.setattr(sd_models.hashes, "sha256_from_cache", lambda *_a, **_kw: None)

        sd_models.list_models()
        listed = {info.name for info in sd_models.checkpoints_list.values()}
        assert listed == {"Anima-With-Index", "Anima-Without-Index"}
