"""Qwen-Image / Qwen-Image-Edit (2509, 2511) Diffusers folders load into the ComfyUI single file's layout: the
transformer's keys and values as they are, Edit 2511's ``zero_cond_t`` as the ``__index_timestep_zero__``
marker, the Qwen2.5-VL text encoder as ``qwen25_7b`` and the ``AutoencoderKLQwenImage`` as the native Wan VAE."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from backend import operations
from backend.args import dynamic_args
from backend.nn import qwen as qwen_nn

TINY = {"patch_size": 2, "in_channels": 64, "out_channels": 16, "num_layers": 2, "attention_head_dim": 32, "num_attention_heads": 2, "joint_attention_dim": 64, "axes_dims_rope": (4, 14, 14)}
TINY_VAE = {"base_dim": 4, "z_dim": 4, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_scales": []}  # the converter follows the real layout


@pytest.fixture
def clean_edit_args():
    saved = {name: getattr(dynamic_args, name) for name in ("ref_latents", "edit", "qwen_edit_single")}
    yield
    for name, value in saved.items():
        setattr(dynamic_args, name, value)


def _transformer(zero: bool):
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    model = diffusers.QwenImageTransformer2DModel(**TINY, zero_cond_t=zero)
    return model, {k: v.contiguous() for k, v in model.state_dict().items()}


def _vae():
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(1)
    vae = diffusers.AutoencoderKLQwenImage(**TINY_VAE, temperal_downsample=[False, True, True], latents_mean=[0.0] * 4, latents_std=[1.0] * 4).eval()
    return vae, {k: v.contiguous() for k, v in vae.state_dict().items()}


def _folder(root: Path, pipeline: str, zero: bool, layered: bool = False) -> tuple[Path, dict, dict]:
    model, transformer_sd = _transformer(zero)
    _, vae_sd = _vae()
    root.mkdir(parents=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": pipeline, "transformer": ["diffusers", "QwenImageTransformer2DModel"], "vae": ["diffusers", "AutoencoderKLQwenImage"]}), encoding="utf-8")
    for name in ("transformer", "text_encoder", "vae"):
        (root / name).mkdir()
    config = dict(model.config)
    if layered:
        config["use_layer3d_rope"] = True
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "QwenImageTransformer2DModel", **{k: v for k, v in config.items() if not k.startswith("_")}}), encoding="utf-8")
    save_file(transformer_sd, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    te_sd = {"model.layers.0.self_attn.k_proj.bias": torch.zeros(512), "model.embed_tokens.weight": torch.zeros(8, 4), "visual.blocks.0.attn.proj.weight": torch.zeros(4, 4), "lm_head.weight": torch.zeros(8, 4)}
    save_file(te_sd, str(root / "text_encoder" / "model.safetensors"))
    save_file(vae_sd, str(root / "vae" / "diffusion_pytorch_model.safetensors"))
    return root, transformer_sd, te_sd


@pytest.mark.parametrize("pipeline", ["QwenImagePipeline", "QwenImageEditPipeline", "QwenImageEditPlusPipeline"])
def test_folder_is_listed(tmp_path, pipeline):
    from backend.nn.dit_registry import diffusers_checkpoint_info, is_diffusers_checkpoint_dir

    root, _, _ = _folder(tmp_path / "Qwen-Image-Edit-2511", pipeline, zero=True)
    assert is_diffusers_checkpoint_dir(root)
    arch, primary = diffusers_checkpoint_info(root)
    assert arch == "qwen-image/diffusers" and primary.endswith("diffusion_pytorch_model.safetensors")
    assert is_diffusers_checkpoint_dir(root / "transformer")  # a standalone transformer folder


def test_layered_and_other_pipelines_are_not_claimed(tmp_path):
    from backend.nn.qwen_image_diffusers import is_qwen_image_checkpoint_dir

    layered, _, _ = _folder(tmp_path / "Qwen-Image-Layered", "QwenImageLayeredPipeline", zero=False, layered=True)
    assert not is_qwen_image_checkpoint_dir(layered)
    assert not is_qwen_image_checkpoint_dir(layered / "transformer")
    other, _, _ = _folder(tmp_path / "other", "SomeOtherPipeline", zero=False)
    assert not is_qwen_image_checkpoint_dir(other)


def _write_sharded_transformer(root: Path, cfg: dict) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shard = root / "diffusion_pytorch_model-00001-of-00002.safetensors"
    save_file({"img_in.weight": torch.zeros(2, 2)}, str(shard))
    (root / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"img_in.weight": shard.name}}),
        encoding="utf-8",
    )
    return root


def test_mage_flow_and_layered_dirs_are_rejected_and_named(tmp_path):
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir, is_rejected_diffusers_dir, unsupported_diffusers_dir_name
    from backend.nn.qwen_image_diffusers import is_qwen_image_checkpoint_dir, is_sharded_qwen_image_transformer_dir

    # Supported Qwen-Image folder stays accepted and is not rejected
    supported, _, _ = _folder(tmp_path / "Qwen-Image", "QwenImagePipeline", zero=False)
    assert is_qwen_image_checkpoint_dir(supported)
    assert not is_rejected_diffusers_dir(supported)
    assert unsupported_diffusers_dir_name(supported) is None

    # 1. QwenImageLayeredPipeline full folder and minimal model_index-only folder
    layered_pipe, _, _ = _folder(tmp_path / "Qwen-Image-Layered", "QwenImageLayeredPipeline", zero=False, layered=True)
    assert is_rejected_diffusers_dir(layered_pipe)
    assert unsupported_diffusers_dir_name(layered_pipe) == "Qwen-Image-Layered"
    assert is_rejected_diffusers_dir(layered_pipe / "transformer")
    assert unsupported_diffusers_dir_name(layered_pipe / "transformer") == "Qwen-Image-Layered"

    layered_index_only = tmp_path / "Qwen-Image-Layered-IndexOnly"
    layered_index_only.mkdir()
    (layered_index_only / "model_index.json").write_text(json.dumps({"_class_name": "QwenImageLayeredPipeline"}), encoding="utf-8")
    assert is_rejected_diffusers_dir(layered_index_only)
    assert unsupported_diffusers_dir_name(layered_index_only) == "Qwen-Image-Layered"

    # 2. Standalone layered transformer folder using use_additional_t_cond
    layered_t_cond = _write_sharded_transformer(
        tmp_path / "Qwen-Image-Layered-Standalone",
        {"_class_name": "QwenImageTransformer2DModel", "joint_attention_dim": 3584, "use_additional_t_cond": True},
    )
    assert not is_sharded_qwen_image_transformer_dir(layered_t_cond)
    assert not is_qwen_image_checkpoint_dir(layered_t_cond)
    assert is_rejected_diffusers_dir(layered_t_cond)
    assert unsupported_diffusers_dir_name(layered_t_cond) == "Qwen-Image-Layered"

    # 3. Sharded Mage-Flow transformer folder (joint_attention_dim == 2560) and pipeline layout
    mage_standalone = _write_sharded_transformer(
        tmp_path / "Mage-Flow-Standalone",
        {"_class_name": "QwenImageTransformer2DModel", "joint_attention_dim": 2560},
    )
    assert not is_sharded_qwen_image_transformer_dir(mage_standalone)
    assert not is_qwen_image_checkpoint_dir(mage_standalone)
    assert not is_diffusers_checkpoint_dir(mage_standalone)
    assert is_rejected_diffusers_dir(mage_standalone)
    assert unsupported_diffusers_dir_name(mage_standalone) == "Mage-Flow"

    mage_pipe = tmp_path / "Mage-Flow-Pipeline"
    _write_sharded_transformer(
        mage_pipe / "transformer",
        {"_class_name": "QwenImageTransformer2DModel", "joint_attention_dim": 2560},
    )
    (mage_pipe / "model_index.json").write_text(json.dumps({"_class_name": "QwenImagePipeline"}), encoding="utf-8")
    assert not is_qwen_image_checkpoint_dir(mage_pipe)
    assert is_rejected_diffusers_dir(mage_pipe)
    assert unsupported_diffusers_dir_name(mage_pipe) == "Mage-Flow"

    # 4. Z-Image regressions: Ming-Image and NewBie-Image stay pruned and named via dit_registry
    ming = tmp_path / "Ming-Image-0.2-Design"
    (ming / "transformer").mkdir(parents=True)
    (ming / "transformer" / "config.json").write_text(json.dumps({"alignment_padding_mode": "zero_masked"}), encoding="utf-8")
    assert is_rejected_diffusers_dir(ming)
    assert unsupported_diffusers_dir_name(ming) == "Ming-Image"

    newbie = tmp_path / "NewBie-Image"
    newbie.mkdir()
    (newbie / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"clip_text_pooled_proj.0.weight": "shard-00001-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert is_rejected_diffusers_dir(newbie)
    assert unsupported_diffusers_dir_name(newbie) == "NewBie-Image"


def test_checkpoint_scanner_prunes_unsupported_qwen_image_dirs(webui, tmp_path, monkeypatch):
    from modules import sd_models, shared

    ckpt_root = tmp_path / "checkpoints"
    ckpt_root.mkdir()

    supported, _, _ = _folder(ckpt_root / "Qwen-Image-Supported", "QwenImagePipeline", zero=False)
    _folder(ckpt_root / "Qwen-Image-Layered", "QwenImageLayeredPipeline", zero=False, layered=True)
    _write_sharded_transformer(
        ckpt_root / "Qwen-Image-Layered-Transformer",
        {"_class_name": "QwenImageTransformer2DModel", "joint_attention_dim": 3584, "use_layer3d_rope": True},
    )
    _write_sharded_transformer(
        ckpt_root / "Mage-Flow-Sharded",
        {"_class_name": "QwenImageTransformer2DModel", "joint_attention_dim": 2560},
    )

    saved_list = dict(sd_models.checkpoints_list)
    saved_aliases = dict(sd_models.checkpoint_aliases)
    monkeypatch.setattr(sd_models.cmd_opts, "ckpt_dirs", [])
    monkeypatch.setattr(sd_models, "model_path", str(ckpt_root))
    monkeypatch.setattr(shared.opts, "list_hidden_files", False)
    try:
        sd_models._list_models()
        listed = [info.filename for info in sd_models.checkpoints_list.values()]
    finally:
        sd_models.checkpoints_list.clear()
        sd_models.checkpoints_list.update(saved_list)
        sd_models.checkpoint_aliases.clear()
        sd_models.checkpoint_aliases.update(saved_aliases)

    assert listed == [str(supported.resolve())]


@pytest.mark.parametrize("zero", [True, False])
def test_split_state_dict_matches_the_single_file_layout(tmp_path, zero):
    from backend.loader import split_state_dict

    root, transformer_sd, te_sd = _folder(tmp_path / ("Qwen-Image-Edit-2511" if zero else "Qwen-Image-Edit-2509"), "QwenImageEditPlusPipeline", zero=zero)
    state_dicts, guess = split_state_dict(str(root))
    assert guess.huggingface_repo == "Qwen/Qwen-Image"
    assert guess.unet_config.get("default_ref_method") == (qwen_nn.TIMESTEP_ZERO if zero else None)
    transformer = state_dicts["transformer"]
    marker = {qwen_nn.TIMESTEP_ZERO_MARKER} if zero else set()
    assert set(transformer) == set(transformer_sd) | marker  # the ComfyUI file's keys (its marker included)
    for key, value in transformer_sd.items():
        assert torch.equal(transformer[key], value)
    assert set(state_dicts["text_encoder"]) == set(te_sd)  # Comfy-Org's qwen_2.5_vl_7b keys
    assert "conv1.weight" in state_dicts["vae"] and "decoder.head.2.weight" in state_dicts["vae"]


def test_vae_decodes_as_diffusers(tmp_path):
    """The converted AutoencoderKLQwenImage in the native Wan VAE encodes and decodes as diffusers does."""
    from backend.nn.anima_diffusers import convert_diffusers_wan_vae
    from backend.nn.wan_vae import WanVAE

    vae, vae_sd = _vae()
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        native = WanVAE(**TINY_VAE, temporal_downsample=[False, True, True])
    missing, unexpected = native.load_state_dict(convert_diffusers_wan_vae(vae_sd), strict=False)
    assert not missing and not unexpected
    native.eval()
    x = torch.rand(1, 3, 1, 16, 16, generator=torch.Generator().manual_seed(2)) * 2 - 1
    with torch.no_grad():
        mu = vae.encode(x).latent_dist.mean
        torch.testing.assert_close(native.encode(x), mu, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(native.decode(mu), vae.decode(mu).sample, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "name, pipeline, marker, expected_edit, expected_single",
    [
        ("Qwen-Image-Edit-2511", "QwenImageEditPlusPipeline", True, True, False),
        ("Qwen-Image-Edit-2509", "QwenImageEditPlusPipeline", False, True, False),
        ("Qwen-Image-Edit", "QwenImageEditPipeline", False, True, True),
        ("my-qwen-model", "QwenImageEditPlusPipeline", False, True, False),  # no "edit" in the name
        ("Qwen-Image-edit-test", "QwenImagePipeline", False, False, False),  # the pipeline decides
    ],
)
def test_folder_sets_the_edit_mode(tmp_path, clean_edit_args, name, pipeline, marker, expected_edit, expected_single):
    from backend.loader import _set_qwen_edit_ref_method

    root = tmp_path / name
    root.mkdir()
    (root / "model_index.json").write_text(json.dumps({"_class_name": pipeline}), encoding="utf-8")
    guess = types.SimpleNamespace(unet_config={"default_ref_method": qwen_nn.TIMESTEP_ZERO} if marker else {})
    dynamic_args.edit = "qwen" in str(root).lower() and "edit" in str(root).lower()
    _set_qwen_edit_ref_method(str(root), guess)
    assert dynamic_args.edit is expected_edit
    assert dynamic_args.qwen_edit_single is expected_single
    assert guess.unet_config.get("default_ref_method") == (qwen_nn.TIMESTEP_ZERO if marker else None)
