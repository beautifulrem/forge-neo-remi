"""Stable Diffusion 3 / 3.5 (Remi): layout detection, the four releases, Diffusers conversion,
LoRA key names, sampling advice and Skip Layer Guidance.

SD3 support was removed from Forge Neo upstream in July 2025 (``edc8c3db6`` "yeet", ``01411f7a0``
"lint", ``850b242e8`` "yeet SD3"); the maintainer declined it as out of scope ("Not interested",
Haoming02/sd-webui-forge-classic#1140), no defect is recorded. So this family lives in Remi-owned
files (this one, ``backend/nn/mmditx.py``, ``backend/diffusion_engine/sd35.py``) with short hooks in
the upstream ones, each named in ``docs/remi-webui/upstream-absorption.md`` and pinned by
``tests/test_remi_sd3.py`` so an upstream merge that drops one fails the suite.

Releases (``stabilityai/*``, Stability AI Community License), told apart by their weights:

- ``sd3-medium``: SD3 Medium, 24 joint blocks without q/k norms.
- ``sd3.5-medium``: SD 3.5 Medium, MMDiT-X (24 blocks, RMS q/k norms, a second image
  self-attention in blocks 0-12); Skip Layer Guidance on blocks 7-9 is its recommended sampling.
- ``sd3.5-large``: SD 3.5 Large, 38 blocks with RMS q/k norms.
- ``sd3.5-large-turbo``: the same layout, ADD-distilled to 4 steps at CFG 1; told by the
  ``modelspec.architecture`` the official single files carry, else by the name.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

import torch

SD3_REPO = "stabilityai/stable-diffusion-3.5-large"  # the config folder every variant loads with
SD3_VARIANTS = ("sd3-medium", "sd3.5-medium", "sd3.5-large", "sd3.5-large-turbo")
SD3_LABELS = {
    "sd3-medium": "SD3 Medium",
    "sd3.5-medium": "SD 3.5 Medium",
    "sd3.5-large": "SD 3.5 Large",
    "sd3.5-large-turbo": "SD 3.5 Large Turbo",
}
# the model cards' Diffusers examples (steps, guidance_scale; Turbo: guidance 0, i.e. no CFG)
SD3_SAMPLING = {
    "sd3-medium": {"steps": 28, "cfg": 7.0},
    "sd3.5-medium": {"steps": 40, "cfg": 4.5},
    "sd3.5-large": {"steps": 28, "cfg": 3.5},
    "sd3.5-large-turbo": {"steps": 4, "cfg": 1.0},
}
SD3_SHIFT = 3.0  # every release's FlowMatchEulerDiscreteScheduler
# Stability's sd3.5 reference (sd3_infer.py CONFIGS["sd3.5_medium"]["skip_layer_config"])
SD3_SLG = {"layers": (7, 8, 9), "scale": 2.5, "start": 0.01, "end": 0.20}

SD3_SENSITIVE_PREFIXES = ("x_embedder.", "t_embedder.", "y_embedder.", "context_embedder.", "final_layer.", "pos_embed")
SD3_BLOCK_PREFIXES = ("joint_blocks.",)

_NATIVE_MARKER = "joint_blocks.0.context_block.attn.qkv.weight"
_DIFFUSERS_PIPELINE = "StableDiffusion3Pipeline"
_DIFFUSERS_TRANSFORMER = "SD3Transformer2DModel"


def _strip_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


# region Layout detection


def is_sd3_state_dict(state_dict: Mapping[str, object]) -> bool:
    """The native MM-DiT layout (``joint_blocks.*``), bare or prefixed."""

    return any(k.endswith(_NATIVE_MARKER) and _strip_prefix(k) == _NATIVE_MARKER for k in state_dict)


def sd3_unet_config(state_dict: Mapping[str, torch.Tensor], key_prefix: str = "") -> dict:
    """The network's sizes from its weights (ComfyUI ``model_detection``'s mmdit branch, plus
    MMDiT-X's dual-attention blocks read from the ``x_block.attn2`` keys)."""

    keys = [k for k in state_dict if k.startswith(key_prefix)]

    def shape(name: str) -> tuple[int, ...]:
        return tuple(state_dict[key_prefix + name].shape)

    x_embed = shape("x_embedder.proj.weight")
    patch = int(x_embed[2])
    depth = int(x_embed[0]) // 64
    config = {
        "image_model": "mmdit",
        "in_channels": int(x_embed[1]),
        "patch_size": patch,
        "depth": depth,
        "out_channels": int(shape("final_layer.linear.weight")[0]) // (patch * patch) if key_prefix + "final_layer.linear.weight" in state_dict else 16,
        "adm_in_channels": int(shape("y_embedder.mlp.0.weight")[1]),
        "context_in_dim": int(shape("context_embedder.weight")[1]),
        "qk_norm": "rms" if key_prefix + "joint_blocks.0.context_block.attn.ln_q.weight" in state_dict else None,
    }
    if key_prefix + "pos_embed" in state_dict:
        num_patches = int(shape("pos_embed")[1])
        config["num_patches"] = num_patches
        config["pos_embed_max_size"] = round(num_patches**0.5)
    marker = re.compile(re.escape(key_prefix) + r"joint_blocks\.(\d+)\.x_block\.attn2\.qkv\.weight$")
    config["x_block_self_attn_layers"] = tuple(sorted(int(m.group(1)) for k in keys if (m := marker.match(k))))
    return config


_TURBO_RE = re.compile(r"turbo", re.IGNORECASE)


def _path_name(path: os.PathLike | str | None) -> str:
    if not path:
        return ""
    parts = os.path.normpath(os.fspath(path)).split(os.sep)
    if parts and parts[-1] == "transformer":
        parts = parts[:-1]
    if len(parts) >= 3 and parts[-2] == "snapshots":
        parts = parts[:-2]
    return parts[-1] if parts else ""


def detect_sd3_variant(unet_config: Mapping[str, object], path: os.PathLike | str | None = None, metadata: Mapping[str, str] | None = None) -> str:
    """Which release: by the network (depth, q/k norms, MMDiT-X blocks); Large Turbo by the
    ``modelspec.architecture`` / ``modelspec.title`` of the official files, else by the name."""

    meta = dict(metadata or {})
    if meta.get("sd3_variant") in SD3_VARIANTS:
        return meta["sd3_variant"]
    if unet_config.get("x_block_self_attn_layers"):
        return "sd3.5-medium"
    if not unet_config.get("qk_norm"):
        return "sd3-medium"
    names = [str(meta.get(k, "")) for k in ("modelspec.architecture", "modelspec.title", "sd3_name_or_path")] + [_path_name(path)]
    return "sd3.5-large-turbo" if any(_TURBO_RE.search(n) for n in names) else "sd3.5-large"


# endregion


# region Diffusers conversion


def swap_scale_shift(weight: torch.Tensor) -> torch.Tensor:
    shift, scale = weight.chunk(2, dim=0)
    return torch.cat([scale, shift], dim=0)


MMDIT_MAP_BASIC = {
    ("context_embedder.bias", "context_embedder.bias"),
    ("context_embedder.weight", "context_embedder.weight"),
    ("t_embedder.mlp.0.bias", "time_text_embed.timestep_embedder.linear_1.bias"),
    ("t_embedder.mlp.0.weight", "time_text_embed.timestep_embedder.linear_1.weight"),
    ("t_embedder.mlp.2.bias", "time_text_embed.timestep_embedder.linear_2.bias"),
    ("t_embedder.mlp.2.weight", "time_text_embed.timestep_embedder.linear_2.weight"),
    ("x_embedder.proj.bias", "pos_embed.proj.bias"),
    ("x_embedder.proj.weight", "pos_embed.proj.weight"),
    ("y_embedder.mlp.0.bias", "time_text_embed.text_embedder.linear_1.bias"),
    ("y_embedder.mlp.0.weight", "time_text_embed.text_embedder.linear_1.weight"),
    ("y_embedder.mlp.2.bias", "time_text_embed.text_embedder.linear_2.bias"),
    ("y_embedder.mlp.2.weight", "time_text_embed.text_embedder.linear_2.weight"),
    ("pos_embed", "pos_embed.pos_embed"),
    ("final_layer.adaLN_modulation.1.bias", "norm_out.linear.bias", swap_scale_shift),
    ("final_layer.adaLN_modulation.1.weight", "norm_out.linear.weight", swap_scale_shift),
    ("final_layer.linear.bias", "proj_out.bias"),
    ("final_layer.linear.weight", "proj_out.weight"),
}

MMDIT_MAP_BLOCK = {
    ("context_block.adaLN_modulation.1.bias", "norm1_context.linear.bias"),
    ("context_block.adaLN_modulation.1.weight", "norm1_context.linear.weight"),
    ("context_block.attn.proj.bias", "attn.to_add_out.bias"),
    ("context_block.attn.proj.weight", "attn.to_add_out.weight"),
    ("context_block.mlp.fc1.bias", "ff_context.net.0.proj.bias"),
    ("context_block.mlp.fc1.weight", "ff_context.net.0.proj.weight"),
    ("context_block.mlp.fc2.bias", "ff_context.net.2.bias"),
    ("context_block.mlp.fc2.weight", "ff_context.net.2.weight"),
    ("context_block.attn.ln_q.weight", "attn.norm_added_q.weight"),
    ("context_block.attn.ln_k.weight", "attn.norm_added_k.weight"),
    ("x_block.adaLN_modulation.1.bias", "norm1.linear.bias"),
    ("x_block.adaLN_modulation.1.weight", "norm1.linear.weight"),
    ("x_block.attn.proj.bias", "attn.to_out.0.bias"),
    ("x_block.attn.proj.weight", "attn.to_out.0.weight"),
    ("x_block.attn.ln_q.weight", "attn.norm_q.weight"),
    ("x_block.attn.ln_k.weight", "attn.norm_k.weight"),
    ("x_block.attn2.proj.bias", "attn2.to_out.0.bias"),
    ("x_block.attn2.proj.weight", "attn2.to_out.0.weight"),
    ("x_block.attn2.ln_q.weight", "attn2.norm_q.weight"),
    ("x_block.attn2.ln_k.weight", "attn2.norm_k.weight"),
    ("x_block.mlp.fc1.bias", "ff.net.0.proj.bias"),
    ("x_block.mlp.fc1.weight", "ff.net.0.proj.weight"),
    ("x_block.mlp.fc2.bias", "ff.net.2.bias"),
    ("x_block.mlp.fc2.weight", "ff.net.2.weight"),
}


def mmdit_to_diffusers(mmdit_config: Mapping[str, int], output_prefix: str = "") -> dict:
    """Diffusers ``SD3Transformer2DModel`` key -> native key, ``(native, (dim, offset, size))`` for
    a slice of a fused q/k/v, or ``(native, None, function)`` (ComfyUI ``utils.mmdit_to_diffusers``,
    the map Forge's ``huggingface_guess.utils`` held until 850b242e8, plus 3.5's norms and attn2)."""

    key_map: dict = {}
    depth = int(mmdit_config.get("depth", 0))
    num_blocks = int(mmdit_config.get("num_blocks", depth))
    offset = depth * 64
    for i in range(num_blocks):
        block_from = f"transformer_blocks.{i}"
        block_to = f"{output_prefix}joint_blocks.{i}"
        for end in ("weight", "bias"):
            for attn, fused in (("attn", "x_block.attn"), ("attn2", "x_block.attn2")):
                qkv = f"{block_to}.{fused}.qkv.{end}"
                for j, name in enumerate(("to_q", "to_k", "to_v")):
                    key_map[f"{block_from}.{attn}.{name}.{end}"] = (qkv, (0, offset * j, offset))
            qkv = f"{block_to}.context_block.attn.qkv.{end}"
            for j, name in enumerate(("add_q_proj", "add_k_proj", "add_v_proj")):
                key_map[f"{block_from}.attn.{name}.{end}"] = (qkv, (0, offset * j, offset))
        for native, diffusers in MMDIT_MAP_BLOCK:
            key_map[f"{block_from}.{diffusers}"] = f"{block_to}.{native}"

    map_basic = set(MMDIT_MAP_BASIC)
    last = depth - 1
    map_basic.add((f"joint_blocks.{last}.context_block.adaLN_modulation.1.bias", f"transformer_blocks.{last}.norm1_context.linear.bias", swap_scale_shift))
    map_basic.add((f"joint_blocks.{last}.context_block.adaLN_modulation.1.weight", f"transformer_blocks.{last}.norm1_context.linear.weight", swap_scale_shift))
    for entry in map_basic:
        key_map[entry[1]] = (f"{output_prefix}{entry[0]}", None, entry[2]) if len(entry) > 2 else f"{output_prefix}{entry[0]}"
    return key_map


def is_diffusers_sd3_transformer(state_dict: Mapping[str, object]) -> bool:
    """A Diffusers ``SD3Transformer2DModel``, bare or prefixed: ``pos_embed.proj`` (Flux and FIBO
    have ``x_embedder``) with joint blocks and no single-stream blocks."""

    keys = {_strip_prefix(k) for k in state_dict}
    return "pos_embed.proj.weight" in keys and "transformer_blocks.0.attn.add_q_proj.weight" in keys and "context_embedder.weight" in keys and "x_embedder.weight" not in keys and "single_transformer_blocks.0.proj_mlp.weight" not in keys


def _count(keys, prefix: str) -> int:
    indices = {int(k[len(prefix) :].split(".", 1)[0]) for k in keys if k.startswith(prefix) and k[len(prefix) :].split(".", 1)[0].isdigit()}
    return max(indices) + 1 if indices else 0


def convert_diffusers_sd3_transformer(state_dict: Mapping[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor]:
    """Diffusers SD3 transformer weights in the native layout (fused q/k/v, ComfyUI's scale/shift order)."""

    sd = {_strip_prefix(k): v for k, v in state_dict.items()}
    depth = int(sd["pos_embed.proj.weight"].shape[0]) // 64
    key_map = mmdit_to_diffusers({"depth": depth, "num_blocks": _count(sd, "transformer_blocks.")}, output_prefix=output_prefix)
    out: dict[str, torch.Tensor] = {}
    for key, target in key_map.items():
        weight = sd.get(key)
        if weight is None:
            continue
        if isinstance(target, str):
            out[target] = weight
            continue
        name, offset = target[0], target[1]
        fn = target[2] if len(target) > 2 else (lambda w: w)
        if offset is None:
            out[name] = fn(weight)
            continue
        dim, start, size = offset
        fused = out.get(name)
        if fused is None:
            shape = list(weight.shape)
            shape[dim] = 3 * size
            fused = out[name] = torch.empty(shape, dtype=weight.dtype, device=weight.device)
        fused.narrow(dim, start, size).copy_(fn(weight))
    return out


# endregion


# region Diffusers folders


def is_sd3_diffusers_dir(path: os.PathLike | str) -> bool:
    """A ``StableDiffusion3Pipeline`` Diffusers folder (SD3 Medium, SD 3.5 Large / Turbo / Medium)."""

    from backend.nn.anima_diffusers import is_pipeline_diffusers_dir

    return is_pipeline_diffusers_dir(path, class_tokens=(_DIFFUSERS_PIPELINE,), transformer_class=_DIFFUSERS_TRANSFORMER)


def is_sharded_sd3_transformer_dir(path: os.PathLike | str) -> bool:
    """An SD3 ``transformer`` folder alone (its config, or ``pos_embed.proj`` in its shard index)."""

    from backend.nn.anima_diffusers import is_sharded_transformer_dir

    return is_sharded_transformer_dir(path, transformer_class=_DIFFUSERS_TRANSFORMER, weight_map_pred=lambda wm: "pos_embed.proj.weight" in wm and "transformer_blocks.0.attn.add_q_proj.weight" in wm)


def is_sd3_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_sd3_diffusers_dir(path) or is_sharded_sd3_transformer_dir(path)


def sd3_diffusers_primary_file(path: os.PathLike | str) -> str | None:
    from backend.nn.anima_diffusers import diffusers_primary_file

    return diffusers_primary_file(path)


def load_sd3_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """An SD3 Diffusers folder as one checkpoint: the transformer converted to the native layout,
    plus CLIP-L, CLIP-G, T5-XXL and the VAE when the folder has them (each may still be replaced
    by an additional module)."""

    from backend.nn.anima_diffusers import _load_component_sd, _read_json
    from modules_forge.packages.huggingface_guess.diffusers_convert import convert_vae_state_dict

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline:
        transformer_dir = root

    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"SD3 Diffusers directory has no transformer weights: {transformer_dir}")
    sd = convert_diffusers_sd3_transformer(raw, output_prefix="model.diffusion_model.")
    del raw

    metadata = dict(metadata or {})
    index = (_read_json(os.path.join(root, "model_index.json")) or {}) if is_pipeline else {}
    if index.get("_name_or_path"):
        metadata.setdefault("sd3_name_or_path", str(index["_name_or_path"]))
    if not is_pipeline:
        return sd, metadata

    for component, prefix in (("text_encoder", "text_encoders.clip_l.transformer."), ("text_encoder_2", "text_encoders.clip_g.transformer."), ("text_encoder_3", "text_encoders.t5xxl.transformer.")):
        component_dir = os.path.join(root, component)
        if os.path.isdir(component_dir):
            te_sd, _ = _load_component_sd(component_dir)
            for key, value in te_sd.items():
                sd[prefix + key] = value
            del te_sd

    vae_dir = os.path.join(root, "vae")
    if os.path.isdir(vae_dir):
        vae_sd, _ = _load_component_sd(vae_dir)
        if "decoder.up_blocks.0.resnets.0.norm1.weight" in vae_sd:
            vae_sd = convert_vae_state_dict(vae_sd)
        for key, value in vae_sd.items():
            sd[f"first_stage_model.{key}"] = value
        del vae_sd

    return sd, metadata


# endregion


# region LoRA


def sd3_lora_key_map(model_state_dict: Mapping[str, object], depth: int) -> dict:
    """LoRA names for the SD3 DiT: Diffusers / PEFT (``transformer.``), ``base_model.model.``,
    OneTrainer (``lora_transformer_``) and SimpleTuner LyCORIS (``lycoris_``), q/k/v landing in
    their slice of the fused ``qkv`` (ComfyUI ``model_lora_keys_unet``'s SD3 branch)."""

    key_map: dict = {}
    if depth <= 0:
        return key_map
    num_blocks = _count([k[len("diffusion_model.") :] for k in model_state_dict if k.startswith("diffusion_model.")], "joint_blocks.")
    diffusers = mmdit_to_diffusers({"depth": depth, "num_blocks": num_blocks}, output_prefix="diffusion_model.")
    for key, target in diffusers.items():
        if not key.endswith(".weight"):
            continue
        name = target if isinstance(target, str) else target[0]
        if name not in model_state_dict:
            continue
        stem = key[: -len(".weight")]
        flat = stem.replace(".", "_")
        for lora_key in (f"transformer.{stem}", f"base_model.model.{stem}", f"lora_transformer_{flat}", f"lycoris_{flat}"):
            key_map[lora_key] = target
    return key_map


# endregion


# region Skip Layer Guidance


def sd3_slg_post_cfg(layers, scale: float, sigma_start: float, sigma_end: float):
    """Stability's Skip Layer Guidance for SD 3.5 Medium (``sd3_impls.SkipLayerCFGDenoiser``,
    ComfyUI ``SkipLayerGuidanceDiT``): inside the window, CFG's result gets
    ``(cond - cond with the layers skipped) * scale`` added. A post-CFG function."""

    from backend.patcher.base import set_model_options_patch_replace
    from backend.sampling.sampling_function import calc_cond_uncond_batch

    layers = tuple(int(layer) for layer in layers)

    def skip(args, extra_args):
        return args

    def post_cfg(args):
        denoised = args["denoised"]
        sigma = args["sigma"]
        if scale == 0 or not layers or args.get("uncond") is None:
            return denoised
        if not (sigma_end < float(sigma.flatten()[0]) <= sigma_start):
            return denoised
        model_options = {"transformer_options": {}, **args["model_options"]}
        for layer in layers:
            model_options = set_model_options_patch_replace(model_options, skip, "dit", "double_block", layer)
        skipped, _ = calc_cond_uncond_batch(args["model"], args["cond"], None, args["input"], sigma, model_options)
        return denoised + (args["cond_denoised"] - skipped) * scale

    return post_cfg


# endregion


# region Workflow advice


def sd3_workflow_advice(p, *, opts=None) -> list[str]:
    """Non-blocking advice: Large Turbo at 4 steps without CFG, the undistilled releases at their
    model cards' step counts with CFG."""

    sd_model = getattr(p, "sd_model", None)
    if sd_model is None or not getattr(sd_model, "is_sd3_engine", False):
        return []

    from remi.ui.sentence import Sentence

    variant = getattr(sd_model, "sd3_variant", None) or "sd3.5-large"
    label, rec = SD3_LABELS.get(variant, SD3_LABELS["sd3.5-large"]), SD3_SAMPLING.get(variant, SD3_SAMPLING["sd3.5-large"])
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)
    advice: list[str] = []
    if variant == "sd3.5-large-turbo":
        if (isinstance(steps, (int, float)) and steps > 2 * rec["steps"]) or (isinstance(cfg, (int, float)) and cfg > 1.5):
            advice.append(Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the distilled checkpoint works best at {{rec_steps}} steps with CFG 1.0.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"]))
    elif isinstance(steps, (int, float)) and steps <= 12 and isinstance(cfg, (int, float)) and cfg <= 1.2:
        advice.append(Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the undistilled checkpoint needs ~{{rec_steps}} steps and CFG {{rec_cfg}}.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"], rec_cfg=rec["cfg"]))
    return advice


# endregion
