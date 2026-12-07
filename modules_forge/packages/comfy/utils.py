# https://github.com/Comfy-Org/ComfyUI/blob/v0.26.1/comfy/utils.py

"""
This file is part of ComfyUI.
Copyright (C) 2024 Comfy

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import torch

from modules_forge.packages.huggingface_guess.detection import count_blocks


def _wb(stems):
    return {f"{s}.{p}" for s in stems for p in ("weight", "bias")}


UNET_MAP_ATTENTIONS = _wb(("proj_in", "proj_out", "norm"))

TRANSFORMER_BLOCKS = _wb(("norm1", "norm2", "norm3", "attn1.to_out.0", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")) | {
    f"attn{i}.to_{q}.weight" for i in (1, 2) for q in ("q", "k", "v")
}

UNET_MAP_RESNET = {
    f"{sd}.{p}": f"{hf}.{p}"
    for sd, hf in (
        ("in_layers.2", "conv1"),
        ("emb_layers.1", "time_emb_proj"),
        ("out_layers.3", "conv2"),
        ("skip_connection", "conv_shortcut"),
        ("in_layers.0", "norm1"),
        ("out_layers.0", "norm2"),
    )
    for p in ("weight", "bias")
}

UNET_MAP_BASIC = {
    (f"{sd}.{p}", f"{hf}.{p}")
    for sd, hf in (
        ("label_emb.0.0", "class_embedding.linear_1"),
        ("label_emb.0.2", "class_embedding.linear_2"),
        ("label_emb.0.0", "add_embedding.linear_1"),
        ("label_emb.0.2", "add_embedding.linear_2"),
        ("input_blocks.0.0", "conv_in"),
        ("out.0", "conv_norm_out"),
        ("out.2", "conv_out"),
        ("time_embed.0", "time_embedding.linear_1"),
        ("time_embed.2", "time_embedding.linear_2"),
    )
    for p in ("weight", "bias")
}


def _map_attn(diffusers_unet_map: dict, src_prefix: str, dst_prefix: str, num_transformers: int) -> None:
    for b in UNET_MAP_ATTENTIONS:
        diffusers_unet_map[f"{src_prefix}.{b}"] = f"{dst_prefix}.{b}"
    for t in range(num_transformers):
        for b in TRANSFORMER_BLOCKS:
            diffusers_unet_map[f"{src_prefix}.transformer_blocks.{t}.{b}"] = f"{dst_prefix}.transformer_blocks.{t}.{b}"


def unet_to_diffusers(unet_config):
    if "num_res_blocks" not in unet_config:
        return {}
    num_res_blocks = unet_config["num_res_blocks"]
    num_blocks = len(unet_config["channel_mult"])
    transformer_depth = unet_config["transformer_depth"][:]
    transformer_depth_output = unet_config["transformer_depth_output"][:]
    transformers_mid = unet_config.get("transformer_depth_middle", None)

    diffusers_unet_map = {}
    for x in range(num_blocks):
        n = 1 + (num_res_blocks[x] + 1) * x
        for i in range(num_res_blocks[x]):
            for sd_k, hf_k in UNET_MAP_RESNET.items():
                diffusers_unet_map[f"down_blocks.{x}.resnets.{i}.{hf_k}"] = f"input_blocks.{n}.0.{sd_k}"
            if (num_transformers := transformer_depth.pop(0)) > 0:
                _map_attn(diffusers_unet_map, f"down_blocks.{x}.attentions.{i}", f"input_blocks.{n}.1", num_transformers)
            n += 1
        for k in ("weight", "bias"):
            diffusers_unet_map[f"down_blocks.{x}.downsamplers.0.conv.{k}"] = f"input_blocks.{n}.0.op.{k}"

    _map_attn(diffusers_unet_map, "mid_block.attentions.0", "middle_block.1", transformers_mid)
    for i, n in enumerate((0, 2)):
        for sd_k, hf_k in UNET_MAP_RESNET.items():
            diffusers_unet_map[f"mid_block.resnets.{i}.{hf_k}"] = f"middle_block.{n}.{sd_k}"

    num_res_blocks = list(reversed(num_res_blocks))
    for x in range(num_blocks):
        n = (num_res_blocks[x] + 1) * x
        l = num_res_blocks[x] + 1
        for i in range(l):
            c = 1
            for sd_k, hf_k in UNET_MAP_RESNET.items():
                diffusers_unet_map[f"up_blocks.{x}.resnets.{i}.{hf_k}"] = f"output_blocks.{n}.0.{sd_k}"
            if (num_transformers := transformer_depth_output.pop()) > 0:
                c += 1
                _map_attn(diffusers_unet_map, f"up_blocks.{x}.attentions.{i}", f"output_blocks.{n}.1", num_transformers)
            if i == l - 1:
                for k in ("weight", "bias"):
                    diffusers_unet_map[f"up_blocks.{x}.upsamplers.0.conv.{k}"] = f"output_blocks.{n}.{c}.conv.{k}"
            n += 1

    for sd_k, hf_k in UNET_MAP_BASIC:
        diffusers_unet_map[hf_k] = sd_k
    return diffusers_unet_map


def swap_scale_shift(weight):
    shift, scale = weight.chunk(2, dim=0)
    return torch.cat([scale, shift], dim=0)


_FLUX_DOUBLE_WB = (
    ("attn.to_out.0", "img_attn.proj"),
    ("norm1.linear", "img_mod.lin"),
    ("norm1_context.linear", "txt_mod.lin"),
    ("attn.to_add_out", "txt_attn.proj"),
    ("ff.net.0.proj", "img_mlp.0"),
    ("ff.net.2", "img_mlp.2"),
    ("ff_context.net.0.proj", "txt_mlp.0"),
    ("ff_context.net.2", "txt_mlp.2"),
    ("ff.linear_in", "img_mlp.0"),
    ("ff.linear_out", "img_mlp.2"),
    ("ff_context.linear_in", "txt_mlp.0"),
    ("ff_context.linear_out", "txt_mlp.2"),
)
_FLUX_DOUBLE_EXTRA = {
    "attn.norm_q.weight": "img_attn.norm.query_norm.scale",
    "attn.norm_k.weight": "img_attn.norm.key_norm.scale",
    "attn.norm_added_q.weight": "txt_attn.norm.query_norm.scale",
    "attn.norm_added_k.weight": "txt_attn.norm.key_norm.scale",
}
_FLUX_SINGLE_MAP = {
    "norm.linear.weight": "modulation.lin.weight",
    "norm.linear.bias": "modulation.lin.bias",
    "proj_out.weight": "linear2.weight",
    "proj_out.bias": "linear2.bias",
    "attn.norm_q.weight": "norm.query_norm.scale",
    "attn.norm_k.weight": "norm.key_norm.scale",
    "attn.to_qkv_mlp_proj.weight": "linear1.weight",
    "attn.to_out.weight": "linear2.weight",
}
_FLUX_BASIC_WB = (
    ("final_layer.linear", "proj_out"),
    ("img_in", "x_embedder"),
    ("time_in.in_layer", "time_text_embed.timestep_embedder.linear_1"),
    ("time_in.out_layer", "time_text_embed.timestep_embedder.linear_2"),
    ("txt_in", "context_embedder"),
    ("vector_in.in_layer", "time_text_embed.text_embedder.linear_1"),
    ("vector_in.out_layer", "time_text_embed.text_embedder.linear_2"),
    ("guidance_in.in_layer", "time_text_embed.guidance_embedder.linear_1"),
    ("guidance_in.out_layer", "time_text_embed.guidance_embedder.linear_2"),
    ("pos_embed_input", "controlnet_x_embedder"),
)


def flux_to_diffusers(mmdit_config, output_prefix=""):
    n_double_layers = mmdit_config.get("depth", 0)
    n_single_layers = mmdit_config.get("depth_single_blocks", 0)
    hidden_size = mmdit_config.get("hidden_size", 0)

    double_block_map = {f"{src}.{p}": f"{dst}.{p}" for src, dst in _FLUX_DOUBLE_WB for p in ("weight", "bias")} | _FLUX_DOUBLE_EXTRA
    key_map = {}

    for index in range(n_double_layers):
        prefix_from, prefix_to = f"transformer_blocks.{index}", f"{output_prefix}double_blocks.{index}"
        for end in ("weight", "bias"):
            for target_sub, src_names in (("img_attn.qkv", ("to_q", "to_k", "to_v")), ("txt_attn.qkv", ("add_q_proj", "add_k_proj", "add_v_proj"))):
                qkv = f"{prefix_to}.{target_sub}.{end}"
                for slot, name in enumerate(src_names):
                    key_map[f"{prefix_from}.attn.{name}.{end}"] = (qkv, (0, slot * hidden_size, hidden_size))
        for k, v in double_block_map.items():
            key_map[f"{prefix_from}.{k}"] = f"{prefix_to}.{v}"

    for index in range(n_single_layers):
        prefix_from, prefix_to = f"single_transformer_blocks.{index}", f"{output_prefix}single_blocks.{index}"
        for end in ("weight", "bias"):
            qkv = f"{prefix_to}.linear1.{end}"
            for slot, name in enumerate(("to_q", "to_k", "to_v")):
                key_map[f"{prefix_from}.attn.{name}.{end}"] = (qkv, (0, slot * hidden_size, hidden_size))
            key_map[f"{prefix_from}.proj_mlp.{end}"] = (qkv, (0, hidden_size * 3, hidden_size * 4))
        for k, v in _FLUX_SINGLE_MAP.items():
            key_map[f"{prefix_from}.{k}"] = f"{prefix_to}.{v}"

    for dst, src in _FLUX_BASIC_WB:
        for p in ("weight", "bias"):
            key_map[f"{src}.{p}"] = f"{output_prefix}{dst}.{p}"
    for p in ("weight", "bias"):
        key_map[f"norm_out.linear.{p}"] = (f"{output_prefix}final_layer.adaLN_modulation.1.{p}", None, swap_scale_shift)

    return key_map


def convert_diffusers_mmdit(state_dict, output_prefix=""):
    if "x_embedder.weight" in state_dict and "perceiver.latent_queries" not in state_dict and "caption_projection.0.linear.weight" not in state_dict and "double_stream_modulation_img.linear.weight" not in state_dict:  # Flux (Bria Fibo 2.0 / FIBO and FLUX.2 load through their own detection)
        depth = count_blocks(state_dict, "transformer_blocks.{}.")
        depth_single_blocks = count_blocks(state_dict, "single_transformer_blocks.{}.")
        hidden_size = state_dict["x_embedder.bias"].shape[0]
        sd_map = flux_to_diffusers({"depth": depth, "depth_single_blocks": depth_single_blocks, "hidden_size": hidden_size}, output_prefix=output_prefix)
    else:
        from backend.nn.dit_registry import convert_registered_diffusers_mmdit

        return convert_registered_diffusers_mmdit(state_dict, output_prefix=output_prefix)

    out_sd = {}
    for k, t in sd_map.items():
        if (weight := state_dict.get(k)) is None:
            continue
        if isinstance(t, str):
            out_sd[t] = weight
        else:
            fun = t[2] if len(t) > 2 else (lambda a: a)
            offset = t[1]
            if offset is not None:
                old_weight = out_sd.get(t[0])
                if old_weight is None:
                    old_weight = torch.empty_like(weight)
                if old_weight.shape[offset[0]] < offset[1] + offset[2]:
                    exp = list(weight.shape)
                    exp[offset[0]] = offset[1] + offset[2]
                    new = torch.empty(exp, device=weight.device, dtype=weight.dtype)
                    new[: old_weight.shape[0]] = old_weight
                    old_weight = new
                w = old_weight.narrow(offset[0], offset[1], offset[2])
            else:
                old_weight = w = weight
            w[:] = fun(weight)
            out_sd[t[0]] = old_weight
        state_dict.pop(k)

    return out_sd
