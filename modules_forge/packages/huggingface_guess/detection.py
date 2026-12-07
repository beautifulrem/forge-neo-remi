# https://github.com/Comfy-Org/ComfyUI/blob/v0.38.0/comfy/model_detection.py

import logging

import torch

from . import model_list


def count_blocks(state_dict_keys: list[str], prefix_string: str) -> int:
    count = 0
    while any(k.startswith(prefix_string.format(count)) for k in state_dict_keys):
        count += 1
    return count


def calculate_transformer_depth(prefix, state_dict_keys, state_dict):
    transformer_prefix = prefix + "1.transformer_blocks."
    if not any(a.startswith(transformer_prefix) for a in state_dict_keys):
        return None
    last_transformer_depth = count_blocks(state_dict_keys, transformer_prefix + "{}")
    context_dim = int(state_dict[f"{transformer_prefix}0.attn2.to_k.weight"].shape[1])
    use_linear_in_transformer = len(state_dict[f"{prefix}1.proj_in.weight"].shape) == 2
    time_stack = f"{prefix}1.time_stack.0.attn1.to_q.weight" in state_dict or f"{prefix}1.time_mix_blocks.0.attn1.to_q.weight" in state_dict
    time_stack_cross = f"{prefix}1.time_stack.0.attn2.to_q.weight" in state_dict or f"{prefix}1.time_mix_blocks.0.attn2.to_q.weight" in state_dict
    return last_transformer_depth, context_dim, use_linear_in_transformer, time_stack, time_stack_cross


def detect_unet_config(state_dict: dict, key_prefix: str) -> dict:
    state_dict_keys = list(state_dict.keys())
    k = lambda s: f"{key_prefix}{s}"
    has = lambda s: f"{key_prefix}{s}" in state_dict
    shape = lambda s: state_dict[f"{key_prefix}{s}"].shape
    blocks = lambda stem: count_blocks(state_dict_keys, f"{key_prefix}{stem}." + "{}.")

    if has("perceiver.latent_queries") and has("layers.0.attention.qkv.weight") and has("perceiver.layers.0.cross_attention.to_kv.weight"):  # Bria Fibo 2.0 (Remi)
        from backend.nn.fibo2 import fibo2_unet_config

        return fibo2_unet_config(state_dict, key_prefix)

    if has("joint_blocks.0.context_block.attn.qkv.weight") and has("x_embedder.proj.weight"):  # Stable Diffusion 3 / 3.5 (Remi)
        from backend.nn.sd3 import sd3_unet_config

        return sd3_unet_config(state_dict, key_prefix)

    if has("caption_projection.0.linear.weight") and has("transformer_blocks.0.attn.add_q_proj.weight") and has("single_transformer_blocks.0.proj_mlp.weight"):  # Bria FIBO v1 (Remi)
        from backend.nn.fibo1 import fibo1_unet_config

        return fibo1_unet_config(state_dict, key_prefix)

    if has("cap_embedder.1.weight") and (has("noise_refiner.0.attention.k_norm.weight") or has("layers.0.attention.to_out.0.qweight")):  # Lumina 2 / Z-Image
        w = state_dict[k("cap_embedder.1.weight")]
        dim = int(w.shape[0])
        dit_config = {"image_model": "lumina2", "patch_size": 2, "in_channels": 16, "dim": dim, "cap_feat_dim": int(w.shape[1]), "n_layers": blocks("layers"), "qk_norm": True}
        if dim == 2304:  # Original Lumina 2
            dit_config.update({"n_heads": 24, "n_kv_heads": 8, "axes_dims": [32, 32, 32], "axes_lens": [300, 512, 512], "rope_theta": 10000.0, "ffn_dim_multiplier": 4.0})
        elif dim == 3840:  # Z-Image
            dit_config.update({
                "nunchaku": has("layers.0.attention.to_out.0.qweight"),
                "n_heads": 30,
                "n_kv_heads": 30,
                "axes_dims": [32, 48, 48],
                "axes_lens": [1536, 512, 512],
                "rope_theta": 256.0,
                "ffn_dim_multiplier": 8.0 / 3.0,
                "z_image_modulation": True,
                "time_scale": 1000.0,
            })
            try:
                dit_config["allow_fp16"] = torch.std(state_dict[k(f"layers.{dit_config['n_layers'] - 2}.ffn_norm1.weight")], unbiased=False).item() < 0.42
            except Exception:
                pass
            if has("cap_pad_token"):
                dit_config["pad_tokens_multiple"] = 32
            if has("siglip_embedder.1.weight"):  # Remi: Z-Image-Omni SigLIP2 branch
                dit_config["siglip_feat_dim"] = int(shape("siglip_embedder.1.weight")[1])
        return dit_config

    if has("head.modulation"):  # Wan 2.1
        dim = int(shape("head.modulation")[-1])
        dit_config = {
            "image_model": "wan2.1",
            "dim": dim,
            "out_dim": int(shape("head.head.weight")[0]) // 4,
            "num_heads": dim // 128,
            "ffn_dim": int(shape("blocks.0.ffn.0.weight")[0]),
            "num_layers": blocks("blocks"),
            "patch_size": (1, 2, 2),
            "freq_dim": 256,
            "window_size": (-1, -1),
            "qk_norm": True,
            "cross_attn_norm": True,
            "eps": 1e-6,
            "in_dim": int(shape("patch_embedding.weight")[1]),
            "model_type": "i2v" if has("img_emb.proj.0.bias") else "t2v",
        }
        if (flf_weight := state_dict.get(k("img_emb.emb_pos"))) is not None:
            dit_config["flf_pos_embed_token_number"] = int(flf_weight.shape[1])
        return dit_config

    if has("single_transformer_blocks.0.mlp_fc1.qweight"):  # SVDQ Flux
        return {"nunchaku": True, "image_model": "flux", "guidance_embed": has("time_text_embed.guidance_embedder.linear_1.weight")}

    if has("content_mode_blocks.image.0.attn_out.weight") and has("single_stream_modulations.txt.lin.weight"):  # FLUX.3 (Remi)
        hidden = int(shape("content_mode_blocks.image.0.attn_out.weight")[0])
        return {
            "image_model": "flux3",
            "hidden_size": hidden,
            "num_heads": hidden // 128,
            "in_channels": int(shape("emb_in.image.weight")[1]),
            "context_in_dim": int(shape("txt_in.weight")[1]),
            "fused_qkv": has("single_blocks.0.qkv.weight"),
            "flow_map": has("ref_time_in.in_layer.weight"),
            "depth": blocks("txt_mode_blocks"),
            "depth_single_blocks": blocks("single_blocks"),
        }

    if (has("double_blocks.0.img_attn.norm.key_norm.scale") or has("double_blocks.0.img_attn.norm.key_norm.weight")) and (has("img_in.weight") or has("distilled_guidance_layer.norms.0.scale")):  # Flux.1 / Flux.2 / Chroma
        if has("double_stream_modulation_img.lin.weight"):
            patch_size = 1
            dit_config = {
                "image_model": "flux2",
                "axes_dim": [32, 32, 32, 32],
                "num_heads": 48,
                "mlp_ratio": 3.0,
                "theta": 2000,
                "out_channels": 128,
                "global_modulation": True,
                "mlp_silu_act": True,
                "qkv_bias": False,
                "ops_bias": False,
                "default_ref_method": "index",
                "ref_index_scale": 10.0,
                "txt_ids_dims": [3],
            }
        else:
            patch_size = 2
            dit_config = {"image_model": "flux", "axes_dim": [16, 56, 56], "num_heads": 24, "mlp_ratio": 4.0, "theta": 10000, "out_channels": 16, "qkv_bias": True, "txt_ids_dims": []}

        dit_config.update({"in_channels": 16, "hidden_size": 3072, "context_in_dim": 4096, "patch_size": patch_size})
        if has("img_in.weight"):
            w = state_dict[k("img_in.weight")]
            dit_config["in_channels"] = int(w.shape[1] // (patch_size * patch_size))
            dit_config["hidden_size"] = int(w.shape[0])
        if has("txt_in.weight"):
            w = state_dict[k("txt_in.weight")]
            dit_config["context_in_dim"] = int(w.shape[1])
            dit_config["hidden_size"] = int(w.shape[0])
        dit_config["vec_in_dim"] = int(shape("vector_in.in_layer.weight")[1]) if has("vector_in.in_layer.weight") else None
        dit_config["num_heads"] = int(dit_config["hidden_size"] // sum(dit_config["axes_dim"]))
        dit_config["depth"] = blocks("double_blocks")
        dit_config["depth_single_blocks"] = blocks("single_blocks")

        if has("distilled_guidance_layer.0.norms.0.scale") or has("distilled_guidance_layer.norms.0.scale"):  # Chroma
            dit_config.update({"image_model": "chroma", "in_channels": 64, "out_channels": 64, "in_dim": 64, "out_dim": 3072, "hidden_dim": 5120, "n_layers": 5})
        else:
            dit_config.update({"guidance_embed": has("guidance_in.in_layer.weight"), "yak_mlp": has("double_blocks.0.img_mlp.gate_proj.weight"), "txt_norm": has("txt_norm.scale")})
        return dit_config

    if has("blocks.0.mlp.layer1.weight"):  # Anima
        assert has("llm_adapter.blocks.0.cross_attn.q_proj.weight") or (has("x_embedder.proj.1.weight") and has("blocks.0.adaln_modulation_self_attn.1.weight"))
        x_shape = shape("x_embedder.proj.1.weight")
        in_channels = int(x_shape[1] / 4) - 1
        model_channels = int(x_shape[0])
        assert in_channels == 16 and model_channels == 2048
        return {
            "image_model": "anima",
            "in_channels": in_channels,
            "out_channels": 16,
            "patch_spatial": 2,
            "patch_temporal": 1,
            "model_channels": model_channels,
            "concat_padding_mask": True,
            "crossattn_emb_channels": 1024,
            "adaln_lora_dim": 256,
            "num_blocks": blocks("blocks"),
            "num_heads": 16,
            "rope_h_extrapolation_ratio": 4.0,
            "rope_w_extrapolation_ratio": 4.0,
            "rope_t_extrapolation_ratio": 1.0,
        }

    if has("lq_proj.latent_proj.0.weight"):  # PiD
        lq_shape = shape("lq_proj.latent_proj.0.weight")
        latent_proj_in_channels = int(lq_shape[1])
        gate_prefix = k("lq_proj.gate_modules.")
        num_gates = len({key[len(gate_prefix) :].split(".")[0] for key in state_dict_keys if key.startswith(gate_prefix)})
        dit_config = {"image_model": "pid", "lq_hidden_dim": int(lq_shape[0]), "lq_latent_channels": latent_proj_in_channels, "latent_spatial_down_factor": 16 if latent_proj_in_channels >= 64 else 8}
        if num_gates > 0:
            dit_config["lq_interval"] = (14 + num_gates - 1) // num_gates
        if has("lq_proj.pit_head.weight"):
            if latent_proj_in_channels == 16:  # Flux & QwenImage
                dit_config.update({"lq_latent_channels": 16, "latent_spatial_down_factor": 8, "lq_latent_unpatchify_factor": 1})
            elif latent_proj_in_channels == 32:  # Flux2
                dit_config.update({"lq_latent_channels": 128, "latent_spatial_down_factor": 16, "lq_latent_unpatchify_factor": 2})
            dit_config.update({
                "lq_conv_padding_mode": "replicate",
                "lq_gate_per_token": int(shape("lq_proj.gate_modules.0.content_proj.weight")[0]) == 1,
                "pit_lq_inject": True,
                "rope_ref_h": 2048,
                "rope_ref_w": 2048,
            })
        return dit_config

    if all(has(s) for s in ("txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.attn.norm_q.weight", "img_in.weight", "proj_out.weight")) and (
        has("transformer_blocks.0.img_mlp.gate_up.weight") or has("transformer_blocks.0.img_mlp.proj.weight")
    ):  # Qwen Image 2.1
        head_dim = int(shape("transformer_blocks.0.attn.norm_q.weight")[0])
        inner_dim, in_ch = int(shape("img_in.weight")[0]), int(shape("img_in.weight")[1])
        gate_up = state_dict.get(k("transformer_blocks.0.img_mlp.gate_up.weight"))
        mlp_ratio = int(gate_up.shape[0]) // 2 // inner_dim if gate_up is not None else int(shape("transformer_blocks.0.img_mlp.proj.weight")[0]) // inner_dim
        return {
            "image_model": "qwen_image21",
            "in_channels": in_ch,
            "out_channels": int(shape("proj_out.weight")[0]),
            "num_layers": blocks("transformer_blocks"),
            "attention_head_dim": head_dim,
            "num_attention_heads": inner_dim // head_dim,
            "context_in_dim": int(shape("txt_in.text_norm.weight")[0]),
            "mlp_ratio": mlp_ratio,
            "fused_mlp": gate_up is not None,
        }

    if has("shared_block_modulation.weight") and has("layers.0.proj.ffn_up_gate.weight"):  # MOSS-Image
        dim = int(shape("shared_block_modulation.weight")[0]) // 6
        return {
            "image_model": "moss_image",
            "dim": dim,
            "ffn_dim": int(shape("layers.0.proj.ffn_up_gate.weight")[0]) // 2,
            "num_heads": dim // 128,
            "num_layers": blocks("layers"),
            "fused_qkv": has("layers.0.proj.qkv.weight"),
        }

    if has("txt_norm.weight"):  # Qwen Image
        dit_config = {"nunchaku": has("transformer_blocks.0.attn.to_qkv.qweight"), "image_model": "qwen_image", "in_channels": int(shape("img_in.weight")[1]), "num_layers": blocks("transformer_blocks")}
        if has("__index_timestep_zero__"):  # Remi: Qwen-Image-Edit-2511
            dit_config["default_ref_method"] = "index_timestep_zero"
        return dit_config

    if has("txtfusion.projector.weight"):  # Krea 2
        first_w = state_dict[k("first.weight")]
        return {
            "image_model": "krea2",
            "features": int(first_w.shape[0]),
            "channels": int(first_w.shape[1]) // 4,
            "patch": 2,
            "layers": blocks("blocks"),
            "heads": int(shape("blocks.0.attn.wq.weight")[0]) // 128,
            "kvheads": int(shape("blocks.0.attn.wk.weight")[0]) // 128,
            "txtlayers": int(shape("txtfusion.projector.weight")[1]),
            "txtdim": int(shape("txtfusion.layerwise_blocks.0.prenorm.scale")[0]),
        }

    if has("layers.0.mlp.linear_fc2.weight"):  # Ernie Image
        return {"image_model": "ernie"}

    if not has("input_blocks.0.0.weight"):
        return None

    unet_config = {"use_checkpoint": False, "use_spatial_transformer": True}
    if has("label_emb.0.0.weight"):
        unet_config["num_classes"] = "sequential"
        unet_config["adm_in_channels"] = int(shape("label_emb.0.0.weight")[1])
    else:
        unet_config["adm_in_channels"] = None

    model_channels, in_channels = int(shape("input_blocks.0.0.weight")[0]), int(shape("input_blocks.0.0.weight")[1])
    out_channels = int(shape("out.2.weight")[0]) if has("out.2.weight") else 4

    num_res_blocks, channel_mult, transformer_depth, transformer_depth_output = [], [], [], []
    context_dim, use_linear_in_transformer, video_model = None, False, False
    last_res_blocks = last_channel_mult = 0

    input_block_count = blocks("input_blocks")
    for count in range(input_block_count):
        prefix = k(f"input_blocks.{count}.")
        prefix_output = k(f"output_blocks.{input_block_count - count - 1}.")
        if not any(a.startswith(prefix) for a in state_dict_keys):
            break

        if f"{prefix}0.op.weight" in state_dict:
            num_res_blocks.append(last_res_blocks)
            channel_mult.append(last_channel_mult)
            last_res_blocks = last_channel_mult = 0
            out = calculate_transformer_depth(prefix_output, state_dict_keys, state_dict)
            transformer_depth_output.append(out[0] if out is not None else 0)
        else:
            if f"{prefix}0.in_layers.0.weight" in state_dict:
                last_res_blocks += 1
                last_channel_mult = int(state_dict[f"{prefix}0.out_layers.3.weight"].shape[0]) // model_channels
                out = calculate_transformer_depth(prefix, state_dict_keys, state_dict)
                if out is not None:
                    transformer_depth.append(out[0])
                    if context_dim is None:
                        context_dim, use_linear_in_transformer, video_model = out[1], out[2], out[3]
                else:
                    transformer_depth.append(0)
            if f"{prefix_output}0.in_layers.0.weight" in state_dict:
                out = calculate_transformer_depth(prefix_output, state_dict_keys, state_dict)
                transformer_depth_output.append(out[0] if out is not None else 0)

    num_res_blocks.append(last_res_blocks)
    channel_mult.append(last_channel_mult)
    if has("middle_block.1.proj_in.weight"):
        transformer_depth_middle = count_blocks(state_dict_keys, k("middle_block.1.transformer_blocks.{}") )
    elif has("middle_block.0.in_layers.0.weight"):
        transformer_depth_middle = -1
    else:
        transformer_depth_middle = -2

    unet_config.update({
        "in_channels": in_channels,
        "out_channels": out_channels,
        "model_channels": model_channels,
        "num_res_blocks": num_res_blocks,
        "transformer_depth": transformer_depth,
        "transformer_depth_output": transformer_depth_output,
        "channel_mult": channel_mult,
        "transformer_depth_middle": transformer_depth_middle,
        "use_linear_in_transformer": use_linear_in_transformer,
        "context_dim": context_dim,
    })

    assert not video_model
    return unet_config


def model_config_from_unet_config(unet_config, state_dict=None):
    for model_config in model_list.models:
        if model_config.matches(unet_config, state_dict):
            return model_config(unet_config)

    logging.error("no match {}".format(unet_config))
    return None


def model_config_from_unet(state_dict, unet_key_prefix, use_base_if_no_match=False):
    unet_config = detect_unet_config(state_dict, unet_key_prefix)
    if unet_config is None:
        return None
    model_config = model_config_from_unet_config(unet_config, state_dict)
    return model_list.BASE(unet_config) if model_config is None and use_base_if_no_match else model_config


def unet_prefix_from_state_dict(state_dict: dict) -> str:
    for prefix in ("model.diffusion_model.", "net."):
        if sum(1 for k in state_dict if k.startswith(prefix)) > 5:
            return prefix
    return "model."  # etc.


def convert_config(unet_config):
    new_config = unet_config.copy()
    num_res_blocks = new_config.get("num_res_blocks", None)
    channel_mult = new_config.get("channel_mult", None)

    if isinstance(num_res_blocks, int):
        num_res_blocks = len(channel_mult) * [num_res_blocks]

    if "attention_resolutions" in new_config:
        attention_resolutions = new_config.pop("attention_resolutions")
        transformer_depth = new_config.get("transformer_depth", None)
        transformer_depth_middle = new_config.get("transformer_depth_middle", None)

        if isinstance(transformer_depth, int):
            transformer_depth = len(channel_mult) * [transformer_depth]
        if transformer_depth_middle is None:
            transformer_depth_middle = transformer_depth[-1]
        t_in, t_out, s = [], [], 1
        for i, res in enumerate(num_res_blocks):
            d = transformer_depth[i] if s in attention_resolutions else 0
            t_in += [d] * res
            t_out += [d] * (res + 1)
            s *= 2
        new_config.update({"transformer_depth": t_in, "transformer_depth_output": t_out, "transformer_depth_middle": transformer_depth_middle})

    new_config["num_res_blocks"] = num_res_blocks
    return new_config


def unet_config_from_diffusers_unet(state_dict, dtype=None):
    match = {}
    transformer_depth = []

    for i in range(count_blocks(state_dict, "down_blocks.{}")):
        attn_blocks = count_blocks(state_dict, f"down_blocks.{i}.attentions." + "{}")
        res_blocks = count_blocks(state_dict, f"down_blocks.{i}.resnets." + "{}")
        for ab in range(attn_blocks):
            transformer_count = count_blocks(state_dict, f"down_blocks.{i}.attentions.{ab}.transformer_blocks." + "{}")
            transformer_depth.append(transformer_count)
            if transformer_count > 0:
                match["context_dim"] = int(state_dict[f"down_blocks.{i}.attentions.{ab}.transformer_blocks.0.attn2.to_k.weight"].shape[1])
        if attn_blocks == 0:
            transformer_depth.extend([0] * res_blocks)

    match["transformer_depth"] = transformer_depth
    match["model_channels"] = int(state_dict["conv_in.weight"].shape[0])
    match["in_channels"] = int(state_dict["conv_in.weight"].shape[1])
    match["adm_in_channels"] = None
    for emb_key in ("class_embedding.linear_1.weight", "add_embedding.linear_1.weight"):
        if emb_key in state_dict:
            match["adm_in_channels"] = int(state_dict[emb_key].shape[1])
            break

    common = {"use_checkpoint": False, "out_channels": 4, "use_spatial_transformer": True, "dtype": dtype, "in_channels": 4, "model_channels": 320}
    sdxl = {
        **common,
        "num_classes": "sequential",
        "adm_in_channels": 2816,
        "num_res_blocks": [2, 2, 2],
        "transformer_depth": [0, 0, 2, 2, 10, 10],
        "channel_mult": [1, 2, 4],
        "transformer_depth_middle": 10,
        "use_linear_in_transformer": True,
        "context_dim": 2048,
        "num_head_channels": 64,
        "transformer_depth_output": [0, 0, 0, 2, 2, 2, 10, 10, 10],
    }
    supported_models = [
        {**common, "adm_in_channels": None, "num_res_blocks": [2, 2, 2, 2], "transformer_depth": [1, 1, 1, 1, 1, 1, 0, 0], "channel_mult": [1, 2, 4, 4], "transformer_depth_middle": 1, "use_linear_in_transformer": False, "context_dim": 768, "num_heads": 8, "transformer_depth_output": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]},
        sdxl,
        {**sdxl, "adm_in_channels": 2560, "model_channels": 384, "num_res_blocks": [2, 2, 2, 2], "transformer_depth": [0, 0, 4, 4, 4, 4, 0, 0], "channel_mult": [1, 2, 4, 4], "transformer_depth_middle": 4, "context_dim": 1280, "transformer_depth_output": [0, 0, 0, 4, 4, 4, 4, 4, 4, 0, 0, 0]},
        {**sdxl, "transformer_depth": [0, 0, 0, 0, 1, 1], "transformer_depth_middle": 1, "transformer_depth_output": [0, 0, 0, 0, 0, 0, 1, 1, 1]},
        {**sdxl, "transformer_depth": [0, 0, 0, 0, 0, 0], "transformer_depth_middle": 0, "context_dim": 1, "transformer_depth_output": [0, 0, 0, 0, 0, 0, 0, 0, 0]},
        {**sdxl, "in_channels": 9},
    ]

    for unet_config in supported_models:
        if all(match[k] == unet_config[k] for k in match):
            return convert_config(unet_config)
    return None
