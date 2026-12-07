import re

import torch

# conversion code from https://github.com/huggingface/diffusers/blob/main/scripts/convert_diffusers_to_original_stable_diffusion.py

# ============== #
# VAE Conversion #
# ============== #

vae_conversion_map = [
    ("nin_shortcut", "conv_shortcut"),
    ("norm_out", "conv_norm_out"),
    ("mid.attn_1.", "mid_block.attentions.0."),
]

for i in range(4):
    for j in range(2):
        vae_conversion_map.append((f"encoder.down.{i}.block.{j}.", f"encoder.down_blocks.{i}.resnets.{j}."))
    if i < 3:
        vae_conversion_map.append((f"down.{i}.downsample.", f"down_blocks.{i}.downsamplers.0."))
        vae_conversion_map.append((f"up.{3 - i}.upsample.", f"up_blocks.{i}.upsamplers.0."))
    for j in range(3):
        vae_conversion_map.append((f"decoder.up.{3 - i}.block.{j}.", f"decoder.up_blocks.{i}.resnets.{j}."))

for i in range(2):
    vae_conversion_map.append((f"mid.block_{i + 1}.", f"mid_block.resnets.{i}."))

vae_conversion_map_attn = [
    ("norm.", "group_norm."),
    ("q.", "query."),
    ("k.", "key."),
    ("v.", "value."),
    ("q.", "to_q."),
    ("k.", "to_k."),
    ("v.", "to_v."),
    ("proj_out.", "to_out.0."),
    ("proj_out.", "proj_attn."),
]


def reshape_weight_for_sd(w, conv3d=False):
    return w.reshape(*w.shape, 1, 1, 1) if conv3d else w.reshape(*w.shape, 1, 1)


def convert_vae_state_dict(vae_state_dict):
    mapping = {k: k for k in vae_state_dict}
    conv3d = False
    for k, v in mapping.items():
        for sd_part, hf_part in vae_conversion_map:
            v = v.replace(hf_part, sd_part)
        if not conv3d and v.endswith(".conv.weight") and vae_state_dict[k].ndim == 5:
            conv3d = True
        if "attentions" in k:
            for sd_part, hf_part in vae_conversion_map_attn:
                v = v.replace(hf_part, sd_part)
        mapping[k] = v
    new_state_dict = {v: vae_state_dict[k] for k, v in mapping.items()}
    for k, v in new_state_dict.items():
        if any(f"mid.attn_1.{w}.weight" in k for w in ("q", "k", "v", "proj_out")):
            new_state_dict[k] = reshape_weight_for_sd(v, conv3d=conv3d)
    return new_state_dict


# =========================#
# Text Encoder Conversion #
# =========================#

textenc_conversion_lst = [
    ("resblocks.", "text_model.encoder.layers."),
    ("ln_1", "layer_norm1"),
    ("ln_2", "layer_norm2"),
    (".c_fc.", ".fc1."),
    (".c_proj.", ".fc2."),
    (".attn", ".self_attn"),
    ("ln_final.", "transformer.text_model.final_layer_norm."),
    ("token_embedding.weight", "transformer.text_model.embeddings.token_embedding.weight"),
    ("positional_embedding", "transformer.text_model.embeddings.position_embedding.weight"),
]
protected = {re.escape(x[1]): x[0] for x in textenc_conversion_lst}
textenc_pattern = re.compile("|".join(protected.keys()))
code2idx = {"q": 0, "k": 1, "v": 2}


# This function exists because at the time of writing torch.cat can't do fp8 with cuda
def cat_tensors(tensors):
    shape = [sum(t.shape[0] for t in tensors), *tensors[0].shape[1:]]
    out = torch.empty(shape, device=tensors[0].device, dtype=tensors[0].dtype)
    x = 0
    for t in tensors:
        out[x : x + t.shape[0]] = t
        x += t.shape[0]
    return out


def convert_text_enc_state_dict_v20(text_enc_dict, prefix=""):
    new_state_dict = {}
    captured = {"weight": {}, "bias": {}}
    text_proj = "transformer.text_projection.weight"
    relabel = lambda key: textenc_pattern.sub(lambda m: protected[re.escape(m.group(0))], key)

    for k, v in text_enc_dict.items():
        if not k.startswith(prefix):
            continue
        matched_qkv = False
        for suffix in ("weight", "bias"):
            if k.endswith((f".self_attn.q_proj.{suffix}", f".self_attn.k_proj.{suffix}", f".self_attn.v_proj.{suffix}")):
                k_pre = k[: -len(f".q_proj.{suffix}")]
                k_code = k[-len(f"q_proj.{suffix}")]
                captured[suffix].setdefault(k_pre, [None, None, None])[code2idx[k_code]] = v
                matched_qkv = True
                break
        if matched_qkv:
            continue
        if k.endswith(text_proj):
            new_state_dict[k.replace(text_proj, "text_projection")] = v.transpose(0, 1).contiguous()
        else:
            new_state_dict[relabel(k)] = v

    for suffix, out_suffix in (("weight", ".in_proj_weight"), ("bias", ".in_proj_bias")):
        for k_pre, tensors in captured[suffix].items():
            if None in tensors:
                raise Exception("CORRUPTED MODEL: one of the q-k-v values for the text encoder was missing")
            new_state_dict[relabel(k_pre) + out_suffix] = cat_tensors(tensors)

    return new_state_dict
