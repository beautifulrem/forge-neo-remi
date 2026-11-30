# https://github.com/Comfy-Org/ComfyUI/blob/v0.38.0/comfy/lora.py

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

from collections import namedtuple

import torch

from modules_forge.packages.comfy import weight_adapter
from modules_forge.packages.comfy.weight_adapter.base import SlicedWeightAdapter

SplitTargets = namedtuple("SplitTargets", ["targets", "slice_dim", "full_dim"])

from .utils import (
    flux_to_diffusers,
    krea2_to_diffusers,
    unet_to_diffusers,
    z_image_to_diffusers,
)

LORA_CLIP_MAP = {
    "mlp.fc1": "mlp_fc1",
    "mlp.fc2": "mlp_fc2",
    "self_attn.k_proj": "self_attn_k_proj",
    "self_attn.q_proj": "self_attn_q_proj",
    "self_attn.v_proj": "self_attn_v_proj",
    "self_attn.out_proj": "self_attn_out_proj",
}


def load_lora(lora, to_load):

    def convert_lora_bfl_control(sd):  # BFL loras for Flux
        sd_out = {}
        for k in sd:
            k_to = "diffusion_model.{}".format(k.replace(".lora_B.bias", ".diff_b").replace("_norm.scale", "_norm.scale.set_weight"))
            if k_to.endswith("_norm.scale.set_weight") and k_to[: -len(".set_weight")] not in to_load:
                # Remi: Forge's FLUX.1 QK norms are nn.RMSNorm ("...key_norm.weight", keyed "...key_norm"):
                # Comfy's ".scale" name matched nothing, so the LoRA's norm scales were dropped
                k_to = k_to[: -len(".scale.set_weight")] + ".set_weight"
            sd_out[k_to] = sd[k]

        sd_out["diffusion_model.img_in.reshape_weight"] = torch.tensor([sd["img_in.lora_B.weight"].shape[0], sd["img_in.lora_A.weight"].shape[1]])
        return sd_out

    if "img_in.lora_A.weight" in lora and "single_blocks.0.norm.key_norm.scale" in lora:
        lora = convert_lora_bfl_control(lora)

    patch_dict = {}
    loaded_keys = set()
    # PEFT DoRA stores its magnitude as "<module>.lora_magnitude_vector" (diffusers' kohya conversion
    # keeps a dot before the last module name: "..._attn1.to_k.lora_magnitude_vector")
    magnitudes = {k[: -len(".lora_magnitude_vector")].replace(".", "_"): k for k in lora.keys() if k.endswith(".lora_magnitude_vector")}
    for x in to_load:
        alpha_name = "{}.alpha".format(x)
        alpha = None
        if alpha_name in lora.keys():
            alpha = lora[alpha_name].item()
            loaded_keys.add(alpha_name)

        dora_scale_name = "{}.dora_scale".format(x)
        dora_scale = None
        if dora_scale_name in lora.keys():
            dora_scale = lora[dora_scale_name]
            loaded_keys.add(dora_scale_name)
        elif (magnitude_name := magnitudes.get(x.replace(".", "_"))) is not None:
            dora_scale = lora[magnitude_name]
            loaded_keys.add(magnitude_name)

        for adapter_cls in weight_adapter.adapters:
            adapter = adapter_cls.load(x, lora, alpha, dora_scale, loaded_keys)
            if adapter is not None:
                target = to_load[x]
                if isinstance(target, SplitTargets):
                    for sub_key, start, length in target.targets:
                        patch_dict[sub_key] = SlicedWeightAdapter(adapter, target.slice_dim, start, length, target.full_dim)
                else:
                    patch_dict[target] = adapter
                loaded_keys.update(adapter.loaded_keys)
                continue

        w_norm_name = "{}.w_norm".format(x)
        b_norm_name = "{}.b_norm".format(x)
        w_norm = lora.get(w_norm_name, None)
        b_norm = lora.get(b_norm_name, None)

        if w_norm is not None:
            loaded_keys.add(w_norm_name)
            patch_dict[to_load[x]] = ("diff", (w_norm,))
            if b_norm is not None:
                loaded_keys.add(b_norm_name)
                patch_dict["{}.bias".format(to_load[x][: -len(".weight")])] = ("diff", (b_norm,))

        diff_name = "{}.diff".format(x)
        diff_weight = lora.get(diff_name, None)
        if diff_weight is not None:
            patch_dict[to_load[x]] = ("diff", (diff_weight,))
            loaded_keys.add(diff_name)

        diff_bias_name = "{}.diff_b".format(x)
        diff_bias = lora.get(diff_bias_name, None)
        if diff_bias is not None:
            patch_dict["{}.bias".format(to_load[x][: -len(".weight")])] = ("diff", (diff_bias,))
            loaded_keys.add(diff_bias_name)

        set_weight_name = "{}.set_weight".format(x)
        set_weight = lora.get(set_weight_name, None)
        if set_weight is not None:
            patch_dict[to_load[x]] = ("set", (set_weight,))
            loaded_keys.add(set_weight_name)

    remaining_dict = {x: y for x, y in lora.items() if x not in loaded_keys}
    return patch_dict, remaining_dict


def model_lora_keys_clip(model, key_map=None):
    if key_map is None:  # a shared default would keep the keys of every model seen before
        key_map = {}
    sdk: list[str] = model.state_dict().keys()

    for k in sdk:
        if k.endswith(".weight"):
            key_map["text_encoders.{}".format(k[: -len(".weight")])] = k  # generic lora format without any weird key names

    text_model_lora_key = "lora_te_text_model_encoder_layers_{}_{}"
    clip_l_present = False
    clip_g_present = False
    for b in range(32):  # TODO: clean up
        for c in LORA_CLIP_MAP:
            k = "clip_h.transformer.text_model.encoder.layers.{}.{}.weight".format(b, c)
            if k in sdk:
                lora_key = text_model_lora_key.format(b, LORA_CLIP_MAP[c])
                key_map[lora_key] = k
                lora_key = "lora_te1_text_model_encoder_layers_{}_{}".format(b, LORA_CLIP_MAP[c])
                key_map[lora_key] = k
                lora_key = "text_encoder.text_model.encoder.layers.{}.{}".format(b, c)  # diffusers lora
                key_map[lora_key] = k

            k = "clip_l.transformer.text_model.encoder.layers.{}.{}.weight".format(b, c)
            if k in sdk:
                lora_key = text_model_lora_key.format(b, LORA_CLIP_MAP[c])
                key_map[lora_key] = k
                lora_key = "lora_te1_text_model_encoder_layers_{}_{}".format(b, LORA_CLIP_MAP[c])  # SDXL base
                key_map[lora_key] = k
                clip_l_present = True
                key_map["lora_te1.text_model.encoder.layers.{}.{}".format(b, c)] = k  # Remi: ai-toolkit (dotted kohya names)
                lora_key = "text_encoder.text_model.encoder.layers.{}.{}".format(b, c)  # diffusers lora
                key_map[lora_key] = k

            k = "clip_g.transformer.text_model.encoder.layers.{}.{}.weight".format(b, c)
            if k in sdk:
                clip_g_present = True
                if clip_l_present:
                    lora_key = "lora_te2_text_model_encoder_layers_{}_{}".format(b, LORA_CLIP_MAP[c])  # SDXL base
                    key_map[lora_key] = k
                    lora_key = "text_encoder_2.text_model.encoder.layers.{}.{}".format(b, c)  # diffusers lora
                    key_map[lora_key] = k
                    key_map["lora_te2.text_model.encoder.layers.{}.{}".format(b, c)] = k  # Remi: ai-toolkit (dotted kohya names)
                else:
                    lora_key = "lora_te_text_model_encoder_layers_{}_{}".format(b, LORA_CLIP_MAP[c])  # TODO: test if this is correct for SDXL-Refiner
                    key_map[lora_key] = k
                    lora_key = "text_encoder.text_model.encoder.layers.{}.{}".format(b, c)  # diffusers lora
                    key_map[lora_key] = k
                    lora_key = "lora_prior_te_text_model_encoder_layers_{}_{}".format(b, LORA_CLIP_MAP[c])  # cascade lora: TODO put lora key prefix in the model config
                    key_map[lora_key] = k

    for k in sdk:
        if k.endswith(".weight") and k.startswith("t5xxl.transformer."):  # OneTrainer SD3 and Flux lora
            l_key = k[len("t5xxl.transformer.") : -len(".weight")]
            t5_index = 1
            if clip_g_present:
                t5_index += 1
            if clip_l_present:
                t5_index += 1
                if t5_index == 2:
                    key_map["lora_te{}_{}".format(t5_index, l_key.replace(".", "_"))] = k  # OneTrainer Flux
                    t5_index += 1

            key_map["lora_te{}_{}".format(t5_index, l_key.replace(".", "_"))] = k

    for k in sdk:  # Anima
        if not k.endswith(".weight"):
            continue
        if k.startswith("qwen3_06b.model"):
            _key = k[len("qwen3_06b.model.layers.") : -len(".weight")]
            key_map["lora_te_layers_{}".format(_key.replace(".", "_"))] = k
        elif k.startswith("qwen3_06b.llm_adapter"):
            _key = k[len("qwen3_06b.") : -len(".weight")]
            key_map["lora_te_{}".format(_key.replace(".", "_"))] = k

    return key_map


def model_lora_keys_unet(model, key_map=None):
    if key_map is None:
        key_map = {}
    sd = model.state_dict()
    sdk = sd.keys()

    for k in sdk:
        if k.startswith("diffusion_model."):
            if k.endswith(".weight"):
                key_lora = k[len("diffusion_model.") : -len(".weight")].replace(".", "_")
                key_map["lora_unet_{}".format(key_lora)] = k
                key_map["{}".format(k[: -len(".weight")])] = k  # generic lora format without any weird key names
            else:
                key_map["{}".format(k)] = k  # generic lora format for not .weight without any weird key names

    diffusers_keys = unet_to_diffusers(model.diffusion_model.config)
    for k in diffusers_keys:
        if k.endswith(".weight"):
            unet_key = "diffusion_model.{}".format(diffusers_keys[k])
            key_lora = k[: -len(".weight")].replace(".", "_")
            key_map["lora_unet_{}".format(key_lora)] = unet_key
            key_map["lycoris_{}".format(key_lora)] = unet_key  # simpletuner lycoris format

            diffusers_lora_prefix = ["", "unet."]
            for p in diffusers_lora_prefix:
                diffusers_lora_key = "{}{}".format(p, k[: -len(".weight")].replace(".to_", ".processor.to_"))
                if diffusers_lora_key.endswith(".to_out.0"):
                    diffusers_lora_key = diffusers_lora_key[:-2]
                key_map[diffusers_lora_key] = unet_key

    _model_name: str = model.config.huggingface_repo.lower()

    if ("flux" in _model_name and "flux.3" not in _model_name) or "chroma" in _model_name:  # Diffusers lora Flux
        diffusers_keys = flux_to_diffusers(model.diffusion_model.config, output_prefix="diffusion_model.")
        for k in diffusers_keys:
            if k.endswith(".weight"):
                to = diffusers_keys[k]
                key_map["transformer.{}".format(k[: -len(".weight")])] = to  # simpletrainer and probably regular diffusers flux lora format
                key_map["lycoris_{}".format(k[: -len(".weight")].replace(".", "_"))] = to  # simpletrainer lycoris
                key_map["lora_transformer_{}".format(k[: -len(".weight")].replace(".", "_"))] = to  # onetrainer
                key_map[k[: -len(".weight")]] = to  # DiffSynth lora format
        for k in sdk:
            hidden_size = model.diffusion_model.config.get("hidden_size", 0)
            if k.endswith(".weight") and ".linear1." in k:
                key_map["{}".format(k.replace(".linear1.weight", ".linear1_qkv"))] = (k, (0, 0, hidden_size * 3))

    if "qwen-image-2.1" in _model_name:  # Remi: Qwen-Image-2.1 (bidirectional fused/unfused MLP + all trainer prefixes)
        from backend.nn.qwen21_diffusers import qwen21_lora_key_map

        key_map.update(qwen21_lora_key_map(sd))
    elif "qwen" in _model_name:
        for k in sdk:
            if k.startswith("diffusion_model.") and k.endswith(".weight"):  # QwenImage lora format
                key_lora = k[len("diffusion_model.") : -len(".weight")]
                # Direct mapping for transformer_blocks format (QwenImage LoRA format)
                key_map["{}".format(key_lora)] = k
                # Support transformer prefix format
                key_map["transformer.{}".format(key_lora)] = k
                key_map["lycoris_{}".format(key_lora.replace(".", "_"))] = k  # SimpleTuner lycoris format

    if "moss" in _model_name:
        def _register_moss_prefixes(bare_name: str, target) -> None:
            flat = bare_name.replace(".", "_")
            key_map[bare_name] = target
            key_map[f"diffusion_model.{bare_name}"] = target
            key_map[f"transformer.{bare_name}"] = target
            key_map[f"base_model.model.{bare_name}"] = target
            key_map[f"lora_unet_{flat}"] = target
            key_map[f"lycoris_{flat}"] = target
            key_map[f"lora_transformer_{flat}"] = target

        for k in sdk:
            if k.startswith("diffusion_model.") and k.endswith(".weight"):
                bare = k[len("diffusion_model.") : -len(".weight")]
                _register_moss_prefixes(bare, k)
            if k.endswith(".proj.qkv.weight"):  # fused q/k/v checkpoint; LoRAs address separate q/k/v
                third = sd[k].shape[0] // 3
                stem = k[len("diffusion_model.") : -len(".qkv.weight")]
                for i, proj in enumerate(("q", "k", "v")):
                    _register_moss_prefixes(f"{stem}.{proj}", (k, (0, i * third, third)))
            elif k.endswith(".proj.q.weight"):  # split q/k/v checkpoint; ai-toolkit LoRAs/LoKrs address fused qkv
                k_key = k[: -len(".q.weight")] + ".k.weight"
                v_key = k[: -len(".q.weight")] + ".v.weight"
                if k_key in sd and v_key in sd:
                    q_dim, k_dim, v_dim = int(sd[k].shape[0]), int(sd[k_key].shape[0]), int(sd[v_key].shape[0])
                    stem = k[len("diffusion_model.") : -len(".q.weight")]
                    _register_moss_prefixes(
                        f"{stem}.qkv",
                        SplitTargets(
                            targets=((k, 0, q_dim), (k_key, q_dim, k_dim), (v_key, q_dim + k_dim, v_dim)),
                            slice_dim=0,
                            full_dim=q_dim + k_dim + v_dim,
                        ),
                    )

    if "lumina" in _model_name or "z-image" in _model_name:
        diffusers_keys = z_image_to_diffusers(model.diffusion_model.config, output_prefix="diffusion_model.")
        for k in diffusers_keys:
            if k.endswith(".weight"):
                to = diffusers_keys[k]
                key_lora = k[: -len(".weight")]
                key_map["diffusion_model.{}".format(key_lora)] = to
                key_map["transformer.{}".format(key_lora)] = to
                key_map["lycoris_{}".format(key_lora.replace(".", "_"))] = to
                key_map[key_lora] = to

    if "anima" in _model_name:
        # Anima LoRAs come from several trainers: ComfyUI / diffusion-pipe
        # ("diffusion_model."), kohya ("lora_unet_", above), PEFT / SimpleTuner
        # ("transformer."), LyCORIS ("lycoris_"), OneTrainer
        # ("lora_transformer_"), native Cosmos code ("net.") and bare keys.
        for k in sdk:
            if k.startswith("diffusion_model.") and k.endswith(".weight"):
                key_lora = k[len("diffusion_model.") : -len(".weight")]
                key_map["transformer.{}".format(key_lora)] = k
                key_map["net.{}".format(key_lora)] = k
                key_map["lycoris_{}".format(key_lora.replace(".", "_"))] = k
                key_map["lora_transformer_{}".format(key_lora.replace(".", "_"))] = k
                key_map[key_lora] = k

    if "ernie" in _model_name:
        for k in sdk:
            if k.startswith("diffusion_model.") and k.endswith(".weight"):
                key_lora = k[len("diffusion_model.") : -len(".weight")]
                key_map["transformer.{}".format(key_lora)] = k

    if "krea-2" in _model_name:
        def _register_krea2_prefixes(bare_name: str, target) -> None:
            flat = bare_name.replace(".", "_")
            key_map[bare_name] = target
            key_map[f"diffusion_model.{bare_name}"] = target
            key_map[f"transformer.{bare_name}"] = target
            key_map[f"base_model.model.{bare_name}"] = target
            key_map[f"base_model.model.diffusion_model.{bare_name}"] = target
            key_map[f"base_model.model.transformer.{bare_name}"] = target
            key_map[f"lora_unet_{flat}"] = target
            key_map[f"lycoris_{flat}"] = target
            key_map[f"lora_transformer_{flat}"] = target

        for k in sdk:
            if k.startswith("diffusion_model."):
                if k.endswith(".weight"):
                    bare = k[len("diffusion_model.") : -len(".weight")]
                    _register_krea2_prefixes(bare, k)
                else:
                    bare = k[len("diffusion_model.") :]
                    key_map[bare] = k
                    key_map[f"transformer.{bare}"] = k
                    key_map[f"base_model.model.{bare}"] = k
                    key_map[f"base_model.model.diffusion_model.{bare}"] = k

        diffusers_keys = krea2_to_diffusers(model.diffusion_model.config, output_prefix="diffusion_model.")
        for k in diffusers_keys:
            if k.endswith(".weight"):
                to = diffusers_keys[k]
                key_lora = k[: -len(".weight")]
                _register_krea2_prefixes(key_lora, to)

    if getattr(model.diffusion_model, "is_fibo1", False):  # Remi: Bria FIBO v1 family (diffusers names: PEFT / diffusers / kohya / OneTrainer prefixes)
        from backend.nn.fibo import fibo_lora_key_map

        key_map.update(fibo_lora_key_map(sd))

    if "flux.3" in _model_name:  # Remi: FLUX.3 Image Klein (native, Diffusers / PEFT, fused-qkv slices)
        from backend.nn.flux3_diffusers import flux3_lora_key_map

        key_map.update(flux3_lora_key_map(sd))

    if "stable-diffusion-3" in _model_name:  # Remi: SD3 / 3.5 (Diffusers / PEFT, OneTrainer, LyCORIS; fused-qkv slices)
        from backend.nn.sd3 import sd3_lora_key_map

        key_map.update(sd3_lora_key_map(sd, int(model.diffusion_model.config.get("depth", 0))))

    return key_map
