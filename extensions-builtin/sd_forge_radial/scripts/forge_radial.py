# https://github.com/woct0rdho/ComfyUI-RadialAttn/blob/main/nodes.py

from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher

import torch
import torch.nn.functional as F
from lib_radial.attn_mask import RADIAL_ENABLE

from backend.nn import wan
from modules import scripts
from remi import ui

ORIG_ATTENTION = wan.attention


def get_radial_attn_func(video_token_num, num_frame, block_size, decay_factor, allow_compile):
    from lib_radial.attn_mask import MaskMap, RadialAttention

    mask_map = MaskMap(video_token_num, num_frame)

    def radial_attn_func(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        assert q.shape == k.shape
        assert mask is None

        if skip_reshape:
            b, _, orig_seq_len, head_dim = q.shape
            q, k, v = map(lambda t: t.permute(0, 2, 1, 3).reshape(b, orig_seq_len, heads, head_dim), (q, k, v))
        else:
            b, orig_seq_len, head_dim = q.shape
            head_dim //= heads
            q, k, v = map(lambda t: t.view(b, orig_seq_len, heads, head_dim), (q, k, v))

        # The backend reads ONE video of video_token_num tokens: each row (cond, uncond, batch) runs
        # apart, padded to it, else the flattened batch gives it the first video and drops the rest
        outs = []
        for i in range(b):
            qi, ki, vi = (t[i] for t in (q, k, v))
            if orig_seq_len != video_token_num:
                qi, ki, vi = (F.pad(t, (0, 0, 0, 0, 0, video_token_num - orig_seq_len)) for t in (qi, ki, vi))
            outs.append(RadialAttention(qi, ki, vi, mask_map=mask_map, block_size=block_size, decay_factor=decay_factor, model_type="wan")[:orig_seq_len])
        out = torch.cat(outs, dim=0)

        if skip_output_reshape:
            out = out.reshape(b, orig_seq_len, heads, head_dim).permute(0, 2, 1, 3)
        else:
            out = out.reshape(b, -1, heads * head_dim)

        return out

    if not allow_compile:
        radial_attn_func = torch.compiler.disable()(radial_attn_func)

    return radial_attn_func


class PatchRadialAttn:

    @staticmethod
    def patch_radial_attn(model: "UnetPatcher", dense_block: int, dense_timestep: int, last_dense_timestep: int, block_size: int, decay_factor: float, allow_compile: bool):
        model = model.clone()

        diffusion_model = model.get_model_object("diffusion_model")
        assert diffusion_model.__class__.__name__ == "WanModel"

        model.model_options["transformer_options"]["radial_attn"] = {
            "patch_size": diffusion_model.patch_size,
            "dense_block": dense_block,
            "dense_timestep": dense_timestep,
            "last_dense_timestep": last_dense_timestep,
            "block_size": block_size,
            "decay_factor": decay_factor,
            "allow_compile": allow_compile,
        }

        previous_wrapper = model.model_options.get("model_function_wrapper")

        def unet_wrapper_function(model_function, kwargs):
            input = kwargs["input"]
            timestep = kwargs["timestep"]
            c = kwargs["c"]
            sigmas = c["transformer_options"]["sampling_sigmas"]

            # timestep holds one value per row (cond + uncond, batch size): the step is the first's
            if len(matched_step_index := (sigmas == timestep[0]).nonzero()) > 0:
                current_step_index = int(matched_step_index[0])
            else:
                for i in range(len(sigmas) - 1):
                    if (sigmas[i] - timestep[0]) * (sigmas[i + 1] - timestep[0]) <= 0:
                        current_step_index = i
                        break
                else:
                    current_step_index = 0

            ra_options = c["transformer_options"]["radial_attn"]

            if not (ra_options["dense_timestep"] <= current_step_index < len(sigmas) - 1 - ra_options["last_dense_timestep"]):
                wan.attention = ORIG_ATTENTION
            else:
                patch_size = ra_options["patch_size"]
                num_frame = (input.shape[2] - 1) // patch_size[0] + 1
                # Wan pads the latent up to the patch size (pad_to_patch_size), so the patches round up
                frame_size = -(-input.shape[3] // patch_size[1]) * -(-input.shape[4] // patch_size[2])
                video_token_num = frame_size * num_frame

                padded_video_token_num = video_token_num
                block_size = ra_options["block_size"]
                if video_token_num % block_size != 0:
                    padded_video_token_num = (video_token_num // block_size + 1) * block_size

                dense_block = ra_options["dense_block"]
                radial_attn_func = get_radial_attn_func(padded_video_token_num, num_frame, block_size, ra_options["decay_factor"], ra_options["allow_compile"])

                @wraps(ORIG_ATTENTION)
                def try_radial_attn(*args, **kwargs):
                    transformer_options = kwargs.get("transformer_options", {})
                    block_index = transformer_options.get("block_index", -1)

                    if block_index >= dense_block:
                        return radial_attn_func(*args, **kwargs)
                    else:
                        return ORIG_ATTENTION(*args, **kwargs)

                wan.attention = try_radial_attn

            try:
                if previous_wrapper is not None:
                    return previous_wrapper(model_function, kwargs)
                return model_function(input, timestep, **c)
            finally:
                wan.attention = ORIG_ATTENTION

        model.set_model_unet_function_wrapper(unet_wrapper_function)

        return model


class RadialAttentionForForge(scripts.ScriptBuiltinUI):
    sorting_priority = 18137

    def title(self):
        return "RadialAttention Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if RADIAL_ENABLE else None

    # The processing order, which differs from the panel's
    param_order = ("enable", "dense_block", "dense_timestep", "last_dense_timestep", "block_size", "decay_factor", "allow_compile")

    def params(self, is_img2img):
        return ui.Section(
            self.title(),
            enable=ui.Toggle("enable", False, label=self.title()),
            children=[
                ui.Row(
                    ui.Slider("dense_block", 0, 40, 1, 1, label="Dense Block", info="Number of first few Blocks to bypass RadialAttention"),
                    ui.Slider("decay_factor", 0.0, 1.0, 0.2, 0.1, label="Decay Factor", info="Lower is Faster ; Higher is more Accurate"),
                ),
                ui.Row(
                    ui.Slider("dense_timestep", 0, 100, 1, 1, label="Dense Timestep", info="Number of first few Steps to bypass RadialAttention"),
                    ui.Slider("last_dense_timestep", 0, 100, 1, 1, label="Last Dense Timestep", info="Number of last few Steps to bypass RadialAttention"),
                ),
                ui.Row(
                    ui.Choice("block_size", [64, 128], 128, style="radio", label="Block Size"),
                    ui.Toggle("allow_compile", False, label="Allow Torch.Compile"),
                ),
            ],
        )

    def process_before_every_sampling(self, p, enable: bool, *args, **kwargs):
        if not enable:
            return

        unet = p.sd_model.forge_objects.unet

        unet = PatchRadialAttn.patch_radial_attn(unet, *args)

        p.sd_model.forge_objects.unet = unet

    def cleanup(self, p, enable: bool = False, *args, **kwargs):
        # The wrapper swaps the module-global wan.attention and puts it back only on a dense step:
        # with no dense last step, or after an error, the next Wan generation (Radial off, or another
        # size) would run this run's radial attention
        if enable:
            wan.attention = ORIG_ATTENTION
