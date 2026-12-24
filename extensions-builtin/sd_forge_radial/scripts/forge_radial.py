# https://github.com/woct0rdho/ComfyUI-RadialAttn/blob/main/nodes.py

import logging
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher

import torch
from lib_radial.attn_mask import RADIAL_ENABLE, UNAVAILABLE_REASON

from backend.logging import setup_logger
from backend.nn import wan
from modules import scripts
from remi import ui

ORIG_ATTENTION = wan.attention
INFOTEXT_KEY = "RadialAttention"
SHORT_KEY = "RadialAttention warning"

# Below this many skipped tokens a query (the video's tokens x the share the mask drops) Radial was no
# faster than dense: Wan 2.1 1.3B on an A100, panel defaults, whole job (two rounds): 0.95x at 2k, 1.03x at 5k,
# 1.06x at 6k, 1.10x at 11k, 1.17x at 16-17k, 1.22x at 20k, 1.31x at 30k. That is under 49 frames at
# 832x480 / 768x512 and under 33 at 1280x720. The reference (mit-han-lab) runs Radial at any length,
# so a short clip still runs it; the job says it buys nothing
MIN_SKIPPED_TOKENS = 10_000

logger = logging.getLogger("RadialAttn")
setup_logger(logger)

if UNAVAILABLE_REASON and torch.cuda.is_available():
    # say once, where the user can see it, why the panel is hidden or slower than it can be
    state = "runs on the built-in Triton kernel" if RADIAL_ENABLE else "is hidden"
    logger.info(f"RadialAttention {state}: its kernel package spas_sage_attn (SpargeAttn) does not load ({UNAVAILABLE_REASON}); launch once with --sparge to install it")


def get_radial_attn_func(video_token_num, num_frame, block_size, decay_factor, allow_compile):
    """``video_token_num``: the tokens of one video (frames x tokens per frame), NOT padded to the
    block size (the kernel masks the keys past the sequence; zero padding were keys it attends to)."""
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
        # apart, else the flattened batch gives it the first video and drops the rest
        out = torch.cat([RadialAttention(q[i], k[i], v[i], mask_map=mask_map, block_size=block_size, decay_factor=decay_factor, model_type="wan") for i in range(b)], dim=0)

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
    def patch_radial_attn(model: "UnetPatcher", dense_block: int, dense_timestep: int, last_dense_timestep: int, block_size: int, decay_factor: float, allow_compile: bool, on_short=None):
        """``on_short(num_frame, frame_size, density)``: called once a size when the video is too short
        for Radial to be faster than dense (``MIN_SKIPPED_TOKENS``)."""
        diffusion_model = model.get_model_object("diffusion_model")
        if diffusion_model.__class__.__name__ != "WanModel":
            logger.warning(f"RadialAttention only applies to Wan (2.1 / 2.2) models, not {diffusion_model.__class__.__name__}: skipped")
            return model

        model = model.clone()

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
        logged = set()  # what this generation has logged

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
                block_size = ra_options["block_size"]

                dense_block = ra_options["dense_block"]
                radial_attn_func = get_radial_attn_func(video_token_num, num_frame, block_size, ra_options["decay_factor"], ra_options["allow_compile"])
                if (num_frame, frame_size) not in logged:
                    logged.add((num_frame, frame_size))
                    density = log_engaged(ra_options, num_frame, frame_size, len(sigmas) - 1, input.device)
                    if too_short(num_frame * frame_size, density):
                        logger.warning(f"RadialAttention: {num_frame} latent frames x {frame_size} tokens is too short to be faster than dense attention (the mask skips {1 - density:.0%} of {num_frame * frame_size} tokens; it pays from about {MIN_SKIPPED_TOKENS} skipped): more frames or a larger size")
                        if on_short is not None:
                            on_short(num_frame, frame_size, density)

                @wraps(ORIG_ATTENTION)
                def try_radial_attn(*args, **kwargs):
                    transformer_options = kwargs.get("transformer_options", {})
                    block_index = transformer_options.get("block_index", -1)

                    if block_index >= dense_block and _sequence_length(args, kwargs) == video_token_num:
                        return radial_attn_func(*args, **kwargs)
                    if block_index >= dense_block and "length" not in logged:
                        logged.add("length")
                        logger.warning(f"RadialAttention: the attention runs on {_sequence_length(args, kwargs)} tokens, not the {video_token_num} of the video: dense attention instead")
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


def _sequence_length(args, kwargs) -> int:
    q = args[0] if args else kwargs["q"]
    return q.shape[2] if kwargs.get("skip_reshape") else q.shape[1]


def too_short(tokens: int, density: float) -> bool:
    return tokens * (1 - density) < MIN_SKIPPED_TOKENS


def log_engaged(ra_options: dict, num_frame: int, frame_size: int, steps: int, device) -> float:
    """Logs the mask and returns the share of the attention it keeps."""
    from lib_radial.attn_mask import mask_density

    tokens = num_frame * frame_size
    density = mask_density(tokens, num_frame, ra_options["block_size"], ra_options["decay_factor"], device)
    first, last = ra_options["dense_timestep"], steps - 1 - ra_options["last_dense_timestep"]
    steps_text = f"steps {first + 1}-{last + 1} of {steps}" if last >= first else f"no step of {steps}"
    logger.info(f"RadialAttention: {num_frame} latent frames x {frame_size} tokens ({tokens}), block {ra_options['block_size']}, decay {ra_options['decay_factor']}: the mask keeps {density:.1%} of the attention, on {steps_text}, from block {ra_options['dense_block']}")
    return density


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

        def on_short(num_frame, frame_size, density):
            frames = (num_frame - 1) * 4 + 1  # Wan's VAE: 4 frames a latent frame, the first alone
            p.comment(ui.Sentence("RadialAttention is no faster than dense on {{frames}} frames at this size (the mask skips {{skipped}} of the attention): it pays from about 49 frames at 832x480, 33 at 1280x720", frames=frames, skipped=f"{1 - density:.0%}"))
            if (extra := getattr(p, "extra_generation_params", None)) is not None:
                extra[SHORT_KEY] = f"too short to speed up ({num_frame} latent frames x {frame_size} tokens, mask keeps {density:.0%})"

        patched = PatchRadialAttn.patch_radial_attn(unet, *args, on_short=on_short)
        if patched is unet:  # not a Wan model
            return

        p.sd_model.forge_objects.unet = patched
        if (extra := getattr(p, "extra_generation_params", None)) is not None:
            dense_block, dense_timestep, last_dense_timestep, block_size, decay_factor = args[:5]
            extra[INFOTEXT_KEY] = f"dense block {dense_block}, dense steps {dense_timestep}+{last_dense_timestep}, block {block_size}, decay {decay_factor}"

    def cleanup(self, p, enable: bool = False, *args, **kwargs):
        # The wrapper swaps the module-global wan.attention and puts it back only on a dense step:
        # with no dense last step, or after an error, the next Wan generation (Radial off, or another
        # size) would run this run's radial attention
        if enable:
            wan.attention = ORIG_ATTENTION
