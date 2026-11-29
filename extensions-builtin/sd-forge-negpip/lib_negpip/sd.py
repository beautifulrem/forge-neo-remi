import weakref
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

    from backend.nn.unet import CrossAttention
    from backend.nn.unet import IntegratedUNet2DConditionModel as UNet

import torch

from lib_negpip import IS_NEO
from modules import shared
from modules.forward_override import install_forward_override, restore_forward_override

if IS_NEO:
    from backend.attention import attention_function as optimized_attention
else:
    from ldm_patched.ldm.modules.attention import optimized_attention


# Weak refs to the modules hooked by the active patch, so unpatching restores
# the same objects even if shared.sd_model changed or failed to load
# meanwhile, without keeping an unloaded checkpoint alive.
_PATCHED_MODULES: list = []


def patch_sd_negpip(instance: "NegPiP", cls: "NegPiP", *, unpatch=False):
    global _PATCHED_MODULES

    if unpatch != cls._patched[0]:
        return

    if unpatch:
        cls._patched[0] = False
        modules, _PATCHED_MODULES = _PATCHED_MODULES, []
        for ref in modules:
            module = ref()
            if module is not None:
                _hook_forward(instance, module, True)
        return

    unet: "UNet" = shared.sd_model.forge_objects.unet.model.diffusion_model
    cls._patched[0] = True
    for name, module in unet.named_modules():
        if "attn2" in name and module.__class__.__name__ == "CrossAttention":
            _hook_forward(instance, module, False)
            _PATCHED_MODULES.append(weakref.ref(module))


# ================================================================================ #


COND, UNCOND = 0, 1  # transformer_options["cond_or_uncond"] labels (calc_cond_uncond_batch)


def _row_labels(options, rows: int) -> list[int] | None:
    """Whether each of the ``rows`` of an attention call is the prompt's
    (COND) or the negative prompt's (UNCOND), from the labels Forge's
    ``calc_cond_uncond_batch`` gives each model call: one per chunk of
    ``sigmas.shape[0]`` rows, in call order. A call batches [uncond, cond]
    when they concatenate and fit, else runs them one by one (always on MPS
    and CPU; also on CUDA when their chunk counts differ); MultiDiffusion
    repeats the chunks once per tile. None when the call carries no labels."""

    labels = options.get("cond_or_uncond") if isinstance(options, dict) else None
    if not labels:
        return None
    sigmas = options.get("sigmas")
    per = int(sigmas.shape[0]) if isinstance(sigmas, torch.Tensor) and sigmas.ndim > 0 else 0
    if per <= 0 or rows % (per * len(labels)):
        if rows % len(labels):
            return None
        per = rows // len(labels)
    return [labels[(row // per) % len(labels)] for row in range(rows)]


def _hook_forward(cls: "NegPiP", module: "CrossAttention", remove: bool):
    if remove:
        # Remove the instance override instead of pinning the old bound method.
        restore = module.__dict__.pop("_negpip_restore", None)
        if restore is not None:
            forward, token, detached = restore
            if not restore_forward_override(module, forward, token):
                # Another override sits on top; make ours a pass-through.
                detached[0] = True
        return

    orig_forward = module.forward
    # Closure flag, not a function attribute: @wraps copies __dict__ into
    # wrappers built later on top of this one.
    detached = [False]

    @torch.inference_mode()
    @wraps(orig_forward)
    def forward(x, context=None, value=None, mask=None, *args, **kwargs):
        if detached[0]:
            return orig_forward(x, context, value, mask, *args, **kwargs)

        # The rows' labels, not their count, a call counter or the sampler
        # name: Forge always batches [uncond, cond], and runs them as separate
        # calls (uncond or cond first) on MPS / CPU, in low memory and when
        # their chunk counts differ. Without labels (a caller outside the
        # sampling function) the attention is left as it is.
        labels = _row_labels(kwargs.get("transformer_options"), x.shape[0])
        if labels is None:
            return _main_forward(cls, module, x, context, value, mask, 0)

        # Every negative target of the current step, joined into one block
        targets = {COND: (cls.conds, cls.c_tokens), UNCOND: (cls.unconds, cls.uc_tokens)}
        runs = []  # (first row, end row, label) of each run of rows with one label
        for row, label in enumerate(labels):
            if runs and runs[-1][2] == label:
                runs[-1][1] = row + 1
            else:
                runs.append([row, row + 1, label])
        if all(targets.get(label, (None, 0))[0] is None for _start, _end, label in runs):
            return _main_forward(cls, module, x, context, value, mask, 0)

        outs = []
        for start, end, label in runs:
            ctx, val = context[start:end], None if value is None else value[start:end]
            extra, tokens = targets.get(label, (None, 0))
            if extra is None:
                tokens = 0
            else:
                # The batch rows share their targets (_getScheduledNegPip): one
                # row of them fits any row count (a subset, tiles)
                extra = extra[:1].expand(end - start, -1, -1).to(device=ctx.device, dtype=ctx.dtype)
                ctx = torch.cat([ctx, extra], 1)
                if val is not None:
                    val = torch.cat([val, extra.to(val)], 1)
            outs.append(_main_forward(cls, module, x[start:end], ctx, val, mask, tokens))
        return outs[0] if len(outs) == 1 else torch.cat(outs)

    module._negpip_restore = (forward, install_forward_override(module, forward), detached)


@torch.inference_mode()
def _main_forward(cls: "NegPiP", attn: "CrossAttention", x, ctx, value, mask, tokens):
    q = attn.to_q(x)
    ctx = ctx.to(x.dtype)
    k = attn.to_k(ctx)

    if value is not None:
        v = attn.to_v(value)
        del value
    else:
        v = attn.to_v(ctx)

    if cls.active:
        if tokens:
            v[:, -tokens:, :] = -v[:, -tokens:, :]

    out = optimized_attention(q, k, v, attn.heads, mask)
    return attn.to_out(out)
