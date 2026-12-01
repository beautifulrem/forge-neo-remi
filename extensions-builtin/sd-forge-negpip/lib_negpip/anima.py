# https://github.com/david419kr/sd-webui-negpip/blob/main/scripts/negpip.py

import logging
import weakref
from functools import wraps
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

    from backend.diffusion_engine.anima import Anima as AnimaEngine
    from backend.nn.anima import Anima
    from backend.text_processing.anima_engine import AnimaTextProcessingEngine
    from modules.prompt_parser import SdConditioning

import torch
import torch.nn.functional as F

from backend.logging import setup_logger
from backend.nn.anima import SelfCrossAttention
from backend.sampling import condition, sampling_function
from modules import shared
from modules.anima_support import NEGPIP_CONTEXT_MASK_KEY, NEGPIP_MASK_KEY, negpip_mask_for
from modules.forward_override import install_forward_override, restore_forward_override

logger = logging.getLogger(__name__)
setup_logger(logger)


# Weak refs to the (engine, dit) patched by the active hook, so unpatching
# restores the same objects even if shared.sd_model changed or failed to load
# meanwhile, without keeping an unloaded checkpoint alive.
_PATCHED_TARGETS = None
# Whether any prompt encoded since patching had a negative weight. Set at
# conditioning time so the DiT hook can skip no-op masks without a per-call
# device sync (which would also break whole-model torch.compile graphs).
_NEGATIVES_SEEN = [False]


def patch_anima_negpip(cls: "NegPiP", *, unpatch=False):
    global _PATCHED_TARGETS

    if unpatch != cls._patched[1]:
        return

    if unpatch:
        cls._patched[1] = False
        targets, _PATCHED_TARGETS = _PATCHED_TARGETS, None
        # Class/module-level hooks first: they must be restored even if the
        # instance targets are gone.
        _hook_forwards(True)
        _hook_compile_conditions(True)
        if targets is not None:
            model, dit = (ref() for ref in targets)
            if model is not None:
                _hook_get_learned_conditioning(model, True)
            if dit is not None:
                _hook_dit_forward(dit, True)
        return

    model: "AnimaEngine" = shared.sd_model
    dit: "Anima" = model.forge_objects.unet.model.diffusion_model
    cls._patched[1] = True
    _PATCHED_TARGETS = (weakref.ref(model), weakref.ref(dit))
    _NEGATIVES_SEEN[0] = False
    _hook_get_learned_conditioning(model, False)
    _hook_dit_forward(dit, False, _text_encoder_adapter(model))
    _hook_forwards(False)
    _hook_compile_conditions(False)


def _text_encoder_adapter(model):
    """The LLM adapter of ``model``'s text encoder (Anima 2B / 2.9B run it there), or None."""

    engine = getattr(model, "text_processing_engine_anima", None)
    return getattr(getattr(engine, "text_encoder", None), "llm_adapter", None)


def patched_engine() -> Optional["AnimaEngine"]:
    """The engine the active hook is on; None if unhooked or since unloaded."""
    return None if _PATCHED_TARGETS is None else _PATCHED_TARGETS[0]()


# ================================================================================ #


def _hook_get_learned_conditioning(model: "AnimaEngine", remove: bool):
    if remove:
        restore = model.__dict__.pop("_negpip_restore_conditioning", None)
        if restore is not None:
            wrapper, token, detached = restore
            if not restore_forward_override(model, wrapper, token, name="get_learned_conditioning"):
                # Another override sits on top; make ours a pass-through.
                detached[0] = True
        return

    orig_get_learned_conditioning = model.get_learned_conditioning
    # Closure flag, not a function attribute: @wraps copies __dict__.
    conditioning_detached = [False]

    engine: "AnimaTextProcessingEngine" = model.text_processing_engine_anima

    @torch.inference_mode()
    @wraps(orig_get_learned_conditioning)
    def negpip_learned_conditioning(prompt: "SdConditioning"):
        if conditioning_detached[0]:
            return orig_get_learned_conditioning(prompt)
        conds = orig_get_learned_conditioning(prompt)
        assert isinstance(conds, list)
        assert len(prompt) == len(conds)

        crossattn = []
        negpip_mask = []
        extras = []
        _count = 0

        for line, cond in zip(prompt, conds):
            # Anima-3.8B: the semantic connector's inputs ride along with the context
            # (its context is rebuilt at every step and then takes the same mask)
            extras.append({key: value for key, value in cond.items() if key != "crossattn"} if isinstance(cond, dict) else {})
            if isinstance(cond, dict):
                cond = cond["crossattn"]
            assert isinstance(cond, torch.Tensor)

            cond_data = cond.reshape(-1, cond.shape[-1])
            assert cond_data.ndim == 2

            mask = _build_negpip_mask(
                engine,
                line,
                cond_data.shape[0],
                cond_data.device,
                cond_data.dtype,
            )

            _count += int((mask < 0).sum())

            # The context keeps a negative token's encoding unweighted (K reads it); the mask
            # holds its weight, which V and K take in the attention hook (_hook_forwards)
            crossattn.append(cond_data / mask.unsqueeze(-1).to(cond_data))
            negpip_mask.append(mask.unsqueeze(-1).to(cond_data))

        if _count > 0:
            _NEGATIVES_SEEN[0] = True
            key = "Negative" if prompt.is_negative_prompt else "Positive"
            logger.info("NegPiP Enable (%s: %d)", key, _count)

        if any(extras):
            return [{"crossattn": cond, "c_negpip_mask": mask, **extra} for cond, mask, extra in zip(crossattn, negpip_mask, extras)]

        # Prompts are padded to max(512, tokens), so lengths can differ; then
        # keep per-prompt lists like the unhooked engine (prompt_parser indexes
        # either form per prompt; rows of different lengths stay a list of
        # per-prompt dicts that compile_conditions groups by shape).
        if len({cond.shape[0] for cond in crossattn}) > 1:
            return {"crossattn": crossattn, "c_negpip_mask": negpip_mask}
        return {
            "crossattn": torch.stack(crossattn, dim=0),
            "c_negpip_mask": torch.stack(negpip_mask, dim=0),
        }

    model._negpip_restore_conditioning = (
        negpip_learned_conditioning,
        install_forward_override(model, negpip_learned_conditioning, name="get_learned_conditioning"),
        conditioning_detached,
    )


def _build_negpip_mask(
    text_processing_engine: "AnimaTextProcessingEngine",
    line: str,
    token_length: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
):
    chunks = text_processing_engine.tokenize_line(line)

    multipliers = []
    for chunk in chunks:
        multipliers.extend(getattr(chunk, "t5_multipliers", []))

    if len(multipliers) == 0:
        return torch.ones(token_length, device=device, dtype=dtype)

    weights = torch.tensor(multipliers, device=device, dtype=dtype)
    # A token weighted below zero: its weight; any other token: 1
    mask = torch.where(weights < 0, weights, torch.ones_like(weights))

    if mask.shape[0] < token_length:
        mask = F.pad(mask, (0, token_length - mask.shape[0]), value=1.0)
    elif mask.shape[0] > token_length:
        mask = mask[:token_length]

    return mask


def _hook_dit_forward(dit: "Anima", remove: bool, adapter=None):
    if remove:
        # Remove the instance override instead of pinning the old bound method;
        # the wrapper keeps its own reference to the original forward.
        restore = dit.__dict__.pop("_negpip_restore", None)
        if restore is not None:
            wrapper, token, detached = restore
            if not restore_forward_override(dit, wrapper, token):
                # Another override sits on top; make ours a pass-through.
                detached[0] = True
        return

    orig_forward = dit.forward
    # Closure flag, not a function attribute: @wraps copies __dict__.
    forward_detached = [False]
    k_gain = negpip_k_gain(dit, adapter)

    @torch.inference_mode()
    @wraps(orig_forward)
    def negpip_forward(
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if forward_detached[0]:
            return orig_forward(x, timesteps, context, padding_mask, **kwargs)
        # Copy: the caller's transformer_options dict is shared across calls.
        transformer_options = dict(kwargs.get("transformer_options", {}))

        # All masks are ones when no encoded prompt had a negative weight (e.g.
        # NegPiP enabled only by a side prompt); skip the no-op multiply.
        negpip_mask = kwargs.get("c_negpip_mask", None) if _NEGATIVES_SEEN[0] else None

        transformer_options[NEGPIP_MASK_KEY] = negpip_mask
        transformer_options[NEGPIP_K_GAIN_KEY] = k_gain
        transformer_options[NEGPIP_TRANSFER_KEY] = kwargs.pop(TRANSFER_COND, None) if negpip_mask is not None else None
        transformer_options[NEGPIP_TRANSFER_WEIGHT_KEY] = kwargs.pop(TRANSFER_WEIGHT_COND, None) if negpip_mask is not None else None
        kwargs.pop(TRANSFER_COND, None)
        kwargs.pop(TRANSFER_WEIGHT_COND, None)
        kwargs["transformer_options"] = transformer_options

        return orig_forward(x, timesteps, context, padding_mask, **kwargs)

    dit._negpip_restore = (negpip_forward, install_forward_override(dit, negpip_forward), forward_detached)


# A negative token's K factor: |weight|, at most this. The SD NegPiP's K (Original emphasis)
# grows with |weight|; Anima's k_norm takes the size out of K and the hook puts it back, but
# past 2 it broke the 2B's image ((red:-2.5): a collage), where SDXL's stays whole at -2.5.
K_FACTOR_CAP = 2.0
# With the LLM adapter Anima-2.9B retrained (which Anima-3.8B also carries) a negative token's K
# factor is 4/3 larger: a calibration measured on 3.8B. The K that removes the red of "a girl in
# a red dress" at (red:-1.5) (red below 0.1 of the image without it, per seed) is 1.25-1.5 on
# 2B, 1.5-1.75 on 2.9B and 3.8B. The adapter is the cause, not the depth: the heads, head size
# and key norms are 2B's in every copied block, the context is padded to 512 on all, on 2.9B
# zeroing every inserted block (self-attention, cross-attention, MLP, or all) kept its
# threshold, and swapping the adapters moved the threshold with them (8 seeds, red removed at K
# 1.25 and at K 1.5: 2B 3 and 8, 2B with 2.9B's adapter 1 and 5, 2.9B with 2B's adapter 2 and 8,
# 2.9B 0 and 5); 2.9B with 2B's adapter and its inserted blocks zeroed is 2B, image for image.
# With 2.9B's adapter the dress is redder without NegPiP (red 1.1-1.3 times 2B's, 3.8B 1.5), so
# the negative token has more to undo. At 4/3 2.9B's -1.5 gets K 2 (red removed on 4 of 4
# seeds, image whole) where about 1.15 would do.
ADAPTER_K_GAIN = 4.0 / 3.0
# The adapters, told apart by the sums of eight 128-value runs of the adapter's output bias
# (``out_proj.bias``): stored at full precision in every public format (bf16 safetensors, int8,
# MXFP8, GGUF F32, diffusers), and the two differ by 0.0085 of their size. "2B": base-v1.0,
# aesthetic v1.0 / v1.0b / v1.1, turbo v1.0 / v1.1 (the GGUFs too). "2.9B": Anima-2.9B
# preview-v1 (safetensors, int8 convrot, diffusers, GGUF) and Anima-3.8B v1 / v1.1 (and its
# MXFP8), built from 2.9B. The previews' adapters (0.0015-0.012 from 2B's) and any other match
# neither and fall back to the depth: more blocks than 2B's 28, the gain.
ADAPTER_SIGNATURES = {
    "2B": (-0.263279, 0.113285, -0.004784, -0.864815, -0.052200, -0.123852, 0.631580, 0.304996),
    "2.9B": (-0.265640, 0.116787, -0.006336, -0.872086, -0.053921, -0.124106, 0.631836, 0.309692),
}
ADAPTER_MATCH = 0.001  # relative distance of a signature that still names that adapter
ADAPTER_GAINS = {"2B": 1.0, "2.9B": ADAPTER_K_GAIN}
REFERENCE_BLOCKS = 28


def adapter_kind(adapter) -> Optional[str]:
    """Which known LLM adapter ``adapter`` is ("2B", "2.9B"), or None when its output bias cannot
    be read or matches neither."""

    try:
        bias = adapter.out_proj.bias.detach().float().cpu().reshape(8, -1)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    sums = bias.sum(dim=1)
    for kind, signature in ADAPTER_SIGNATURES.items():
        known = torch.tensor(signature)
        if float((sums - known).norm() / known.norm()) < ADAPTER_MATCH:
            return kind
    return None


def negpip_k_gain(dit, adapter=None) -> float:
    """A negative token's K gain: by the LLM adapter in use (the DiT's own on Anima-3.8B,
    else ``adapter``, the text encoder's), or by the depth when it is not a known one."""

    own = getattr(dit, "llm_adapter", None)
    kind = adapter_kind(own if own is not None else adapter)
    if kind is not None:
        return ADAPTER_GAINS[kind]
    blocks = getattr(dit, "blocks", None)
    try:
        count = len(blocks)
    except TypeError:
        return 1.0
    return ADAPTER_K_GAIN if count > REFERENCE_BLOCKS else 1.0


def negative_k_factor(mask: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """The K factor of each token of a NegPiP ``mask`` (a negative weight where the token has
    one, 1 elsewhere): ``min(|weight| * gain, K_FACTOR_CAP)`` for a negative token, 1 for the others."""

    size = (mask.abs() * float(gain)).clamp(max=K_FACTOR_CAP)
    return torch.where(mask < 0, size, torch.ones_like(size))


# (installed forward, original forward, detached flag) while the class hook is active.
_CLASS_HOOK = None


def _hook_forwards(remove: bool):
    global _CLASS_HOOK

    if remove:
        if _CLASS_HOOK is None:
            return
        installed, original, detached = _CLASS_HOOK
        _CLASS_HOOK = None
        if SelfCrossAttention.__dict__.get("forward") is installed:
            SelfCrossAttention.forward = original
        else:
            # Another patch wraps ours; keep the chain intact but pass through.
            detached[0] = True
        return

    original = SelfCrossAttention.forward
    # Closure flag, not a function attribute: @wraps copies __dict__.
    detached = [False]

    @torch.inference_mode()
    @wraps(original)
    def negpip_forward(
        self: SelfCrossAttention,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
    ):
        if detached[0] or self.is_SelfAttn:
            return original(self, x, context, rope_emb, transformer_options)
        # The mask describes one context's tokens (base prompt, or a region /
        # artist context that sets its own); it only applies to that context.
        negpip_mask = negpip_mask_for(context, transformer_options)
        if negpip_mask is None:
            return original(self, x, context, rope_emb, transformer_options)
        # V takes the negative tokens' weights (negated); K their size (negative_k_factor), as
        # the SD NegPiP's K takes it: Anima's k_norm takes it out, so it is put back after the norm.
        q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb, value_context=context * negpip_mask)
        mask = negpip_mask.flatten(1, 2) if negpip_mask.ndim == 4 else negpip_mask  # [B, tokens, 1]
        options = transformer_options or {}
        k = k * negative_k_factor(mask, options.get(NEGPIP_K_GAIN_KEY, 1.0)).unsqueeze(-1).to(k)
        if NEGPIP_CONTEXT_MASK_KEY not in options:  # the base prompt's context, not a swapped-in one
            k, v = _with_transferred(self, k, v, options)
        return self.compute_attention(q, k, v, transformer_options=transformer_options)

    SelfCrossAttention.forward = negpip_forward
    _CLASS_HOOK = (negpip_forward, original, detached)


# ================================================================================ #
# Negative weights in the negative prompt


# Model conds the conditioning modifier adds (passed to the DiT's forward, taken off by its hook)
TRANSFER_COND = "c_negpip_transfer"
TRANSFER_WEIGHT_COND = "c_negpip_transfer_weight"
# transformer_options keys the DiT hook sets for the attention hook
NEGPIP_K_GAIN_KEY = "negpip_k_gain"
NEGPIP_TRANSFER_KEY = "negpip_transfer"
NEGPIP_TRANSFER_WEIGHT_KEY = "negpip_transfer_weight"


def _rows_like(value: torch.Tensor, batch: int) -> Optional[torch.Tensor]:
    """``value`` (rows of a call, or one row set tiled across it) fitted to ``batch`` rows."""
    if value.shape[0] == batch:
        return value
    if batch % value.shape[0]:
        return None
    return value.repeat(batch // value.shape[0], *([1] * (value.ndim - 1)))


# A transferred token's V: its |weight| times this, set to SDXL's NegPiP, the reference.
# Measured as the share of "aqua hair" in the positive prompt that (aqua hair:w) in the negative
# prompt brings in (cyan score, 4 seeds, CFG 7): SDXL 0.44 / 0.51 / 0.51 at -1.5 / -2 / -2.5
# (per seed 0.13 to 1.06: aqua eyes and a cyan cast, or the hair itself). Anima 2B's share follows
# this scale times |weight| (p): about 0 up to p 0.3, then 0.45 / 0.53 / 0.8 / 1.13 at p 0.45 /
# 0.5 / 0.6 / 1.25, at CFG 3 as at 6. At 0.5 Anima brought in about twice SDXL's share (0.83 to
# 1.13); 0.25 matches SDXL's mean over the three weights: measured at 0.25, 2B 0.14 / 0.54 /
# 0.71 (at -1.5 a teal tint on 3 of 4 seeds), 3.8B 0.18 / 0.73 / 0.99. The shapes differ: SDXL's share
# barely changes with the weight, while Anima's starts at a threshold, so at 0.25 -1.5 does
# less than on SDXL and -2.5 does more. A white dress with (red:-1.5) stays white at 0.1 to
# 0.3. At |weight| (scale 1) the concept took the scene over (a red flower field), and a K at
# |weight| as well (the positive prompt's K factor) broke the image at -2.
TRANSFER_V_SCALE = 0.25


def _with_transferred(attention: SelfCrossAttention, k: torch.Tensor, v: torch.Tensor, options: dict):
    """K and V with the transferred tokens of this call's rows appended (transfer_negative_prompt_negatives):
    the cond rows attend to the negative prompt's negative-weighted text, K as the text encodes
    it and V at ``TRANSFER_V_SCALE`` times its |weight|; the other rows' entries are zero, so their
    K and V are zero (as the context's zero padding)."""

    extra = options.get(NEGPIP_TRANSFER_KEY)
    weight = options.get(NEGPIP_TRANSFER_WEIGHT_KEY)
    if not torch.is_tensor(extra) or not torch.is_tensor(weight) or extra.shape[1] == 0:
        return k, v
    extra, weight = _rows_like(extra, k.shape[0]), _rows_like(weight, k.shape[0])
    if extra is None or weight is None:
        return k, v
    k_extra, v_extra = attention.compute_kv(extra.to(device=k.device))
    weight = weight.to(k)  # [B, tokens, 1]
    k_extra = k_extra * (weight > 0).to(k_extra).unsqueeze(-1)
    v_extra = v_extra * (weight * TRANSFER_V_SCALE).unsqueeze(-1).to(v_extra)
    return torch.cat([k, k_extra.to(k)], dim=1), torch.cat([v, v_extra.to(v)], dim=1)


def _cond_tensor(entry: dict, key: str):
    cond = entry.get("model_conds", {}).get(key)
    value = getattr(cond, "cond", None)
    return value if torch.is_tensor(value) else None


def transfer_negative_prompt_negatives(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
    """A ``conditioning_modifiers`` entry: the negative prompt's negative-weighted text moves to
    the positive side. Each uncond row's negative tokens leave its context (zeroed, as padding)
    and ride with the cond rows of the same image as extra context the attention hook appends,
    its value at ``TRANSFER_V_SCALE`` times their |weight|: the upstream NegPiP README's "positive
    effect", at the strength SDXL's NegPiP gives it.

    The SD NegPiP keeps such a token in the uncond with V negated; under CFG,
    ``uncond + s * (cond - uncond)``, that adds ``(s - 1)`` times the token's attention output,
    close to the ``s`` times a cond-side token adds. On Anima the negated V in the uncond did
    nothing ((aqua hair:-1.5) in the negative prompt left the hair dark on 2B and 3.8B), and at
    -2 and -2.5 it washed the 2B's image out to blank white, while the same text on the cond side
    pulls the concept in."""

    if not _NEGATIVES_SEEN[0] or not uncond or not cond:
        return model, x, timestep, uncond, cond, cond_scale, model_options, seed
    tokens = {}  # image index -> (encodings [n, dim], weights [n])
    new_uncond = []
    for entry in uncond:
        mask, context = _cond_tensor(entry, "c_negpip_mask"), _cond_tensor(entry, "c_crossattn")
        if mask is None or context is None:
            new_uncond.append(entry)
            continue
        flat_mask = mask.flatten(1, 2) if mask.ndim == 4 else mask  # [B, tokens, 1]
        flat_context = context.flatten(1, 2) if context.ndim == 4 else context
        if flat_mask.shape[:2] != flat_context.shape[:2]:
            new_uncond.append(entry)
            continue
        negative = flat_mask[..., 0] < 0
        if not bool(negative.any()):
            new_uncond.append(entry)
            continue
        indices = entry.get("batch_indices") or list(range(flat_context.shape[0]))
        for row, index in enumerate(indices[: flat_context.shape[0]]):
            picked = negative[row]
            tokens[index] = (flat_context[row][picked], flat_mask[row][picked][:, 0].abs())
        kept = negative.unsqueeze(-1)
        context = torch.where(kept, torch.zeros_like(flat_context), flat_context).reshape(context.shape)
        mask = torch.where(kept, torch.ones_like(flat_mask), flat_mask).reshape(mask.shape)
        model_conds = dict(entry["model_conds"])
        model_conds["c_crossattn"] = condition.ConditionCrossAttn(context)
        model_conds["c_negpip_mask"] = condition.ConditionCrossAttn(mask)
        new_uncond.append({**entry, "cross_attn": context, "model_conds": model_conds})
    if not tokens:
        return model, x, timestep, uncond, cond, cond_scale, model_options, seed

    count = max(enc.shape[0] for enc, _ in tokens.values())
    sample = next(iter(tokens.values()))[0]
    dim, device, dtype = sample.shape[-1], sample.device, sample.dtype

    def extras(entry, take):
        context = _cond_tensor(entry, "c_crossattn")
        rows = context.shape[0] if context is not None else 1
        indices = entry.get("batch_indices") or list(range(rows))
        extra = torch.zeros((rows, count, dim), device=device, dtype=dtype)
        weight = torch.zeros((rows, count, 1), device=device, dtype=dtype)
        for row, index in enumerate(indices[:rows]):
            if take and index in tokens:
                enc, w = tokens[index]
                extra[row, : enc.shape[0]] = enc
                weight[row, : w.shape[0], 0] = w
        model_conds = dict(entry["model_conds"])
        model_conds[TRANSFER_COND] = condition.Condition(extra)
        model_conds[TRANSFER_WEIGHT_COND] = condition.Condition(weight)
        return {**entry, "model_conds": model_conds}

    # Both sides carry the conds with the same shapes, so cond and uncond rows still batch
    return model, x, timestep, [extras(entry, False) for entry in new_uncond], [extras(entry, True) for entry in cond], cond_scale, model_options, seed


def install_transfer(process) -> None:
    """Add transfer_negative_prompt_negatives to the pass's UNet (a clone: Forge copies
    forge_objects for every batch, so it lasts the pass)."""

    unet = getattr(getattr(getattr(process, "sd_model", None), "forge_objects", None), "unet", None)
    options = getattr(unet, "model_options", None)
    if not isinstance(options, dict) or not hasattr(unet, "add_conditioning_modifier"):
        return
    if transfer_negative_prompt_negatives in (options.get("conditioning_modifiers") or []):
        return
    unet = unet.clone()
    unet.add_conditioning_modifier(transfer_negative_prompt_negatives)
    process.sd_model.forge_objects.unet = unet


# (installed function, original function) while the hook is active.
_COMPILE_HOOK = None


def _hook_compile_conditions(remove: bool):
    global _COMPILE_HOOK

    if remove:
        if _COMPILE_HOOK is None:
            return
        installed, original = _COMPILE_HOOK
        _COMPILE_HOOK = None
        for module in (condition, sampling_function):
            if getattr(module, "compile_conditions", None) is installed:
                module.compile_conditions = original
        return

    original = condition.compile_conditions

    @wraps(original)
    def compile_conditions(cond):
        if cond is None:
            return None

        if isinstance(cond, dict) and "crossattn" in cond and "vector" not in cond:
            cross_attn = cond["crossattn"]
            model_conds = {"c_crossattn": condition.ConditionCrossAttn(cross_attn)}
            if "c_negpip_mask" in cond:
                # The same condition type as the context, so the mask batches
                # (and is sliced by ``batch_indices``) exactly like it. Rows of
                # different lengths arrive as a list: Forge's compile_conditions
                # stacks each shape group and calls this hook once per group.
                model_conds["c_negpip_mask"] = condition.ConditionCrossAttn(
                    cond["c_negpip_mask"]
                )
            for key, value in cond.items():  # Anima-3.8B's connector inputs
                if key not in ("crossattn", "c_negpip_mask") and isinstance(value, torch.Tensor):
                    model_conds[key] = condition.Condition(value)
            return [dict(cross_attn=cross_attn, model_conds=model_conds)]

        return original(cond)

    condition.compile_conditions = compile_conditions
    sampling_function.compile_conditions = compile_conditions
    _COMPILE_HOOK = (compile_conditions, original)
