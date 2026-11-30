"""Anima reference control-LoRA: the control image as a reference frame, plus a LoRA trained for it.

The format of CabalResearch/Anima-Canny-Scribble-Adjustable-Control-LoRA (``Anima Scribble+Canny
Variable Control LoRA.safetensors``): a plain LyCORIS LoRA on the DiT blocks (``lora_down`` /
``lora_up`` / ``alpha``, no control embedder) whose metadata names its control training
(``anima.per_control_strength``, ``anima.control_strength_range``, ``anima.control_*``).

It is meant for Anzhc's ComfyUI-Cosmos-Reference nodes (``ApplyCosmosReferenceModelPatch`` and
``CosmosReferenceConditioning`` with ``kv_gating``), which this ports:

- the control image's latent (the VAE's, ``process_in`` applied, at the generation's size) is
  stacked after the generated frame along the frames, for the conditional and the unconditional
  rows; the model's output is cut back to the generated frame. Remi's Anima already stacks
  references so (``dynamic_args.ref_latents``, as Anima Edit);
- the LoRA is applied at 1.0;
- the strength gates the reference's keys and values in every self-attention (``kv_gating``):
  below 1 an evenly spread subset of its tokens, 1 all of them once, above 1 repeated (2.5: twice
  and half once more); 0 (and outside the unit's steps) none.

Without the reference frame (upstream: the file was not recognised at all) the LoRA alone does
nothing the control image asks for.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Optional

import torch

from backend.args import dynamic_args

from backend.nn.dit_control_patch import is_anima_reference_control_lora as is_reference_control_lora  # noqa: F401 - the detection the model list uses too


def reference_indices(n_ref: int, strength: float, device) -> Optional[torch.Tensor]:
    """The reference tokens a strength below 1 keeps (``select_reference_indices``): ``n_ref * strength``
    of them, evenly spread, at least one; all for 1 and above; ``None`` for 0."""

    if strength <= 0.0 or n_ref <= 0:
        return None
    if strength < 1.0:
        keep = max(1, int(round(n_ref * strength)))
        return torch.linspace(0, n_ref - 1, keep, device=device).round().long().unique()
    return torch.arange(n_ref, device=device)


def gate_reference(k: torch.Tensor, v: torch.Tensor, start: int, length: int, strength: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``k`` / ``v`` ``[B, tokens, heads, dim]`` with the reference tokens ``start : start + length``
    gated by ``strength`` (``ref_kv_gated_attention_op``; the other tokens keep their order)."""

    if strength == 1.0 or length <= 0:
        return k, v
    head_k, ref_k, tail_k = k[:, :start], k[:, start : start + length], k[:, start + length :]
    head_v, ref_v, tail_v = v[:, :start], v[:, start : start + length], v[:, start + length :]
    if strength <= 0.0:
        refs_k, refs_v = [], []
    elif strength < 1.0:
        idx = reference_indices(length, strength, k.device)
        refs_k, refs_v = [ref_k[:, idx]], [ref_v[:, idx]]
    else:
        whole = int(math.floor(strength))
        frac = strength - whole
        refs_k, refs_v = [ref_k] * whole, [ref_v] * whole
        if frac > 0.0 and (idx := reference_indices(length, frac, k.device)) is not None:
            refs_k.append(ref_k[:, idx])
            refs_v.append(ref_v[:, idx])
    return torch.cat([head_k, *refs_k, tail_k], dim=1), torch.cat([head_v, *refs_v, tail_v], dim=1)


class ReferenceKVGate:
    """An Anima attention modifier (``ANIMA_ATTENTION_MODIFIERS``) gating one reference frame's
    keys and values in the self-attentions. The frame is found by identity in
    ``dynamic_args.ref_latents`` on every call (the generated frame comes first, then the
    references in list order), so other references (Anima Edit, ImageStitch) keep theirs."""

    def __init__(self, reference: torch.Tensor, strength: float, active: Optional[Callable[[], bool]] = None):
        self.reference = reference
        self.strength = float(strength)
        self.on = active

    def frame(self) -> tuple[int, int] | None:
        """(the reference's frame index, frames in all) while it is stacked, else None."""

        refs = dynamic_args.ref_latents
        for index, ref in enumerate(refs):
            if ref is self.reference:
                return 1 + index, 1 + len(refs)
        return None

    def __call__(self, next_attention, q, k, v, *, mask=None, transformer_options=None, is_self_attention=False):
        strength = self.strength if self.on is None or self.on() else 0.0
        if not is_self_attention or strength == 1.0 or (where := self.frame()) is None:
            return next_attention(q, k, v, mask=mask)
        index, frames = where
        tokens = k.shape[1]
        if tokens % frames or q.shape[1] != tokens:
            return next_attention(q, k, v, mask=mask)
        per_frame = tokens // frames
        k, v = gate_reference(k, v, index * per_frame, per_frame, strength)
        return next_attention(q, k, v, mask=mask)


def stack_reference(reference: torch.Tensor) -> None:
    """Stack ``reference`` after the references already set (Anima's forward reads them)."""

    dynamic_args.ref_latents.append(reference)


def unstack_reference(reference: Optional[torch.Tensor]) -> None:
    if reference is None:
        return
    refs = dynamic_args.ref_latents
    for index in range(len(refs) - 1, -1, -1):
        if refs[index] is reference:
            del refs[index]
