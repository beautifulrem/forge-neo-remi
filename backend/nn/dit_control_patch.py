"""Unified DiT ControlNet-Union ModelPatch abstraction.

Inspired by ``anima_vace.py`` and ComfyUI's ``control_blocks`` ModelPatches,
this module provides:

- :class:`DiTControlPatch` — abstract forward-hook control injector for DiT
  block stacks with per-call hint isolation (keyed by ``id(transformer_options)``)
  and safe Prefix KV Cache invalidation/bypass;
- :class:`Qwen21FunControlNet` — ``Qwen-Image-2.1-Fun-Controlnet-Union``
  (16 even-layer zero-gated ``control_blocks`` on 32 base layers,
  ``control_in_dim=129`` = 64 control + 1 mask + 64 masked latent, plus
  64-channel structural-only variant);
- :class:`ZImageFunControlNet` — ``Z-Image-Turbo-Fun-Controlnet-Union``
  (spaced zero-gated ``control_blocks`` on ``NextDiT.layers``, supporting both
  native ``NextDiT`` and Diffusers weight naming, 16-ch structural and 33-ch
  control+mask+masked-latent inpaint inputs);
- :class:`FunControlNetUnionPatch` — unified :class:`DiTControlPatch` runtime
  for both Qwen-Image-2.1 and Z-Image Fun ControlNet-Union adapters;
- :class:`DiTControlNetUnionPatcher` — Forge ``ControlModelPatcher`` bridge
  auto-detecting ``control_blocks.*`` + ``control_img_in.*`` weights;
- :func:`detect_dit_control_family` / :func:`active_control_family` — key-only
  family classifier used by ControlNet UI model filtering.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from backend import memory_management
from backend.nn.dit_control_models import (
    ANIMA_REFERENCE_LORA_SUFFIXES as ANIMA_REFERENCE_LORA_SUFFIXES,
)
from backend.nn.dit_control_models import (
    ANIMA_REFERENCE_METADATA_KEYS as ANIMA_REFERENCE_METADATA_KEYS,
)
from backend.nn.dit_control_models import (
    Qwen21FunControlNet as Qwen21FunControlNet,
)
from backend.nn.dit_control_models import (
    ZeroGatedControlBlock as ZeroGatedControlBlock,
)
from backend.nn.dit_control_models import (
    ZImageFunControlNet as ZImageFunControlNet,
)
from backend.nn.dit_control_models import (
    ZImageFunVXControlNet as ZImageFunVXControlNet,
)
from backend.nn.dit_control_models import (
    _latent_mask as _latent_mask,
)
from backend.nn.dit_control_models import (
    _strip_key_prefix as _strip_key_prefix,
)
from backend.nn.dit_control_models import (
    active_control_family as active_control_family,
)
from backend.nn.dit_control_models import (
    detect_dit_control_family as detect_dit_control_family,
)
from backend.nn.dit_control_models import (
    is_anima_reference_control_lora as is_anima_reference_control_lora,
)
from backend.nn.dit_control_models import (
    normalize_zimage_control_state_dict as normalize_zimage_control_state_dict,
)
from backend.nn.dit_control_models import (
    strip_control_prefix as strip_control_prefix,
)

logger = logging.getLogger("ControlNet")


# region Abstract DiTControlPatch & unified FunControlNetUnionPatch


class DiTControlPatch(ABC):
    """Abstract forward-hook ModelPatch for DiT ``control_blocks`` injection.

    Subclasses implement :meth:`_block_list`, :meth:`_extract_target_and_compute`,
    and :meth:`_inject_hint`. Handles:
    - Safe Prefix KV Cache invalidation & bypass on DiTs that expose
      ``clear_caches`` / ``_prefix_cacheable`` (e.g. ``QwenImage21Transformer2DModel``);
    - Per-call hint buckets keyed by ``id(transformer_options)`` so stacked
      patches never clobber one another or leak hints across steps;
    - Clean ``attach(dit)`` / ``detach()`` lifecycle.
    """

    def __init__(
        self,
        *,
        family: str,
        target_layers: list[int],
        strength: float = 1.0,
        control_context_scale: float = 1.0,
        mask: torch.Tensor | None = None,
        active: Callable[[], bool] | None = None,
    ) -> None:
        self.family = family
        self.target_layers = list(target_layers)
        self.strength = float(strength)
        self.control_context_scale = float(control_context_scale)
        self.mask = mask
        self.active = active
        self._handles: list = []
        self._hints: dict[int, dict[int, torch.Tensor]] = {}
        self._dit: nn.Module | None = None
        self._warned = False

    @abstractmethod
    def _block_list(self, dit: nn.Module) -> nn.ModuleList:
        """Return the base DiT block list to hook."""

    @abstractmethod
    def _compute_call_hints(self, block_args: tuple, block_kwargs: dict) -> dict[int, torch.Tensor] | None:
        """Compute per-layer raw residual hints on entry to block 0."""

    @abstractmethod
    def _apply_hint_to_output(self, output: torch.Tensor, hint: torch.Tensor) -> torch.Tensor:
        """Add ``hint`` to the target token slice of a base block's ``output``."""

    @staticmethod
    def _call_key(args: tuple, kwargs: dict) -> int:
        opts = kwargs.get("transformer_options")
        if isinstance(opts, dict):
            return id(opts)
        for item in args:
            if isinstance(item, dict) and ("block_index" in item or "total_blocks" in item or "patches" in item):
                return id(item)
        return 0

    def _on_dit_pre_forward(self, module: nn.Module, args: tuple, kwargs: dict):
        """Invalidate Prefix KV Cache and pass a non-mutated copy of
        ``transformer_options`` carrying a control-patch marker so
        ``QwenImage21Transformer2DModel._prefix_cacheable`` cleanly bypasses
        prefix KV caching while control is active."""

        if callable(clear := getattr(module, "clear_caches", None)):
            clear()
        orig_opts = kwargs.get("transformer_options")
        new_opts = dict(orig_opts) if isinstance(orig_opts, dict) else {}
        patches = dict(new_opts.get("patches") or {}) if isinstance(new_opts.get("patches"), dict) else {}
        patches["_dit_control_patch"] = [self.family]
        new_opts["patches"] = patches
        new_kwargs = dict(kwargs)
        new_kwargs["transformer_options"] = new_opts
        return args, new_kwargs

    def attach(self, dit: nn.Module) -> None:
        self.detach()
        self._dit = dit
        if callable(clear := getattr(dit, "clear_caches", None)):
            clear()
        blocks = self._block_list(dit)
        self._handles.append(dit.register_forward_pre_hook(self._on_dit_pre_forward, with_kwargs=True))
        self._handles.append(blocks[0].register_forward_pre_hook(self._pre_block0, with_kwargs=True))
        for base_idx in self.target_layers:
            if 0 <= base_idx < len(blocks):
                self._handles.append(blocks[base_idx].register_forward_hook(self._make_post_hook(base_idx), with_kwargs=True))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._hints.clear()
        if self._dit is not None and callable(clear := getattr(self._dit, "clear_caches", None)):
            clear()
        self._dit = None

    def _pre_block0(self, _module, args: tuple, kwargs: dict):
        key = self._call_key(args, kwargs)
        self._hints.pop(key, None)
        if self.strength == 0.0 or (self.active is not None and not self.active()):
            return None
        hints = self._compute_call_hints(args, kwargs)
        if not hints:
            return None
        scale = self.strength * self.control_context_scale
        for idx in list(hints):  # one at a time: each unscaled hint is freed as its copy is made (hint_memory)
            hints[idx] = hints[idx] * scale
        self._hints[key] = hints
        return None

    def _make_post_hook(self, base_idx: int):
        def _post_hook(_module, args: tuple, kwargs: dict, output: torch.Tensor) -> torch.Tensor:
            key = self._call_key(args, kwargs)
            bucket = self._hints.get(key)
            if not bucket:
                return output
            hint = bucket.pop(base_idx, None)
            if not bucket:
                self._hints.pop(key, None)
            if hint is None:
                return output
            return self._apply_hint_to_output(output, hint)

        return _post_hook


class FunControlNetUnionPatch(DiTControlPatch):
    """Unified ``DiTControlPatch`` for ``Qwen-Image-2.1-Fun-Controlnet-Union``
    and ``Z-Image-Turbo-Fun-Controlnet-Union``."""

    def __init__(
        self,
        control_model: Qwen21FunControlNet | ZImageFunControlNet,
        control_latent: torch.Tensor,
        *,
        strength: float = 1.0,
        control_context_scale: float | None = None,
        mask: torch.Tensor | None = None,
        masked_latent: torch.Tensor | None = None,
        target_layers: list[int] | None = None,
        active: Callable[[], bool] | None = None,
    ) -> None:
        self.control_model = control_model
        self.control_latent = control_latent
        self.masked_latent = masked_latent
        self._last_span: tuple[int, int] = (0, 0)  # (start_tok, num_tok)
        scale = control_model.control_context_scale if control_context_scale is None else float(control_context_scale)
        layers = list(control_model.control_layers) if target_layers is None else list(target_layers)
        super().__init__(
            family=control_model.family,
            target_layers=layers,
            strength=strength,
            control_context_scale=scale,
            mask=mask,
            active=active,
        )

    def _block_list(self, dit: nn.Module) -> nn.ModuleList:
        if self.family == "qwen21":
            blocks = getattr(dit, "transformer_blocks", None)
            if blocks is None:
                raise ValueError("Qwen-Image-2.1 Fun ControlNet-Union requires a QwenImage21Transformer2DModel")
            return blocks
        blocks = getattr(dit, "layers", None)
        if blocks is None:
            raise ValueError("Z-Image Fun ControlNet-Union requires a NextDiT model with .layers")
        return blocks

    def _compute_call_hints(self, block_args: tuple, block_kwargs: dict) -> dict[int, torch.Tensor] | None:
        if self.family == "qwen21":
            return self._compute_qwen21_hints(block_args, block_kwargs)
        return self._compute_zimage_hints(block_args, block_kwargs)

    def _compute_qwen21_hints(self, args: tuple, kwargs: dict) -> dict[int, torch.Tensor] | None:
        # QwenImage21TransformerBlock.forward(x, mod, pe, attn_fn, prefix_len, transformer_options=...)
        x, mod, pe = args[0], args[1], args[2]
        attn_fn = args[3] if len(args) > 3 else kwargs.get("attn_fn")
        prefix_len = int(args[4]) if len(args) > 4 else int(kwargs.get("prefix_len", 0))
        b, seq_len, _ = x.shape
        target_tokens = seq_len - prefix_len

        # VideoX-Fun's mask channel is 1 where the image is kept (1 - the inpaint mask)
        keep = None if self.mask is None else 1.0 - self.mask.float()
        ctrl_in = self.control_model.build_control_input(self.control_latent, mask=keep, masked_latent=self.masked_latent)
        ctrl_tok = int(ctrl_in.shape[-2] * ctrl_in.shape[-1])
        if ctrl_tok != target_tokens or b % ctrl_in.shape[0] != 0:
            if not self._warned:
                self._warned = True
                logger.warning(
                    "Qwen-Image-2.1 Fun ControlNet-Union skipped: control tokens (%d) != target tokens (%d)",
                    ctrl_tok,
                    target_tokens,
                )
            return None
        if ctrl_in.shape[0] != b:
            ctrl_in = ctrl_in.repeat(b // ctrl_in.shape[0], 1, 1, 1)

        if attn_fn is not None or prefix_len == 0:
            # the whole joint stream (the reference): hints for every position
            self._last_span = (0, seq_len)
            return self.control_model.forward_joint(ctrl_in, x, mod, pe, attn_fn, prefix_len, target_layers=self.target_layers)
        self._last_span = (prefix_len, target_tokens)
        x_target = x[:, prefix_len:]
        pe_target = pe[:, :, prefix_len:] if pe.ndim >= 4 and pe.shape[2] == seq_len else pe[:, prefix_len:]
        return self.control_model(ctrl_in, x_target, mod, pe_target, target_layers=self.target_layers)

    def _compute_zimage_hints(self, args: tuple, kwargs: dict) -> dict[int, torch.Tensor] | None:
        # NextDiT JointTransformerBlock.forward(x, x_mask, freqs_cis, adaln_input, transformer_options=...)
        x = args[0]
        freqs_cis = args[2] if len(args) > 2 else kwargs.get("freqs_cis")
        adaln_input = args[3] if len(args) > 3 else kwargs.get("adaln_input")
        b, seq_len, _ = x.shape

        ctrl_patches = self.control_model.build_control_input(self.control_latent, mask=self.mask, masked_latent=self.masked_latent)
        ctrl_tok = int(ctrl_patches.shape[1])
        if ctrl_tok > seq_len or b % ctrl_patches.shape[0] != 0:
            if not self._warned:
                self._warned = True
                logger.warning(
                    "Z-Image Fun ControlNet-Union skipped: control tokens (%d) exceed sequence (%d)",
                    ctrl_tok,
                    seq_len,
                )
            return None
        if ctrl_patches.shape[0] != b:
            ctrl_patches = ctrl_patches.repeat(b // ctrl_patches.shape[0], 1, 1)

        # In NextDiT, sequence is [cap_tokens, image_tokens (, ref_tokens...)];
        # locate target image tokens from dit._last_cap_len when set, else trailing ctrl_tok.
        cap_len = getattr(self._dit, "_last_cap_len", None)
        if isinstance(cap_len, int) and cap_len + ctrl_tok <= seq_len:
            start = cap_len
        else:
            start = seq_len - ctrl_tok

        self._last_span = (start, ctrl_tok)
        x_img = x[:, start : start + ctrl_tok]
        freqs_img = freqs_cis[:, start : start + ctrl_tok] if freqs_cis.shape[1] == seq_len else freqs_cis[:, :, start : start + ctrl_tok]
        return self.control_model(ctrl_patches, x_img, freqs_img, adaln_input, target_layers=self.target_layers)

    def _apply_hint_to_output(self, output: torch.Tensor, hint: torch.Tensor) -> torch.Tensor:
        start, length = self._last_span
        hint = hint.to(device=output.device, dtype=output.dtype)
        if start == 0 and length == output.shape[1]:
            return output + hint
        out = output.clone()
        out[:, start : start + length] = out[:, start : start + length] + hint
        return out


class ZImageFunVXPatch(DiTControlPatch):
    """Hooks a :class:`ZImageFunVXControlNet` into ``NextDiT``: on entry to ``noise_refiner[0]``
    the control tokens are embedded and refined (2.x: their hints are added after each base
    refiner block); on entry to ``layers[0]`` the refined control tokens replace the image tokens
    of the joint ``[caption, image]`` stream and the ``control_layers`` chain gives the hints added
    after the base layers at ``control_layers_places``.

    One unit is VideoX-Fun's pipeline: its control stream is ``[caption, control]`` and its hints
    cover the caption tokens too. VideoX-Fun has no second unit; when two or more units run in the
    same DiT call, each runs its ``control_layers`` on the image tokens only and adds its hints there,
    as ComfyUI combines Z-Image units. Every unit's caption hint is about 3.4 times its per-token
    image hint, so stacking them pushed the captions and cast the picture's colours."""

    _UNITS_ATTR = "_zimage_vx_units"

    def __init__(self, control_model: ZImageFunVXControlNet, control_latent: torch.Tensor, *, strength: float = 1.0, mask: torch.Tensor | None = None, masked_latent: torch.Tensor | None = None, target_layers: list[int] | None = None, active: Callable[[], bool] | None = None) -> None:
        self.control_model = control_model
        self.control_latent = control_latent
        self.masked_latent = masked_latent
        self._ctrl: torch.Tensor | None = None
        self._ready = False  # this DiT call embedded control tokens (counted by every unit on the DiT)
        self._refiner_hints: list[torch.Tensor] = []
        self._place_index = {place: i for i, place in enumerate(control_model.control_layers)}
        super().__init__(family="zimage", target_layers=list(control_model.control_layers) if target_layers is None else list(target_layers), strength=strength, control_context_scale=control_model.control_context_scale, mask=mask, active=active)

    def _block_list(self, dit: nn.Module) -> nn.ModuleList:
        blocks = getattr(dit, "layers", None)
        if blocks is None or not hasattr(dit, "noise_refiner"):
            raise ValueError("Z-Image Fun ControlNet-Union requires a NextDiT model with .layers and .noise_refiner")
        return blocks

    def attach(self, dit: nn.Module) -> None:
        super().attach(dit)
        units = dit.__dict__.setdefault(self._UNITS_ATTR, [])
        if self not in units:
            units.append(self)
        refiner = dit.noise_refiner
        self._handles.append(refiner[0].register_forward_pre_hook(self._pre_refiner0, with_kwargs=True))
        if self.control_model.refiner_gated:
            for i in range(min(len(refiner), len(self.control_model.control_noise_refiner))):
                self._handles.append(refiner[i].register_forward_hook(self._make_refiner_hook(i), with_kwargs=True))

    def _on(self) -> bool:
        return self.strength != 0.0 and (self.active is None or self.active())

    def _pre_refiner0(self, _module, args: tuple, kwargs: dict):
        self._ctrl, self._refiner_hints, self._ready = None, [], False
        if not self._on():
            return None
        # NextDiT.noise_refiner block: (x_tok, mask, freqs_cis_img, t, transformer_options=...)
        x_tok = args[0]
        freqs = args[2] if len(args) > 2 else kwargs.get("freqs_cis")
        t = args[3] if len(args) > 3 else kwargs.get("adaln_input")
        b, n_tok, _ = x_tok.shape
        param = self.control_model._param()
        patches = self.control_model.build_control_input(self.control_latent, mask=self.mask, masked_latent=self.masked_latent)
        ctrl = self.control_model.control_img_in(patches.to(device=param.device, dtype=param.dtype))
        if ctrl.shape[1] < n_tok and (pad := getattr(self._dit, "x_pad_token", None)) is not None:
            ctrl = torch.cat([ctrl, pad.to(device=ctrl.device, dtype=ctrl.dtype).unsqueeze(0).expand(ctrl.shape[0], n_tok - ctrl.shape[1], -1)], dim=1)
        if ctrl.shape[1] != n_tok or b % ctrl.shape[0] != 0:
            if not self._warned:
                self._warned = True
                logger.warning("Z-Image Fun ControlNet-Union skipped: control tokens (%d) != image tokens (%d)", ctrl.shape[1], n_tok)
            return None
        if ctrl.shape[0] != b:
            ctrl = ctrl.repeat(b // ctrl.shape[0], 1, 1)
        c, hints = self.control_model.refine(ctrl, x_tok, freqs, t)
        scale = self.strength * self.control_context_scale
        self._ctrl, self._ready = c, True
        self._refiner_hints = [h * scale for h in hints]
        return None

    def _joint_units(self) -> int:
        """Units on this DiT that take part in the current call: on (strength, step window) and with
        control tokens embedded. Every unit's refiner pre-hook runs before any ``layers[0]`` hook."""
        return sum(1 for u in getattr(self._dit, "__dict__", {}).get(self._UNITS_ATTR, ()) if u._ready)

    def _make_refiner_hook(self, i: int):
        def _hook(_module, args: tuple, kwargs: dict, output: torch.Tensor) -> torch.Tensor:
            if i >= len(self._refiner_hints):
                return output
            return output + self._refiner_hints[i].to(device=output.device, dtype=output.dtype)

        return _hook

    def _compute_call_hints(self, block_args: tuple, block_kwargs: dict) -> dict[int, torch.Tensor] | None:
        ctrl, self._ctrl = self._ctrl, None
        if ctrl is None:
            return None
        x = block_args[0]
        x_mask = block_args[1] if len(block_args) > 1 else block_kwargs.get("x_mask")
        freqs = block_args[2] if len(block_args) > 2 else block_kwargs.get("freqs_cis")
        adaln = block_args[3] if len(block_args) > 3 else block_kwargs.get("adaln_input")
        cap_len = getattr(self._dit, "_last_cap_len", None)
        n = ctrl.shape[1]
        if not isinstance(cap_len, int) or cap_len + n > x.shape[1]:
            cap_len = x.shape[1] - n
        if self._joint_units() > 1:
            # ComfyUI's combination: the control layers on the image tokens, hints added there only
            img = slice(cap_len, cap_len + n)
            hints = self.control_model.layer_hints(ctrl, x[:, img], None, freqs[:, img], adaln)
            pad = (0, 0, cap_len, x.shape[1] - cap_len - n)
            hints = [torch.nn.functional.pad(h, pad) for h in hints]
        else:
            c = x.clone()
            c[:, cap_len : cap_len + n] = ctrl.to(device=c.device, dtype=c.dtype)
            hints = self.control_model.layer_hints(c, x, x_mask, freqs, adaln)
        return {place: hints[self._place_index[place]] for place in self.target_layers if place in self._place_index}

    def _apply_hint_to_output(self, output: torch.Tensor, hint: torch.Tensor) -> torch.Tensor:
        return output + hint.to(device=output.device, dtype=output.dtype)

    def detach(self) -> None:
        if self._dit is not None and self in (units := self._dit.__dict__.get(self._UNITS_ATTR, [])):
            units.remove(self)
        super().detach()
        self._ctrl, self._refiner_hints, self._ready = None, [], False


# endregion


# region Forge ControlModelPatcher registration


def _step_window(process: Any, start_percent: float, end_percent: float) -> Callable[[], bool] | None:
    """``active`` for a unit's start / end steps: whether the sampler running
    ``process``'s pass is inside floor(total × start) ≤ step < floor(total × end)
    (the window of the other ControlNets). ``None`` (always on) for the full range;
    on while the step is unknown, and off in another pass (Hires) than the one it
    was set up for."""

    if start_percent <= 0.0 and end_percent >= 1.0:
        return None
    hires = getattr(process, "is_hr_pass", False)

    def active() -> bool:
        if getattr(process, "is_hr_pass", False) != hires:
            return False
        denoiser = getattr(getattr(process, "sampler", None), "model_wrap_cfg", None)
        step, total = getattr(denoiser, "step", None), getattr(denoiser, "total_steps", None)
        if not isinstance(step, int) or not isinstance(total, int) or total <= 0:
            return True
        start = math.floor(total * start_percent) if start_percent > 0 else 0
        end = math.floor(total * end_percent) if end_percent > 0 else total
        return start <= step < end

    return active



def union_inpaint_inputs(cond: torch.Tensor, mask: torch.Tensor | None, pure: bool = False) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Split a unit's control image into the Fun-Union inputs ``(control_image, mask, masked_image)``.

    Pixel tensors are ``(B, C, H, W)`` in ``[0, 1]``; ``mask`` is 1 where the image is regenerated.

    - The inpaint preprocessors mark the masked pixels -1. That unit is VideoX-Fun's pure-inpaint
      recipe: no control signal (``control_image`` None: zero control latents), the mask from the
      marker, and the image with the masked pixels removed.
    - Otherwise the image is the control signal; with a mask the masked image is that image with the
      masked pixels removed.
    - ``pure`` (the unit's image is the img2img image itself, no preprocessor): with a mask that is
      the pure-inpaint recipe too. The image is no control map, and as one it held the regenerated
      region's old content, so the fill followed it instead of the prompt.

    Removed pixels are mid grey: VideoX-Fun zeroes them in the VAE's ``[-1, 1]`` range. Black reads as
    content to keep, and the region came out as a dark box.
    """

    marker = (cond < -0.5).any(dim=1, keepdim=True)
    if bool(marker.any()):
        image = cond.clamp(0.0, 1.0)
        m = marker.to(cond.dtype)
        return None, m, image * (1.0 - m) + 0.5 * m
    if mask is None:
        return cond, None, None
    m = mask.float()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    if m.shape[-2:] != cond.shape[-2:]:
        m = F.interpolate(m, size=cond.shape[-2:], mode="bilinear", align_corners=False)
    # cut at 0.5 as VideoX-Fun does (``init_image * (mask < 0.5)``): a soft edge here would grey pixels
    # the mask channel (``_latent_mask``, also cut at 0.5) marks as kept
    m = (m[:, :1] >= 0.5).to(device=cond.device, dtype=cond.dtype)
    return (None if pure else cond), mask, cond * (1.0 - m) + 0.5 * m


def make_room_for(model, device: torch.device, dtype: torch.dtype) -> int:
    """Free the VRAM a union control model needs before it is moved there; returns the bytes asked for.

    The model goes to the device outside the memory manager, which still held the DiT (and the text
    encoder) from the last job: on a 24 GB card the Z-Image 2.1 union (about 6 GB in bf16) raised CUDA
    out of memory, and the unit was skipped. ``free_memory`` offloads loaded models (the DiT partly)
    until the control model fits; sampling then loads the DiT into what is left."""

    if device.type == "cpu" or not callable(getattr(model, "parameters", None)):
        return 0
    item = torch.empty((), dtype=dtype).element_size()
    size = sum(t.numel() * (item if t.is_floating_point() else t.element_size()) for t in (*model.parameters(), *model.buffers()) if t.device.type != device.type)
    if size == 0:
        return 0
    required = size + memory_management.extra_reserved_memory()
    memory_management.free_memory(required, device)
    return required


def sampling_batch(process) -> int:
    """The batch each DiT call runs: the job's batch, twice when CFG adds the negative prompt."""

    batch = max(1, int(getattr(process, "batch_size", 1) or 1))
    return batch * (2 if float(getattr(process, "cfg_scale", 1.0) or 1.0) > 1.0 else 1)


def hint_memory(model, latent: torch.Tensor, target_layers: list[int], batch: int, dtype: torch.dtype) -> int:
    """The VRAM a union unit's hints take while the DiT samples, for the sampler to keep free.

    A unit computes one hint per target layer (image tokens x the control width) on entry to the
    DiT's first block and holds them until its last target layer; one more covers the hint being
    scaled (VideoX-Fun 2.x: the refined control tokens) and the refiner hints. The sampler's
    estimate covers the DiT alone: two Qwen-Image-2.1 units (16 hints of 4096 x 4096 each, about
    1.1 GB a unit at 1024x1024 with CFG) left 1.4 GB free on a 24 GB card and ran out of memory."""

    width = int(getattr(model, "inner_dim", 0) or getattr(model, "dim", 0) or 0)
    if width <= 0 or latent is None or latent.ndim < 2:
        return 0
    patch = int(getattr(model, "patch_size", 2) or 2)
    tokens = (int(latent.shape[-2]) // patch) * (int(latent.shape[-1]) // patch)
    held = len(target_layers) + len(getattr(model, "control_noise_refiner", None) or ()) + 1
    return held * batch * tokens * width * torch.empty((), dtype=dtype).element_size()


def turn_off_init_image_reference(process) -> bool:
    """Qwen-Image-2.1 img2img with a Fun ControlNet-Union unit: the img2img image is no edit reference
    for this job (``QwenImage21.encode_first_stage`` reads ``init_image_reference_off``).

    VideoX-Fun's control and inpaint pipelines never show the image to the text encoder; with the
    reference on the job was an edit of the image, which held its content against the control map
    and the inpaint prompt. True when it was on and is now off."""

    engine = getattr(process, "sd_model", None)
    if not getattr(engine, "is_qwen21_engine", False) or not getattr(process, "init_images", None):
        return False
    from modules import shared

    if not getattr(shared.opts, "qwen21_do_reference", True):
        return False
    engine.init_image_reference_off = True
    return True


def restore_init_image_reference(engine) -> None:
    if engine is not None and getattr(engine, "init_image_reference_off", False):
        engine.init_image_reference_off = False


_SHARED_CONTROL_MODELS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
"""The union control models some unit still holds, by :func:`shared_model_key`: a second unit naming
the same file runs on the same weights. Each unit built its own copy before (ControlNet loads a model
per unit), so two Qwen-Image-2.1 units held two 3.8B-parameter copies (about 7.5 GB each in bf16) on
the GPU next to an offloaded DiT, and a job took 235-280 s against 90 s."""

_UNION_PATCHERS: weakref.WeakSet = weakref.WeakSet()


def _run_dtype() -> torch.dtype | None:
    shared = sys.modules.get("modules.shared")  # not loaded: no checkpoint either
    model = getattr(getattr(getattr(getattr(shared, "sd_model", None), "forge_objects", None), "unet", None), "model", None)
    return getattr(model, "computation_dtype", None)


def shared_model_key(ckpt_path: str | os.PathLike | None) -> tuple | None:
    """A built model is shared for the same file *contents* (real path, mtime, size) and the dtype it
    runs at: the first unit casts it to the DiT's computation dtype in place."""

    if not ckpt_path:
        return None
    try:
        stat = os.stat(ckpt_path)
    except OSError:
        return None
    return (os.path.realpath(ckpt_path), stat.st_mtime_ns, stat.st_size, str(_run_dtype()))


def read_safetensors_metadata(ckpt_path: str | os.PathLike | None, *, fallback_torch: bool = False) -> dict[str, Any]:
    """Read only the JSON header metadata of a safetensors file without loading tensors."""

    if not ckpt_path or not os.path.isfile(ckpt_path):
        return {}
    if str(ckpt_path).lower().endswith((".safetensors", ".sft")):
        with safe_open(ckpt_path, framework="pt") as sf:
            return dict(sf.metadata() or {})
    if fallback_torch:
        from backend.utils import load_torch_file

        _, metadata = load_torch_file(ckpt_path, return_metadata=True)
        return dict(metadata or {})
    return {}


def request_spectrum_window(unet, start_percent: float, end_percent: float, label: str, *, clone: bool = False):
    """Tell Spectrum to run actual forwards across a windowed control's active steps
    so it does not extrapolate across the control's on/off switch boundaries."""

    if (start_percent <= 0.0 and end_percent >= 1.0) or not hasattr(unet, "model_options"):
        return unet
    from modules import spectrum_force

    if clone and hasattr(unet, "clone"):
        unet = unet.clone()
    predictor = getattr(getattr(unet, "model", None), "predictor", None)
    if predictor is not None and hasattr(predictor, "percent_to_sigma"):
        reason = spectrum_force.sigma_window(predictor.percent_to_sigma(start_percent), predictor.percent_to_sigma(end_percent))
    else:
        reason = label
    spectrum_force.request(unet, reason)
    return unet


def resolve_control_mask(process, mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is not None and getattr(process, "inpainting_mask_invert", False):
        return 1.0 - mask
    return mask


class DiTControlNetUnionPatcher:
    """Forge ``ControlModelPatcher`` subclass for Qwen-Image-2.1 and Z-Image
    Fun ControlNet-Union models (registered via ``add_supported_control_model``)."""

    anima_compatible: bool = False

    def __init__(self, control_model: Qwen21FunControlNet | ZImageFunControlNet) -> None:
        self.model_patcher = None
        self.control_model = control_model
        self.family = control_model.family
        self.strength = 1.0
        self.start_percent = 0.0
        self.end_percent = 1.0
        self.positive_advanced_weighting = None
        self.negative_advanced_weighting = None
        self.advanced_frame_weighting = None
        self.advanced_sigma_weighting = None
        self.advanced_mask_weighting = None
        self._patch: FunControlNetUnionPatch | None = None
        self.init_image_as_control = False
        _UNION_PATCHERS.add(self)

    @staticmethod
    def try_reuse(ckpt_path: str | os.PathLike | None):
        """A unit of its own (strength, window, hooks) on the model another unit already holds for
        this file, before the file is read again (``modules_forge.shared.try_load_supported_control_model``)."""

        key = shared_model_key(ckpt_path)
        model = _SHARED_CONTROL_MODELS.get(key) if key is not None else None
        if model is None:
            return None
        logger.info("Reusing the Fun ControlNet-Union model another unit holds")
        return DiTControlNetUnionPatcher(model)

    @staticmethod
    def try_build_from_state_dict(state_dict: dict[str, torch.Tensor], ckpt_path: str | None = None):
        family = detect_dit_control_family(state_dict)
        if family not in ("qwen21", "zimage"):
            return None
        metadata: dict[str, Any] = {}
        try:
            metadata = read_safetensors_metadata(ckpt_path)
        except Exception:
            metadata = {}
        if family == "qwen21":
            model = Qwen21FunControlNet.from_state_dict(state_dict, metadata=metadata)
        elif any(_strip_key_prefix(k).startswith("control_layers.") for k in state_dict):
            model = ZImageFunVXControlNet.from_state_dict(state_dict, metadata=metadata)
        else:
            model = ZImageFunControlNet.from_state_dict(state_dict, metadata=metadata)
        if (key := shared_model_key(ckpt_path)) is not None:
            _SHARED_CONTROL_MODELS[key] = model
        return DiTControlNetUnionPatcher(model)

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        # the unit has no image of its own and no preprocessor: ControlNet handed it the img2img image
        preprocessor = getattr(getattr(params, "preprocessor", None), "name", None)
        self.init_image_as_control = bool(getattr(params, "from_init_image", False)) and preprocessor == "None"
        if self.family == "qwen21":
            turn_off_init_image_reference(process)

    def process_before_conditioning(self, process) -> bool:
        return False

    def process_before_every_sampling(self, process, cond: torch.Tensor, mask: torch.Tensor | None, *args, **kwargs):
        objects = process.sd_model.forge_objects
        unet = objects.unet
        dit = unet.model.diffusion_model

        if self.family == "qwen21" and not hasattr(dit, "transformer_blocks"):
            raise ValueError("Qwen-Image-2.1 Fun ControlNet-Union requires an active Qwen-Image-2.1 checkpoint")
        if self.family == "zimage" and not hasattr(dit, "layers"):
            raise ValueError("Z-Image Fun ControlNet-Union requires an active Z-Image checkpoint")

        if self._patch is not None:
            self._patch.detach()
            self._patch = None
        if self.strength == 0.0:
            # A weight-0 unit adds nothing; attaching would still turn off Qwen-Image-2.1's prefix
            # KV cache and change the image (the hints are scaled to zero, the numerics are not).
            return

        blocks = dit.transformer_blocks if self.family == "qwen21" else dit.layers
        target_layers = self.control_model.target_layers_for_dit(len(blocks))

        unet = request_spectrum_window(unet, self.start_percent, self.end_percent, f"dit_control_union_{self.family}", clone=True)
        objects.unet = unet
        mask = resolve_control_mask(process, mask)

        latent_format = getattr(getattr(process.sd_model, "model_config", None), "latent_format", None)

        def encode(pixels: torch.Tensor) -> torch.Tensor:
            vae_in = pixels.movedim(1, -1)
            if self.family == "qwen21" and vae_in.shape[-1] == 3:
                vae_in = torch.cat([vae_in, torch.ones_like(vae_in[..., :1])], dim=-1)
            out = objects.vae.encode(vae_in)
            if latent_format is not None and hasattr(latent_format, "process_in"):
                out = latent_format.process_in(out)
            return out

        # Z-Image counts control_in_dim per patch (2.1: 33 channels x 2x2); a plain compare read the
        # inpaint-capable 2.1 file as control-only and never handed it the mask or the masked image
        patch_area = self.control_model.patch_size ** 2 if self.family == "zimage" else 1
        inpaint_capable = self.control_model.control_in_dim // patch_area == 2 * self.control_model.latent_channels + 1
        control_image, mask, masked_image = union_inpaint_inputs(cond, mask, pure=getattr(self, "init_image_as_control", False)) if inpaint_capable else (cond, mask, None)
        if inpaint_capable and masked_image is None and self.family == "zimage":
            # No inpaint: Z-Image 2.x was trained with a whole-masked image in the inpaint channels, a
            # mid-grey picture through the VAE (VideoX-Fun's z_image_fun control examples pass a zero
            # [-1, 1] image, ComfyUI's ZImageControlPatch 0.5 grey). A zero latent there is an input
            # the model was not trained on (more of a pose map's colours drawn in, an over-saturated
            # multi-unit image); with the grey picture the unit's input is VideoX-Fun's. Qwen-Image-2.1's
            # own pipeline encodes no image (zero latent), so it keeps that.
            masked_image = torch.full_like(cond[:, :3], 0.5)
        masked_latent = encode(masked_image) if masked_image is not None else None
        # Encode control image into active DiT latent space (zeros for a pure-inpaint unit)
        latent = encode(control_image) if control_image is not None else torch.zeros_like(masked_latent)

        device, dtype = unet.load_device, unet.model.computation_dtype
        make_room_for(self.control_model, device, dtype)
        self.control_model.to(device=device, dtype=dtype)
        latent = latent.to(device=device, dtype=dtype)
        if masked_latent is not None:
            masked_latent = masked_latent.to(device=device, dtype=dtype)

        patch_cls = ZImageFunVXPatch if isinstance(self.control_model, ZImageFunVXControlNet) else FunControlNetUnionPatch
        self._patch = patch_cls(
            self.control_model,
            latent,
            strength=self.strength,
            mask=mask,
            masked_latent=masked_latent,
            target_layers=target_layers,
            active=_step_window(process, self.start_percent, self.end_percent),
        )
        self._patch.attach(dit)

        # the hints this unit holds through each DiT call are memory the sampler's own estimate leaves out
        reserve = hint_memory(self.control_model, latent, target_layers, sampling_batch(process), dtype)
        if reserve and callable(getattr(objects.unet, "add_extra_preserved_memory_during_sampling", None)):
            unet = objects.unet.clone()  # this pass's copy: the job's own UNet patcher is shared by every pass
            unet.add_extra_preserved_memory_during_sampling(reserve)
            objects.unet = unet

    def process_after_every_sampling(self, *args, **kwargs):
        if self._patch is not None:
            self._patch.detach()
            self._patch = None
        # a shared model stays while another unit is attached to it: a unit skipped before sampling
        # (ControlNet's error path calls this) moved it to the CPU under the unit still to run
        if any(other is not self and other.control_model is self.control_model and other._patch is not None for other in list(_UNION_PATCHERS)):
            return
        self.control_model.to(device=memory_management.unet_offload_device())


# endregion
