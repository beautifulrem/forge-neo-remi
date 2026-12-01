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
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend import memory_management
from backend.args import dynamic_args
from backend.nn.lumina import JointTransformerBlock
from backend.nn.qwen21 import QwenImage21TransformerBlock
from backend.operations import using_forge_operations
from backend.utils import load_torch_file, pad_to_patch_size

logger = logging.getLogger("ControlNet")

_CONTROL_PREFIXES = ("control_model.", "diffusion_model.", "model.", "net.")


# region Prefix stripping & family auto-detection


def strip_control_prefix(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip an optional wrapper prefix (``control_model.`` / ``diffusion_model.``)."""

    if any(k.startswith(("control_blocks.", "control_img_in.", "control_all_x_embedder.")) for k in state_dict):
        return dict(state_dict)
    for prefix in _CONTROL_PREFIXES:
        if any(k.startswith((f"{prefix}control_blocks.", f"{prefix}control_img_in.", f"{prefix}control_all_x_embedder.")) for k in state_dict):
            return {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in state_dict.items()}
    return dict(state_dict)


def _strip_key_prefix(key: str) -> str:
    for prefix in _CONTROL_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


ANIMA_REFERENCE_LORA_SUFFIXES = (".lora_down.weight", ".lora_up.weight", ".alpha", ".lora_A.weight", ".lora_B.weight", ".dora_scale")
ANIMA_REFERENCE_METADATA_KEYS = ("anima.per_control_strength", "anima.control_strength_range")


def is_anima_reference_control_lora(keys: Iterable[str], metadata: Mapping[str, Any] | None) -> bool:
    """An Anima reference control-LoRA (CabalResearch's Scribble+Canny control LoRA, for
    Cosmos-Reference's ``kv_gating``): LoRA tensors only, and metadata naming its control training.
    Its tensor names are an ordinary LoRA's, so the metadata tells it apart."""

    if not metadata or not any(key in metadata for key in ANIMA_REFERENCE_METADATA_KEYS):
        return False
    keys = list(keys)
    return bool(keys) and all(key.endswith(ANIMA_REFERENCE_LORA_SUFFIXES) for key in keys)


def detect_dit_control_family(state_dict_or_keys: Mapping[str, Any] | Iterable[str]) -> str | None:
    """Classify a control checkpoint by tensor keys (without loading weights).

    Returns ``"qwen21"``, ``"zimage"``, ``"anima"``, or ``None`` (standard UNet).
    """

    if isinstance(state_dict_or_keys, Mapping):
        raw_keys = list(state_dict_or_keys.keys())
        tensors = state_dict_or_keys
    else:
        raw_keys = list(state_dict_or_keys)
        tensors = None

    keys = [_strip_key_prefix(k) for k in raw_keys]

    # Anima LLLite / Control-LoRA / VACE
    if any(
        k.startswith(("lllite_dit", "control_blocks.0.block.self_attn."))
        or k.endswith("control_embedder.proj.weight")
        or k == "control_embedder.proj.1.weight"
        for k in keys
    ):
        return "anima"

    # Z-Image-Turbo-Fun-Controlnet-Union as alibaba-pai releases it (VideoX-Fun
    # ``ZImageControlTransformer2DModel``): ``control_layers`` + ``control_noise_refiner``
    if any(k.startswith("control_layers.") for k in keys) and any(k.startswith(("control_all_x_embedder.", "control_noise_refiner.")) for k in keys):
        return "zimage"

    has_control_blocks = any(k.startswith("control_blocks.") for k in keys)
    if not has_control_blocks:
        return None

    # Qwen-Image-2.1 Fun ControlNet-Union signatures
    has_qwen_block = any(
        ".img_mlp." in k
        or ".img_norm1." in k
        or (".attn.to_q." in k and k.startswith("control_blocks."))
        or (".attn.norm_q." in k and k.startswith("control_blocks."))
        for k in keys
    )
    if has_qwen_block:
        return "qwen21"

    # Z-Image-Turbo Fun ControlNet-Union signatures (native NextDiT or Diffusers)
    has_zimage_block = any(
        ".feed_forward." in k
        or ".attention.qkv." in k
        or ".attention.to_q." in k
        or ".attention_norm1." in k
        or ".adaLN_modulation." in k
        or k.startswith(("control_all_x_embedder.", "control_x_embedder."))
        for k in keys
    )
    if has_zimage_block:
        return "zimage"

    # Fallback on control_img_in shape when tensors are available
    if tensors is not None:
        sd = strip_control_prefix(tensors)
        w = sd.get("control_img_in.weight")
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            if int(w.shape[1]) in (64, 129):
                return "qwen21"
            if int(w.shape[1]) in (16, 33, 64, 132):
                return "zimage"

    return None


def active_control_family() -> str:
    """Return the active loaded model's control family (``"anima"``, ``"qwen21"``,
    ``"zimage"``, or ``"unet"``)."""

    if bool(getattr(dynamic_args, "anima", False)):
        return "anima"
    if bool(getattr(dynamic_args, "qwen21", False)):
        return "qwen21"
    if bool(getattr(dynamic_args, "zimage", False)):
        return "zimage"
    try:
        import sys

        sd_models = sys.modules.get("modules.sd_models")
        sd_model = getattr(getattr(sd_models, "model_data", None), "sd_model", None) if sd_models else None
        if sd_model is not None:
            if getattr(sd_model, "is_anima_engine", False):
                return "anima"
            if getattr(sd_model, "is_qwen21_engine", False):
                return "qwen21"
            if getattr(sd_model, "is_zimage_engine", False) or type(sd_model).__name__ == "ZImage":
                return "zimage"
    except Exception:
        pass
    return "unet"


# endregion


# region Zero-gated control blocks & Fun ControlNet-Union modules


def _latent_mask(keep: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The Fun-Union mask channel (``keep``: 1 where the image is kept) at latent size, as VideoX-Fun's
    control pipelines build it (``pipeline_qwenimage21_control.py`` / ``pipeline_z_image_control.py``):
    a pixel is regenerated from an inpaint mask of 0.5 up, then ``nearest``. Bilinear (used before)
    marked a latent column the mask edge splits as kept while the masked image there was already grey,
    a mismatched input at every edge off the 8 px grid."""

    m = keep
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    m = (m.float() > 0.5).float()  # inpaint mask 0.5 (keep 0.5) is regenerated, as union_inpaint_inputs greys it
    if m.shape[-2:] != (h, w):
        m = F.interpolate(m, size=(h, w), mode="nearest")
    return m


class ZeroGatedControlBlock(nn.Module):
    """Wraps a DiT block with optional zero-initialized ``before_proj`` (block 0)
    and zero-initialized ``after_proj`` residual output gate."""

    def __init__(
        self,
        block: nn.Module,
        dim: int,
        block_id: int = 0,
        *,
        use_before_proj: bool = True,
        use_after_proj: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.block = block
        self.block_id = int(block_id)
        self.dim = int(dim)
        self.use_before_proj = bool(use_before_proj and block_id == 0)
        self.use_after_proj = bool(use_after_proj)
        if self.use_before_proj:
            self.before_proj = nn.Linear(dim, dim, bias=bias)
        if self.use_after_proj:
            self.after_proj = nn.Linear(dim, dim, bias=bias)

    def init_zero_weights(self) -> None:
        with torch.no_grad():
            if self.use_before_proj:
                self.before_proj.weight.zero_()
                if self.before_proj.bias is not None:
                    self.before_proj.bias.zero_()
            if self.use_after_proj:
                self.after_proj.weight.zero_()
                if self.after_proj.bias is not None:
                    self.after_proj.bias.zero_()

    def forward(self, c: torch.Tensor, x_base: torch.Tensor, *block_args, **block_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_before_proj:
            c = self.before_proj(c) + x_base
        c = self.block(c, *block_args, **block_kwargs)
        hint = self.after_proj(c) if self.use_after_proj else c
        return hint, c


def _control_block_indices(sd: Mapping[str, Any]) -> list[int]:
    return sorted({int(k.split(".")[1]) for k in sd if k.startswith("control_blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()})


def _normalize_control_block_sd(sd: Mapping[str, torch.Tensor], *, nested_block_key: str) -> dict[str, torch.Tensor]:
    """Accept both ``control_blocks.{i}.block.<sub...>`` and flat ``control_blocks.{i}.<sub...>``."""

    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not k.startswith("control_blocks."):
            out[k] = v
            continue
        parts = k.split(".", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            out[k] = v
            continue
        idx, tail = parts[1], parts[2]
        if tail.startswith(("before_proj.", "after_proj.", "block.")):
            out[k] = v
        elif tail.startswith(nested_block_key):
            out[f"control_blocks.{idx}.block.{tail}"] = v
        else:
            out[f"control_blocks.{idx}.block.{tail}"] = v
    return out


class Qwen21FunControlNet(nn.Module):
    """``Qwen-Image-2.1-Fun-Controlnet-Union`` branch.

    Default architecture: 16 even-layer zero-gated ``control_blocks`` targeting
    layers ``[0, 2, 4, ..., 30]`` of 32-layer Qwen-Image-2.1, with
    ``control_in_dim=129`` (64 control latent + 1 mask + 64 masked image latent).
    Also supports 64-channel structural-only checkpoints and custom layer counts.
    """

    family = "qwen21"

    def __init__(
        self,
        *,
        inner_dim: int = 4096,
        num_attention_heads: int = 32,
        attention_head_dim: int = 128,
        mlp_ratio: int = 3,
        fused_mlp: bool = False,
        control_in_dim: int = 129,
        latent_channels: int = 64,
        num_base_layers: int = 32,
        control_layers: list[int] | None = None,
        use_before_proj: bool = True,
        use_after_proj: bool = True,
        proj_bias: bool = False,
        img_in_bias: bool = False,
        control_context_scale: float = 1.0,
        eps: float = 1e-6,
        _device: torch.device | None = None,
        _dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.inner_dim = int(inner_dim)
        self.num_attention_heads = int(num_attention_heads)
        self.attention_head_dim = int(attention_head_dim)
        self.control_in_dim = int(control_in_dim)
        self.latent_channels = int(latent_channels)
        self.num_base_layers = int(num_base_layers)
        self.control_context_scale = float(control_context_scale)
        if control_layers is None:
            self.control_layers = list(range(0, self.num_base_layers, 2))
        else:
            self.control_layers = [int(i) for i in control_layers]

        with using_forge_operations(
            device=_device if _device is not None else torch.device("cpu"),
            dtype=_dtype if _dtype is not None else torch.float32,
            manual_cast_enabled=True,
        ):
            self.control_img_in = nn.Linear(self.control_in_dim, self.inner_dim, bias=img_in_bias)
            self.control_blocks = nn.ModuleList(
                [
                    ZeroGatedControlBlock(
                        QwenImage21TransformerBlock(
                            self.inner_dim,
                            self.num_attention_heads,
                            self.attention_head_dim,
                            mlp_ratio=mlp_ratio,
                            eps=eps,
                            fused_mlp=fused_mlp,
                        ),
                        dim=self.inner_dim,
                        block_id=i,
                        use_before_proj=use_before_proj,
                        use_after_proj=use_after_proj,
                        bias=proj_bias,
                    )
                    for i in range(len(self.control_layers))
                ]
            )

    def init_zero_weights(self) -> None:
        for cb in self.control_blocks:
            cb.init_zero_weights()

    @staticmethod
    def infer_config(state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        sd = _normalize_control_block_sd(strip_control_prefix(state_dict), nested_block_key="attn.")
        meta = metadata or {}

        img_in_w = sd.get("control_img_in.weight")
        if img_in_w is None:
            raise ValueError("Qwen21FunControlNet checkpoint is missing control_img_in.weight")
        inner_dim = int(img_in_w.shape[0])
        control_in_dim = int(img_in_w.shape[1])

        norm_q = sd.get("control_blocks.0.block.attn.norm_q.weight")
        head_dim = int(norm_q.shape[0]) if norm_q is not None else 128
        num_heads = max(1, inner_dim // head_dim)

        fused_mlp = "control_blocks.0.block.img_mlp.gate_up.weight" in sd
        if fused_mlp:
            mlp_ratio = max(1, int(sd["control_blocks.0.block.img_mlp.gate_up.weight"].shape[0]) // (2 * inner_dim))
        elif (proj_w := sd.get("control_blocks.0.block.img_mlp.proj.weight")) is not None:
            mlp_ratio = max(1, int(proj_w.shape[0]) // inner_dim)
        else:
            mlp_ratio = 3

        ctrl_indices = _control_block_indices(sd)
        if not ctrl_indices:
            raise ValueError("Qwen21FunControlNet checkpoint contains no control_blocks")
        n_ctrl = len(ctrl_indices)
        num_base_layers = int(meta.get("control_num_base_layers", max(32, n_ctrl * 2) if n_ctrl == 16 else n_ctrl * 2))
        if "control_layers" in meta:
            raw_layers = meta["control_layers"]
            if isinstance(raw_layers, str):
                control_layers = [int(x.strip()) for x in raw_layers.strip("[]").split(",") if x.strip()]
            else:
                control_layers = [int(x) for x in raw_layers]
        else:
            # Even layers [0, 2, 4, ..., 30] on 32-layer Qwen-Image-2.1
            step = max(1, num_base_layers // n_ctrl)
            control_layers = [i * step for i in range(n_ctrl)]

        latent_channels = (control_in_dim - 1) // 2 if control_in_dim % 2 == 1 and control_in_dim > 1 else control_in_dim
        use_before_proj = "control_blocks.0.before_proj.weight" in sd
        use_after_proj = "control_blocks.0.after_proj.weight" in sd
        proj_bias = "control_blocks.0.after_proj.bias" in sd or "control_blocks.0.before_proj.bias" in sd
        img_in_bias = "control_img_in.bias" in sd
        scale = float(meta.get("control_context_scale", 1.0))

        return {
            "inner_dim": inner_dim,
            "num_attention_heads": num_heads,
            "attention_head_dim": head_dim,
            "mlp_ratio": mlp_ratio,
            "fused_mlp": fused_mlp,
            "control_in_dim": control_in_dim,
            "latent_channels": latent_channels,
            "num_base_layers": num_base_layers,
            "control_layers": control_layers,
            "use_before_proj": use_before_proj,
            "use_after_proj": use_after_proj,
            "proj_bias": proj_bias,
            "img_in_bias": img_in_bias,
            "control_context_scale": scale,
        }

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> Qwen21FunControlNet:
        sd = _normalize_control_block_sd(strip_control_prefix(state_dict), nested_block_key="attn.")
        cfg = cls.infer_config(sd, metadata)
        dtype = next((v.dtype for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point()), torch.float32)
        model = cls(**cfg, _device=torch.device("meta"), _dtype=dtype)
        model.load_state_dict(sd, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def build_control_input(
        self,
        control_latent: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        masked_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble the ``(B, control_in_dim, H, W)`` control tensor.

        For ``control_in_dim == 129`` (``2 * latent_channels + 1``), concatenates
        ``[control_latent (64), mask (1), masked_latent (64)]``.
        """

        b, c, h, w = control_latent.shape
        if c == self.control_in_dim:
            return control_latent
        if self.control_in_dim == 2 * self.latent_channels + 1:
            if c != self.latent_channels:
                raise ValueError(f"Expected control_latent with {self.latent_channels} channels, got {c}")
            if mask is None:
                m = torch.zeros((b, 1, h, w), device=control_latent.device, dtype=control_latent.dtype)
            else:
                m = _latent_mask(mask, h, w)
                if m.shape[0] != b:
                    m = m[:1].expand(b, -1, -1, -1)
                m = m.to(device=control_latent.device, dtype=control_latent.dtype)
            if masked_latent is None:
                ml = torch.zeros_like(control_latent)
            else:
                ml = masked_latent
                if ml.shape[-2:] != (h, w):
                    ml = F.interpolate(ml.float(), size=(h, w), mode="bilinear", align_corners=False)
                if ml.shape[0] != b:
                    ml = ml[:1].expand(b, -1, -1, -1)
                ml = ml.to(device=control_latent.device, dtype=control_latent.dtype)
            return torch.cat([control_latent, m, ml], dim=1)
        raise ValueError(f"Control latent channels {c} incompatible with control_in_dim={self.control_in_dim}")

    def target_layers_for_dit(self, num_dit_layers: int) -> list[int]:
        if all(0 <= idx < num_dit_layers for idx in self.control_layers):
            return list(self.control_layers)
        n_ctrl = len(self.control_layers)
        step = max(1, num_dit_layers // max(1, n_ctrl))
        return [min(num_dit_layers - 1, i * step) for i in range(n_ctrl)]

    def forward(
        self,
        control_input: torch.Tensor,
        x_target_tokens: torch.Tensor,
        mod: tuple,
        pe_target: torch.Tensor,
        *,
        target_layers: list[int] | None = None,
    ) -> dict[int, torch.Tensor]:
        """Run the 16 even-layer control blocks and return ``{base_layer_idx: hint}``."""

        param = next(self.parameters())
        device, dtype = param.device, param.dtype

        ctrl_tokens = self.control_img_in(control_input.flatten(2).transpose(1, 2).to(device=device, dtype=dtype))
        x_base = x_target_tokens.to(device=device, dtype=dtype)
        pe = pe_target.to(device=device)

        # Normalize modulation rows to target-only (prefix_len=0 inside control branch)
        scale1, gate1, scale2, gate2, zero = mod
        t_mod = (
            (scale1[1].to(device=device, dtype=dtype), scale1[1].to(device=device, dtype=dtype)),
            (gate1[1].to(device=device, dtype=dtype), gate1[1].to(device=device, dtype=dtype)),
            (scale2[1].to(device=device, dtype=dtype), scale2[1].to(device=device, dtype=dtype)),
            (gate2[1].to(device=device, dtype=dtype), gate2[1].to(device=device, dtype=dtype)),
            zero.to(device=device, dtype=dtype),
        )

        layers = self.control_layers if target_layers is None else target_layers
        hints: dict[int, torch.Tensor] = {}
        c = ctrl_tokens
        for ctrl_idx, cb in enumerate(self.control_blocks):
            hint, c = cb(c, x_base, t_mod, pe, None, 0, {})
            base_idx = layers[ctrl_idx]
            if base_idx >= 0:
                hints[base_idx] = hint
        return hints

    def forward_joint(
        self,
        control_input: torch.Tensor,
        x_joint: torch.Tensor,
        mod: tuple,
        pe: torch.Tensor,
        attn_fn,
        prefix_len: int,
        *,
        target_layers: list[int] | None = None,
    ) -> dict[int, torch.Tensor]:
        """The control chain over the whole joint stream, as VideoX-Fun's
        ``QwenImage21ControlTransformer2DModel`` runs it (its pipeline turns the prefix KV cache off
        under control): the control tokens sit at the target positions and zeros at the prefix
        (text / reference) positions, ``before_proj`` merges the base stream in at block 0, every
        block attends over the prefix with the base blocks' own modulation rows and block-causal
        attention, and each ``{base_layer_idx: hint}`` spans the whole joint stream."""

        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        x = x_joint.to(device=device, dtype=dtype)
        ctrl_tokens = self.control_img_in(control_input.flatten(2).transpose(1, 2).to(device=device, dtype=dtype))
        c = torch.zeros_like(x)
        c[:, prefix_len:] = ctrl_tokens
        pe = pe.to(device=device)

        def cast(rows):
            return tuple(r.to(device=device, dtype=dtype) for r in rows)

        scale1, gate1, scale2, gate2, zero = mod
        j_mod = (cast(scale1), cast(gate1), cast(scale2), cast(gate2), zero.to(device=device, dtype=dtype))

        layers = self.control_layers if target_layers is None else target_layers
        hints: dict[int, torch.Tensor] = {}
        for ctrl_idx, cb in enumerate(self.control_blocks):
            hint, c = cb(c, x, j_mod, pe, attn_fn, prefix_len, {})
            base_idx = layers[ctrl_idx]
            if base_idx >= 0:
                hints[base_idx] = hint
        return hints


def normalize_zimage_control_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize Diffusers/Fun ``Z-Image-Turbo-Fun-Controlnet-Union`` keys to
    :class:`ZImageFunControlNet` layout (including fusing ``to_q/to_k/to_v`` -> ``qkv``)."""

    raw = strip_control_prefix(state_dict)
    out: dict[str, torch.Tensor] = {}
    skip: set[str] = set()

    for k, v in raw.items():
        if k in skip:
            continue
        nk = k
        if nk.startswith("control_all_x_embedder.2-1."):
            nk = "control_img_in." + nk[len("control_all_x_embedder.2-1.") :]
        elif nk.startswith("control_x_embedder."):
            nk = "control_img_in." + nk[len("control_x_embedder.") :]

        if ".attention.to_q." in nk:
            k_key = k.replace(".attention.to_q.", ".attention.to_k.")
            v_key = k.replace(".attention.to_q.", ".attention.to_v.")
            if k_key in raw and v_key in raw:
                skip.add(k_key)
                skip.add(v_key)
                nk = nk.replace(".attention.to_q.", ".attention.qkv.")
                v = torch.cat([v, raw[k_key], raw[v_key]], dim=0)
        elif ".attention.to_k." in nk or ".attention.to_v." in nk:
            q_key = k.replace(".attention.to_k.", ".attention.to_q.").replace(".attention.to_v.", ".attention.to_q.")
            if q_key in raw:
                continue
        elif ".attention.to_out.0." in nk:
            nk = nk.replace(".attention.to_out.0.", ".attention.out.")
        elif ".attention.norm_q." in nk:
            nk = nk.replace(".attention.norm_q.", ".attention.q_norm.")
        elif ".attention.norm_k." in nk:
            nk = nk.replace(".attention.norm_k.", ".attention.k_norm.")

        out[nk] = v

    return _normalize_control_block_sd(out, nested_block_key="attention.")


class ZImageFunControlNet(nn.Module):
    """``Z-Image-Turbo-Fun-Controlnet-Union`` branch for ``NextDiT`` (Z-Image)."""

    family = "zimage"

    def __init__(
        self,
        *,
        dim: int = 3840,
        n_heads: int = 30,
        n_kv_heads: int | None = None,
        multiple_of: int = 256,
        ffn_dim_multiplier: float = 8.0 / 3.0,
        norm_eps: float = 1e-5,
        qk_norm: bool = True,
        patch_size: int = 2,
        control_in_dim: int = 64,
        latent_channels: int = 16,
        num_base_layers: int = 30,
        control_layers: list[int] | None = None,
        use_before_proj: bool = True,
        use_after_proj: bool = True,
        proj_bias: bool = True,
        control_context_scale: float = 1.0,
        _device: torch.device | None = None,
        _dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.patch_size = int(patch_size)
        self.control_in_dim = int(control_in_dim)
        self.latent_channels = int(latent_channels)
        self.num_base_layers = int(num_base_layers)
        self.control_context_scale = float(control_context_scale)
        if control_layers is None:
            self.control_layers = list(range(0, self.num_base_layers, 2))
        else:
            self.control_layers = [int(i) for i in control_layers]

        with using_forge_operations(
            device=_device if _device is not None else torch.device("cpu"),
            dtype=_dtype if _dtype is not None else torch.float32,
            manual_cast_enabled=True,
        ):
            self.control_img_in = nn.Linear(self.control_in_dim, self.dim, bias=True)
            self.control_blocks = nn.ModuleList(
                [
                    ZeroGatedControlBlock(
                        JointTransformerBlock(
                            layer_id=i,
                            dim=self.dim,
                            n_heads=self.n_heads,
                            n_kv_heads=n_kv_heads,
                            multiple_of=multiple_of,
                            ffn_dim_multiplier=ffn_dim_multiplier,
                            norm_eps=norm_eps,
                            qk_norm=qk_norm,
                            modulation=True,
                            z_image_modulation=True,
                        ),
                        dim=self.dim,
                        block_id=i,
                        use_before_proj=use_before_proj,
                        use_after_proj=use_after_proj,
                        bias=proj_bias,
                    )
                    for i in range(len(self.control_layers))
                ]
            )

    def init_zero_weights(self) -> None:
        for cb in self.control_blocks:
            cb.init_zero_weights()

    @staticmethod
    def infer_config(state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        sd = normalize_zimage_control_state_dict(state_dict)
        meta = metadata or {}

        img_in_w = sd.get("control_img_in.weight")
        if img_in_w is None:
            raise ValueError("ZImageFunControlNet checkpoint is missing control_img_in.weight")
        dim = int(img_in_w.shape[0])
        control_in_dim = int(img_in_w.shape[1])

        qk_norm = "control_blocks.0.block.attention.q_norm.weight" in sd
        if qk_norm:
            head_dim = int(sd["control_blocks.0.block.attention.q_norm.weight"].shape[0])
            n_heads = max(1, dim // head_dim)
        else:
            n_heads = max(1, dim // 128)

        w1 = sd.get("control_blocks.0.block.feed_forward.w1.weight")
        if w1 is not None:
            ffn_hidden = int(w1.shape[0])
            ffn_dim_multiplier = float(ffn_hidden) / float(dim)
            multiple_of = 1
        else:
            ffn_dim_multiplier = 8.0 / 3.0
            multiple_of = 256

        patch_size = int(meta.get("control_patch_size", 2))
        per_patch = control_in_dim // max(1, patch_size * patch_size)
        latent_channels = (per_patch - 1) // 2 if per_patch % 2 == 1 and per_patch > 1 else per_patch

        ctrl_indices = _control_block_indices(sd)
        if not ctrl_indices:
            raise ValueError("ZImageFunControlNet checkpoint contains no control_blocks")
        n_ctrl = len(ctrl_indices)
        num_base_layers = int(meta.get("control_num_base_layers", max(30, n_ctrl * 2) if n_ctrl == 15 else n_ctrl * 2))
        if "control_layers" in meta:
            raw_layers = meta["control_layers"]
            if isinstance(raw_layers, str):
                control_layers = [int(x.strip()) for x in raw_layers.strip("[]").split(",") if x.strip()]
            else:
                control_layers = [int(x) for x in raw_layers]
        else:
            step = max(1, num_base_layers // n_ctrl)
            control_layers = [i * step for i in range(n_ctrl)]

        use_before_proj = "control_blocks.0.before_proj.weight" in sd
        use_after_proj = "control_blocks.0.after_proj.weight" in sd
        proj_bias = "control_blocks.0.after_proj.bias" in sd or "control_blocks.0.before_proj.bias" in sd

        return {
            "dim": dim,
            "n_heads": n_heads,
            "multiple_of": multiple_of,
            "ffn_dim_multiplier": ffn_dim_multiplier,
            "qk_norm": qk_norm,
            "patch_size": patch_size,
            "control_in_dim": control_in_dim,
            "latent_channels": latent_channels,
            "num_base_layers": num_base_layers,
            "control_layers": control_layers,
            "use_before_proj": use_before_proj,
            "use_after_proj": use_after_proj,
            "proj_bias": proj_bias,
            "control_context_scale": float(meta.get("control_context_scale", 1.0)),
        }

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> ZImageFunControlNet:
        sd = normalize_zimage_control_state_dict(state_dict)
        cfg = cls.infer_config(sd, metadata)
        dtype = next((v.dtype for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point()), torch.float32)
        model = cls(**cfg, _device=torch.device("meta"), _dtype=dtype)
        model.load_state_dict(sd, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def build_control_input(
        self,
        control_latent: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        masked_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble & patchify ``(B, C, H, W)`` into ``(B, H_tok*W_tok, control_in_dim)``."""

        p = self.patch_size
        ctrl = pad_to_patch_size(control_latent, (p, p))
        b, c, h, w = ctrl.shape
        per_patch_expected = self.control_in_dim // (p * p)
        if c == per_patch_expected:
            combined = ctrl
        elif per_patch_expected == 2 * self.latent_channels + 1 and c == self.latent_channels:
            if mask is None:
                m = torch.zeros((b, 1, h, w), device=ctrl.device, dtype=ctrl.dtype)
            else:
                m = _latent_mask(mask, h, w)
                if m.shape[0] != b:
                    m = m[:1].expand(b, -1, -1, -1)
                m = m.to(device=ctrl.device, dtype=ctrl.dtype)
            if masked_latent is None:
                ml = torch.zeros_like(ctrl)
            else:
                ml = pad_to_patch_size(masked_latent, (p, p))
                if ml.shape[-2:] != (h, w):
                    ml = F.interpolate(ml.float(), size=(h, w), mode="bilinear", align_corners=False)
                if ml.shape[0] != b:
                    ml = ml[:1].expand(b, -1, -1, -1)
                ml = ml.to(device=ctrl.device, dtype=ctrl.dtype)
            combined = torch.cat([ctrl, m, ml], dim=1)
        else:
            raise ValueError(f"Z-Image control channels {c} incompatible with control_in_dim={self.control_in_dim} (patch_size={p})")

        return combined.view(b, combined.shape[1], h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2)

    def target_layers_for_dit(self, num_dit_layers: int) -> list[int]:
        if all(0 <= idx < num_dit_layers for idx in self.control_layers):
            return list(self.control_layers)
        n_ctrl = len(self.control_layers)
        step = max(1, num_dit_layers // max(1, n_ctrl))
        return [min(num_dit_layers - 1, i * step) for i in range(n_ctrl)]

    def forward(
        self,
        control_patches: torch.Tensor,
        x_image_tokens: torch.Tensor,
        freqs_cis_img: torch.Tensor,
        adaln_input: torch.Tensor,
        *,
        target_layers: list[int] | None = None,
    ) -> dict[int, torch.Tensor]:
        param = next(self.parameters())
        device, dtype = param.device, param.dtype

        c = self.control_img_in(control_patches.to(device=device, dtype=dtype))
        x_base = x_image_tokens.to(device=device, dtype=dtype)
        freqs = freqs_cis_img.to(device=device, dtype=dtype)
        adaln = adaln_input.to(device=device, dtype=dtype)

        layers = self.control_layers if target_layers is None else target_layers
        hints: dict[int, torch.Tensor] = {}
        for ctrl_idx, cb in enumerate(self.control_blocks):
            hint, c = cb(c, x_base, None, freqs, adaln, transformer_options={})
            base_idx = layers[ctrl_idx]
            if base_idx >= 0:
                hints[base_idx] = hint
        return hints


class _VXControlBlock(JointTransformerBlock):
    """A VideoX-Fun ``ZImageControlTransformerBlock``: a Z-Image block whose first instance
    (``block_id == 0``) merges the control stream into the base stream through ``before_proj``,
    and which emits ``after_proj(c)`` as the hint (``gated``); a plain block when not gated
    (the 1.0 ``control_noise_refiner``)."""

    def __init__(self, block_id: int, gated: bool, **kwargs) -> None:
        super().__init__(**kwargs)
        self.block_id = int(block_id)
        self.gated = bool(gated)
        if self.gated:
            if self.block_id == 0:
                self.before_proj = nn.Linear(self.dim, self.dim, bias=True)
            self.after_proj = nn.Linear(self.dim, self.dim, bias=True)


class ZImageFunVXControlNet(nn.Module):
    """``Z-Image-Turbo-Fun-Controlnet-Union`` as alibaba-pai releases it (1.0, 2.0/2.1, 2.1-lite).

    Port of VideoX-Fun ``ZImageControlTransformer2DModel``: the control latent (16 ch, or 33 =
    control + mask + masked image) goes through ``control_all_x_embedder`` and the two
    ``control_noise_refiner`` blocks (2.x: zero-gated, adding hints to the base ``noise_refiner``),
    is joined with the refined caption tokens, and runs the ``control_layers`` chain whose
    ``after_proj`` outputs are added after the base layers ``control_layers_places``."""

    family = "zimage"

    def __init__(
        self,
        *,
        dim: int = 3840,
        n_heads: int = 30,
        multiple_of: int = 256,
        ffn_dim_multiplier: float = 8.0 / 3.0,
        norm_eps: float = 1e-5,
        qk_norm: bool = True,
        patch_size: int = 2,
        control_in_dim: int = 64,
        latent_channels: int = 16,
        n_control_layers: int = 6,
        n_refiner_layers: int = 2,
        refiner_gated: bool = False,
        num_base_layers: int = 30,
        control_layers: list[int] | None = None,
        control_context_scale: float = 1.0,
        _device: torch.device | None = None,
        _dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.patch_size = int(patch_size)
        self.control_in_dim = int(control_in_dim)
        self.latent_channels = int(latent_channels)
        self.num_base_layers = int(num_base_layers)
        self.refiner_gated = bool(refiner_gated)
        self.control_context_scale = float(control_context_scale)
        if control_layers is None:
            # VideoX-Fun configs: 6 -> [0, 5, ..., 25], 15 -> [0, 2, ..., 28], 3 (lite) -> [0, 10, 20]
            step = max(1, self.num_base_layers // max(1, int(n_control_layers)))
            control_layers = [i * step for i in range(int(n_control_layers))]
        self.control_layers = [int(i) for i in control_layers]

        block_kwargs = {"dim": self.dim, "n_heads": int(n_heads), "n_kv_heads": int(n_heads), "multiple_of": int(multiple_of), "ffn_dim_multiplier": ffn_dim_multiplier, "norm_eps": norm_eps, "qk_norm": qk_norm, "modulation": True, "z_image_modulation": True}
        with using_forge_operations(
            device=_device if _device is not None else torch.device("cpu"),
            dtype=_dtype if _dtype is not None else torch.float32,
            manual_cast_enabled=True,
        ):
            self.control_img_in = nn.Linear(self.control_in_dim, self.dim, bias=True)
            self.control_noise_refiner = nn.ModuleList([_VXControlBlock(i, self.refiner_gated, layer_id=1000 + i, **block_kwargs) for i in range(int(n_refiner_layers))])
            self.control_layers_blocks = nn.ModuleList([_VXControlBlock(i, True, layer_id=place, **block_kwargs) for i, place in enumerate(self.control_layers)])

    @staticmethod
    def normalize_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sd = normalize_zimage_control_state_dict(state_dict)
        return {("control_layers_blocks." + k[len("control_layers.") :]) if k.startswith("control_layers.") else k: v for k, v in sd.items()}

    @classmethod
    def infer_config(cls, state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        sd = cls.normalize_state_dict(state_dict)
        meta = metadata or {}
        img_in_w = sd.get("control_img_in.weight")
        if img_in_w is None:
            raise ValueError("Z-Image Fun ControlNet-Union checkpoint is missing control_all_x_embedder")
        dim, control_in_dim = int(img_in_w.shape[0]), int(img_in_w.shape[1])
        q_norm = sd.get("control_layers_blocks.0.attention.q_norm.weight")
        n_heads = max(1, dim // (int(q_norm.shape[0]) if q_norm is not None else 128))
        w1 = sd.get("control_layers_blocks.0.feed_forward.w1.weight")
        hidden = int(w1.shape[0]) if w1 is not None else dim * 8 // 3
        patch_size = int(meta.get("control_patch_size", 2))
        per_patch = control_in_dim // max(1, patch_size * patch_size)
        latent_channels = (per_patch - 1) // 2 if per_patch % 2 == 1 and per_patch > 1 else per_patch
        n_ctrl = len({int(k.split(".")[1]) for k in sd if k.startswith("control_layers_blocks.")})
        n_ref = len({int(k.split(".")[1]) for k in sd if k.startswith("control_noise_refiner.")})
        control_layers = None
        if "control_layers" in meta:
            raw = meta["control_layers"]
            control_layers = [int(x.strip()) for x in raw.strip("[]").split(",") if x.strip()] if isinstance(raw, str) else [int(x) for x in raw]
        return {
            "dim": dim,
            "n_heads": n_heads,
            "multiple_of": 256 if hidden % 256 == 0 else 1,
            "ffn_dim_multiplier": hidden / dim,
            "qk_norm": q_norm is not None,
            "patch_size": patch_size,
            "control_in_dim": control_in_dim,
            "latent_channels": latent_channels,
            "n_control_layers": n_ctrl,
            "n_refiner_layers": n_ref,
            "refiner_gated": "control_noise_refiner.0.before_proj.weight" in sd,
            "num_base_layers": int(meta.get("control_num_base_layers", 30)),
            "control_layers": control_layers,
            "control_context_scale": float(meta.get("control_context_scale", 1.0)),
        }

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> ZImageFunVXControlNet:
        sd = cls.normalize_state_dict(state_dict)
        cfg = cls.infer_config(state_dict, metadata)
        dtype = next((v.dtype for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point()), torch.float32)
        model = cls(**cfg, _device=torch.device("meta"), _dtype=dtype)
        model.load_state_dict(sd, strict=True, assign=True)
        return model.eval().requires_grad_(False)

    def build_control_input(self, control_latent: torch.Tensor, *, mask: torch.Tensor | None = None, masked_latent: torch.Tensor | None = None) -> torch.Tensor:
        # VideoX-Fun's mask channel is 1 where the image is kept (1 - inpaint mask)
        keep = None if mask is None else 1.0 - mask.float()
        return ZImageFunControlNet.build_control_input(self, control_latent, mask=keep, masked_latent=masked_latent)

    def target_layers_for_dit(self, num_dit_layers: int) -> list[int]:
        return [i for i in self.control_layers if 0 <= i < num_dit_layers]

    def _param(self) -> torch.Tensor:
        return next(self.parameters())

    def refine(self, ctrl_tokens: torch.Tensor, x_img: torch.Tensor, freqs_img: torch.Tensor, adaln: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The control_noise_refiner chain: (refined control tokens, hints for the base noise_refiner)."""

        param = self._param()
        c = ctrl_tokens.to(device=param.device, dtype=param.dtype)
        x = x_img.to(device=param.device, dtype=param.dtype)
        freqs = freqs_img.to(device=param.device)
        t = adaln.to(device=param.device, dtype=param.dtype)
        hints: list[torch.Tensor] = []
        for block in self.control_noise_refiner:
            if block.gated and block.block_id == 0:
                c = block.before_proj(c) + x
            c = block(c, None, freqs, t)
            if block.gated:
                hints.append(block.after_proj(c))
        return c, hints

    def layer_hints(self, c: torch.Tensor, x: torch.Tensor, x_mask, freqs: torch.Tensor, adaln: torch.Tensor) -> list[torch.Tensor]:
        param = self._param()
        c = c.to(device=param.device, dtype=param.dtype)
        x = x.to(device=param.device, dtype=param.dtype)
        freqs = freqs.to(device=param.device)
        t = adaln.to(device=param.device, dtype=param.dtype)
        hints: list[torch.Tensor] = []
        for block in self.control_layers_blocks:
            if block.block_id == 0:
                c = block.before_proj(c) + x
            c = block(c, x_mask, freqs, t)
            hints.append(block.after_proj(c))
        return hints


# endregion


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
        if ckpt_path and os.path.isfile(ckpt_path) and str(ckpt_path).lower().endswith((".safetensors", ".sft")):
            try:
                _, raw_meta = load_torch_file(ckpt_path, return_metadata=True)
                metadata = dict(raw_meta or {})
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
        from modules import spectrum_force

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

        if (self.start_percent > 0.0 or self.end_percent < 1.0) and hasattr(unet, "model_options"):
            unet = unet.clone() if hasattr(unet, "clone") else unet
            predictor = getattr(getattr(unet, "model", None), "predictor", None)
            if predictor is not None and hasattr(predictor, "percent_to_sigma"):
                reason = spectrum_force.sigma_window(predictor.percent_to_sigma(self.start_percent), predictor.percent_to_sigma(self.end_percent))
            else:
                reason = f"dit_control_union_{self.family}"
            spectrum_force.request(unet, reason)
            objects.unet = unet

        if mask is not None and getattr(process, "inpainting_mask_invert", False):
            mask = 1.0 - mask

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

        if self._patch is not None:
            self._patch.detach()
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
