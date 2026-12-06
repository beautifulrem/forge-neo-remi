"""DiT Fun ControlNet-Union architectures and checkpoint family classifiers.

Split from :mod:`backend.nn.dit_control_patch` so the model definitions and
weight normalizers stay cleanly separated from the forward-hook patcher:

- :func:`detect_dit_control_family` / :func:`active_control_family` — key-only
  family classifier used by ControlNet UI model filtering;
- :class:`ZeroGatedControlBlock` — zero-gated residual DiT control block;
- :class:`Qwen21FunControlNet` — ``Qwen-Image-2.1-Fun-Controlnet-Union``;
- :class:`ZImageFunControlNet` — ``Z-Image-Turbo-Fun-Controlnet-Union``;
- :class:`ZImageFunVXControlNet` — alibaba-pai VideoX-Fun ``ZImageControlTransformer2DModel``.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.args import dynamic_args
from backend.nn.lumina import JointTransformerBlock
from backend.nn.qwen21 import QwenImage21TransformerBlock
from backend.operations import using_forge_operations
from backend.utils import pad_to_patch_size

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


def _normalize_control_block_sd(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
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
        out[k if tail.startswith(("before_proj.", "after_proj.", "block.")) else f"control_blocks.{idx}.block.{tail}"] = v
    return out


def _parse_control_layers(meta: Mapping[str, Any], *, n_ctrl: int, num_base_layers: int) -> list[int]:
    if "control_layers" in meta:
        raw = meta["control_layers"]
        if isinstance(raw, str):
            return [int(x.strip()) for x in raw.strip("[]").split(",") if x.strip()]
        return [int(x) for x in raw]
    step = max(1, num_base_layers // max(1, n_ctrl))
    return [i * step for i in range(n_ctrl)]


def _assemble_inpaint_control(
    ctrl: torch.Tensor,
    *,
    mask: torch.Tensor | None,
    masked_latent: torch.Tensor | None,
    patch_size: int | None = None,
) -> torch.Tensor:
    b, _c, h, w = ctrl.shape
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
        ml = pad_to_patch_size(masked_latent, (patch_size, patch_size)) if patch_size is not None else masked_latent
        if ml.shape[-2:] != (h, w):
            ml = F.interpolate(ml.float(), size=(h, w), mode="bilinear", align_corners=False)
        if ml.shape[0] != b:
            ml = ml[:1].expand(b, -1, -1, -1)
        ml = ml.to(device=ctrl.device, dtype=ctrl.dtype)
    return torch.cat([ctrl, m, ml], dim=1)


def _target_layers_for_dit(control_layers: list[int], num_dit_layers: int) -> list[int]:
    if all(0 <= idx < num_dit_layers for idx in control_layers):
        return list(control_layers)
    n_ctrl = len(control_layers)
    step = max(1, num_dit_layers // max(1, n_ctrl))
    return [min(num_dit_layers - 1, i * step) for i in range(n_ctrl)]


def _instantiate_from_normalized_sd(cls, sd: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None):
    cfg = cls.infer_config(sd, metadata)
    dtype = next((v.dtype for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point()), torch.float32)
    model = cls(**cfg, _device=torch.device("meta"), _dtype=dtype)
    model.load_state_dict(sd, strict=True, assign=True)
    return model.eval().requires_grad_(False)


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
        sd = _normalize_control_block_sd(strip_control_prefix(state_dict))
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
        control_layers = _parse_control_layers(meta, n_ctrl=n_ctrl, num_base_layers=num_base_layers)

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
        sd = _normalize_control_block_sd(strip_control_prefix(state_dict))
        return _instantiate_from_normalized_sd(cls, sd, metadata)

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

        c = control_latent.shape[1]
        if c == self.control_in_dim:
            return control_latent
        if self.control_in_dim == 2 * self.latent_channels + 1:
            if c != self.latent_channels:
                raise ValueError(f"Expected control_latent with {self.latent_channels} channels, got {c}")
            return _assemble_inpaint_control(control_latent, mask=mask, masked_latent=masked_latent)
        raise ValueError(f"Control latent channels {c} incompatible with control_in_dim={self.control_in_dim}")

    def target_layers_for_dit(self, num_dit_layers: int) -> list[int]:
        return _target_layers_for_dit(self.control_layers, num_dit_layers)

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

    return _normalize_control_block_sd(out)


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
        control_layers = _parse_control_layers(meta, n_ctrl=n_ctrl, num_base_layers=num_base_layers)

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
        return _instantiate_from_normalized_sd(cls, normalize_zimage_control_state_dict(state_dict), metadata)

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
            combined = _assemble_inpaint_control(ctrl, mask=mask, masked_latent=masked_latent, patch_size=p)
        else:
            raise ValueError(f"Z-Image control channels {c} incompatible with control_in_dim={self.control_in_dim} (patch_size={p})")

        return combined.view(b, combined.shape[1], h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2)

    def target_layers_for_dit(self, num_dit_layers: int) -> list[int]:
        return _target_layers_for_dit(self.control_layers, num_dit_layers)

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
        num_base_layers = int(meta.get("control_num_base_layers", 30))
        control_layers = _parse_control_layers(meta, n_ctrl=n_ctrl, num_base_layers=num_base_layers) if "control_layers" in meta else None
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
            "num_base_layers": num_base_layers,
            "control_layers": control_layers,
            "control_context_scale": float(meta.get("control_context_scale", 1.0)),
        }

    @classmethod
    def from_state_dict(cls, state_dict: Mapping[str, torch.Tensor], metadata: Mapping[str, Any] | None = None) -> ZImageFunVXControlNet:
        return _instantiate_from_normalized_sd(cls, cls.normalize_state_dict(state_dict), metadata)

    def build_control_input(self, control_latent: torch.Tensor, *, mask: torch.Tensor | None = None, masked_latent: torch.Tensor | None = None) -> torch.Tensor:
        # VideoX-Fun's mask channel is 1 where the image is kept (1 - inpaint mask)
        keep = None if mask is None else 1.0 - mask.float()
        return ZImageFunControlNet.build_control_input(self, control_latent, mask=keep, masked_latent=masked_latent)

    def target_layers_for_dit(self, num_dit_layers: int) -> list[int]:
        return [i for i in self.control_layers if 0 <= i < num_dit_layers]

    def _param(self) -> torch.Tensor:
        return next(self.parameters())

    def _run_vx_blocks(
        self,
        blocks: nn.ModuleList,
        c: torch.Tensor,
        x: torch.Tensor,
        x_mask,
        freqs: torch.Tensor,
        adaln: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        param = self._param()
        c = c.to(device=param.device, dtype=param.dtype)
        x = x.to(device=param.device, dtype=param.dtype)
        freqs = freqs.to(device=param.device)
        t = adaln.to(device=param.device, dtype=param.dtype)
        hints: list[torch.Tensor] = []
        for block in blocks:
            if block.gated and block.block_id == 0:
                c = block.before_proj(c) + x
            c = block(c, x_mask, freqs, t)
            if block.gated:
                hints.append(block.after_proj(c))
        return c, hints

    def refine(self, ctrl_tokens: torch.Tensor, x_img: torch.Tensor, freqs_img: torch.Tensor, adaln: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The control_noise_refiner chain: (refined control tokens, hints for the base noise_refiner)."""

        return self._run_vx_blocks(self.control_noise_refiner, ctrl_tokens, x_img, None, freqs_img, adaln)

    def layer_hints(self, c: torch.Tensor, x: torch.Tensor, x_mask, freqs: torch.Tensor, adaln: torch.Tensor) -> list[torch.Tensor]:
        _, hints = self._run_vx_blocks(self.control_layers_blocks, c, x, x_mask, freqs, adaln)
        return hints


# endregion
