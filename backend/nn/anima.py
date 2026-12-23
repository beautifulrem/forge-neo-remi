# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/anima.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/predict2.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/position_embedding.py

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# References: https://github.com/nvidia-cosmos/cosmos-predict2

import math
import os
from typing import Callable, Optional

import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn
from torchvision.transforms import InterpolationMode, functional

from backend.args import dynamic_args
from backend.attention import attention_function
from backend.memory_management import is_device_mps
from backend.nn import _anima_kv_cache, _mps_kernels, anima_layout
from backend.nn.anima_attention import ANIMA_ATTENTION_MODIFIERS, ANIMA_PROJECT_KV, run_anima_attention
from backend.operations import (
    main_stream_worker,
    scaled_dot_product_attention,
    weights_manual_cast,
)
from backend.quant_ops import ck
from backend.utils import pad_to_patch_size

# Expanded Anima depths (2.9B, 3.8B): see backend.nn.anima_layout
BLOCK_MAPPINGS = anima_layout.BLOCK_MAPPINGS


_FUSED_ADALN_BACKENDS: dict[tuple, bool] = {}
_CUDA_ADALN_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_CUDA_ROPE_DTYPES = (torch.float16, torch.bfloat16)


def _direct_cuda_ck_backend(func_name: str):
    """Return comfy-kitchen's CUDA backend module when eager direct dispatch is valid.

    Bypasses per-call ``torch.library.custom_op`` boxing and ``BackendRegistry``
    constraint scans while honoring ``use_backend``, ``disable_backend``,
    ``set_backend_priority``, autograd, ``torch.compile``, torch-function modes,
    and ``REMI_CK_DIRECT_DISPATCH=0``.
    """
    if os.environ.get("REMI_CK_DIRECT_DISPATCH", "1") == "0":
        return None
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or torch._C._is_torch_function_mode_enabled():
        return None
    reg = getattr(ck, "registry", None)
    if reg is None or getattr(getattr(reg, "_thread_local", None), "backend_override", None) is not None:
        return None
    priority = getattr(reg, "_priority", None)
    capabilities = getattr(reg, "_capabilities", None)
    backends = getattr(reg, "_backends", None)
    if priority is None or capabilities is None or backends is None or not reg.is_available("cuda"):
        return None
    for name in priority:
        if reg.is_available(name) and func_name in capabilities.get(name, ()):
            if name != "cuda":
                return None
            constraints = reg.get_constraints("cuda", func_name)
            min_cc = getattr(constraints, "min_compute_capability", None)
            cc = getattr(reg, "_compute_capability", None)
            if min_cc is not None and (cc is None or cc < min_cc):
                return None
            return backends.get("cuda")
    return None


def _try_direct_cuda_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> Optional[torch.Tensor]:
    if type(x) is not torch.Tensor or type(scale) is not torch.Tensor or type(shift) is not torch.Tensor:
        return None
    if x.ndim < 1 or x.numel() == 0 or x.device.type != "cuda" or scale.device != x.device or shift.device != x.device:
        return None
    if x.dtype not in _CUDA_ADALN_DTYPES or scale.dtype not in _CUDA_ADALN_DTYPES or shift.dtype not in _CUDA_ADALN_DTYPES:
        return None
    cuda_backend = _direct_cuda_ck_backend("adaln")
    fn = getattr(cuda_backend, "adaln", None)
    return None if fn is None else fn(x, scale, shift, eps)


def _cuda_rms_rope_tensors_valid(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_emb: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
) -> bool:
    if any(type(t) is not torch.Tensor for t in (q, k, rope_emb, q_scale, k_scale)):
        return False
    dev = q.device
    if dev.type != "cuda" or k.device != dev or rope_emb.device != dev or q_scale.device != dev or k_scale.device != dev:
        return False
    if q.dtype not in _CUDA_ROPE_DTYPES or k.dtype != q.dtype:
        return False
    return rope_emb.dtype in _CUDA_ADALN_DTYPES and q_scale.dtype in _CUDA_ADALN_DTYPES and k_scale.dtype == q_scale.dtype


def _cuda_rms_rope_shapes_valid(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_emb: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
) -> bool:
    if q.ndim != 4 or q.numel() == 0 or q.shape != k.shape or rope_emb.ndim != 6:
        return False
    head_dim = q.shape[3]
    if head_dim < 32 or (head_dim & 31) != 0:
        return False
    if q_scale.ndim != 1 or q_scale.numel() != head_dim or k_scale.ndim != 1 or k_scale.numel() != head_dim:
        return False
    if rope_emb.shape[3:] != (head_dim >> 1, 2, 2) or rope_emb.shape[0] not in (1, q.shape[0]):
        return False
    return (rope_emb.shape[1] == 1 and rope_emb.shape[2] in (1, q.shape[2])) or (rope_emb.shape[1] in (1, q.shape[1]) and rope_emb.shape[2] == 1)


def _try_direct_cuda_rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_emb: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    eps: float,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    k_scale_eff = q_scale if k_scale is None else k_scale
    if not _cuda_rms_rope_tensors_valid(q, k, rope_emb, q_scale, k_scale_eff):
        return None
    if not _cuda_rms_rope_shapes_valid(q, k, rope_emb, q_scale, k_scale_eff):
        return None
    cuda_backend = _direct_cuda_ck_backend("rms_rope_split_half")
    ext = getattr(cuda_backend, "_C", None)
    fn = getattr(cuda_backend, "rms_rope_split_half", None)
    if fn is None or ext is None or not hasattr(ext, "rms_rope"):
        return None
    return fn(q, k, rope_emb, q_scale, k_scale_eff, eps)


def fit_reference(ref: torch.Tensor, size) -> torch.Tensor:
    """A ``(B, C, T, H, W)`` reference latent resized to the ``(H, W)`` of the
    latent it is stacked with (area when shrinking, bilinear when growing)."""

    size = tuple(size)
    if tuple(ref.shape[-2:]) == size:
        return ref
    b, c, t = ref.shape[:3]
    flat = ref.reshape(b, c * t, *ref.shape[-2:]).float()
    if size[0] <= ref.shape[-2] and size[1] <= ref.shape[-1]:
        flat = torch.nn.functional.interpolate(flat, size=size, mode="area")
    else:
        flat = torch.nn.functional.interpolate(flat, size=size, mode="bilinear", align_corners=False)
    return flat.reshape(b, c, t, *size).to(ref.dtype)


def _has_fused_adaln(x: torch.Tensor) -> bool:
    """Whether comfy-kitchen runs ``adaln`` on a real kernel (CUDA / Triton) for ``x``;
    its eager fallback is one kernel slower than ``addcmul``"""
    key = (x.device, x.dtype)
    if (fused := _FUSED_ADALN_BACKENDS.get(key)) is None:
        if torch.compiler.is_compiling():
            # not resolved yet (Anima.forward resolves it eagerly before the
            # blocks run): the registry lookup is not traceable
            return False
        try:
            fused = ck.registry.get_capable_backend("adaln", {"x": x, "scale": x, "shift": x}) != "eager"
        except Exception:
            fused = False
        _FUSED_ADALN_BACKENDS[key] = fused
    return fused


def _fn(x: torch.Tensor, _norm: nn.Module, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    # LayerNorm + modulation in one pass instead of three kernels, also under
    # torch.compile (the per-block presets): Comfy Kitchen's adaln is a custom op
    # the graph keeps, so compiled blocks round like the eager default. Inductor's
    # own fusion of the native formula was no faster (A100: 95.0 vs 95.3 ms per
    # 1024² call) and rounded differently, which moved compiled images further
    # from eager than eager's fused and native paths are from each other.
    if isinstance(_norm, nn.LayerNorm) and _norm.weight is None and _norm.bias is None:
        # the kernel takes one dtype: only when upcasting y / z to x's dtype is exact
        if _norm.normalized_shape == x.shape[-1:] and torch.promote_types(torch.promote_types(y.dtype, z.dtype), x.dtype) == x.dtype and _has_fused_adaln(x):
            # keep ``1 + y`` rounded in y's dtype like the native path (subtracting 1 again
            # in the wider dtype is exact). When y already has x's dtype (all-bf16), the
            # kernel skips the native path's intermediate bf16 roundings: not bit-identical
            # to CPU / eager, slightly more accurate
            scale = y if y.dtype == x.dtype else (1 + y).to(x.dtype) - 1
            shift = z if z.dtype == x.dtype else z.to(x.dtype)
            if not torch.compiler.is_compiling():
                direct = _try_direct_cuda_adaln(x, scale, shift, _norm.eps)
                if direct is not None:
                    return direct
            return ck.adaln(x, scale, shift, _norm.eps)
    return torch.addcmul(z, _norm(x), 1 + y)


# region DiT


class VideoRopePosition3DEmb(nn.Module):
    def __init__(self, head_dim: int, h_extrapolation_ratio: float, w_extrapolation_ratio: float, t_extrapolation_ratio: float):
        super().__init__()

        dim = head_dim
        dim_h = dim // 6 * 2
        dim_w = dim_h
        dim_t = dim - 2 * dim_h
        assert dim == dim_h + dim_w + dim_t

        self.register_buffer(
            "dim_spatial_range",
            torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h,
            persistent=False,
        )
        self.register_buffer(
            "dim_temporal_range",
            torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t,
            persistent=False,
        )

        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))
        # The embedding depends only on the latent grid: every sampling step
        # at a resolution reuses it instead of rebuilding it (~15 kernels).
        self._cache: dict[tuple, torch.Tensor] = {}

    def _apply(self, fn, *args, **kwargs):
        # A plain dict is not a buffer: moving the model (e.g. offloading it)
        # would leave the cached embeddings on the old device.
        self._cache.clear()
        return super()._apply(fn, *args, **kwargs)

    def forward(self, x_B_T_H_W_C: torch.Tensor, device: torch.device) -> torch.Tensor:
        B, T, H, W, _ = x_B_T_H_W_C.shape
        if torch.compiler.is_compiling():
            # Dynamo cannot trace the cache key (is_inference_mode_enabled) and
            # the compiled graph folds the build in anyway
            return self._build(T, H, W, device)
        key = (T, H, W, torch.device(device), torch.is_inference_mode_enabled())
        cached = self._cache.get(key)
        if cached is None:
            cached = self._build(T, H, W, device)
            if len(self._cache) >= 4:  # e.g. base + hires resolutions
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = cached
        return cached

    def _build(self, T: int, H: int, W: int, device: torch.device) -> torch.Tensor:

        h_theta = 10000.0 * self.h_ntk_factor
        w_theta = 10000.0 * self.w_ntk_factor
        t_theta = 10000.0 * self.t_ntk_factor

        h_spatial_freqs = 1.0 / (h_theta ** self.dim_spatial_range.to(dtype=torch.float16, device=device))
        w_spatial_freqs = 1.0 / (w_theta ** self.dim_spatial_range.to(dtype=torch.float16, device=device))
        temporal_freqs = 1.0 / (t_theta ** self.dim_temporal_range.to(dtype=torch.float16, device=device))

        seq = torch.arange(max(H, W, T), dtype=torch.float, device=device)
        half_emb_h = torch.outer(seq[:H].to(device=device), h_spatial_freqs)
        half_emb_w = torch.outer(seq[:W].to(device=device), w_spatial_freqs)

        half_emb_t = torch.outer(seq[:T].to(device=device), temporal_freqs)

        half_emb_h = torch.stack([torch.cos(half_emb_h), -torch.sin(half_emb_h), torch.sin(half_emb_h), torch.cos(half_emb_h)], dim=-1)
        half_emb_w = torch.stack([torch.cos(half_emb_w), -torch.sin(half_emb_w), torch.sin(half_emb_w), torch.cos(half_emb_w)], dim=-1)
        half_emb_t = torch.stack([torch.cos(half_emb_t), -torch.sin(half_emb_t), torch.sin(half_emb_t), torch.cos(half_emb_t)], dim=-1)

        em_T_H_W_D = torch.cat(
            [
                repeat(half_emb_t, "t d x -> t h w d x", h=H, w=W),
                repeat(half_emb_h, "h d x -> t h w d x", t=T, w=W),
                repeat(half_emb_w, "w d x -> t h w d x", t=T, h=H),
            ],
            dim=-2,
        )

        return rearrange(em_T_H_W_D, "t h w d (i j) -> (t h w) d i j", i=2, j=2).float()


class GPT2FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flatten_2d = (
            x.ndim > 2
            and x.is_contiguous()
            and not torch.compiler.is_compiling()
            and not (self.layer1._forward_hooks or self.layer1._forward_pre_hooks)
            and not (self.activation._forward_hooks or self.activation._forward_pre_hooks)
            and not (self.layer2._forward_hooks or self.layer2._forward_pre_hooks)
        )
        if flatten_2d:
            x = x.reshape(-1, orig_shape[-1])
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        if flatten_2d:
            x = x.reshape(*orig_shape[:-1], x.shape[-1])
        return x


class SelfCrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: Optional[int] = None, n_heads: int = 8, head_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.is_SelfAttn = context_dim is None

        inner_dim = head_dim * n_heads

        self.n_heads = n_heads
        self.head_dim = head_dim
        self.context_dim = context_dim or query_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.v_norm = nn.Identity()

        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)
        self.output_dropout = nn.Dropout(dropout) if dropout > 1e-4 else nn.Identity()

    def compute_qkv(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, rope_emb: Optional[torch.Tensor] = None, value_context: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``value_context`` (cross-attention only) projects V from another
        context than K (NegPiP negates V only, with its sign mask applied to
        the context)."""
        heads = (self.n_heads, self.head_dim)
        q = self.q_proj(x).unflatten(-1, heads)
        fused_rope = self.is_SelfAttn and rope_emb is not None
        if context is not None and not fused_rope:
            # the cross-attention K/V path is compute_kv's (NegPiP/FreeFuse re-project through it)
            if not torch.compiler.is_compiling() and value_context is None:
                ca_kv_cache = _anima_kv_cache.current_cache()
                if ca_kv_cache is not None:
                    cached = ca_kv_cache.get_or_compute(self, context)
                    if cached is not None:
                        return self.q_norm(q), cached[0], cached[1]
            k, v = self.compute_kv(context, value_context)
            return self.q_norm(q), k, v

        # self-attention: the blocks pass context=None. K/V come from x here,
        # so a context (upstream would project from it) must not be dropped silently.
        if context is not None or value_context is not None:
            given = "context" if context is not None else "value_context"
            raise ValueError(f"Anima self-attention projects K/V from x (rope path or no context); {given} would be ignored")
        k = self.k_proj(x).unflatten(-1, heads)
        v = self.v_proj(x).unflatten(-1, heads)

        if fused_rope:
            q_scale, _, q_offload_stream = weights_manual_cast(self.q_norm, q)
            k_scale, _, k_offload_stream = weights_manual_cast(self.k_norm, k)
            with main_stream_worker(q_scale, None, q_offload_stream), main_stream_worker(k_scale, None, k_offload_stream):
                if torch.compiler.is_compiling():
                    q, k = ck.rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
                else:
                    res = _mps_kernels.mps_rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
                    if res is None:
                        res = _try_direct_cuda_rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
                    q, k = res if res is not None else ck.rms_rope_split_half(q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)

        v = self.v_norm(v)

        return q, k, v

    def compute_kv(self, context: torch.Tensor, value_context: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attention K/V for ``context``; compute_qkv takes its K/V from here
        (``value_context`` as there: V from another context, for NegPiP)."""
        heads = (self.n_heads, self.head_dim)
        # Remi: a stack of per-prompt contexts is [B, 1, tokens, dim] (see Anima.forward); NAG and
        # NegPiP project their own contexts through here
        if context.ndim == 4:
            context = context.flatten(1, 2)
        if value_context is not None and value_context.ndim == 4:
            value_context = value_context.flatten(1, 2)
        k = self.k_norm(self.k_proj(context).unflatten(-1, heads))
        v = self.v_norm(self.v_proj(context if value_context is None else value_context).unflatten(-1, heads))
        return k, v

    def compute_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        transformer_options: Optional[dict] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.is_SelfAttn and transformer_options and transformer_options.get(ANIMA_ATTENTION_MODIFIERS):
            transformer_options = {**transformer_options, ANIMA_PROJECT_KV: self.compute_kv}
        result = run_anima_attention(
            q,
            k,
            v,
            heads=self.n_heads,
            base_attention=attention_function,
            transformer_options=transformer_options,
            is_self_attention=self.is_SelfAttn,
            mask=mask,
        )
        return self.output_dropout(self.output_proj(result))

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, rope_emb: Optional[torch.Tensor] = None, transformer_options: Optional[dict] = {}) -> torch.Tensor:
        q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb)
        return self.compute_attention(q, k, v, transformer_options=transformer_options)


class Timesteps(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        assert timesteps_B_T.ndim == 2
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - 0.0)

        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]

        sin_emb = torch.sin(emb)
        cos_emb = torch.cos(emb)
        emb = torch.cat([cos_emb, sin_emb], dim=-1)

        return rearrange(emb, "(b t) d -> b t d", b=timesteps_B_T.shape[0], t=timesteps_B_T.shape[1])


class TimestepEmbedding(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_dim = in_features
        self.out_dim = out_features
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        emb = self.linear_1(sample)
        emb = self.activation(emb)
        emb = self.linear_2(emb)

        return sample, emb


class PatchEmbed(nn.Module):
    def __init__(self, spatial_patch_size: int, temporal_patch_size: int, in_channels: int = 3, out_channels: int = 768):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size

        self.proj = nn.Sequential(
            Rearrange(
                "b c (t r) (h m) (w n) -> b t h w (c r m n)",
                r=temporal_patch_size,
                m=spatial_patch_size,
                n=spatial_patch_size,
            ),
            nn.Linear(in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size, out_channels, bias=False),
        )
        self.dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        _, _, T, H, W = x.shape
        assert H % self.spatial_patch_size == 0 and W % self.spatial_patch_size == 0 and T % self.temporal_patch_size == 0
        x = self.proj(x)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, spatial_patch_size: int, temporal_patch_size: int, out_channels: int, adaln_lora_dim: int = 256):
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False)
        self.hidden_size = hidden_size
        self.n_adaln_chunks = 2
        self.adaln_lora_dim = adaln_lora_dim
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, self.n_adaln_chunks * hidden_size, bias=False),
        )

    def forward(self, x_B_T_H_W_D: torch.Tensor, emb_B_T_D: torch.Tensor, adaln_lora_B_T_3D: Optional[torch.Tensor] = None):
        shift_B_T_D, scale_B_T_D = (self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        shift_B_T_1_1_D, scale_B_T_1_1_D = shift_B_T_D[:, :, None, None, :], scale_B_T_D[:, :, None, None, :]

        x_B_T_H_W_D = _fn(x_B_T_H_W_D, self.layer_norm, scale_B_T_1_1_D, shift_B_T_1_1_D)
        x_B_T_H_W_O = self.linear(x_B_T_H_W_D)
        return x_B_T_H_W_O


class Block(nn.Module):
    def __init__(self, x_dim: int, context_dim: int, num_heads: int, mlp_ratio: float = 4.0, adaln_lora_dim: int = 256):
        super().__init__()
        self.x_dim = x_dim
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfCrossAttention(x_dim, None, num_heads, x_dim // num_heads)

        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = SelfCrossAttention(x_dim, context_dim, num_heads, x_dim // num_heads)

        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.adaln_modulation_self_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_cross_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        rope_emb_L_1_1_D: Optional[torch.Tensor] = None,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        extra_per_block_pos_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
        silu_emb_B_T_D: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual_dtype = x_B_T_H_W_D.dtype
        compute_dtype = emb_B_T_D.dtype
        if extra_per_block_pos_emb is not None:
            x_B_T_H_W_D = x_B_T_H_W_D + extra_per_block_pos_emb

        # Every modulation MLP starts with SiLU(emb), and emb is the same for
        # all blocks: the model passes it in once instead of 3 per block.
        if silu_emb_B_T_D is None:
            silu_emb_B_T_D = nn.functional.silu(emb_B_T_D)

        def modulation(mlp: nn.Sequential) -> torch.Tensor:
            return mlp[2](mlp[1](silu_emb_B_T_D))

        shift_self_attn_B_T_D, scale_self_attn_B_T_D, gate_self_attn_B_T_D = (modulation(self.adaln_modulation_self_attn) + adaln_lora_B_T_3D).chunk(3, dim=-1)
        shift_cross_attn_B_T_D, scale_cross_attn_B_T_D, gate_cross_attn_B_T_D = (modulation(self.adaln_modulation_cross_attn) + adaln_lora_B_T_3D).chunk(3, dim=-1)
        shift_mlp_B_T_D, scale_mlp_B_T_D, gate_mlp_B_T_D = (modulation(self.adaln_modulation_mlp) + adaln_lora_B_T_3D).chunk(3, dim=-1)

        shift_self_attn_B_T_1_1_D = shift_self_attn_B_T_D[:, :, None, None, :]
        scale_self_attn_B_T_1_1_D = scale_self_attn_B_T_D[:, :, None, None, :]
        gate_self_attn_B_T_1_1_D = gate_self_attn_B_T_D[:, :, None, None, :]

        shift_cross_attn_B_T_1_1_D = shift_cross_attn_B_T_D[:, :, None, None, :]
        scale_cross_attn_B_T_1_1_D = scale_cross_attn_B_T_D[:, :, None, None, :]
        gate_cross_attn_B_T_1_1_D = gate_cross_attn_B_T_D[:, :, None, None, :]

        shift_mlp_B_T_1_1_D = shift_mlp_B_T_D[:, :, None, None, :]
        scale_mlp_B_T_1_1_D = scale_mlp_B_T_D[:, :, None, None, :]
        gate_mlp_B_T_1_1_D = gate_mlp_B_T_D[:, :, None, None, :]

        B, T, H, W, D = x_B_T_H_W_D.shape

        normalized_x_B_T_H_W_D = _fn(
            x_B_T_H_W_D,
            self.layer_norm_self_attn,
            scale_self_attn_B_T_1_1_D,
            shift_self_attn_B_T_1_1_D,
        )
        result_B_T_H_W_D = self.self_attn(
            normalized_x_B_T_H_W_D.to(compute_dtype).flatten(1, 3),
            None,
            rope_emb=rope_emb_L_1_1_D,
            transformer_options=transformer_options,
        ).unflatten(1, (T, H, W))
        x_B_T_H_W_D = torch.addcmul(x_B_T_H_W_D, gate_self_attn_B_T_1_1_D.to(residual_dtype), result_B_T_H_W_D.to(residual_dtype))

        def _x_fn(_x_B_T_H_W_D: torch.Tensor, layer_norm_cross_attn: Callable, _scale_cross_attn_B_T_1_1_D: torch.Tensor, _shift_cross_attn_B_T_1_1_D: torch.Tensor, transformer_options: Optional[dict] = {}) -> torch.Tensor:
            _normalized_x_B_T_H_W_D = _fn(_x_B_T_H_W_D, layer_norm_cross_attn, _scale_cross_attn_B_T_1_1_D, _shift_cross_attn_B_T_1_1_D)
            cross_opts = {**transformer_options, "is_cross_attn": True} if isinstance(transformer_options, dict) else transformer_options
            _result_B_T_H_W_D = self.cross_attn(
                _normalized_x_B_T_H_W_D.to(compute_dtype).flatten(1, 3),
                crossattn_emb,
                rope_emb=rope_emb_L_1_1_D,
                transformer_options=cross_opts,
            ).unflatten(1, (T, H, W))
            return _result_B_T_H_W_D

        result_B_T_H_W_D = _x_fn(
            x_B_T_H_W_D,
            self.layer_norm_cross_attn,
            scale_cross_attn_B_T_1_1_D,
            shift_cross_attn_B_T_1_1_D,
            transformer_options=transformer_options,
        )
        x_B_T_H_W_D = torch.addcmul(x_B_T_H_W_D, gate_cross_attn_B_T_1_1_D.to(residual_dtype), result_B_T_H_W_D.to(residual_dtype))

        normalized_x_B_T_H_W_D = _fn(
            x_B_T_H_W_D,
            self.layer_norm_mlp,
            scale_mlp_B_T_1_1_D,
            shift_mlp_B_T_1_1_D,
        )
        result_B_T_H_W_D = self.mlp(normalized_x_B_T_H_W_D.to(compute_dtype))
        x_B_T_H_W_D = torch.addcmul(x_B_T_H_W_D, gate_mlp_B_T_1_1_D.to(residual_dtype), result_B_T_H_W_D.to(residual_dtype))
        return x_B_T_H_W_D


class Anima(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_spatial: int,
        patch_temporal: int,
        model_channels: int = 768,
        concat_padding_mask: bool = True,
        crossattn_emb_channels: int = 1024,
        adaln_lora_dim: int = 256,
        num_blocks: int = 10,
        num_heads: int = 16,
        rope_h_extrapolation_ratio: float = 1.0,
        rope_w_extrapolation_ratio: float = 1.0,
        rope_t_extrapolation_ratio: float = 1.0,
        mlp_ratio: float = 4.0,
        semantic_connector: Optional[dict] = None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal

        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=model_channels // num_heads,
            h_extrapolation_ratio=rope_h_extrapolation_ratio,
            w_extrapolation_ratio=rope_w_extrapolation_ratio,
            t_extrapolation_ratio=rope_t_extrapolation_ratio,
        )

        self.t_embedder = nn.Sequential(
            Timesteps(model_channels),
            TimestepEmbedding(model_channels, model_channels),
        )

        in_channels = in_channels + 1 if concat_padding_mask else in_channels
        self.x_embedder = PatchEmbed(
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            in_channels=in_channels,
            out_channels=model_channels,
        )

        self.blocks = nn.ModuleList(
            [
                Block(
                    x_dim=model_channels,
                    context_dim=crossattn_emb_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    adaln_lora_dim=adaln_lora_dim,
                )
                for _ in range(num_blocks)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=model_channels,
            spatial_patch_size=self.patch_spatial,
            temporal_patch_size=self.patch_temporal,
            out_channels=self.out_channels,
            adaln_lora_dim=adaln_lora_dim,
        )

        self.t_embedding_norm = nn.RMSNorm(model_channels, eps=1e-6)

        # Remi: Anima-3.8B's Semantic Connector v2 (backend.nn.anima_connector) runs the LLM
        # adapter at every step, so the DiT keeps a copy of it; the text encoder keeps its
        # own for contexts encoded without the connector (negatives, Regional, NAG).
        if semantic_connector:
            from backend.nn.anima_connector import SemanticConnector

            self.llm_adapter = LLMAdapter()
            self.anima_v2_connector = SemanticConnector(**semantic_connector)
        else:
            self.llm_adapter = self.anima_v2_connector = None
        self._ca_kv_cache = _anima_kv_cache._AnimaCrossAttnKVCache()

    def _apply(self, fn, *args, **kwargs):
        if (cache := getattr(self, "_ca_kv_cache", None)) is not None:
            cache.clear()
        return super()._apply(fn, *args, **kwargs)

    @staticmethod
    def _finalize_semantic_context(
        expanded: torch.Tensor,
        weights: torch.Tensor,
        target_length: int,
        negpip: Optional[torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        expanded = expanded * weights.unsqueeze(-1).to(expanded)
        if expanded.shape[1] < target_length:
            expanded = nn.functional.pad(expanded, (0, 0, 0, target_length - expanded.shape[1]))
        if negpip is not None and negpip.shape[1] == expanded.shape[1]:
            # Remi: NegPiP keeps a negative token's encoding unweighted; its mask holds the
            # weight, which V and K take in NegPiP's attention hook
            expanded = expanded / negpip.to(expanded)
        return expanded.to(dtype)

    def semantic_context(self, context: torch.Tensor, timesteps: torch.Tensor, kwargs: dict) -> torch.Tensor:
        """Anima-3.8B: the context of the rows encoded for the connector, recomputed for
        this step's ``timesteps`` (``anima_semantic`` and co. come from the conditioning,
        see ``backend.text_processing.anima_engine``); other contexts pass through."""

        rows = kwargs.get("anima_semantic_rows")
        if rows is not None:
            if not any(row is not None for row in rows):
                return context
            if self.anima_v2_connector is None:
                raise RuntimeError("This prompt was encoded for Anima-3.8B's semantic connector, but the loaded model has none")
            if len(rows) != context.shape[0]:
                raise ValueError(f"anima_semantic_rows has {len(rows)} entries for batch size {context.shape[0]}")
            flat_timesteps = timesteps.reshape(-1).float()
            if flat_timesteps.shape[0] == 1 and context.shape[0] > 1:
                flat_timesteps = flat_timesteps.expand(context.shape[0])
            out = context.clone()
            negpip = kwargs.get("c_negpip_mask")
            # Group positions by source chunk so each unique chunk runs on its original
            # tensors (preserving SemanticConnector's static KV cache across steps and tiles).
            groups: dict[int, tuple[dict[str, torch.Tensor], list[tuple[int, int]]]] = {}
            for out_idx, entry in enumerate(rows):
                if entry is None:
                    continue
                chunk, row_idx = entry if isinstance(entry, tuple) else (entry, 0)
                group = groups.get(id(chunk))
                if group is None:
                    groups[id(chunk)] = (chunk, [(out_idx, row_idx)])
                else:
                    group[1].append((out_idx, row_idx))
            for chunk, placements in groups.values():
                chunk_batch = chunk["anima_semantic"].shape[0]
                full_order = list(range(chunk_batch))
                pos = 0
                while pos < len(placements):
                    batch_slice = placements[pos : pos + chunk_batch]
                    if len(batch_slice) == chunk_batch and [row_idx for _, row_idx in batch_slice] == full_order:
                        out_indices = [out_idx for out_idx, _ in batch_slice]
                        source = chunk["anima_source"].to(device=context.device)
                        ids = chunk["anima_ids"].to(device=context.device, dtype=torch.long)
                        semantic = chunk["anima_semantic"].to(device=context.device)
                        mask = chunk.get("anima_semantic_mask")
                        if mask is not None:
                            mask = mask.to(device=context.device)
                        weights = chunk["anima_weights"]
                        pos += chunk_batch
                    else:
                        out_indices = [out_idx for out_idx, _ in placements[pos:]]
                        row_indices = [row_idx for _, row_idx in placements[pos:]]
                        source = chunk["anima_source"][row_indices].to(device=context.device)
                        ids = chunk["anima_ids"][row_indices].to(device=context.device, dtype=torch.long)
                        semantic = chunk["anima_semantic"][row_indices].to(device=context.device)
                        mask = chunk.get("anima_semantic_mask")
                        if mask is not None:
                            mask = mask[row_indices].to(device=context.device)
                        weights = chunk["anima_weights"][row_indices]
                        pos = len(placements)
                    expanded = self.anima_v2_connector(
                        self.llm_adapter,
                        source,
                        ids,
                        semantic,
                        flat_timesteps[out_indices],
                        mask,
                        dtype=context.dtype,
                    )
                    row_negpip = negpip[out_indices] if negpip is not None else None
                    out[out_indices] = Anima._finalize_semantic_context(expanded, weights, context.shape[1], row_negpip, context.dtype)
            return out

        semantic = kwargs.get("anima_semantic")
        if semantic is None:
            return context
        if self.anima_v2_connector is None:
            raise RuntimeError("This prompt was encoded for Anima-3.8B's semantic connector, but the loaded model has none")
        expanded = self.anima_v2_connector(
            self.llm_adapter,
            kwargs["anima_source"],
            kwargs["anima_ids"].long(),
            semantic,
            timesteps.reshape(-1).float(),
            kwargs.get("anima_semantic_mask"),
            dtype=context.dtype,
        )
        return Anima._finalize_semantic_context(expanded, kwargs["anima_weights"], context.shape[1], kwargs.get("c_negpip_mask"), context.dtype)

    def prepare_embedded_sequence(self, x_B_C_T_H_W: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if padding_mask is None:
            padding_mask = torch.zeros(x_B_C_T_H_W.shape[0], 1, x_B_C_T_H_W.shape[3], x_B_C_T_H_W.shape[4], dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)
        else:
            padding_mask = functional.resize(padding_mask, list(x_B_C_T_H_W.shape[-2:]), interpolation=InterpolationMode.NEAREST)
        x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, padding_mask.unsqueeze(1).expand(-1, -1, x_B_C_T_H_W.shape[2], -1, -1)], dim=1)
        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)

        return x_B_T_H_W_D, self.pos_embedder(x_B_T_H_W_D, device=x_B_C_T_H_W.device), None

    def unpatchify(self, x_B_T_H_W_M: torch.Tensor) -> torch.Tensor:
        x_B_C_Tt_Hp_Wp = rearrange(
            x_B_T_H_W_M,
            "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)",
            p1=self.patch_spatial,
            p2=self.patch_spatial,
            t=self.patch_temporal,
        )
        return x_B_C_Tt_Hp_Wp

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, **kwargs):
        orig_shape = list(x.shape)

        for ref in dynamic_args.ref_latents:
            # One reference per image, repeated for the cond/uncond (and
            # batch-size) copies Forge batches together.
            if ref.shape[0] != x.shape[0] and x.shape[0] % ref.shape[0] == 0:
                ref = ref.repeat(x.shape[0] // ref.shape[0], *([1] * (ref.ndim - 1)))
            # Remi: references are stacked along the frames, so they take the
            # generation's size (ImageStitch references are resized to
            # reference_max_side, not to the image being generated)
            ref = fit_reference(ref, x.shape[-2:])
            x = torch.cat((x, ref.to(x)), dim=2)

        x = pad_to_patch_size(x, (self.patch_temporal, self.patch_spatial, self.patch_spatial))
        x_B_C_T_H_W = x
        timesteps_B_T = timesteps
        if context.ndim == 4:
            # Remi: each prompt's context is [1, tokens, dim], so a stacked batch is [B, 1, tokens, dim];
            # upstream's attention op flattened the middle dims, Remi's run_anima_attention does not
            context = _anima_kv_cache.flatten_context_4d(context)
        crossattn_emb = self.semantic_context(context, timesteps, kwargs)

        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_None = self.prepare_embedded_sequence(x_B_C_T_H_W, padding_mask=padding_mask)

        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder[1](self.t_embedder[0](timesteps_B_T).to(x_B_T_H_W_D.dtype))
        t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # A per-call copy: block_index below must not leak into the caller's
        # (shared) options dict.
        transformer_options = dict(kwargs.get("transformer_options", {}))
        transformer_options.setdefault("remi_mps_scale_softmax", True)
        block_kwargs = {
            "rope_emb_L_1_1_D": rope_emb_L_1_1_D.unsqueeze(1).unsqueeze(0),
            "adaln_lora_B_T_3D": adaln_lora_B_T_3D,
            "extra_per_block_pos_emb": extra_pos_emb_None,
            "transformer_options": transformer_options,
            "silu_emb_B_T_D": nn.functional.silu(t_embedding_B_T_D),
        }

        # To make fp16 compute_dtype work, we keep the residual stream in fp32 but run attention and MLP modules in fp16.
        if x_B_T_H_W_D.dtype is torch.float16:
            x_B_T_H_W_D = x_B_T_H_W_D.float()

        if not torch.compiler.is_compiling():
            _has_fused_adaln(x_B_T_H_W_D)  # resolved here, eagerly, for compiled blocks
            _mps_kernels.prepare_mps_colmajor_linears(self)
        has_semantic = kwargs.get("anima_semantic") is not None or any(r is not None for r in (kwargs.get("anima_semantic_rows") or ()))
        cache_obj = getattr(self, "_ca_kv_cache", None)
        ca_kv_cache = None if (cache_obj is None or torch.compiler.is_compiling()) else cache_obj.begin_forward(self, crossattn_emb, transformer_options, has_semantic=has_semantic)
        with _anima_kv_cache.activate_cache(ca_kv_cache, crossattn_emb):
            transformer_options["total_blocks"] = len(self.blocks)
            for block_index, block in enumerate(self.blocks):
                # Like Flux / Wan / UNet: lets attention overrides act per block
                # (e.g. Sparse Attention's "Dense Blocks").
                transformer_options["block_index"] = block_index
                x_B_T_H_W_D = block(
                    x_B_T_H_W_D,
                    t_embedding_B_T_D,
                    crossattn_emb,
                    **block_kwargs,
                )

        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D.to(crossattn_emb.dtype), t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)[:, :, : orig_shape[-3], : orig_shape[-2], : orig_shape[-1]]
        return x_B_C_Tt_Hp_Wp


# region LLM


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return torch.addcmul(x * cos, rotate_half(x), sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.rope_theta = 10000
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type: str = "cpu" if is_device_mps(x.device) else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim, n_heads, head_dim):
        super().__init__()

        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.query_dim = query_dim
        self.context_dim = context_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.o_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(self, x, mask=None, context=None, position_embeddings=None, position_embeddings_context=None):
        context = x if context is None else context
        input_shape = x.shape[:-1]
        q_shape = (*input_shape, self.n_heads, self.head_dim)
        context_shape = context.shape[:-1]
        kv_shape = (*context_shape, self.n_heads, self.head_dim)

        query_states = self.q_norm(self.q_proj(x).view(q_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(context).view(kv_shape)).transpose(1, 2)
        value_states = self.v_proj(context).view(kv_shape).transpose(1, 2)

        if position_embeddings is not None:
            assert position_embeddings_context is not None
            cos, sin = position_embeddings
            query_states = apply_rotary_pos_emb(query_states, cos, sin)
            cos, sin = position_embeddings_context
            key_states = apply_rotary_pos_emb(key_states, cos, sin)

        attn_output = scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=mask)

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output

    def init_weights(self):
        torch.nn.init.zeros_(self.o_proj.weight)


class TransformerBlock(nn.Module):
    def __init__(self, source_dim, model_dim, num_heads=16, mlp_ratio=4.0, use_self_attn=False, layer_norm=False):
        super().__init__()
        self.use_self_attn = use_self_attn

        if self.use_self_attn:
            self.norm_self_attn = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
            self.self_attn = Attention(
                query_dim=model_dim,
                context_dim=model_dim,
                n_heads=num_heads,
                head_dim=model_dim // num_heads,
            )

        self.norm_cross_attn = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        self.cross_attn = Attention(
            query_dim=model_dim,
            context_dim=source_dim,
            n_heads=num_heads,
            head_dim=model_dim // num_heads,
        )

        self.norm_mlp = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(model_dim, int(model_dim * mlp_ratio)), nn.GELU(), nn.Linear(int(model_dim * mlp_ratio), model_dim))

    def forward(self, x: torch.Tensor, context, target_attention_mask=None, source_attention_mask=None, position_embeddings=None, position_embeddings_context=None):
        if self.use_self_attn:
            normed = self.norm_self_attn(x)
            attn_out = self.self_attn(normed, mask=target_attention_mask, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings)
            x.add_(attn_out)

        normed = self.norm_cross_attn(x)
        attn_out = self.cross_attn(normed, mask=source_attention_mask, context=context, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings_context)
        x.add_(attn_out)

        x.add_(self.mlp(self.norm_mlp(x)))
        return x

    def init_weights(self):
        torch.nn.init.zeros_(self.mlp[2].weight)
        self.cross_attn.init_weights()


class LLMAdapter(nn.Module):
    def __init__(self, source_dim=1024, target_dim=1024, model_dim=1024, num_layers=6, num_heads=16, use_self_attn=True, layer_norm=False):
        super().__init__()

        self.embed = nn.Embedding(32128, target_dim)
        self.in_proj = nn.Identity()
        self.rotary_emb = RotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList([TransformerBlock(source_dim, model_dim, num_heads=num_heads, use_self_attn=use_self_attn, layer_norm=layer_norm) for _ in range(num_layers)])
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = nn.RMSNorm(target_dim, eps=1e-6)

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 2:
                target_attention_mask = target_attention_mask.unsqueeze(1).unsqueeze(1)

        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 2:
                source_attention_mask = source_attention_mask.unsqueeze(1).unsqueeze(1)

        x = self.in_proj(self.embed(target_input_ids))
        context = source_hidden_states.to(dtype=x.dtype)
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        position_ids_context = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        position_embeddings_context = self.rotary_emb(x, position_ids_context)
        for block in self.blocks:
            x = block(x, context, target_attention_mask=target_attention_mask, source_attention_mask=source_attention_mask, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings_context)
        return self.norm(self.out_proj(x))
