# https://github.com/comfyanonymous/ComfyUI/blob/v0.3.64/comfy/ldm/qwen_image/model.py
# Reference: https://github.com/QwenLM/Qwen-Image

from collections import OrderedDict
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from backend.args import dynamic_args
from backend.attention import attention_function
from backend.nn._cache import (
    ROPE_CACHE_MAX as _ROPE_CACHE_MAX,
    ContextSnapshotCache,
    cached_txt_embed,
    lru_get,
    lru_put,
)
from backend.nn._cuda_fusion import fused_adaln
from backend.nn.flux import EmbedND
from backend.quant_ops import ck
from backend.utils import pad_to_patch_size

TIMESTEP_ZERO = "index_timestep_zero"
"""Qwen-Image-Edit-2511's reference method: reference latents at timestep 0 (Remi)"""
TIMESTEP_ZERO_MARKER = "__index_timestep_zero__"
"""The empty tensor ComfyUI (and ComfyUI-saved files, GGUF conversions) put in a 2511 checkpoint"""
REF_TIMESTEP_CHOICES = ("Auto", "Noisy (2509)", "Zero (2511)")
"""Choices of the setting qwen_edit_ref_timestep; Auto keeps what the checkpoint was detected as"""


def resolve_ref_method(default: str) -> str:
    """The reference method for this call: the checkpoint's own unless the setting overrides it (Remi)."""
    try:
        from modules.shared import opts

        choice = getattr(opts, "qwen_edit_ref_timestep", "Auto")
    except Exception:  # the backend without the WebUI (tests, tools)
        choice = "Auto"
    if choice == REF_TIMESTEP_CHOICES[1]:
        return "index"
    if choice == REF_TIMESTEP_CHOICES[2]:
        return TIMESTEP_ZERO
    return default


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1,
    scale: float = 1,
    max_period: int = 10000,
):
    assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]

    # scale embeddings
    emb = scale * emb

    # concat sine and cosine embeddings
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    # flip sine and cosine embeddings
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)

    # zero pad
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        act_fn: str = "silu",
        out_dim: int = None,
        post_act_fn: Optional[str] = None,
        cond_proj_dim=None,
        sample_proj_bias=True,
    ):
        super().__init__()

        self.linear_1 = nn.Linear(in_channels, time_embed_dim, sample_proj_bias)

        if cond_proj_dim is not None:
            self.cond_proj = nn.Linear(cond_proj_dim, in_channels, bias=False)
        else:
            self.cond_proj = None

        self.act = nn.SiLU()

        if out_dim is not None:
            time_embed_dim_out = out_dim
        else:
            time_embed_dim_out = time_embed_dim
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim_out, sample_proj_bias)

        if post_act_fn is None:
            self.post_act = None
        # else:
        #     self.post_act = get_activation(post_act_fn)

    def forward(self, sample, condition=None):
        if condition is not None:
            sample = sample + self.cond_proj(condition)
        sample = self.linear_1(sample)

        if self.act is not None:
            sample = self.act(sample)

        sample = self.linear_2(sample)

        if self.post_act is not None:
            sample = self.post_act(sample)
        return sample


class Timesteps(nn.Module):
    def __init__(self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float, scale: int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale

    def forward(self, timesteps):
        t_emb = get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
            scale=self.scale,
        )
        return t_emb


class GELU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, approximate: str = "none", bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=bias)
        self.approximate = approximate

    def forward(self, hidden_states):
        hidden_states = self.proj(hidden_states)
        hidden_states = F.gelu(hidden_states, approximate=self.approximate)
        return hidden_states


class FeedForward(nn.Module):
    def __init__(self, dim: int, dim_out: Optional[int] = None, mult: int = 4, dropout: float = 0.0, inner_dim=None, bias: bool = True):
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim

        self.net = nn.ModuleList([])
        self.net.append(GELU(dim, inner_dim, approximate="tanh", bias=bias))
        self.net.append(nn.Dropout(dropout))
        self.net.append(nn.Linear(inner_dim, dim_out, bias=bias))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


def apply_rotary_emb(x, freqs_cis):
    if x.shape[1] == 0:
        return x

    t_ = x.reshape(*x.shape[:-1], -1, 1, 2)
    t_out = freqs_cis[..., 0] * t_[..., 0] + freqs_cis[..., 1] * t_[..., 1]
    return t_out.reshape(*x.shape)


class QwenTimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim, pooled_projection_dim):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timestep, hidden_states):
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))
        return timesteps_emb


class Attention(nn.Module):
    def __init__(self, query_dim: int, dim_head: int = 64, heads: int = 8, dropout: float = 0.0, bias: bool = False, eps: float = 1e-5, out_bias: bool = True, out_dim: int = None, out_context_dim: int = None):
        super().__init__()
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.inner_kv_dim = self.inner_dim
        self.heads = heads
        self.dim_head = dim_head
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.out_context_dim = out_context_dim if out_context_dim is not None else query_dim
        self.dropout = dropout

        # Q/K normalization
        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
        self.norm_added_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_added_k = nn.RMSNorm(dim_head, eps=eps)

        # Image stream projections
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(query_dim, self.inner_kv_dim, bias=bias)
        self.to_v = nn.Linear(query_dim, self.inner_kv_dim, bias=bias)

        # Text stream projections
        self.add_q_proj = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.add_k_proj = nn.Linear(query_dim, self.inner_kv_dim, bias=bias)
        self.add_v_proj = nn.Linear(query_dim, self.inner_kv_dim, bias=bias)

        # Output projections
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, self.out_dim, bias=out_bias), nn.Dropout(dropout)])
        self.to_add_out = nn.Linear(self.inner_dim, self.out_context_dim, bias=out_bias)

    def forward(
        self,
        hidden_states: torch.FloatTensor,  # Image stream
        encoder_hidden_states: torch.FloatTensor = None,  # Text stream
        encoder_hidden_states_mask: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        transformer_options: dict | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_txt = encoder_hidden_states.shape[1]

        img_query = self.to_q(hidden_states).unflatten(-1, (self.heads, -1))
        img_key = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        img_value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))

        txt_query = self.add_q_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))
        txt_key = self.add_k_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))
        txt_value = self.add_v_proj(encoder_hidden_states).unflatten(-1, (self.heads, -1))

        img_query = self.norm_q(img_query)
        img_key = self.norm_k(img_key)
        txt_query = self.norm_added_q(txt_query)
        txt_key = self.norm_added_k(txt_key)

        joint_query = torch.cat([txt_query, img_query], dim=1)
        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)
        del img_query, img_key, img_value, txt_query, txt_key, txt_value

        if image_rotary_emb is not None and joint_query.shape[1] > 0:
            joint_query, joint_key = ck.apply_rope(joint_query, joint_key, image_rotary_emb)

        joint_hidden_states = attention_function(
            joint_query.transpose(1, 2),
            joint_key.transpose(1, 2),
            joint_value.transpose(1, 2),
            self.heads,
            attention_mask,
            skip_reshape=True,
            transformer_options=transformer_options or {},
        )
        del joint_query, joint_key, joint_value

        txt_attn_output = joint_hidden_states[:, :seq_txt, :]
        img_attn_output = joint_hidden_states[:, seq_txt:, :]

        img_attn_output = self.to_out[0](img_attn_output)
        img_attn_output = self.to_out[1](img_attn_output)
        txt_attn_output = self.to_add_out(txt_attn_output)

        return img_attn_output, txt_attn_output


class QwenImageTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim

        self.img_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(dim=dim, dim_out=dim)

        self.txt_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        self.txt_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(dim=dim, dim_out=dim)

        self.attn = Attention(
            query_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=True,
            eps=eps,
        )

    def _modulate(self, x: torch.Tensor, mod_params: torch.Tensor, timestep_zero_index: Optional[int] = None, norm: nn.Module | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = torch.chunk(mod_params, 3, dim=-1)
        if timestep_zero_index is not None:
            if norm is not None:
                x = norm(x)
            # Remi: Qwen-Image-Edit-2511 ("index_timestep_zero"): mod_params holds the noisy rows, then
            # the t=0 rows; the tokens from timestep_zero_index on (the reference latents) take the t=0 ones
            batch = shift.size(0) // 2
            reg = torch.addcmul(shift[:batch].unsqueeze(1), x[:, :timestep_zero_index], 1 + scale[:batch].unsqueeze(1))
            zero = torch.addcmul(shift[batch:].unsqueeze(1), x[:, timestep_zero_index:], 1 + scale[batch:].unsqueeze(1))
            return torch.cat((reg, zero), dim=1), (gate[:batch].unsqueeze(1), gate[batch:].unsqueeze(1))
        if norm is not None:
            return fused_adaln(x, norm, scale.unsqueeze(1), shift.unsqueeze(1)), gate.unsqueeze(1)
        return torch.addcmul(shift.unsqueeze(1), x, 1 + scale.unsqueeze(1)), gate.unsqueeze(1)

    @staticmethod
    def _apply_gate(x: torch.Tensor, residual: torch.Tensor, gate, timestep_zero_index: Optional[int] = None) -> torch.Tensor:
        if timestep_zero_index is not None:
            return residual + torch.cat((x[:, :timestep_zero_index] * gate[0], x[:, timestep_zero_index:] * gate[1]), dim=1)
        return torch.addcmul(residual, gate, x)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep_zero_index: Optional[int] = None,
        transformer_options: dict | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_mod_params = self.img_mod(temb)
        if timestep_zero_index is not None:
            temb = temb.chunk(2, dim=0)[0]  # the text stream keeps the noisy timestep
        txt_mod_params = self.txt_mod(temb)
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

        img_modulated, img_gate1 = self._modulate(hidden_states, img_mod1, timestep_zero_index, norm=self.img_norm1)
        txt_modulated, txt_gate1 = self._modulate(encoder_hidden_states, txt_mod1, norm=self.txt_norm1)

        img_attn_output, txt_attn_output = self.attn(
            hidden_states=img_modulated,
            encoder_hidden_states=txt_modulated,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
            image_rotary_emb=image_rotary_emb,
            transformer_options=transformer_options,
        )
        del img_modulated, txt_modulated

        if timestep_zero_index is None:
            hidden_states = torch.addcmul(hidden_states, img_gate1, img_attn_output)
        else:
            hidden_states = self._apply_gate(img_attn_output, hidden_states, img_gate1, timestep_zero_index)
        encoder_hidden_states = torch.addcmul(encoder_hidden_states, txt_gate1, txt_attn_output)
        del img_attn_output, txt_attn_output

        img_modulated2, img_gate2 = self._modulate(hidden_states, img_mod2, timestep_zero_index, norm=self.img_norm2)
        hidden_states = self._apply_gate(self.img_mlp(img_modulated2), hidden_states, img_gate2, timestep_zero_index)
        del img_modulated2

        txt_modulated2, txt_gate2 = self._modulate(encoder_hidden_states, txt_mod2, norm=self.txt_norm2)
        encoder_hidden_states = torch.addcmul(encoder_hidden_states, txt_gate2, self.txt_mlp(txt_modulated2))
        del txt_modulated2

        return encoder_hidden_states, hidden_states


class LastLayer(nn.Module):
    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, elementwise_affine=False, eps=1e-6, bias=True):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim * 2, bias=bias)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine=False, bias=bias)

    def forward(self, x: torch.Tensor, conditioning_embedding: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.silu(conditioning_embedding))
        scale, shift = torch.chunk(emb, 2, dim=1)
        return fused_adaln(x, self.norm, scale[:, None, :], shift[:, None, :])


class QwenImageTransformer2DModel(nn.Module):
    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 64,
        out_channels: Optional[int] = 16,
        num_layers: int = 60,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 3584,
        pooled_projection_dim: int = 768,
        guidance_embeds: bool = False,
        axes_dims_rope: Tuple[int, int, int] = (16, 56, 56),
        image_model=None,
        final_layer=True,
        default_ref_method: str = "index",
    ):
        super().__init__()
        self.default_ref_method = default_ref_method
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pe_embedder = EmbedND(dim=attention_head_dim, theta=10000, axes_dim=list(axes_dims_rope))

        self.time_text_embed = QwenTimestepProjEmbeddings(embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim)

        self.txt_norm = nn.RMSNorm(joint_attention_dim, eps=1e-6)
        self.img_in = nn.Linear(in_channels, self.inner_dim)
        self.txt_in = nn.Linear(joint_attention_dim, self.inner_dim)

        self.transformer_blocks = nn.ModuleList([QwenImageTransformerBlock(dim=self.inner_dim, num_attention_heads=num_attention_heads, attention_head_dim=attention_head_dim) for _ in range(num_layers)])

        if self.default_ref_method == TIMESTEP_ZERO:
            # Remi: the empty marker tensor of Qwen-Image-Edit-2511 checkpoints (loads without an "unexpected key")
            self.register_buffer(TIMESTEP_ZERO_MARKER, torch.tensor([]))

        if final_layer:
            self.qwen_final_input = nn.Identity()  # Spectrum/TeaCache pre-head capture seam (0 params)
            self.norm_out = LastLayer(self.inner_dim, self.inner_dim)
            self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

        self._rope_cache: OrderedDict = OrderedDict()
        self._txt_cache = ContextSnapshotCache(max_entries=4)

    def clear_caches(self) -> None:
        """Free cross-step RoPE and projected text caches."""

        if (rope := getattr(self, "_rope_cache", None)) is not None:
            rope.clear()
        if (txt := getattr(self, "_txt_cache", None)) is not None:
            txt.clear()

    def _apply(self, fn, recurse=True):
        self.clear_caches()
        return super()._apply(fn, recurse=recurse)

    def _embed_txt(self, context: torch.Tensor, transformer_options: dict) -> torch.Tensor:
        return cached_txt_embed(self._txt_cache, context, (self.txt_norm, self.txt_in), lambda c: self.txt_in(self.txt_norm(c)), transformer_options)

    def _cached_rope(
        self,
        x: torch.Tensor,
        img_ids: torch.Tensor,
        txt_len: int,
        txt_start: int,
        timestep_zero_index: int | None,
        ref_method: str | None = None,
    ) -> torch.Tensor:
        ref_shapes = tuple((int(r.shape[-2]), int(r.shape[-1])) for r in (dynamic_args.ref_latents or ()))
        rope_key = (x.shape[0], tuple(x.shape[-2:]), txt_len, ref_shapes, ref_method if ref_shapes else None, txt_start, timestep_zero_index, x.device, x.dtype)
        if (cached_rope := lru_get(self._rope_cache, rope_key)) is not None:
            return cached_rope
        txt_ids = torch.arange(txt_start, txt_start + txt_len, device=x.device).reshape(1, -1, 1).repeat(x.shape[0], 1, 3)
        rope = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1)).squeeze(1).unsqueeze(2).to(x.dtype)
        return lru_put(self._rope_cache, rope_key, rope, _ROPE_CACHE_MAX)

    def compute_qwen_final(
        self,
        feature: torch.Tensor,
        timestep: torch.Tensor,
        input_shape: tuple[int, ...],
        *,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run timestep embedding + ``norm_out`` + ``proj_out`` + unpatchify on a cached/forecast pre-head feature."""

        bs = feature.shape[0]
        h_orig, w_orig = int(input_shape[-2]), int(input_shape[-1])
        t_orig = int(input_shape[2]) if len(input_shape) >= 5 else 1
        p = self.patch_size
        h_pad = ((h_orig + p - 1) // p) * p
        w_pad = ((w_orig + p - 1) // p) * p
        t_in = timestep.reshape(-1)
        if t_in.shape[0] == 1 and bs > 1:
            t_in = t_in.expand(bs)
        if guidance is not None:
            g_in = guidance.to(device=feature.device, dtype=feature.dtype).reshape(-1)
            if g_in.shape[0] == 1 and bs > 1:
                g_in = g_in.expand(bs)
            temb = self.time_text_embed(t_in, g_in * 1000, feature)
        else:
            temb = self.time_text_embed(t_in, feature)
        hidden = self.proj_out(self.norm_out(feature, temb))
        hidden = hidden.view(bs, h_pad // p, w_pad // p, self.out_channels, p, p)
        hidden = hidden.permute(0, 3, 1, 4, 2, 5).reshape(bs, self.out_channels, t_orig, h_pad, w_pad)
        out = hidden[:, :, :, :h_orig, :w_orig]
        return out if len(input_shape) >= 5 else out.squeeze(2)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.default_ref_method == TIMESTEP_ZERO:
            # Remi: a 2511 file found by its name carries no marker; do not report the buffer as missing
            state_dict.setdefault(prefix + TIMESTEP_ZERO_MARKER, torch.tensor([]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def process_img(self, x, index=0, h_offset=0, w_offset=0):
        bs, c, t, h, w = x.shape
        patch_size = self.patch_size
        hidden_states = pad_to_patch_size(x, (1, self.patch_size, self.patch_size))
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(orig_shape[0], orig_shape[1], orig_shape[-2] // 2, 2, orig_shape[-1] // 2, 2)
        hidden_states = hidden_states.permute(0, 2, 4, 1, 3, 5)
        hidden_states = hidden_states.reshape(orig_shape[0], (orig_shape[-2] // 2) * (orig_shape[-1] // 2), orig_shape[1] * 4)
        h_len = (h + (patch_size // 2)) // patch_size
        w_len = (w + (patch_size // 2)) // patch_size

        h_offset = (h_offset + (patch_size // 2)) // patch_size
        w_offset = (w_offset + (patch_size // 2)) // patch_size

        img_ids = torch.zeros((h_len, w_len, 3), device=x.device)
        # Remi: rows / columns centred as diffusers' QwenEmbedRope(scale_rope=True): an odd side starts at -(n - n // 2), not -(n // 2)
        img_ids[:, :, 0] = img_ids[:, :, 1] + index
        img_ids[:, :, 1] = img_ids[:, :, 1] + torch.linspace(h_offset, h_len - 1 + h_offset, steps=h_len, device=x.device, dtype=x.dtype).unsqueeze(1) - (h_len - h_len // 2)
        img_ids[:, :, 2] = img_ids[:, :, 2] + torch.linspace(w_offset, w_len - 1 + w_offset, steps=w_len, device=x.device, dtype=x.dtype).unsqueeze(0) - (w_len - w_len // 2)
        return hidden_states, repeat(img_ids, "h w c -> b (h w) c", b=bs), orig_shape

    def embed_references(self, x, hidden_states, img_ids, timestep, kwargs):
        """Append the reference latents (``dynamic_args.ref_latents``) to the image tokens; returns
        ``(hidden_states, img_ids, timestep, timestep_zero_index, txt_start)``."""
        num_embeds = hidden_states.shape[1]
        ref_latents: list[torch.Tensor] = dynamic_args.ref_latents
        sizes = [tuple(x.shape[-2:])]

        timestep_zero_index = None
        if bool(ref_latents):
            h = 0
            w = 0
            index = 0
            ref_method = kwargs.get("ref_latents_method") or resolve_ref_method(self.default_ref_method)
            index_ref_method = ref_method in ("index", TIMESTEP_ZERO)
            for ref in ref_latents:
                if index_ref_method:
                    index += 1
                    h_offset = 0
                    w_offset = 0
                    sizes.append(tuple(ref.shape[-2:]))
                else:
                    index = 1
                    h_offset = 0
                    w_offset = 0
                    if ref.shape[-2] + h > ref.shape[-1] + w:
                        w_offset = w
                    else:
                        h_offset = h
                    h = max(h, ref.shape[-2] + h_offset)
                    w = max(w, ref.shape[-1] + w_offset)

                kontext, kontext_ids, _ = self.process_img(ref.to(x), index=index, h_offset=h_offset, w_offset=w_offset)
                # the engine stores one reference (x[:1]); the sampler's batch may hold more rows
                if kontext.shape[0] != hidden_states.shape[0]:
                    kontext = kontext.expand(hidden_states.shape[0], *kontext.shape[1:])
                if kontext_ids.shape[0] != img_ids.shape[0]:
                    kontext_ids = kontext_ids.expand(img_ids.shape[0], *kontext_ids.shape[1:])
                hidden_states = torch.cat([hidden_states, kontext], dim=1)
                img_ids = torch.cat([img_ids, kontext_ids], dim=1)

            if ref_method == TIMESTEP_ZERO and index > 0:
                # Remi: Qwen-Image-Edit-2511 embeds the reference tokens at timestep 0 (ComfyUI
                # "index_timestep_zero", diffusers zero_cond_t), the noisy tokens at t
                timestep = torch.cat([timestep, timestep * 0], dim=0)
                timestep_zero_index = num_embeds

        # Remi: the text positions start after the largest image, the references included, as in diffusers'
        # QwenEmbedRope (ComfyUI counts only the noisy latent)
        half = self.patch_size // 2
        txt_start = max(max(((hh + half) // self.patch_size) // 2, ((ww + half) // self.patch_size) // 2) for hh, ww in sizes)
        return hidden_states, img_ids, timestep, timestep_zero_index, txt_start

    def forward(self, x, timesteps, context, attention_mask=None, guidance: torch.Tensor = None, transformer_options={}, control=None, **kwargs):
        timestep = timesteps
        encoder_hidden_states = context
        encoder_hidden_states_mask = attention_mask

        hidden_states, img_ids, orig_shape = self.process_img(x)
        num_embeds = hidden_states.shape[1]

        hidden_states, img_ids, timestep, timestep_zero_index, txt_start = self.embed_references(x, hidden_states, img_ids, timestep, kwargs)
        ref_method = (kwargs.get("ref_latents_method") or resolve_ref_method(self.default_ref_method)) if dynamic_args.ref_latents else None
        image_rotary_emb = self._cached_rope(x, img_ids, context.shape[1], txt_start, timestep_zero_index, ref_method=ref_method)
        del img_ids

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self._embed_txt(encoder_hidden_states, transformer_options)

        if guidance is not None:
            guidance = guidance * 1000

        temb = self.time_text_embed(timestep, hidden_states) if guidance is None else self.time_text_embed(timestep, guidance, hidden_states)

        opts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        patches_replace = opts.get("patches_replace", {})
        patches = opts.get("patches", {})
        blocks_replace = patches_replace.get("dit", {})
        opts["img_token_start"] = encoder_hidden_states.shape[1]
        opts["total_blocks"] = len(self.transformer_blocks)
        opts["block_type"] = "double"

        for i, block in enumerate(self.transformer_blocks):
            opts["block_index"] = i
            if ("double_block", i) in blocks_replace:

                def block_wrap(args):
                    out = {}
                    out["txt"], out["img"] = block(hidden_states=args["img"], encoder_hidden_states=args["txt"], encoder_hidden_states_mask=encoder_hidden_states_mask, temb=args["vec"], image_rotary_emb=args["pe"], timestep_zero_index=timestep_zero_index, transformer_options=args.get("transformer_options"))
                    return out

                out = blocks_replace[("double_block", i)]({"img": hidden_states, "txt": encoder_hidden_states, "vec": temb, "pe": image_rotary_emb, "transformer_options": opts}, {"original_block": block_wrap})
                hidden_states = out["img"]
                encoder_hidden_states = out["txt"]
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    timestep_zero_index=timestep_zero_index,
                    transformer_options=opts,
                )

            if "double_block" in patches:
                for p in patches["double_block"]:
                    out = p({"img": hidden_states, "txt": encoder_hidden_states, "x": x, "block_index": i})
                    hidden_states = out["img"]
                    encoder_hidden_states = out["txt"]

            if control is not None:  # Controlnet
                control_i = control.get("input")
                if i < len(control_i):
                    add = control_i[i]
                    if add is not None:
                        hidden_states[:, : add.shape[1]] += add

        if timestep_zero_index is not None:
            temb = temb.chunk(2, dim=0)[0]

        hidden_states = self.qwen_final_input(hidden_states[:, :num_embeds])
        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.view(orig_shape[0], orig_shape[-2] // 2, orig_shape[-1] // 2, orig_shape[1], 2, 2)
        hidden_states = hidden_states.permute(0, 3, 1, 4, 2, 5)
        return hidden_states.reshape(orig_shape)[:, :, :, : x.shape[-2], : x.shape[-1]]
