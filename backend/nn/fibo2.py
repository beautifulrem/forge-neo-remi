"""Bria Fibo 2.0 DiT (8.1B Dev & 4-step Edit Turbo), ported from the released weights.

The network is Z-Image's single-stream block stack plus a Perceiver text resampler:
- 2 noise-refiner blocks over the image (and the reference images, clean tokens);
- a 2-layer Perceiver squeezing Qwen3-VL-4B hidden states into 256-512 gist tokens;
- 44 main blocks over [gist, image, references], five of which (6, 14, 22, 30, 38)
  also cross-attend to their own text bundle through a tanh-gated cross-attention;
- per-token AdaLN: image tokens use the timestep, gist and reference tokens t = 0.

The native layout is ComfyUI's repack (``Comfy-Org/Fibo-2.0``: fused ``attention.qkv``,
``to_kv`` and ``feed_forward.w13`` with the SwiGLU width zero padded to 9728). The diffusers
layout (``briaai/Fibo-2.0-dev`` / ``-edit-turbo``, ``BriaFibo2Transformer2DModel``) is
converted to it on load.

References: diffusers ``models/transformers/transformer_bria_fibo2.py`` and
``pipelines/bria_fibo2/pipeline_bria_fibo2.py``; ComfyUI ``comfy/ldm/fibo2/model.py``.
"""

from __future__ import annotations

import math
import os
import weakref
from collections import OrderedDict
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.args import dynamic_args
from backend.attention import attention_function
from backend.nn.flux import EmbedND
from backend.nn.lumina import FinalLayer, JointAttention, TimestepEmbedder
from backend.utils import fp16_fix

FIBO2_MAX_REFERENCES = 5  # the pipeline edits up to 5 images at once
FIBO2_TEXT_IMAGES_MAX_SIGMA = 0.9  # above it a generation runs on the caption without the images of its text
FIBO2_BUNDLES = 6  # the Perceiver's text bundle, then one per injection block
FIBO2_BUNDLE_DIM = 7680  # three Qwen3-VL-4B layers of 2560

# Qwen3-VL-4B hidden states behind the six bundles (``hidden_states[i]``, the input of layer i)
FIBO2_TEXT_LAYERS: tuple[tuple[int, int, int], ...] = ((9, 20, 31), (5, 16, 27), (7, 18, 29), (9, 20, 31), (11, 22, 33), (13, 24, 35))

DIFFUSERS_CLASS = "BriaFibo2Transformer2DModel"
DIFFUSERS_PIPELINE_CLASSES = ("BriaFibo2Pipeline",)

FIBO2_SENSITIVE_PREFIXES: tuple[str, ...] = (
    "x_embedder.",
    "t_embedder.",
    "final_layer.",
    "perceiver.latent_queries",
    "perceiver.norm_out.",
)

# the linears ComfyUI's int8 ConvRot repack quantizes (adaLN modulation stays bf16)
FIBO2_INT8_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".attention.qkv.weight",
    ".attention.out.weight",
    ".cross_attention.to_q.weight",
    ".cross_attention.to_kv.weight",
    ".cross_attention.to_out.weight",
    ".self_attention.to_q.weight",
    ".self_attention.to_kv.weight",
    ".self_attention.to_out.weight",
    ".feed_forward.w13.weight",
    ".feed_forward.w2.weight",
    ".ffn.w13.weight",
    ".ffn.w2.weight",
)
FIBO2_BLOCK_PREFIXES: tuple[str, ...] = ("layers.", "noise_refiner.", "perceiver.layers.")

_GIST_CACHE_MAX = 4
_ROPE_CACHE_MAX = 4


def gist_count(text_len: int, min_gist: int = 256, max_gist: int = 512, step: int = 64, min_text: int = 256, max_text: int = 2048) -> int:
    """Gist tokens for a prompt of ``text_len`` tokens: ``min_gist`` up to ``min_text`` tokens,
    rising linearly to ``max_gist`` at ``max_text``, rounded up to a multiple of ``step``."""

    ratio = min(1.0, max(0.0, (float(text_len) - min_text) / (max_text - min_text)))
    raw = min_gist + ratio * (max_gist - min_gist)
    return max(min_gist, min(max_gist, int(math.ceil(raw / step)) * step))


def _tensor_version(tensor: torch.Tensor) -> int:
    return -1 if tensor.is_inference() else int(getattr(tensor, "_version", 0))


def _per_token(x: torch.Tensor, noisy: torch.Tensor, clean: torch.Tensor, span: tuple[int, int] | None) -> torch.Tensor:
    """``x * value`` with the noisy value on the ``span`` tokens and the clean value elsewhere."""

    if span is None:
        return x * noisy.unsqueeze(1)
    a, b = span
    return torch.cat((x[:, :a] * clean.unsqueeze(1), x[:, a:b] * noisy.unsqueeze(1), x[:, b:] * clean.unsqueeze(1)), dim=1)


class Fibo2Attention(nn.Module):
    """RoPE-free attention: the text cross-attention and the Perceiver's self-attention."""

    def __init__(self, dim: int, n_heads: int, kv_dim: int, norm_eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(kv_dim, 2 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.RMSNorm(dim // n_heads, eps=norm_eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(dim // n_heads, eps=norm_eps, elementwise_affine=True)

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None = None, transformer_options={}) -> torch.Tensor:
        q = self.norm_q(self.to_q(x).unflatten(-1, (self.n_heads, -1)))
        k, v = self.to_kv(context).unflatten(-1, (2, self.n_heads, -1)).unbind(2)
        k = self.norm_k(k)
        out = attention_function(q.movedim(1, 2), k.movedim(1, 2), v.movedim(1, 2), self.n_heads, mask, skip_reshape=True, transformer_options=transformer_options)
        return self.to_out(out)


class Fibo2FeedForward(nn.Module):
    """SwiGLU with ``w1`` and ``w3`` fused into ``w13`` (gate first, up second)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w13 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(fp16_fix(F.silu(gate) * up))


class Fibo2Block(nn.Module):
    """Z-Image's block; with ``cap_feat_dim`` an injection block that also reads its text bundle."""

    def __init__(self, dim: int, n_heads: int, ffn_dim: int, norm_eps: float, cap_feat_dim: int | None = None):
        super().__init__()
        self.attention = JointAttention(dim, n_heads, None, True)
        self.attention.q_norm.eps = self.attention.k_norm.eps = norm_eps
        self.feed_forward = Fibo2FeedForward(dim, ffn_dim)
        self.attention_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.attention_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.adaLN_modulation = nn.Sequential(nn.Linear(min(dim, 256), 4 * dim, bias=True))
        self.cross_attention = None
        if cap_feat_dim is not None:
            self.cross_attn_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
            self.cross_attention = Fibo2Attention(dim, n_heads, cap_feat_dim, norm_eps)
            self.cross_attn_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
            self.cross_attn_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, freqs_cis, adaln_noisy, adaln_clean=None, span=None, context=None, transformer_options={}):
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_noisy).chunk(4, dim=1)
        if span is not None:
            c_scale_msa, c_gate_msa, c_scale_mlp, c_gate_mlp = self.adaLN_modulation(adaln_clean).chunk(4, dim=1)
        else:
            c_scale_msa = c_gate_msa = c_scale_mlp = c_gate_mlp = None

        def scale(h, s, cs):
            return _per_token(h, 1.0 + s, None if cs is None else 1.0 + cs, span)

        def gate(h, g, cg):
            return _per_token(h, g.tanh(), None if cg is None else cg.tanh(), span)

        y = self.attention(scale(self.attention_norm1(x), scale_msa, c_scale_msa), None, freqs_cis, transformer_options=transformer_options)
        x = x + gate(self.attention_norm2(fp16_fix(y)), gate_msa, c_gate_msa)
        if self.cross_attention is not None:
            y = self.cross_attention(self.cross_attn_norm1(x), context, transformer_options=transformer_options)
            x = x + self.cross_attn_gate.to(y).tanh() * self.cross_attn_norm2(y)
        y = self.feed_forward(scale(self.ffn_norm1(x), scale_mlp, c_scale_mlp))
        return fp16_fix(x + gate(self.ffn_norm2(fp16_fix(y)), gate_mlp, c_gate_mlp))


class Fibo2PerceiverLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, cap_feat_dim: int, norm_eps: float):
        super().__init__()
        self.cross_attn_norm = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.cross_attention = Fibo2Attention(dim, n_heads, cap_feat_dim, norm_eps)
        self.self_attn_norm = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.self_attention = Fibo2Attention(dim, n_heads, dim, norm_eps)
        self.ffn_norm = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn = Fibo2FeedForward(dim, ffn_dim)

    def forward(self, x, context, transformer_options={}):
        x = x + self.cross_attention(self.cross_attn_norm(x), context, transformer_options=transformer_options)
        y = self.self_attn_norm(x)
        x = x + self.self_attention(y, y, transformer_options=transformer_options)
        return x + self.ffn(self.ffn_norm(x))


class Fibo2Perceiver(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_dim: int, cap_feat_dim: int, num_queries: int, num_layers: int, norm_eps: float):
        super().__init__()
        self.latent_queries = nn.Parameter(torch.empty(num_queries, dim))
        self.layers = nn.ModuleList([Fibo2PerceiverLayer(dim, n_heads, ffn_dim, cap_feat_dim, norm_eps) for _ in range(num_layers)])
        self.norm_out = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)

    def forward(self, context: torch.Tensor, num_gist: int, transformer_options={}) -> torch.Tensor:
        x = self.latent_queries[:num_gist].to(device=context.device, dtype=context.dtype).unsqueeze(0).expand(context.shape[0], -1, -1)
        for layer in self.layers:
            x = layer(x, context, transformer_options)
        return self.norm_out(x)


class Fibo2Transformer(nn.Module):
    """Bria Fibo 2.0 DiT on 128-channel FLUX.2 latents (2x2 patches already packed)."""

    is_fibo2 = True

    def __init__(
        self,
        in_channels: int = 128,
        dim: int = 3584,
        n_heads: int = 28,
        n_layers: int = 44,
        n_refiner_layers: int = 2,
        injection_layers: tuple[int, ...] = (6, 14, 22, 30, 38),
        cap_feat_dim: int = FIBO2_BUNDLE_DIM,
        perceiver_layers: int = 2,
        max_gist_tokens: int = 512,
        ffn_dim: int = 9728,
        norm_eps: float = 1e-5,
        rope_theta: float = 256.0,
        axes_dims: tuple[int, ...] = (32, 48, 48),
        t_scale: float = 1000.0,
        is_edit_turbo: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.dim = dim
        self.n_heads = n_heads
        self.max_gist_tokens = max_gist_tokens
        self.injection_layers = tuple(int(i) for i in injection_layers)
        self.cap_feat_dim = cap_feat_dim
        self.t_scale = t_scale
        self.is_edit_turbo = bool(is_edit_turbo)

        self.x_embedder = nn.Linear(in_channels, dim, bias=True)
        self.t_embedder = TimestepEmbedder(1024, output_size=min(dim, 256))
        self.noise_refiner = nn.ModuleList([Fibo2Block(dim, n_heads, ffn_dim, norm_eps) for _ in range(n_refiner_layers)])
        self.perceiver = Fibo2Perceiver(dim, n_heads, ffn_dim, cap_feat_dim, max_gist_tokens, perceiver_layers, norm_eps)
        self.layers = nn.ModuleList([Fibo2Block(dim, n_heads, ffn_dim, norm_eps, cap_feat_dim if i in self.injection_layers else None) for i in range(n_layers)])
        self.fibo_final_input = nn.Identity()  # Spectrum pre-head capture seam (0 params)
        self.final_layer = FinalLayer(dim, 1, in_channels, z_image_modulation=True)
        self.rope_embedder = EmbedND(dim=dim // n_heads, theta=rope_theta, axes_dim=list(axes_dims))

        self._gist_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._rope_cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()

    # region caches

    def clear_caches(self) -> None:
        self._gist_cache.clear()
        self._rope_cache.clear()

    def _apply(self, fn, *args, **kwargs):
        self.clear_caches()
        return super()._apply(fn, *args, **kwargs)

    def _rope(self, num_gist: int, h: int, w: int, ref_grids: tuple[tuple[int, int], ...], device) -> torch.Tensor:
        key = (num_gist, h, w, ref_grids, device)
        if (cached := self._rope_cache.get(key)) is not None:
            self._rope_cache.move_to_end(key)
            return cached

        def grid(plane: int, gh: int, gw: int) -> torch.Tensor:
            ids = torch.zeros(gh * gw, 3, dtype=torch.float32, device=device)
            ids[:, 0] = plane
            ids[:, 1] = torch.arange(gh, dtype=torch.float32, device=device).repeat_interleave(gw)
            ids[:, 2] = torch.arange(gw, dtype=torch.float32, device=device).repeat(gh)
            return ids

        gist_ids = torch.zeros(num_gist, 3, dtype=torch.float32, device=device)
        gist_ids[:, 0] = torch.arange(1, num_gist + 1, dtype=torch.float32, device=device)
        plane = self.max_gist_tokens + 1  # the image's plane whatever the gist count; reference k on plane + 1 + k
        parts = [gist_ids, grid(plane, h, w)] + [grid(plane + 1 + k, rh, rw) for k, (rh, rw) in enumerate(ref_grids)]
        freqs = self.rope_embedder(torch.cat(parts).unsqueeze(0)).movedim(1, 2)
        self._rope_cache[key] = freqs
        while len(self._rope_cache) > _ROPE_CACHE_MAX:
            self._rope_cache.popitem(last=False)
        return freqs

    def _gist(self, context: torch.Tensor, num_gist: int, transformer_options: dict) -> torch.Tensor:
        """The Perceiver reads the context's first bundle, not the timestep: cache its output across steps,
        keyed by the context tensor the sampler passes each step (a ``chunk`` view would be new every call)."""

        def run():
            return self.perceiver(context[..., : self.cap_feat_dim], num_gist, transformer_options)

        hooked = any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None) for m in self.perceiver.modules())
        if torch.is_grad_enabled() or hooked:
            return run()
        params = tuple((id(p), p.data_ptr(), _tensor_version(p), p.device, p.dtype) for p in self.perceiver.parameters())
        key = (id(context), context.data_ptr(), _tensor_version(context), tuple(context.shape), context.dtype, context.device, num_gist, params)
        entry = self._gist_cache.get(key)
        if entry is not None and entry[0]() is context:
            self._gist_cache.move_to_end(key)
            return entry[1]
        out = run()
        try:
            self._gist_cache[key] = (weakref.ref(context), out)
        except TypeError:
            return out
        while len(self._gist_cache) > _GIST_CACHE_MAX:
            self._gist_cache.popitem(last=False)
        return out

    # endregion

    def _t_embed(self, sigma: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.t_embedder(sigma.float() * self.t_scale, dtype=dtype)

    def compute_fibo_final(self, feature: torch.Tensor, timestep: torch.Tensor, input_shape: tuple[int, ...]) -> torch.Tensor:
        """Time embedding + ``final_layer`` on a cached / forecast pre-head image feature (Spectrum)."""

        b = feature.shape[0]
        h, w = int(input_shape[-2]), int(input_shape[-1])
        t = timestep.reshape(-1)
        if t.shape[0] == 1 and b > 1:
            t = t.expand(b)
        out = self.final_layer(feature, self._t_embed(t, feature.dtype))
        return out.transpose(1, 2).reshape(b, self.in_channels, h, w)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, ref_latents: list[torch.Tensor] | None = None, transformer_options={}, **kwargs) -> torch.Tensor:
        """``timesteps`` is the flow sigma (1 = noise); the output is the velocity ``noise - x0``.
        ``context`` is (B, L, 6 * 7680): the Perceiver's bundle, then one per injection block."""

        if transformer_options is None:
            transformer_options = {}
        B, C, H, W = x.shape
        dtype, device = x.dtype, x.device
        if ref_latents is None:
            ref_latents = list(dynamic_args.ref_latents or [])
        refs = []
        for ref in ref_latents[:FIBO2_MAX_REFERENCES]:
            ref = ref.squeeze(2) if ref.ndim == 5 else ref
            ref = ref.to(device=device, dtype=dtype)
            if ref.shape[0] != B:
                ref = ref[:1].expand(B, -1, -1, -1) if ref.shape[0] == 1 else ref.repeat(B // ref.shape[0], 1, 1, 1)
            refs.append(ref)

        timesteps = timesteps.reshape(-1)
        if timesteps.shape[0] != B:
            timesteps = timesteps[:1].expand(B)
        adaln = self._t_embed(torch.cat((timesteps, torch.zeros_like(timesteps[:1]))), dtype)
        adaln_noisy, adaln_clean = adaln[:B], adaln[B:].expand(B, -1)

        base = kwargs.get("fibo_base_context")
        if base is not None and float(timesteps.max()) > FIBO2_TEXT_IMAGES_MAX_SIGMA:
            # a generation whose caption has text to draw runs its noisiest steps on the caption without the text images
            context = base
        context = context.to(device=device, dtype=dtype)
        if context.shape[0] != B:
            context = context[:1].expand(B, -1, -1) if context.shape[0] == 1 else context.repeat(B // context.shape[0], 1, 1)
        bundles = context.chunk(1 + len(self.injection_layers), dim=-1)
        num_gist = gist_count(context.shape[1], min_gist=min(256, self.max_gist_tokens), max_gist=self.max_gist_tokens, step=min(64, self.max_gist_tokens))

        n_img = H * W
        tokens = [x.flatten(2).transpose(1, 2)] + [r.flatten(2).transpose(1, 2) for r in refs]
        img = self.x_embedder(torch.cat(tokens, dim=1))
        freqs = self._rope(num_gist, H, W, tuple((int(r.shape[-2]), int(r.shape[-1])) for r in refs), device)

        refiner_span = (0, n_img) if refs else None
        for block in self.noise_refiner:
            img = block(img, freqs[:, num_gist:], adaln_noisy, adaln_clean, refiner_span, transformer_options=transformer_options)

        gist = self._gist(context, num_gist, transformer_options)
        text = dict(zip(self.injection_layers, bundles[1:], strict=False))
        hidden = torch.cat((gist, img), dim=1)
        del img
        span = (num_gist, num_gist + n_img)

        opts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        blocks_replace = opts.get("patches_replace", {}).get("dit", {})
        opts["total_blocks"] = len(self.layers)
        opts["block_type"] = "single"
        for i, block in enumerate(self.layers):
            opts["block_index"] = i
            if ("single_block", i) in blocks_replace:

                def block_wrap(args, _block=block, _i=i):
                    return {"img": _block(args["img"], args["pe"], args["vec"], adaln_clean, span, text.get(_i), args["transformer_options"])}

                hidden = blocks_replace[("single_block", i)]({"img": hidden, "vec": adaln_noisy, "pe": freqs, "transformer_options": opts}, {"original_block": block_wrap})["img"]
            else:
                hidden = block(hidden, freqs, adaln_noisy, adaln_clean, span, text.get(i), opts)

        feature = self.fibo_final_input(hidden[:, span[0] : span[1]])
        out = self.final_layer(feature, adaln_noisy)
        return out.transpose(1, 2).reshape(B, C, H, W)


# region Layout detection & diffusers conversion


def _strip_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def is_fibo2_state_dict(state_dict: Mapping[str, object]) -> bool:
    """The released Fibo 2.0 transformer, in either the ComfyUI or the diffusers layout."""

    keys = {_strip_prefix(k) for k in state_dict}
    return "perceiver.latent_queries" in keys and ("perceiver.layers.0.cross_attention.to_kv.weight" in keys or "perceiver.layers.0.cross_attention.to_k.weight" in keys)


def is_diffusers_fibo2_transformer(state_dict: Mapping[str, object]) -> bool:
    keys = {_strip_prefix(k) for k in state_dict}
    return "perceiver.latent_queries" in keys and "perceiver.layers.0.cross_attention.to_k.weight" in keys and "layers.0.attention.to_q.weight" in keys


_UNFUSABLE_SIDECARS = (".weight_scale", ".comfy_quant", ".input_scale", ".scale_weight")


def convert_diffusers_fibo2_transformer(state_dict: Mapping[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor]:
    """diffusers ``BriaFibo2Transformer2DModel`` keys -> the native (ComfyUI repack) layout:
    ``to_q/to_k/to_v`` -> ``qkv``, cross / Perceiver ``to_k/to_v`` -> ``to_kv``, ``w1/w3`` -> ``w13``,
    ``to_out.0`` -> ``out`` / ``to_out``, ``norm_q/norm_k`` -> ``q_norm/k_norm`` in the RoPE attention."""

    sd = {_strip_prefix(k): v for k, v in state_dict.items()}
    if bad := sorted(k for k in sd if k.endswith(_UNFUSABLE_SIDECARS)):
        raise ValueError(f"Bria Fibo 2.0: pre-quantized diffusers-layout weights cannot be fused ({bad[0]}); use the bf16 diffusers release or the Comfy-Org repack")
    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    def take(*keys: str) -> list[torch.Tensor]:
        consumed.update(keys)
        return [sd[k] for k in keys]

    stems = sorted({k.rsplit(".", 2)[0] for k in sd if k.endswith((".to_q.weight", ".w1.weight"))})
    for stem in stems:
        if stem.endswith(".attention"):
            out[f"{stem}.qkv.weight"] = torch.cat(take(f"{stem}.to_q.weight", f"{stem}.to_k.weight", f"{stem}.to_v.weight"), dim=0)
            out[f"{stem}.out.weight"] = take(f"{stem}.to_out.0.weight")[0]
            out[f"{stem}.q_norm.weight"] = take(f"{stem}.norm_q.weight")[0]
            out[f"{stem}.k_norm.weight"] = take(f"{stem}.norm_k.weight")[0]
        elif stem.endswith(("cross_attention", "self_attention")):
            out[f"{stem}.to_q.weight"] = take(f"{stem}.to_q.weight")[0]
            out[f"{stem}.to_kv.weight"] = torch.cat(take(f"{stem}.to_k.weight", f"{stem}.to_v.weight"), dim=0)
            out[f"{stem}.to_out.weight"] = take(f"{stem}.to_out.0.weight")[0]
        elif f"{stem}.w3.weight" in sd:
            out[f"{stem}.w13.weight"] = torch.cat(take(f"{stem}.w1.weight", f"{stem}.w3.weight"), dim=0)
    for k, v in sd.items():
        if k not in consumed:
            out[k] = v
    return {f"{output_prefix}{k}": v for k, v in out.items()}


def fibo2_unet_config(state_dict: Mapping[str, torch.Tensor], key_prefix: str = "") -> dict:
    """Architecture hyper-parameters from a native-layout state dict (as ComfyUI detects them)."""

    keys = [k[len(key_prefix) :] for k in state_dict if k.startswith(key_prefix)]

    def count(prefix: str) -> int:
        n = 0
        while any(k.startswith(f"{prefix}{n}.") for k in keys):
            n += 1
        return n

    max_gist, dim = state_dict[f"{key_prefix}perceiver.latent_queries"].shape
    n_layers = count("layers.")
    keyset = set(keys)
    return {
        "image_model": "fibo2",
        "dim": int(dim),
        "max_gist_tokens": int(max_gist),
        "n_heads": int(dim) // 128,
        "in_channels": int(state_dict[f"{key_prefix}final_layer.linear.weight"].shape[0]),
        "n_layers": n_layers,
        "n_refiner_layers": count("noise_refiner."),
        "perceiver_layers": count("perceiver.layers."),
        "injection_layers": [i for i in range(n_layers) if f"layers.{i}.cross_attn_gate" in keyset],
        "ffn_dim": int(state_dict[f"{key_prefix}layers.0.feed_forward.w2.weight"].shape[1]),
        "cap_feat_dim": int(state_dict[f"{key_prefix}perceiver.layers.0.cross_attention.to_kv.weight"].shape[1]),
    }


# endregion


# region Diffusers folders


def is_fibo2_diffusers_dir(path: os.PathLike | str) -> bool:
    from backend.nn.anima_diffusers import is_pipeline_diffusers_dir

    return is_pipeline_diffusers_dir(path, class_tokens=DIFFUSERS_PIPELINE_CLASSES, transformer_class=DIFFUSERS_CLASS)


def is_sharded_fibo2_transformer_dir(path: os.PathLike | str) -> bool:
    from backend.nn.anima_diffusers import is_sharded_transformer_dir

    return is_sharded_transformer_dir(path, transformer_class=DIFFUSERS_CLASS, weight_map_pred=lambda wm: "perceiver.latent_queries" in wm)


def is_fibo2_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_fibo2_diffusers_dir(path) or is_sharded_fibo2_transformer_dir(path)


def fibo2_diffusers_primary_file(path: os.PathLike | str) -> str | None:
    from backend.nn.anima_diffusers import diffusers_primary_file

    return diffusers_primary_file(path)


def is_fibo2_turbo_path(path: os.PathLike | str) -> bool:
    """Dev and Edit Turbo share one layout, so the name tells them apart: the file or folder, its parent for a
    ``transformer`` subfolder, or the repo of a Hugging Face cache snapshot (``models--briaai--Fibo-2.0-edit-turbo``)."""
    parts = os.path.normpath(os.fspath(path)).split(os.sep)
    if parts and parts[-1] == "transformer":
        parts = parts[:-1]
    if len(parts) >= 3 and parts[-2] == "snapshots":
        parts = parts[:-2]
    return bool(parts) and "turbo" in parts[-1].lower()


def load_fibo2_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """A ``briaai/Fibo-2.0-*`` Diffusers folder (or its ``transformer`` folder alone): the
    transformer in the native layout, plus Qwen3-VL-4B and the FLUX.2 VAE when present."""

    from backend.nn.anima_diffusers import _load_component_sd
    from backend.nn.fibo import FIBO_COMMERCIAL_USE, FIBO_LICENSE, FIBO_LICENSE_NOTICE
    from backend.nn.krea_diffusers import normalize_qwen3vl_key

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline:
        transformer_dir = root

    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"Bria Fibo 2.0 Diffusers directory has no transformer weights: {transformer_dir}")
    native = convert_diffusers_fibo2_transformer(raw) if is_diffusers_fibo2_transformer(raw) else {_strip_prefix(k): v for k, v in raw.items()}
    del raw
    sd: dict[str, torch.Tensor] = {f"model.diffusion_model.{k}": v for k, v in native.items()}
    del native

    metadata = dict(metadata or {})
    metadata.setdefault("license", FIBO_LICENSE)
    metadata.setdefault("license_notice", FIBO_LICENSE_NOTICE)
    metadata.setdefault("commercial_use", str(FIBO_COMMERCIAL_USE).lower())
    if is_fibo2_turbo_path(root):
        metadata["fibo_variant"] = "edit_turbo"

    if not is_pipeline:
        return sd, metadata

    te_dir = os.path.join(root, "text_encoder")
    if os.path.isdir(te_dir):
        te_sd, _ = _load_component_sd(te_dir)
        for key, value in te_sd.items():
            sd[f"text_encoders.qwen3vl_4b.transformer.{normalize_qwen3vl_key(key)}"] = value
        del te_sd

    vae_dir = os.path.join(root, "vae")
    if os.path.isdir(vae_dir):
        vae_sd, _ = _load_component_sd(vae_dir)
        if "decoder.up_blocks.0.resnets.0.norm1.weight" in vae_sd:
            from modules_forge.packages.huggingface_guess.diffusers_convert import convert_vae_state_dict

            vae_sd = convert_vae_state_dict(vae_sd)
        for key, value in vae_sd.items():
            if key.startswith("decoder.post_quant_conv."):
                key = "post_quant_conv." + key[len("decoder.post_quant_conv.") :]
            elif key.startswith("encoder.quant_conv."):
                key = "quant_conv." + key[len("encoder.quant_conv.") :]
            sd[f"vae.{key}"] = value
        del vae_sd

    return sd, metadata


# endregion


def fast_forward_fibo2(dit, predictor, sigma, input_x, feature):
    """Spectrum pre-head fast-forward for ``Fibo2Transformer``."""

    internal_timestep = predictor.timestep(sigma).float()
    model_output = dit.compute_fibo_final(feature, internal_timestep, tuple(input_x.shape))
    return predictor.calculate_denoised(sigma, model_output.float(), input_x)
