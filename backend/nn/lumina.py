# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/lumina/model.py
# Reference: https://github.com/Alpha-VLLM/Lumina-Image-2.0

import math
import weakref
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from backend.args import dynamic_args
from backend.attention import attention_function
from backend.nn.flux import EmbedND
from backend.operations import main_stream_worker, weights_manual_cast
from backend.quant_ops import ck
from backend.utils import fp16_fix as clamp_fp16
from backend.utils import pad_to_patch_size

_CONTEXT_CACHE_MAX = 4
_ROPE_CACHE_MAX = 4


def _tensor_version(tensor: torch.Tensor) -> int:
    return -1 if tensor.is_inference() else int(getattr(tensor, "_version", 0))


def modulate(x, scale):
    return x * (1 + scale.unsqueeze(1))


def _select_per_token(noisy: torch.Tensor, clean: torch.Tensor, noise_mask: torch.Tensor) -> torch.Tensor:
    """``(B, D)`` noisy / clean modulation picked per token by ``noise_mask`` (``(S,)``, 1 = noisy) -> ``(B, S, D)``."""

    return torch.where(noise_mask.view(1, -1, 1).bool(), noisy.unsqueeze(1), clean.unsqueeze(1))


def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    if not repeat_only:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    else:
        embedding = repeat(timesteps, "b -> b d", d=dim)
    return embedding


class TimestepEmbedder(nn.Module):

    def __init__(self, hidden_size, frequency_embedding_size=256, output_size=None):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, output_size or hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t, dtype, **kwargs):
        t_freq = timestep_embedding(t, self.frequency_embedding_size).to(dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class JointAttention(nn.Module):

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, qk_norm: bool, out_bias: bool = False):
        super().__init__()
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.n_local_heads = n_heads
        self.n_local_kv_heads = self.n_kv_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = dim // n_heads
        self.qk_norm = qk_norm

        self.qkv = nn.Linear(dim, (n_heads + self.n_kv_heads + self.n_kv_heads) * self.head_dim, bias=False)
        self.out = nn.Linear(n_heads * self.head_dim, dim, bias=out_bias)

        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, elementwise_affine=True)
            self.k_norm = nn.RMSNorm(self.head_dim, elementwise_affine=True)
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor, transformer_options={}) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        xq, xk, xv = torch.split(
            self.qkv(x),
            [
                self.n_local_heads * self.head_dim,
                self.n_local_kv_heads * self.head_dim,
                self.n_local_kv_heads * self.head_dim,
            ],
            dim=-1,
        )
        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        if self.qk_norm:
            q_scale, _, q_offload_stream = weights_manual_cast(self.q_norm, xq)
            k_scale, _, k_offload_stream = weights_manual_cast(self.k_norm, xk)
            epsilon = self.q_norm.eps if self.q_norm.eps is not None else torch.finfo(torch.float32).eps
            with main_stream_worker(q_scale, None, q_offload_stream), main_stream_worker(k_scale, None, k_offload_stream):
                if self.n_local_heads == self.n_local_kv_heads:
                    xq, xk = ck.rms_rope(xq, xk, freqs_cis, q_scale, k_scale, epsilon)
                else:
                    xq = ck.rms_rope1(xq, freqs_cis, q_scale, epsilon)
                    xk = ck.rms_rope1(xk, freqs_cis, k_scale, epsilon)
        else:
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)
            xq, xk = ck.apply_rope(xq, xk, freqs_cis)

        n_rep = self.n_local_heads // self.n_local_kv_heads
        if n_rep > 1:
            xk = xk.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
            xv = xv.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
        output = attention_function(xq.movedim(1, 2), xk.movedim(1, 2), xv.movedim(1, 2), self.n_local_heads, x_mask, skip_reshape=True, transformer_options=transformer_options)

        return self.out(output)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, multiple_of: int, ffn_dim_multiplier: float):
        super().__init__()
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def _forward_silu_gating(self, x1, x3):
        return clamp_fp16(F.silu(x1) * x3)

    def forward(self, x):
        return self.w2(self._forward_silu_gating(self.w1(x), self.w3(x)))


class JointTransformerBlock(nn.Module):
    def __init__(self, layer_id: int, dim: int, n_heads: int, n_kv_heads: int, multiple_of: int, ffn_dim_multiplier: float, norm_eps: float, qk_norm: bool, modulation=True, z_image_modulation=False, attn_out_bias=False):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads
        self.attention = JointAttention(dim, n_heads, n_kv_heads, qk_norm, out_bias=attn_out_bias)
        self.feed_forward = FeedForward(
            dim=dim,
            hidden_dim=dim,
            multiple_of=multiple_of,
            ffn_dim_multiplier=ffn_dim_multiplier,
        )
        self.layer_id = layer_id
        self.attention_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)

        self.attention_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)

        self.modulation = modulation
        if modulation:
            if z_image_modulation:
                self.adaLN_modulation = nn.Sequential(
                    nn.Linear(min(dim, 256), 4 * dim, bias=True),
                )
            else:
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(min(dim, 1024), 4 * dim, bias=True),
                )

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor, adaln_input: torch.Tensor = None, transformer_options={}, noise_mask: torch.Tensor = None, adaln_clean: torch.Tensor = None):
        if self.modulation and noise_mask is not None:
            # Z-Image-Omni: noisy tokens follow ``adaln_input`` (t), clean reference tokens ``adaln_clean`` (t = 1)
            noisy = self.adaLN_modulation(adaln_input).chunk(4, dim=1)
            clean = self.adaLN_modulation(adaln_clean).chunk(4, dim=1)
            scale_msa, gate_msa, scale_mlp, gate_mlp = (_select_per_token(n, c, noise_mask) for n, c in zip(noisy, clean))
            x = x + gate_msa.tanh() * self.attention_norm2(clamp_fp16(self.attention(self.attention_norm1(x) * (1 + scale_msa), x_mask, freqs_cis, transformer_options=transformer_options)))
            x = x + gate_mlp.tanh() * self.ffn_norm2(clamp_fp16(self.feed_forward(self.ffn_norm1(x) * (1 + scale_mlp))))
            return x
        if self.modulation:
            assert adaln_input is not None
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=1)

            x = x + gate_msa.unsqueeze(1).tanh() * self.attention_norm2(
                clamp_fp16(
                    self.attention(
                        modulate(self.attention_norm1(x), scale_msa),
                        x_mask,
                        freqs_cis,
                        transformer_options=transformer_options,
                    )
                )
            )
            x = x + gate_mlp.unsqueeze(1).tanh() * self.ffn_norm2(
                clamp_fp16(
                    self.feed_forward(
                        modulate(self.ffn_norm1(x), scale_mlp),
                    )
                )
            )
        else:
            assert adaln_input is None
            x = x + self.attention_norm2(
                clamp_fp16(
                    self.attention(
                        self.attention_norm1(x),
                        x_mask,
                        freqs_cis,
                        transformer_options=transformer_options,
                    )
                )
            )
            x = x + self.ffn_norm2(
                self.feed_forward(
                    self.ffn_norm1(x),
                )
            )
        return x


class FinalLayer(nn.Module):

    def __init__(self, hidden_size, patch_size, out_channels, z_image_modulation=False):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)

        if z_image_modulation:
            min_mod = 256
        else:
            min_mod = 1024

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, min_mod), hidden_size, bias=True),
        )

    def forward(self, x, c, noise_mask=None, c_clean=None):
        if noise_mask is not None:  # Z-Image-Omni per-token (noisy / clean) modulation
            x = self.norm_final(x) * (1 + _select_per_token(self.adaLN_modulation(c), self.adaLN_modulation(c_clean), noise_mask))
            return self.linear(x)
        scale = self.adaLN_modulation(c)
        x = modulate(self.norm_final(x), scale)
        x = self.linear(x)
        return x


class NextDiT(nn.Module):

    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 4,
        dim: int = 4096,
        n_layers: int = 32,
        n_refiner_layers: int = 2,
        n_heads: int = 32,
        n_kv_heads: int = None,
        multiple_of: int = 256,
        ffn_dim_multiplier: float = 4.0,
        norm_eps: float = 1e-5,
        qk_norm: bool = False,
        cap_feat_dim: int = 5120,
        axes_dims: list[int] = (16, 56, 56),
        axes_lens: list[int] = (1, 512, 512),
        rope_theta: float = 10000.0,
        z_image_modulation: bool = False,
        time_scale: float = 1.0,
        pad_tokens_multiple: int = None,
        clip_text_dim=None,
        siglip_feat_dim: int = None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.time_scale = time_scale
        self.pad_tokens_multiple = pad_tokens_multiple

        self.x_embedder = nn.Linear(in_features=patch_size * patch_size * in_channels, out_features=dim, bias=True)

        self.noise_refiner = nn.ModuleList(
            [
                JointTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    multiple_of,
                    ffn_dim_multiplier,
                    norm_eps,
                    qk_norm,
                    modulation=True,
                    z_image_modulation=z_image_modulation,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )
        self.context_refiner = nn.ModuleList(
            [
                JointTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    multiple_of,
                    ffn_dim_multiplier,
                    norm_eps,
                    qk_norm,
                    modulation=False,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )

        self.t_embedder = TimestepEmbedder(min(dim, 1024), output_size=min(dim, 256) if z_image_modulation else None)
        self.cap_embedder = nn.Sequential(
            nn.RMSNorm(cap_feat_dim, eps=norm_eps, elementwise_affine=True),
            nn.Linear(cap_feat_dim, dim, bias=True),
        )

        self.clip_text_pooled_proj = None

        if clip_text_dim is not None:
            self.clip_text_dim = clip_text_dim
            self.clip_text_pooled_proj = nn.Sequential(
                nn.RMSNorm(clip_text_dim, eps=norm_eps, elementwise_affine=True),
                nn.Linear(clip_text_dim, clip_text_dim, bias=True),
            )
            self.time_text_embed = nn.Sequential(
                nn.SiLU(),
                nn.Linear(min(dim, 1024) + clip_text_dim, min(dim, 1024), bias=True),
            )

        self.layers = nn.ModuleList(
            [
                JointTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    multiple_of,
                    ffn_dim_multiplier,
                    norm_eps,
                    qk_norm,
                    z_image_modulation=z_image_modulation,
                    attn_out_bias=False,
                )
                for layer_id in range(n_layers)
            ]
        )
        self.zimage_final_input = nn.Identity()  # Spectrum pre-head capture seam (0 params)
        self.final_layer = FinalLayer(dim, patch_size, self.out_channels, z_image_modulation=z_image_modulation)

        if self.pad_tokens_multiple is not None:
            self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
            self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        # Z-Image-Omni: SigLIP2 semantic tokens of the reference images (diffusers ``siglip_feat_dim``)
        self.siglip_feat_dim = siglip_feat_dim
        if siglip_feat_dim is not None:
            self.siglip_embedder = nn.Sequential(
                nn.RMSNorm(siglip_feat_dim, eps=norm_eps, elementwise_affine=True),
                nn.Linear(siglip_feat_dim, dim, bias=True),
            )
            self.siglip_refiner = nn.ModuleList([JointTransformerBlock(2000 + layer_id, dim, n_heads, n_kv_heads, multiple_of, ffn_dim_multiplier, norm_eps, qk_norm, modulation=False) for layer_id in range(n_refiner_layers)])
            self.siglip_pad_token = nn.Parameter(torch.empty((1, dim)))
        else:
            self.siglip_embedder = self.siglip_refiner = self.siglip_pad_token = None

        assert (dim // n_heads) == sum(axes_dims)
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens
        self.rope_embedder = EmbedND(dim=dim // n_heads, theta=rope_theta, axes_dim=axes_dims)
        self.dim = dim
        self.n_heads = n_heads
        self.z_image_modulation = bool(z_image_modulation)
        self._context_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._rope_cache: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._omni_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._last_cap_len: int = 0
        self._last_img_size: list[tuple[int, int]] = []
        self._last_cap_size: list[int] = []

    def clear_caches(self) -> None:
        """Free cross-step refined context and RoPE caches."""

        self._context_cache.clear()
        self._rope_cache.clear()
        self._omni_cache.clear()

    def _apply(self, fn):
        self.clear_caches()
        return super()._apply(fn)

    @staticmethod
    def _has_online_hooks(module: nn.Module) -> bool:
        for child in module.modules():
            if getattr(child, "weight_function", None) or getattr(child, "bias_function", None):
                return True
        return False

    @staticmethod
    def _module_state_token(module: nn.Module) -> tuple:
        params = tuple((id(p), p.data_ptr(), _tensor_version(p), p.device, p.dtype) for p in module.parameters())
        hooks = tuple(id(f) for child in module.modules() for f in (*getattr(child, "weight_function", ()), *getattr(child, "bias_function", ())))
        return params, hooks

    @staticmethod
    def _options_cacheable(transformer_options: dict) -> bool:
        if torch.is_grad_enabled():
            return False
        if not transformer_options:
            return True
        if transformer_options.get("optimized_attention_override") is not None:
            return False
        patches = transformer_options.get("patches")
        return not (isinstance(patches, dict) and any(patches.values()))

    def _cached_rope(
        self,
        bsz: int,
        cap_len: int,
        h_tokens: int,
        w_tokens: int,
        pad_extra: int,
        ref_grids: tuple[tuple[int, int], ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (bsz, cap_len, h_tokens, w_tokens, pad_extra, ref_grids, device, dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            self._rope_cache.move_to_end(key)
            return cached

        cap_pos_ids = torch.zeros(bsz, cap_len, 3, dtype=torch.float32, device=device)
        cap_pos_ids[:, :, 0] = torch.arange(cap_len, dtype=torch.float32, device=device) + 1.0

        x_pos_ids = torch.zeros((bsz, h_tokens * w_tokens, 3), dtype=torch.float32, device=device)
        x_pos_ids[:, :, 0] = cap_len + 1
        x_pos_ids[:, :, 1] = torch.arange(h_tokens, dtype=torch.float32, device=device).view(-1, 1).repeat(1, w_tokens).flatten()
        x_pos_ids[:, :, 2] = torch.arange(w_tokens, dtype=torch.float32, device=device).view(1, -1).repeat(h_tokens, 1).flatten()
        if pad_extra > 0:
            x_pos_ids = torch.nn.functional.pad(x_pos_ids, (0, 0, 0, pad_extra))

        id_parts = [cap_pos_ids, x_pos_ids]
        for ref_idx, (rh, rw) in enumerate(ref_grids):
            r_ids = torch.zeros((bsz, rh * rw, 3), dtype=torch.float32, device=device)
            r_ids[:, :, 0] = cap_len + 2 + ref_idx
            r_ids[:, :, 1] = torch.arange(rh, dtype=torch.float32, device=device).view(-1, 1).repeat(1, rw).flatten()
            r_ids[:, :, 2] = torch.arange(rw, dtype=torch.float32, device=device).view(1, -1).repeat(rh, 1).flatten()
            id_parts.append(r_ids)

        freqs_cis = self.rope_embedder(torch.cat(id_parts, dim=1)).movedim(1, 2).to(dtype)
        self._rope_cache[key] = freqs_cis
        while len(self._rope_cache) > _ROPE_CACHE_MAX:
            self._rope_cache.popitem(last=False)
        return freqs_cis

    def _refine_context(
        self,
        raw_context: torch.Tensor,
        cap_mask: torch.Tensor | None,
        cap_freqs: torch.Tensor,
        transformer_options: dict,
    ) -> torch.Tensor:
        cacheable = (
            cap_mask is None
            and self._options_cacheable(transformer_options)
            and not self._has_online_hooks(self.cap_embedder)
            and not self._has_online_hooks(self.context_refiner)
        )
        if cacheable:
            key = (
                id(raw_context),
                raw_context.data_ptr(),
                _tensor_version(raw_context),
                tuple(raw_context.shape),
                raw_context.dtype,
                raw_context.device,
                tuple(cap_freqs.shape),
                self._module_state_token(self.cap_embedder),
                self._module_state_token(self.context_refiner),
            )
            entry = self._context_cache.get(key)
            if entry is not None:
                wref, cached = entry
                if wref() is raw_context:
                    self._context_cache.move_to_end(key)
                    return cached
                self._context_cache.pop(key, None)

        cap_feats = self.cap_embedder(raw_context)
        if self.pad_tokens_multiple is not None:
            pad_extra = (-cap_feats.shape[1]) % self.pad_tokens_multiple
            if pad_extra:
                cap_feats = torch.cat(
                    (cap_feats, self.cap_pad_token.to(device=cap_feats.device, dtype=cap_feats.dtype, copy=True).unsqueeze(0).repeat(cap_feats.shape[0], pad_extra, 1)),
                    dim=1,
                )
        for layer in self.context_refiner:
            cap_feats = layer(cap_feats, cap_mask, cap_freqs, transformer_options=transformer_options)

        if cacheable:
            try:
                wref = weakref.ref(raw_context)
            except TypeError:
                return cap_feats
            self._context_cache[key] = (wref, cap_feats)
            while len(self._context_cache) > _CONTEXT_CACHE_MAX:
                self._context_cache.popitem(last=False)
        return cap_feats

    def compute_zimage_final(
        self,
        feature: torch.Tensor,
        timestep: torch.Tensor,
        input_shape: tuple[int, ...],
        *,
        img_size: list[tuple[int, int]] | None = None,
        cap_size: list[int] | None = None,
        clip_text_pooled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run timestep embedding + ``final_layer`` + ``unpatchify`` + negation
        on a cached/forecast pre-head feature (Spectrum)."""

        bs = feature.shape[0]
        h, w = int(input_shape[-2]), int(input_shape[-1])
        p = self.patch_size
        h_pad = ((h + p - 1) // p) * p
        w_pad = ((w + p - 1) // p) * p

        t_in = 1.0 - timestep.reshape(-1)
        if t_in.shape[0] == 1 and bs > 1:
            t_in = t_in.expand(bs)
        t_emb = self.t_embedder(t_in * self.time_scale, dtype=feature.dtype)
        adaln_input = t_emb
        if self.clip_text_pooled_proj is not None:
            if clip_text_pooled is not None:
                pooled = self.clip_text_pooled_proj(clip_text_pooled.to(device=feature.device, dtype=feature.dtype))
            else:
                pooled = torch.zeros((1, self.clip_text_dim), device=feature.device, dtype=feature.dtype)
            adaln_input = self.time_text_embed(torch.cat((t_emb, pooled), dim=-1))

        out = self.final_layer(feature, adaln_input)
        sizes = img_size if img_size is not None else [(h_pad, w_pad)] * bs
        if cap_size is not None:
            caps = cap_size
        elif self._last_cap_size and len(self._last_cap_size) == bs:
            caps = self._last_cap_size
        else:
            caps = [self._last_cap_len] * bs
        unpatched = self.unpatchify(out, sizes, caps, return_tensor=True)[:, :, :h, :w]
        return -unpatched

    def unpatchify(self, x: torch.Tensor, img_size: list[tuple[int, int]], cap_size: list[int], return_tensor=False) -> list[torch.Tensor]:
        pH = pW = self.patch_size
        imgs = []
        for i in range(x.size(0)):
            H, W = img_size[i]
            begin = cap_size[i]
            end = begin + (H // pH) * (W // pW)
            imgs.append(x[i][begin:end].view(H // pH, W // pW, pH, pW, self.out_channels).permute(4, 0, 2, 1, 3).flatten(3, 4).flatten(1, 2))

        if return_tensor:
            imgs = torch.stack(imgs, dim=0)
        return imgs

    def patchify_and_embed(
        self,
        x: list[torch.Tensor] | torch.Tensor,
        cap_feats: torch.Tensor,
        cap_mask: torch.Tensor,
        t: torch.Tensor,
        num_tokens,
        transformer_options={},
        *,
        raw_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], list[int], torch.Tensor]:
        bsz = len(x)
        pH = pW = self.patch_size
        device = x[0].device
        dtype = x[0].dtype

        raw_cap_len = raw_context.shape[1] if raw_context is not None else cap_feats.shape[1]
        cap_pad_extra = (-raw_cap_len) % self.pad_tokens_multiple if self.pad_tokens_multiple is not None else 0
        cap_len = raw_cap_len + cap_pad_extra

        B, C, H, W = x.shape
        x_tok = self.x_embedder(x.view(B, C, H // pH, pH, W // pW, pW).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2))
        H_tokens, W_tokens = H // pH, W // pW
        x_pad_extra = (-x_tok.shape[1]) % self.pad_tokens_multiple if self.pad_tokens_multiple is not None else 0
        if x_pad_extra:
            x_tok = torch.cat((x_tok, self.x_pad_token.to(device=x_tok.device, dtype=dtype, copy=True).unsqueeze(0).repeat(x_tok.shape[0], x_pad_extra, 1)), dim=1)

        freqs_cis = self._cached_rope(bsz, cap_len, H_tokens, W_tokens, x_pad_extra, (), device, dtype)

        # Refine context (cached across denoising steps when raw_context is provided)
        if raw_context is not None:
            cap_feats = self._refine_context(raw_context, cap_mask, freqs_cis[:, :cap_len], transformer_options)
        else:
            if cap_pad_extra:
                cap_feats = torch.cat(
                    (cap_feats, self.cap_pad_token.to(device=cap_feats.device, dtype=cap_feats.dtype, copy=True).unsqueeze(0).repeat(cap_feats.shape[0], cap_pad_extra, 1)),
                    dim=1,
                )
            for layer in self.context_refiner:
                cap_feats = layer(cap_feats, cap_mask, freqs_cis[:, :cap_len], transformer_options=transformer_options)

        x_end = cap_len + x_tok.shape[1]
        padded_img_mask = None
        for layer in self.noise_refiner:
            x_tok = layer(x_tok, padded_img_mask, freqs_cis[:, cap_len:x_end], t, transformer_options=transformer_options)

        padded_full_embed = torch.cat([cap_feats, x_tok], dim=1)
        mask = None
        img_sizes = [(H, W)] * bsz
        l_effective_cap_len = [cap_feats.shape[1]] * bsz
        self._last_cap_len = int(cap_feats.shape[1])
        self._last_img_size = img_sizes
        self._last_cap_size = l_effective_cap_len
        return padded_full_embed, mask, img_sizes, l_effective_cap_len, freqs_cis

    def forward(self, x, timesteps, context, num_tokens=None, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
        t = 1.0 - timesteps
        cap_mask = attention_mask
        bs, c, h, w = x.shape
        x = pad_to_patch_size(x, (self.patch_size, self.patch_size))

        t = self.t_embedder(t * self.time_scale, dtype=x.dtype)  # (N, D)
        adaln_input = t

        if self.clip_text_pooled_proj is not None:
            pooled = kwargs.get("clip_text_pooled", None)
            if pooled is not None:
                pooled = self.clip_text_pooled_proj(pooled)
            else:
                pooled = torch.zeros((1, self.clip_text_dim), device=x.device, dtype=x.dtype)

            adaln_input = self.time_text_embed(torch.cat((t, pooled), dim=-1))

        if ref_latents is None and self.z_image_modulation and getattr(dynamic_args, "zimage", False):
            ref_latents = list(dynamic_args.ref_latents or [])
        if ref_latents and self.z_image_modulation:
            siglip = kwargs.get("siglip_feats", dynamic_args.zimage_siglip)
            segments = kwargs.get("caption_segments", dynamic_args.zimage_segments)
            return self.forward_omni(x[..., :h, :w], timesteps, context, ref_latents, siglip, segments, transformer_options=transformer_options)

        x_is_tensor = isinstance(x, torch.Tensor)
        x, mask, img_size, cap_size, freqs_cis = self.patchify_and_embed(
            x,
            context,
            cap_mask,
            t,
            num_tokens,
            transformer_options=transformer_options,
            raw_context=context,
        )
        freqs_cis = freqs_cis.to(x.device)

        opts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        blocks_replace = opts.get("patches_replace", {}).get("dit", {})
        opts["total_blocks"] = len(self.layers)
        opts["block_type"] = "single"
        for i, layer in enumerate(self.layers):
            opts["block_index"] = i
            if ("single_block", i) in blocks_replace:
                def block_wrap(args):
                    return {"img": layer(args["img"], mask, args["pe"], args["vec"], transformer_options=args["transformer_options"])}

                x = blocks_replace[("single_block", i)]({"img": x, "vec": adaln_input, "pe": freqs_cis, "transformer_options": opts}, {"original_block": block_wrap})["img"]
            else:
                x = layer(x, mask, freqs_cis, adaln_input, transformer_options=opts)

        x = self.zimage_final_input(x)
        x = self.final_layer(x, adaln_input)
        x = self.unpatchify(x, img_size, cap_size, return_tensor=x_is_tensor)[:, :, :h, :w]

        return -x

    # region Z-Image-Omni reference conditioning
    # Port of diffusers 0.37 ``ZImageTransformer2DModel`` omni mode (``patchify_and_embed_omni``,
    # ``_build_unified_sequence``, per-token noisy / clean modulation), the reference implementation
    # ``ZImageOmniPipeline`` runs. Position ids follow it exactly, including two of its quirks: a caption
    # segment's grid is built at the padded length and then gets ``pad`` extra zero ids (so later segments
    # are offset by the earlier segments' padding), and SigLIP features are flattened with
    # ``permute(2, 0, 1).reshape(H * W, C)`` and placed on the latent's pixel (not token) grid.

    _OMNI_SEQ_MULTIPLE = 32
    _OMNI_CACHE_MAX = 8

    @staticmethod
    def omni_segment_lengths(total: int, num_refs: int, segments: tuple[int, int, int]) -> list[int]:
        """Lengths of the ``num_refs + 2`` caption segments of one encoded Omni prompt."""

        head, mid, tail = segments
        fixed = head + mid * (num_refs - 1) + tail
        if total - fixed < 1:
            raise ValueError(f"Z-Image-Omni: a {total}-token prompt is too short for {num_refs} reference(s) {segments}")
        return [head, *([mid] * (num_refs - 1)), total - fixed, tail]

    @staticmethod
    def _omni_ids(n: int, pad: int, axis0: int, h: int, w: int, device) -> torch.Tensor:
        ids = torch.zeros((n + pad, 3), dtype=torch.float32, device=device)
        ids[:n, 0] = axis0
        ids[:n, 1] = torch.arange(h, dtype=torch.float32, device=device).repeat_interleave(w)
        ids[:n, 2] = torch.arange(w, dtype=torch.float32, device=device).repeat(h)
        return ids

    def _omni_rope(self, ids: torch.Tensor, bsz: int, dtype: torch.dtype) -> torch.Tensor:
        return self.rope_embedder(ids.unsqueeze(0).expand(bsz, -1, -1)).movedim(1, 2).to(dtype)

    def _omni_remember(self, key, value, tensors: tuple[torch.Tensor, ...] = ()):
        try:
            refs = tuple(weakref.ref(t) for t in tensors)
        except TypeError:
            return value
        self._omni_cache[key] = (refs, value)
        while len(self._omni_cache) > self._OMNI_CACHE_MAX:
            self._omni_cache.popitem(last=False)
        return value

    def _omni_recall(self, key, tensors: tuple[torch.Tensor, ...] = ()):
        entry = self._omni_cache.get(key)
        if entry is None:
            return None
        refs, value = entry
        if len(refs) == len(tensors) and all(r() is t for r, t in zip(refs, tensors, strict=True)):
            self._omni_cache.move_to_end(key)
            return value
        self._omni_cache.pop(key, None)
        return None

    def _omni_layout(self, bsz: int, lengths: tuple[int, ...], image_hw: tuple[tuple[int, int], ...], sig_hw: tuple | None, device, dtype) -> dict:
        """The timestep-independent layout (RoPE tables, per-token noise masks, token spans), cached across steps."""

        key = ("layout", bsz, lengths, image_hw, sig_hw, device, dtype)
        if (cached := self._omni_recall(key)) is not None:
            return cached
        M = self._OMNI_SEQ_MULTIPLE
        num_refs = len(image_hw) - 1
        noise_values = [0] * num_refs + [1]  # per image: references clean, the target noisy

        cap_ids, cap_noise, cap_end = [], [], []
        cursor = 1
        for j, n in enumerate(lengths):
            pad = (-n) % M
            ids = torch.zeros((n + 2 * pad, 3), dtype=torch.float32, device=device)
            ids[: n + pad, 0] = torch.arange(cursor, cursor + n + pad, dtype=torch.float32, device=device)
            cap_ids.append(ids)
            cap_noise += [noise_values[j] if j < len(noise_values) else 1] * (n + pad)
            cursor += n
            cap_end.append(cursor)
            cursor += 2  # one position for the image's VAE tokens, one for its SigLIP tokens
        cap_len = len(cap_noise)

        x_ids, x_noise, x_lens = [], [], []
        for j, (H, W) in enumerate(image_hw):
            ht, wt = H // self.patch_size, W // self.patch_size
            n = ht * wt
            pad = (-n) % M
            x_ids.append(self._omni_ids(n, pad, cap_end[j], ht, wt, device))
            x_noise += [noise_values[j]] * (n + pad)
            x_lens.append((n, pad))

        layout = {
            "cap_len": cap_len,
            "cap_freqs": self._omni_rope(torch.cat(cap_ids)[:cap_len], bsz, dtype),
            "x_freqs": self._omni_rope(torch.cat(x_ids), bsz, dtype),
            "x_noise": torch.tensor(x_noise, device=device),
            "x_lens": x_lens,
            "sig_freqs": None,
        }
        noise = cap_noise + x_noise
        if sig_hw is not None:
            sig_ids = []
            for j in range(num_refs + 1):
                hw = sig_hw[j] if j < num_refs else None
                if hw is not None:
                    sh, sw = hw
                    n = sh * sw
                    pad = (-n) % M
                    ids = self._omni_ids(n, pad, cap_end[j] + 1, sh, sw, device)
                    H, W = image_hw[j]
                    ids[:, 1] = (ids[:, 1] / max(sh - 1, 1) * (H - 1)).to(torch.int32).float()
                    ids[:, 2] = (ids[:, 2] / max(sw - 1, 1) * (W - 1)).to(torch.int32).float()
                else:
                    n, pad = 0, M
                    ids = torch.zeros((pad, 3), dtype=torch.float32, device=device)
                sig_ids.append(ids)
                noise += [noise_values[j]] * (n + pad)
            layout["sig_freqs"] = self._omni_rope(torch.cat(sig_ids), bsz, dtype)
        layout["noise"] = torch.tensor(noise, device=device)
        return self._omni_remember(key, layout)

    def _omni_cacheable(self, transformer_options, *modules: nn.Module) -> bool:
        return self._options_cacheable(transformer_options) and not any(self._has_online_hooks(m) for m in modules)

    @staticmethod
    def _tensor_token(t: torch.Tensor) -> tuple:
        return (id(t), t.data_ptr(), _tensor_version(t), tuple(t.shape), t.dtype, t.device)

    def _omni_caption(self, context: torch.Tensor, lengths: tuple[int, ...], layout: dict, transformer_options) -> torch.Tensor:
        """Caption segments, each padded to 32 with ``cap_pad_token``, through ``context_refiner`` (cached across steps)."""

        cacheable = self._omni_cacheable(transformer_options, self.cap_embedder, self.context_refiner)
        if cacheable:
            key = ("caption", self._tensor_token(context), lengths, self._tensor_token(self.cap_pad_token), self._module_state_token(self.cap_embedder), self._module_state_token(self.context_refiner))
            if (cached := self._omni_recall(key, (context,))) is not None:
                return cached
        bsz, device = context.shape[0], context.device
        embedded = self.cap_embedder(context)
        parts, offset = [], 0
        for n in lengths:
            pad = (-n) % self._OMNI_SEQ_MULTIPLE
            part = embedded[:, offset : offset + n]
            offset += n
            if pad:
                part = torch.cat((part, self.cap_pad_token.to(device=device, dtype=part.dtype).unsqueeze(0).expand(bsz, pad, -1)), dim=1)
            parts.append(part)
        cap = torch.cat(parts, dim=1)
        for layer in self.context_refiner:
            cap = layer(cap, None, layout["cap_freqs"], transformer_options=transformer_options)
        return self._omni_remember(key, cap, (context,)) if cacheable else cap

    def _omni_siglip(self, feats: list[torch.Tensor | None], bsz: int, layout: dict, device, dtype, transformer_options) -> torch.Tensor:
        """SigLIP2 tokens: one block per reference, an all-padding block for the target (cached across steps)."""

        present = tuple(f for f in feats if f is not None)
        cacheable = self._omni_cacheable(transformer_options, self.siglip_embedder, self.siglip_refiner)
        if cacheable:
            key = ("siglip", tuple(self._tensor_token(f) for f in present), tuple(f is None for f in feats), bsz, device, dtype, self._tensor_token(self.siglip_pad_token), self._module_state_token(self.siglip_embedder), self._module_state_token(self.siglip_refiner))
            if (cached := self._omni_recall(key, present)) is not None:
                return cached
        M = self._OMNI_SEQ_MULTIPLE
        parts = []
        for feat in [*feats, None]:
            if feat is not None:
                sh, sw, sc = feat.shape
                pad = (-(sh * sw)) % M
                # (diffusers flattens with permute(2, 0, 1).reshape(H * W, C), not a transpose)
                tokens = self.siglip_embedder(feat.to(device=device, dtype=dtype).permute(2, 0, 1).reshape(sh * sw, sc)).unsqueeze(0).expand(bsz, -1, -1)
            else:
                pad = M
                tokens = torch.zeros((bsz, 0, self.dim), device=device, dtype=dtype)
            if pad:
                tokens = torch.cat((tokens, self.siglip_pad_token.to(device=device, dtype=tokens.dtype).unsqueeze(0).expand(bsz, pad, -1)), dim=1)
            parts.append(tokens)
        sig = torch.cat(parts, dim=1)
        for layer in self.siglip_refiner:
            sig = layer(sig, None, layout["sig_freqs"], transformer_options=transformer_options)
        return self._omni_remember(key, sig, present) if cacheable else sig

    def forward_omni(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        ref_latents: list[torch.Tensor],
        siglip_feats: list[torch.Tensor | None] | None,
        segments: tuple[int, int, int] | None,
        transformer_options={},
    ) -> torch.Tensor:
        """Denoise ``x`` conditioned on clean reference latents (and their SigLIP2 features), Omni layout.

        ``context`` is one encoded Omni prompt per batch row (``Qwen34BEngine.encode_omni``): the caption
        segments around the references, concatenated; ``segments`` are the lengths of its fixed parts.
        The caption / SigLIP refinement and every RoPE table are timestep-independent and cached across steps."""

        if segments is None:
            raise ValueError("Z-Image-Omni: reference latents need a prompt encoded in the Omni layout")
        bsz, _, h, w = x.shape
        pH = pW = self.patch_size
        device, dtype = x.device, x.dtype
        num_refs = len(ref_latents)

        t_noisy = self.t_embedder((1.0 - timesteps) * self.time_scale, dtype=dtype)
        t_clean = self.t_embedder(torch.ones_like(timesteps) * self.time_scale, dtype=dtype)

        images = [pad_to_patch_size(image.to(device=device, dtype=dtype), (pH, pW)) for image in [*ref_latents, x]]
        image_hw = tuple((int(image.shape[-2]), int(image.shape[-1])) for image in images)
        feats = None
        if siglip_feats is not None and self.siglip_embedder is not None and any(f is not None for f in siglip_feats[:num_refs]):
            feats = [siglip_feats[j] if j < len(siglip_feats) else None for j in range(num_refs)]
        sig_hw = tuple(None if f is None else (int(f.shape[0]), int(f.shape[1])) for f in feats) if feats is not None else None
        lengths = tuple(self.omni_segment_lengths(context.shape[1], num_refs, segments))
        layout = self._omni_layout(bsz, lengths, image_hw, sig_hw, device, dtype)

        cap = self._omni_caption(context, lengths, layout, transformer_options)

        x_parts = []
        for image, (n, pad) in zip(images, layout["x_lens"], strict=True):
            if image.shape[0] != bsz:
                image = image[:1].expand(bsz, -1, -1, -1)
            _, c, H, W = image.shape
            tokens = self.x_embedder(image.reshape(bsz, c, H // pH, pH, W // pW, pW).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2))
            if pad:
                tokens = torch.cat((tokens, self.x_pad_token.to(device=device, dtype=tokens.dtype).unsqueeze(0).expand(bsz, pad, -1)), dim=1)
            x_parts.append(tokens)
        xs = torch.cat(x_parts, dim=1)
        for layer in self.noise_refiner:
            xs = layer(xs, None, layout["x_freqs"], t_noisy, transformer_options=transformer_options, noise_mask=layout["x_noise"], adaln_clean=t_clean)

        parts, freqs = [cap, xs], [layout["cap_freqs"], layout["x_freqs"]]
        if feats is not None:
            parts.append(self._omni_siglip(feats, bsz, layout, device, dtype, transformer_options))
            freqs.append(layout["sig_freqs"])
        unified = torch.cat(parts, dim=1)
        unified_freqs = torch.cat(freqs, dim=1)
        noise_mask = layout["noise"]

        opts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        opts["total_blocks"] = len(self.layers)
        opts["block_type"] = "single"
        for i, layer in enumerate(self.layers):
            opts["block_index"] = i
            unified = layer(unified, None, unified_freqs, t_noisy, transformer_options=opts, noise_mask=noise_mask, adaln_clean=t_clean)

        unified = self.final_layer(unified, t_noisy, noise_mask=noise_mask, c_clean=t_clean)

        start = layout["cap_len"] + sum(n + pad for n, pad in layout["x_lens"][:-1])
        n, _ = layout["x_lens"][-1]
        H, W = image_hw[-1]
        out = unified[:, start : start + n].reshape(bsz, H // pH, W // pW, pH, pW, self.out_channels).permute(0, 5, 1, 3, 2, 4).reshape(bsz, self.out_channels, H, W)
        return -out[:, :, :h, :w]

    # endregion
