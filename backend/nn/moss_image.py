# https://github.com/Comfy-Org/ComfyUI/blob/v0.42.0/comfy/ldm/moss_image/model.py

from collections import OrderedDict
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend import memory_management
from backend.args import dynamic_args
from backend.attention import attention_function, attention_pytorch
from backend.nn.flux import EmbedND, timestep_embedding
from backend.nn.moss_control import (
    CONTROL_REFS_KEY,
    active_control_refs,
    build_ref_attention_bias,
    current_step_percent,
    reference_key_bias,
    uses_reference_kv,
)
from backend.operations import main_stream_worker, weights_manual_cast
from backend.operations_mixed_precision import _fp16_linear_wanted, linear_input_act
from backend.quant_ops import QuantizedTensor, ck
from backend.utils import fp16_fix, resize_to_batch_size

from backend.nn._cache import (
    ROPE_CACHE_MAX as _ROPE_CACHE_MAX,
)
from backend.nn._cache import (
    has_online_hooks,
    lru_get,
    lru_put,
    module_state_token,
    options_cacheable,
    tensor_token,
    weakref_lru_get,
    weakref_lru_put,
)
from backend.nn._cache import (
    tensor_version as _tensor_version,
)

_TEXT_EMBED_CACHE_MAX = 4


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _uses_fused_input_act(linear: nn.Module, x: torch.Tensor) -> bool:
    weight = getattr(linear, "weight", None)
    if getattr(linear, "_full_precision_mm", False):
        return False
    if isinstance(weight, QuantizedTensor):
        return weight._layout_cls == "TensorWiseINT8Layout" and not getattr(weight._params, "transposed", False)
    return _fp16_linear_wanted(x) and getattr(weight, "gguf_cls", None) is None


def modulated_rms_norm(x, norm, scale, shift):
    weight, _, stream = weights_manual_cast(norm, x)
    with main_stream_worker(weight, None, stream):
        return ck.rms_adaln(x, weight * (1 + scale) - 1, shift, norm.eps)


def gated_residual(x, y, gate):
    return x.addcmul_(y, gate)


def modulate(x, norm, mod, i, ref):
    if ref is None:
        return modulated_rms_norm(x, norm, mod[i + 1], mod[i])
    s, ref_mod = ref[0], ref[1]
    return torch.cat((modulated_rms_norm(x[:, :s], norm, mod[i + 1], mod[i]), modulated_rms_norm(x[:, s:], norm, ref_mod[i + 1], ref_mod[i])), dim=1)


def residual(x, y, mod, i, ref):
    if ref is None:
        return gated_residual(x, y, mod[i])
    s, ref_mod = ref[0], ref[1]
    gated_residual(x[:, :s], y[:, :s], mod[i])
    gated_residual(x[:, s:], y[:, s:], ref_mod[i])
    return x


def _tiled_reference_attention(q, k, v, heads, video_len, bias, transformer_options):
    # One bias row per tile, broadcast over its queries and heads. K/V are views, not copies.
    tiles = q.shape[1] // 128
    mask = bias.new_zeros((tiles, 1, 1, k.shape[1]))
    mask[: video_len // 128].copy_(bias)
    out = attention_pytorch(q.reshape(tiles, 128, -1), k.expand(tiles, -1, -1), v.expand(tiles, -1, -1), heads, mask=mask, transformer_options=transformer_options)
    return out.reshape_as(q)


def reference_attention(q, k, v, heads, video_len, bias, transformer_options):
    """Split-row SDPA for the compact ``(1, 1, 1, K)`` ref bias: only the video
    query rows take the mask, text (and joint reference) rows run unmasked.
    On CUDA with batch 1 and 128-aligned rows a single tiled SDPA call
    (:func:`_tiled_reference_attention`) replaces the two split calls."""

    def attend(rows, mask):
        return attention_pytorch(rows, k, v, heads, mask=mask, transformer_options=transformer_options)

    if video_len >= q.shape[1]:
        return attend(q, bias)
    if not video_len:
        return attend(q, None)
    # Avoid a second CUDA SDPA launch. Bound the tiled mask by the split
    # output workspace already reserved by _reference_inference_memory.
    if q.is_cuda and torch.version.hip is None and bias is not None and q.shape[0] == 1 and video_len % 128 == 0 and q.shape[1] % 128 == 0 and k.shape[1] <= 128 * q.shape[2] and "optimized_attention_override" not in transformer_options:
        return _tiled_reference_attention(q, k, v, heads, video_len, bias, transformer_options)
    return torch.cat((attend(q[:, :video_len], bias), attend(q[:, video_len:], None)), dim=1)


def attention(q, k, v, q_norm, k_norm, pe, heads, transformer_options={}, ref_kv=None, kv_out=None, attn_mask=None):
    B, N, _ = q.shape
    q = q.view(B, N, heads, -1)
    k = k.view(B, N, heads, -1)
    q_scale, _, q_stream = weights_manual_cast(q_norm, q)
    k_scale, _, k_stream = weights_manual_cast(k_norm, k)
    with main_stream_worker(q_scale, None, q_stream), main_stream_worker(k_scale, None, k_stream):
        q, k = ck.rms_rope_split_half(q, k, pe, q_scale, k_scale, q_norm.eps)
    q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
    if kv_out is not None:
        kv_out[:, 0].copy_(k)
        kv_out[:, 1].copy_(v)
    if ref_kv is not None:
        k = torch.cat((k, ref_kv[:, 0]), dim=1)
        v = torch.cat((v, ref_kv[:, 1]), dim=1)
    if attn_mask is not None:
        if isinstance(attn_mask, tuple):
            video_len, bias = attn_mask
            return reference_attention(q, k, v, heads, video_len, bias, transformer_options)
        return attention_pytorch(q, k, v, heads, mask=attn_mask, transformer_options=transformer_options)
    return attention_function(q, k, v, heads, transformer_options=transformer_options)


class TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, pe, transformer_options={}):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.proj(attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, transformer_options))
        del q, k, v
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, num_heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([TextBlock(dim, ffn_dim, num_heads) for _ in range(2)])

    def forward(self, x, pe, transformer_options={}):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, pe, transformer_options)
        return x


class Block(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, fused_qkv=False):
        super().__init__()
        self.num_heads = num_heads
        self.fused_qkv = fused_qkv
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        names = ("qkv", "o") if fused_qkv else ("q", "k", "v", "o")
        self.proj = nn.ModuleDict({name: nn.Linear(dim, 3 * dim if name == "qkv" else dim, bias=False) for name in names})
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, attn_mask=None):
        y = modulate(x, self.norm1, mod, 0, ref)
        if self.fused_qkv:
            q, k, v = self.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        del y
        out = attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, transformer_options, ref_kv, kv_out, attn_mask=attn_mask)
        del q, k, v
        x = residual(x, self.proj["o"](out), mod, 2, ref)
        del out
        y = modulate(x, self.norm2, mod, 3, ref)
        y = self.proj["ffn_up_gate"](y)
        ffn_down = self.proj["ffn_down"]
        if _uses_fused_input_act(ffn_down, y):
            ffn_out = linear_input_act(ffn_down, y, "situ")
        else:
            hidden, gate = y.chunk(2, dim=-1)
            ffn_out = ffn_down(situ(hidden, gate))
        z = residual(x, ffn_out, mod, 5, ref)
        del x, y, ffn_out
        return fp16_fix(z)


class MOSSImage(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42, text_dim=4096, latent_channels=128, fused_qkv=False):
        super().__init__()
        self.latent_channels = latent_channels
        head_dim = dim // num_heads
        self.pe_embedder = EmbedND(dim=head_dim, theta=10000, axes_dim=[head_dim // 4] * 4)
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = TextEmbedder(text_dim, dim, ffn_dim, num_heads)
        self.time_embedding = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([Block(dim, ffn_dim, num_heads, fused_qkv=fused_qkv) for _ in range(num_layers)])
        self.video_head_input = nn.Identity()  # hook point for Spectrum pre-head feature forecasting (0 params)
        self.final_norm_video = nn.RMSNorm(dim, eps=1e-6)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)
        self._text_embed_cache: OrderedDict = OrderedDict()
        self._rope_cache: OrderedDict = OrderedDict()
        self._ref_kv_meta: tuple | None = None
        self._ref_kv_refs: tuple = ()

    def _release_ref_kv(self) -> None:
        """Drop the cached per-layer ref KV (~GBs) and the metadata pinning its sources."""

        if dynamic_args.get("moss_ref_kv", None) is not None:
            dynamic_args.moss_ref_kv = None
        self._ref_kv_meta = None
        self._ref_kv_refs = ()

    def clear_caches(self) -> None:
        """Free step-level TextEmbedder / RoPE caches and invalidate cached ref KV."""

        self._text_embed_cache.clear()
        self._rope_cache.clear()
        self._release_ref_kv()

    def _apply(self, fn):
        self.clear_caches()
        return super()._apply(fn)

    def _cached_rope(self, h: int, w: int, text_len: int, device, ref_shapes: tuple[tuple[int, int], ...], f_offset: int) -> torch.Tensor:
        key = (h, w, text_len, ref_shapes, f_offset, device)
        if (cached := lru_get(self._rope_cache, key)) is not None:
            return cached
        return lru_put(self._rope_cache, key, self.rope(h, w, text_len, device, ref_shapes, f_offset), _ROPE_CACHE_MAX)

    def _embed_text(self, context: torch.Tensor, text_pe: torch.Tensor, f_offset: int, transformer_options: dict) -> torch.Tensor:
        if has_online_hooks(self.text_embedder) or not options_cacheable(transformer_options, check_grad=False):
            return self.text_embedder(context, text_pe, transformer_options)
        key = (tensor_token(context), f_offset, module_state_token(self.text_embedder))
        if (cached := weakref_lru_get(self._text_embed_cache, key, context)) is not None:
            return cached
        txt = self.text_embedder(context, text_pe, transformer_options)
        return weakref_lru_put(self._text_embed_cache, key, context, txt, _TEXT_EMBED_CACHE_MAX)

    def compute_video_head(self, video_tokens: torch.Tensor, timestep: torch.Tensor, out_shape: tuple[int, ...]) -> torch.Tensor:
        vec = self.time_embedding(timestep_embedding(timestep, 256).to(video_tokens.dtype))
        head_shift, head_scale = self.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)
        out = self.final_linear_video(modulated_rms_norm(video_tokens, self.final_norm_video, head_scale, head_shift))
        return out.transpose(1, 2).reshape(out_shape)

    def rope(self, h, w, text_len, device, ref_shapes=(), f_offset=0):
        n = h * w + text_len
        ids = torch.zeros(n + sum(rh * rw for rh, rw in ref_shapes), 4, device=device, dtype=torch.float32)
        ids[: h * w, 1] = text_len + f_offset
        ids[: h * w, 2] = (torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2).repeat_interleave(w)
        ids[: h * w, 3] = (torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2).repeat(h)
        ids[h * w : n, 1] = torch.arange(text_len, device=device, dtype=torch.float32) + f_offset
        for i, (rh, rw) in enumerate(ref_shapes):
            ref = ids[n : n + rh * rw]
            ref[:, 0] = i + 1
            ref[:, 2] = (torch.arange(rh, device=device, dtype=torch.float32) - (rh - 1) / 2).repeat_interleave(rw)
            ref[:, 3] = (torch.arange(rw, device=device, dtype=torch.float32) - (rw - 1) / 2).repeat(rh)
            n += rh * rw
        return self.pe_embedder(ids.unsqueeze(0)).transpose(1, 2).contiguous()

    @staticmethod
    def _pad_ref_channels(ref: torch.Tensor, target_channels: int) -> torch.Tensor:
        if ref.shape[1] < target_channels:
            return F.pad(ref, (0, 0, 0, 0, 0, target_channels - ref.shape[1]))
        return ref

    def preprocess_refs(self, refs, transformer_options={}, target_channels: int | None = None):
        batch = max(ref.shape[0] for ref in refs)
        in_ch = target_channels or int(self.video_embedder.weight.shape[1])
        x = torch.cat([self.video_embedder(self._pad_ref_channels(resize_to_batch_size(ref, batch), in_ch).flatten(2).transpose(1, 2)) for ref in refs], dim=1)
        pe = self.rope(0, 0, 0, x.device, [ref.shape[-2:] for ref in refs])
        vec = self.time_embedding(timestep_embedding(torch.zeros(1, device=x.device), 256).to(x.dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        if x.device.type != "cpu":
            kv_bytes = x.shape[0] * len(self.layers) * 2 * x.shape[1] * x.shape[2] * x.element_size()
            needed = int(kv_bytes * 1.35) + 512 * 1024 * 1024
            if memory_management.get_free_memory(x.device) < needed:
                keep = [m for m in memory_management.current_loaded_models if m.currently_used]
                memory_management.free_memory(needed, x.device, keep_loaded=keep)
        kv = x.new_empty((x.shape[0], len(self.layers), 2) + x.shape[1:])
        for i, block in enumerate(self.layers):
            # One-shot KV fill runs once per generation: bypass any compiled wrapper so
            # torch.compile does not compile a one-off kv_out graph variant.
            eager_block = getattr(block, "_orig_mod", block)
            x = eager_block(x, mod, pe, transformer_options, None, None, kv[:, i])
        return kv

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        B, in_ch, H, W = x.shape
        dtype, device = x.dtype, x.device
        transformer_options = transformer_options.copy()
        text_len = context.shape[1]

        method: str | None = dynamic_args.moss_reference_method
        base_refs: list[torch.Tensor] = list(dynamic_args.ref_latents)
        raw_strength = dynamic_args.get("moss_ref_strength", 1.0)
        base_strength = 1.0 if raw_strength is None else float(raw_strength)
        ctrl_refs = active_control_refs(transformer_options.get(CONTROL_REFS_KEY), step_percent=current_step_percent())

        combined_refs: list[torch.Tensor] = list(base_refs)
        combined_strengths: list[float] = [base_strength] * len(base_refs)
        for ctrl_lat, ctrl_strength in ctrl_refs:
            combined_refs.append(ctrl_lat)
            combined_strengths.append(ctrl_strength)

        if ctrl_refs and method is None:
            # Reference-conditioned Control LoRAs (e.g. thedeoxen 7 Control LoRAs)
            # use timestep-0 reference tokens alongside the prompt.
            method = "index_timestep_zero_text_start"

        kv_cache_enabled = bool(dynamic_args.get("moss_kv_cache", True))
        if combined_refs and uses_reference_kv(method, kv_cache_enabled, bool(ctrl_refs)):
            kv_cacheable = options_cacheable(transformer_options, check_grad=False)
            ref_meta = (
                tuple((id(r), r.data_ptr(), _tensor_version(r), tuple(r.shape)) for r in combined_refs),
                in_ch,
                device,
                dtype,
                module_state_token(self.layers),
                module_state_token(self.video_embedder),
                module_state_token(self.time_embedding),
                module_state_token(self.shared_block_modulation),
            )
            refs_alive = len(self._ref_kv_refs) == len(combined_refs) and all(w() is r for w, r in zip(self._ref_kv_refs, combined_refs))
            ref_kv = dynamic_args.get("moss_ref_kv", None) if kv_cacheable else None
            if (
                not kv_cacheable
                or not isinstance(ref_kv, torch.Tensor)
                or not refs_alive
                or self._ref_kv_meta != ref_meta
                or ref_kv.device != device
                or ref_kv.dtype != dtype
            ):
                self._release_ref_kv()  # free the stale buffer before preparing the replacement
                ref_kv = None  # the local still points at the old tensor — drop it before the alloc
                ref_kv = self.preprocess_refs([ref.to(device=device, dtype=dtype) for ref in combined_refs], transformer_options=transformer_options, target_channels=in_ch)
                if kv_cacheable:
                    dynamic_args.moss_ref_kv = ref_kv
                    self._ref_kv_meta = ref_meta
                    try:
                        self._ref_kv_refs = tuple(weakref.ref(r) for r in combined_refs)
                    except TypeError:
                        self._ref_kv_refs = ()
            ref_kv = ref_kv.expand(B, -1, -1, -1, -1) if ref_kv.shape[0] == 1 and B > 1 else resize_to_batch_size(ref_kv, B)
            refs = []
        else:
            ref_kv = None
            self._release_ref_kv()  # joint/off paths must not keep a stale KV alive
            refs = [resize_to_batch_size(ref.to(device=device, dtype=dtype), B) for ref in combined_refs]
        use_refs = bool(refs)

        ref_counts_and_strengths = [
            (int(r.shape[-2]) * int(r.shape[-1]), strength)
            for r, strength in zip(combined_refs, combined_strengths)
        ]
        base_seq_len = H * W + text_len
        query_len = base_seq_len if ref_kv is not None else base_seq_len + sum(c for c, _ in ref_counts_and_strengths)
        if "optimized_attention_override" in transformer_options:
            # the override wraps a single attend call: keep the dense (Q, K) mask contract
            attn_mask = build_ref_attention_bias(H * W, query_len, base_seq_len, ref_counts_and_strengths, device=device, dtype=dtype)
        else:
            bias = reference_key_bias(base_seq_len, ref_counts_and_strengths, device=device, dtype=dtype)
            attn_mask = (H * W, bias) if bias is not None else None

        f_offset = -text_len if ((use_refs or ref_kv is not None) and method != "index_timestep_zero_text_start") else 0
        ref_shapes = tuple(tuple(ref.shape[-2:]) for ref in refs)
        pe = self._cached_rope(H, W, text_len, device, ref_shapes, f_offset)

        vec = self.time_embedding(timestep_embedding(timestep, 256).to(dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        head_shift, head_scale = self.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)

        ref = None
        if use_refs and method != "index":
            ref_vec = self.time_embedding(timestep_embedding(torch.zeros_like(timestep), 256).to(dtype))
            ref = (H * W + text_len, self.shared_block_modulation(ref_vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1))

        txt = self._embed_text(context, pe[:, H * W : H * W + text_len], f_offset, transformer_options)
        x = torch.cat(
            [self.video_embedder(x.flatten(2).transpose(1, 2)), txt]
            + [self.video_embedder(self._pad_ref_channels(r, in_ch).flatten(2).transpose(1, 2)) for r in refs],
            dim=1,
        )
        del txt, refs

        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        transformer_options["total_blocks"] = len(self.layers)
        transformer_options["block_type"] = "single"
        for i, block in enumerate(self.layers):
            transformer_options["block_index"] = i
            ref_kv_i = None if ref_kv is None else ref_kv[:, i]
            if ("single_block", i) in blocks_replace:

                def block_wrap(args):
                    return {"img": block(args["img"], args["mod"], args["pe"], args["transformer_options"], args["ref"], args["ref_kv"], attn_mask=attn_mask)}

                x = blocks_replace[("single_block", i)]({"img": x, "vec": vec, "mod": mod, "pe": pe, "ref": ref, "ref_kv": ref_kv_i, "transformer_options": transformer_options}, {"original_block": block_wrap})["img"]
            else:
                x = block(x, mod, pe, transformer_options, ref, ref_kv_i, attn_mask=attn_mask)

        video_tokens = self.video_head_input(x[:, : H * W])
        out = self.final_linear_video(modulated_rms_norm(video_tokens, self.final_norm_video, head_scale, head_shift))
        return out.transpose(1, 2).reshape(B, self.latent_channels, H, W)
