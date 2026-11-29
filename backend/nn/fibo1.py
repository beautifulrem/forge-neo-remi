"""Bria FIBO (v1, 8B): a FLUX-style MMDiT (8 joint + 38 single blocks, 24 heads x 128) on
48-channel Wan 2.2 latents (16x, no 2x2 patches), conditioned on SmolLM3-3B.

Each block sees its own SmolLM3 hidden state: the second half of the text stream is replaced,
before every block, by that layer's projection (``caption_projection[i]``, 2048 -> 1536). The
stream starts from ``context_embedder`` over the last two hidden states. Text tokens sit at
position 0 of every RoPE axis; image tokens at (0, row, column).

The weights keep the diffusers names (``briaai/FIBO`` / ``ml-resources/FIBO``,
``BriaFiboTransformer2DModel``, released as ``Bria4Transformer2DModel``).

Reference: diffusers ``models/transformers/transformer_bria_fibo.py`` and
``pipelines/bria_fibo/pipeline_bria_fibo.py``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.nn.flux import EmbedND, attention, timestep_embedding

DIFFUSERS_CLASSES = ("BriaFiboTransformer2DModel", "Bria4Transformer2DModel")
DIFFUSERS_PIPELINE_CLASSES = ("BriaFiboPipeline",)

FIBO1_TEXT_DIM = 2048  # SmolLM3-3B hidden size
FIBO1_TEXT_STATES = 37  # SmolLM3's hidden states: the embeddings, 35 layer outputs, the normed last one
FIBO1_SENSITIVE_PREFIXES: tuple[str, ...] = ("x_embedder.", "time_embed.", "norm_out.", "proj_out.", "context_embedder.")
FIBO1_BLOCK_PREFIXES: tuple[str, ...] = ("transformer_blocks.", "single_transformer_blocks.")


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]


class Fibo1AdaNorm(nn.Module):
    """``AdaLayerNormZero`` (6 chunks), ``AdaLayerNormZeroSingle`` (3) or ``AdaLayerNormContinuous`` (2)."""

    def __init__(self, dim: int, chunks: int):
        super().__init__()
        self.chunks = chunks
        self.linear = nn.Linear(dim, chunks * dim, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.linear(F.silu(temb)).chunk(self.chunks, dim=1)


class Fibo1FeedForward(nn.Module):
    """diffusers ``FeedForward(activation_fn="gelu-approximate")``: ``net.0.proj`` and ``net.2``."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.ModuleList([nn.Module(), nn.Identity(), nn.Linear(dim * mult, dim, bias=True)])
        self.net[0].proj = nn.Linear(dim, dim * mult, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](F.gelu(self.net[0].proj(x), approximate="tanh"))


class Fibo1Attention(nn.Module):
    """Joint (image + text projections) or single-stream attention with per-head RMSNorm on q and k."""

    def __init__(self, dim: int, heads: int, joint: bool):
        super().__init__()
        head_dim = dim // heads
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.joint = joint
        if joint:
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True), nn.Identity()])
            self.add_q_proj = nn.Linear(dim, dim, bias=True)
            self.add_k_proj = nn.Linear(dim, dim, bias=True)
            self.add_v_proj = nn.Linear(dim, dim, bias=True)
            self.norm_added_q = nn.RMSNorm(head_dim, eps=1e-6)
            self.norm_added_k = nn.RMSNorm(head_dim, eps=1e-6)
            self.to_add_out = nn.Linear(dim, dim, bias=True)

    def _heads(self, x: torch.Tensor, proj: nn.Module, norm: nn.Module | None = None) -> torch.Tensor:
        x = proj(x).unflatten(-1, (self.heads, -1))
        return (norm(x) if norm is not None else x).transpose(1, 2)

    def forward(self, x: torch.Tensor, pe: torch.Tensor, context: torch.Tensor | None = None, transformer_options={}):
        q, k, v = self._heads(x, self.to_q, self.norm_q), self._heads(x, self.to_k, self.norm_k), self._heads(x, self.to_v)
        if context is not None:
            q = torch.cat((self._heads(context, self.add_q_proj, self.norm_added_q), q), dim=2)
            k = torch.cat((self._heads(context, self.add_k_proj, self.norm_added_k), k), dim=2)
            v = torch.cat((self._heads(context, self.add_v_proj), v), dim=2)
        out = attention(q, k, v, pe=pe, transformer_options=transformer_options)
        if context is None:
            return out
        txt, img = out[:, : context.shape[1]], out[:, context.shape[1] :]
        return self.to_out[0](img), self.to_add_out(txt)


class Fibo1JointBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = Fibo1AdaNorm(dim, 6)
        self.norm1_context = Fibo1AdaNorm(dim, 6)
        self.attn = Fibo1Attention(dim, heads, joint=True)
        self.ff = Fibo1FeedForward(dim)
        self.ff_context = Fibo1FeedForward(dim)

    def forward(self, img: torch.Tensor, txt: torch.Tensor, temb: torch.Tensor, pe: torch.Tensor, transformer_options={}):
        shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = self.norm1(temb)
        c_shift, c_scale, c_gate, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(temb)
        img_attn, txt_attn = self.attn(_modulate(img, shift, scale), pe, _modulate(txt, c_shift, c_scale), transformer_options)

        img = img + gate[:, None] * img_attn
        img = img + gate_mlp[:, None] * self.ff(_modulate(img, shift_mlp, scale_mlp))
        txt = txt + c_gate[:, None] * txt_attn
        txt = txt + c_gate_mlp[:, None] * self.ff_context(_modulate(txt, c_shift_mlp, c_scale_mlp))
        if txt.dtype == torch.float16:
            txt = txt.clip(-65504, 65504)
        return img, txt


class Fibo1SingleBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = Fibo1AdaNorm(dim, 3)
        self.proj_mlp = nn.Linear(dim, hidden, bias=True)
        self.proj_out = nn.Linear(dim + hidden, dim, bias=True)
        self.attn = Fibo1Attention(dim, heads, joint=False)

    def forward(self, x: torch.Tensor, temb: torch.Tensor, pe: torch.Tensor, transformer_options={}):
        shift, scale, gate = self.norm(temb)
        h = _modulate(x, shift, scale)
        out = torch.cat((self.attn(h, pe, transformer_options=transformer_options), F.gelu(self.proj_mlp(h), approximate="tanh")), dim=2)
        x = x + gate[:, None] * self.proj_out(out)
        if x.dtype == torch.float16:
            x = x.clip(-65504, 65504)
        return x


class Fibo1TimestepEmbedder(nn.Module):
    """``time_embed.timestep_embedder``: diffusers ``TimestepEmbedding(256, dim)``."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(256, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class Fibo1TextProjection(nn.Module):
    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(in_features, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class Fibo1Transformer(nn.Module):
    """Bria FIBO's DiT. ``context`` is (B, L, 37 * 2048): SmolLM3's hidden states side by side."""

    is_fibo1 = True

    def __init__(
        self,
        in_channels: int = 48,
        num_layers: int = 8,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        text_encoder_dim: int = FIBO1_TEXT_DIM,
        axes_dims_rope: tuple[int, ...] = (16, 56, 56),
        rope_theta: int = 10000,
        time_theta: int = 10000,
        patch_size: int = 1,
        **kwargs,
    ):
        super().__init__()
        assert patch_size == 1, "Bria FIBO runs without 2x2 patches"
        dim = num_attention_heads * attention_head_dim
        self.in_channels = in_channels
        self.dim = dim
        self.time_theta = time_theta
        self.text_encoder_dim = text_encoder_dim
        self.joint_attention_dim = joint_attention_dim

        self.pos_embed = EmbedND(dim=attention_head_dim, theta=rope_theta, axes_dim=list(axes_dims_rope))
        self.time_embed = nn.Module()
        self.time_embed.timestep_embedder = Fibo1TimestepEmbedder(dim)
        self.context_embedder = nn.Linear(joint_attention_dim, dim, bias=True)
        self.x_embedder = nn.Linear(in_channels, dim, bias=True)
        self.transformer_blocks = nn.ModuleList([Fibo1JointBlock(dim, num_attention_heads) for _ in range(num_layers)])
        self.single_transformer_blocks = nn.ModuleList([Fibo1SingleBlock(dim, num_attention_heads) for _ in range(num_single_layers)])
        self.norm_out = Fibo1AdaNorm(dim, 2)
        self.proj_out = nn.Linear(dim, in_channels, bias=True)
        self.caption_projection = nn.ModuleList([Fibo1TextProjection(text_encoder_dim, dim // 2) for _ in range(num_layers + num_single_layers)])

    def text_layers(self, context: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The text stream's input and the hidden state each block sees, as the pipeline picks them:
        the last ``blocks`` hidden states, or all of them with the last one repeated."""

        states = list(context.unflatten(-1, (-1, self.text_encoder_dim)).unbind(-2))
        prompt = torch.cat((states[-1], states[-2]), dim=-1)
        blocks = len(self.caption_projection)
        layers = states[len(states) - blocks :] if len(states) >= blocks else states + [states[-1]] * (blocks - len(states))
        return prompt, layers

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, transformer_options={}, **kwargs) -> torch.Tensor:
        """``timesteps`` is the flow sigma (1 = noise); the output is the velocity ``noise - x0``."""

        if transformer_options is None:
            transformer_options = {}
        B, C, H, W = x.shape
        dtype, device = x.dtype, x.device

        context = context.to(device=device, dtype=dtype)
        if context.shape[0] != B:
            context = context[:1].expand(B, -1, -1) if context.shape[0] == 1 else context.repeat(B // context.shape[0], 1, 1)
        prompt, layers = self.text_layers(context)

        timesteps = timesteps.reshape(-1)
        if timesteps.shape[0] != B:
            timesteps = timesteps[:1].expand(B)
        temb = self.time_embed.timestep_embedder(timestep_embedding(timesteps.float(), 256, max_period=self.time_theta, time_factor=1000.0).to(dtype))

        img = self.x_embedder(x.flatten(2).transpose(1, 2))
        txt = self.context_embedder(prompt)
        L = txt.shape[1]

        ids = torch.zeros(L + H * W, 3, device=device, dtype=torch.float32)
        ids[L:, 1] = torch.arange(H, device=device, dtype=torch.float32).repeat_interleave(W)
        ids[L:, 2] = torch.arange(W, device=device, dtype=torch.float32).repeat(H)
        pe = self.pos_embed(ids[None])

        half = self.dim // 2
        index = 0
        for block in self.transformer_blocks:
            txt = torch.cat((txt[..., :half], self.caption_projection[index](layers[index])), dim=-1)
            index += 1
            img, txt = block(img, txt, temb, pe, transformer_options)

        hidden = torch.cat((txt, img), dim=1)
        for block in self.single_transformer_blocks:
            hidden = torch.cat((torch.cat((hidden[:, :L, :half], self.caption_projection[index](layers[index])), dim=-1), hidden[:, L:]), dim=1)
            index += 1
            hidden = block(hidden, temb, pe, transformer_options)

        scale, shift = self.norm_out(temb)
        out = self.proj_out(_modulate(hidden[:, L:], shift, scale))
        return out.transpose(1, 2).reshape(B, C, H, W)


# region Layout detection & loading


def _strip_prefix(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def is_fibo1_state_dict(state_dict: Mapping[str, object]) -> bool:
    """FIBO v1's DiT, bare or prefixed: per-block caption projections over FLUX-style joint blocks."""

    keys = {_strip_prefix(k) for k in state_dict}
    return "caption_projection.0.linear.weight" in keys and "transformer_blocks.0.attn.add_q_proj.weight" in keys and "single_transformer_blocks.0.proj_mlp.weight" in keys


def fibo1_unet_config(state_dict: Mapping[str, torch.Tensor], key_prefix: str = "") -> dict:
    """The network's sizes from its weights."""

    def shape(key: str) -> tuple[int, ...]:
        return tuple(state_dict[key_prefix + key].shape)

    def count(prefix: str) -> int:
        indices = {int(k[len(key_prefix + prefix) :].split(".", 1)[0]) for k in state_dict if k.startswith(key_prefix + prefix)}
        return max(indices) + 1 if indices else 0

    dim = shape("x_embedder.weight")[0]
    head_dim = shape("transformer_blocks.0.attn.norm_q.weight")[0]
    return {
        "image_model": "fibo1",
        "in_channels": shape("x_embedder.weight")[1],
        "num_layers": count("transformer_blocks."),
        "num_single_layers": count("single_transformer_blocks."),
        "attention_head_dim": head_dim,
        "num_attention_heads": dim // head_dim,
        "joint_attention_dim": shape("context_embedder.weight")[1],
        "text_encoder_dim": shape("caption_projection.0.linear.weight")[1],
    }


def is_fibo1_diffusers_dir(path: os.PathLike | str) -> bool:
    """A ``briaai/FIBO`` Diffusers folder (``BriaFiboPipeline``)."""

    from backend.nn.anima_diffusers import is_pipeline_diffusers_dir

    return any(is_pipeline_diffusers_dir(path, class_tokens=DIFFUSERS_PIPELINE_CLASSES, transformer_class=cls) for cls in DIFFUSERS_CLASSES)


def is_sharded_fibo1_transformer_dir(path: os.PathLike | str) -> bool:
    """A FIBO ``transformer`` folder alone (sharded, ``caption_projection`` in its weight map)."""

    from backend.nn.anima_diffusers import is_sharded_transformer_dir

    return any(is_sharded_transformer_dir(path, transformer_class=cls, weight_map_pred=lambda wm: "caption_projection.0.linear.weight" in wm) for cls in DIFFUSERS_CLASSES)


def is_fibo1_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_fibo1_diffusers_dir(path) or is_sharded_fibo1_transformer_dir(path)


def fibo1_diffusers_primary_file(path: os.PathLike | str) -> str | None:
    from backend.nn.anima_diffusers import diffusers_primary_file

    return diffusers_primary_file(path)


def load_fibo1_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """A ``briaai/FIBO`` Diffusers folder (or its ``transformer`` folder alone): the transformer,
    plus SmolLM3-3B and the Wan 2.2 VAE (converted to the native layout) when present."""

    from backend.nn.anima_diffusers import _load_component_sd
    from backend.nn.fibo import FIBO_COMMERCIAL_USE, FIBO_LICENSE, FIBO_LICENSE_NOTICE
    from backend.nn.qwen21_diffusers import convert_diffusers_qwen21_vae, is_diffusers_qwen21_vae

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline:
        transformer_dir = root

    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"Bria FIBO Diffusers directory has no transformer weights: {transformer_dir}")
    sd: dict[str, torch.Tensor] = {f"model.diffusion_model.{_strip_prefix(k)}": v for k, v in raw.items()}
    del raw

    metadata = dict(metadata or {})
    metadata.setdefault("license", FIBO_LICENSE)
    metadata.setdefault("license_notice", FIBO_LICENSE_NOTICE)
    metadata.setdefault("commercial_use", str(FIBO_COMMERCIAL_USE).lower())
    if not is_pipeline:
        return sd, metadata

    te_dir = os.path.join(root, "text_encoder")
    if os.path.isdir(te_dir):
        te_sd, _ = _load_component_sd(te_dir)
        for key, value in te_sd.items():
            sd[f"text_encoders.smollm3_3b.transformer.{key}"] = value
        del te_sd

    vae_dir = os.path.join(root, "vae")
    if os.path.isdir(vae_dir):
        vae_sd, _ = _load_component_sd(vae_dir)
        if is_diffusers_qwen21_vae(vae_sd):
            vae_sd = convert_diffusers_qwen21_vae(vae_sd)
        for key, value in vae_sd.items():
            sd[f"vae.{key}"] = value
        del vae_sd

    return sd, metadata


# endregion
