"""Bria FIBO (v1, 8B): a FLUX-style MMDiT (8 joint + 38 single blocks, 24 heads x 128) on
48-channel Wan 2.2 latents (16x, no 2x2 patches), conditioned on SmolLM3-3B.

Each block sees its own SmolLM3 hidden state: the second half of the text stream is replaced,
before every block, by that layer's projection (``caption_projection[i]``, 2048 -> 1536). The
stream starts from ``context_embedder`` over the last two hidden states. Text tokens sit at
position 0 of every RoPE axis; image tokens at (0, row, column).

One network for the whole family: FIBO 1.0, FIBO 1.5 (DMD-distilled: 6 steps, CFG 1) and Fibo-lite
(text to image), Fibo-Edit 1.0
and Fibo-Edit 1.5 base / turbo (``BriaFiboEditPipeline``). The edit models take the images to
edit as more image tokens after the generated ones, each VAE-encoded at its own size and placed
at (k, row, column) for the k-th image (1 to 4); only the generated tokens are returned. The
layout and the configs are the same for all of them: the official releases are told apart by a
fingerprint of their weights, anything else by the pipeline class of a Diffusers folder or the
name (``detect_fibo1_variant``).

The weights keep the diffusers names (``briaai/FIBO`` / ``ml-resources/FIBO``,
``BriaFiboTransformer2DModel``, released as ``Bria4Transformer2DModel``).

Reference: diffusers ``models/transformers/transformer_bria_fibo.py``,
``pipelines/bria_fibo/pipeline_bria_fibo.py`` and ``pipeline_bria_fibo_edit.py`` (multi-reference,
diffusers main after 0.37).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.nn.flux import EmbedND, attention, timestep_embedding

DIFFUSERS_CLASSES = ("BriaFiboTransformer2DModel", "Bria4Transformer2DModel")
DIFFUSERS_PIPELINE_CLASSES = ("BriaFiboPipeline", "BriaFiboEditPipeline")
EDIT_PIPELINE_CLASS = "BriaFiboEditPipeline"

FIBO1_TEXT_DIM = 2048  # SmolLM3-3B hidden size
FIBO1_TEXT_STATES = 37  # SmolLM3's hidden states: the embeddings, 35 layer outputs, the normed last one
FIBO1_SENSITIVE_PREFIXES: tuple[str, ...] = ("x_embedder.", "time_embed.", "norm_out.", "proj_out.", "context_embedder.")
FIBO1_BLOCK_PREFIXES: tuple[str, ...] = ("transformer_blocks.", "single_transformer_blocks.")
FIBO1_MAX_REFERENCES = 4  # Fibo-Edit 1.5 takes up to four images to edit
FIBO1_EDIT10_REFERENCES = 1  # Fibo-Edit 1.0 reads only the first: on real weights a second one changes nothing
FIBO1_REFERENCE_AREA = 1024  # a larger image to edit is scaled down to 1024 x 1024 pixels of area
FIBO1_VARIANTS = ("base", "1.5", "lite", "edit", "edit-turbo")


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

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, ref_latents: list[torch.Tensor] | None = None, transformer_options={}, **kwargs) -> torch.Tensor:
        """``timesteps`` is the flow sigma (1 = noise); the output is the velocity ``noise - x0``.
        ``ref_latents``: the images to edit (Fibo-Edit), as normalized latents; by default the ones
        the engine set (``dynamic_args.ref_latents``), which it leaves empty for the other variants."""

        if transformer_options is None:
            transformer_options = {}
        if ref_latents is None:
            from backend.args import dynamic_args

            ref_latents = list(dynamic_args.ref_latents or [])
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

        tokens, ids = [x.flatten(2).transpose(1, 2)], [torch.zeros(context.shape[1], 3, device=device, dtype=torch.float32), _grid_ids(0, H, W, device)]
        for index, ref in enumerate(ref_latents[:FIBO1_MAX_REFERENCES], start=1):
            ref = ref.to(device=device, dtype=dtype)
            if ref.ndim == 5:
                ref = ref[:, :, 0]
            if ref.shape[0] != B:
                ref = ref[:1].expand(B, -1, -1, -1) if ref.shape[0] == 1 else ref.repeat(-(-B // ref.shape[0]), 1, 1, 1)[:B]
            tokens.append(ref.flatten(2).transpose(1, 2))
            ids.append(_grid_ids(index, *ref.shape[-2:], device))
        img = self.x_embedder(torch.cat(tokens, dim=1))
        txt = self.context_embedder(prompt)
        L = txt.shape[1]
        pe = self.pos_embed(torch.cat(ids)[None])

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
        out = self.proj_out(_modulate(hidden[:, L : L + H * W], shift, scale))  # the generated tokens; not the images to edit
        return out.transpose(1, 2).reshape(B, C, H, W)


def _grid_ids(index: int, height: int, width: int, device) -> torch.Tensor:
    """RoPE positions of an image's tokens: (index, row, column); 0 for the generated image, k for the k-th to edit."""

    ids = torch.zeros(height * width, 3, device=device, dtype=torch.float32)
    ids[:, 0] = index
    ids[:, 1] = torch.arange(height, device=device, dtype=torch.float32).repeat_interleave(width)
    ids[:, 2] = torch.arange(width, device=device, dtype=torch.float32).repeat(height)
    return ids


# region Fibo-Edit: the images to edit


def fibo1_reference_size(width: int, height: int, area: int = FIBO1_REFERENCE_AREA, multiple: int = 16) -> tuple[int, int]:
    """The size an image to edit is VAE-encoded at, as the edit pipeline's ``_vae_safe_dims``: its own
    aspect ratio, scaled down (never up) to ``area`` squared pixels, each side a multiple of 16."""

    scale = min(1.0, ((area * area) / float(width * height)) ** 0.5) if area > 0 else 1.0
    return tuple(max(multiple, int(round(side * scale / multiple)) * multiple) for side in (width, height))


def fibo1_mask_reference(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The edit pipeline's native mask: the masked area of the image to edit painted mid gray (128),
    blended by the mask (``Image.composite``). ``image`` is (B, 3, H, W) in [-1, 1]; ``mask`` in
    [0, 1], any size (resized to the image), 1 = edit."""

    mask = mask.to(device=image.device, dtype=image.dtype)
    while mask.ndim < 4:
        mask = mask[None]
    mask = mask[:, :1]
    if mask.shape[-2:] != image.shape[-2:]:
        mask = F.interpolate(mask, size=image.shape[-2:], mode="bilinear", align_corners=False)
    mask = (mask * 255.0).round().clamp(0, 255) / 255.0  # an 8-bit "L" mask
    gray = 128.0 / 255.0 * 2.0 - 1.0
    return image * (1.0 - mask) + gray * mask


# The official releases by a fingerprint of their weights (``fibo1_fingerprint``): FIBO 1.0 and
# 1.5 share every config (even ``_name_or_path``), so a renamed 1.5 would otherwise get 1.0's
# 30 steps / CFG 5 and burn. Fibo-lite keeps FIBO 1.0's biases: the weight row tells it apart.
FIBO1_RELEASES: dict[str, tuple[str, str]] = {
    # fingerprint (bf16 / fp32 copy, then an fp16 copy where it differs): (release, variant)
    "dc50c56086f19c07": ("FIBO", "base"),
    "9f63c1ecd1b446bf": ("Fibo-1.5", "1.5"),
    "d3428aee353ff675": ("Fibo-1.5", "1.5"),
    "5061e2b551dcffad": ("Fibo-lite", "lite"),
    "e7f6018309cdb3ec": ("Fibo-Edit", "edit"),
    "adc203d71811849e": ("Fibo-Edit", "edit"),
    "26ff65207125de5e": ("Fibo-Edit-1.5-base", "edit"),
    "c5a747fe809ff9a5": ("Fibo-Edit-1.5-turbo", "edit-turbo"),
    "ea77bcf3bb85c916": ("Fibo-Edit-1.5-turbo", "edit-turbo"),
}
_FINGERPRINT_ROW = 256  # proj_out.weight[0, :256], with all of proj_out.bias


def fibo1_fingerprint(state_dict: Mapping[str, object]) -> str | None:
    """A short hash of ``proj_out`` (its bias, the start of its first weight row) as bfloat16 bits,
    or None when the weights are not in a float format that holds the released bfloat16 values
    exactly (fp8, GGUF, a merge that changed them: those fall back to the name)."""

    found = {}
    for key, value in state_dict.items():
        name = _strip_prefix(key)
        if name in ("proj_out.bias", "proj_out.weight"):
            found[name] = value
    if len(found) != 2:
        return None
    try:
        bias, weight = (found["proj_out.bias"], found["proj_out.weight"])
        if not all(isinstance(t, torch.Tensor) and t.dtype in (torch.bfloat16, torch.float16, torch.float32) for t in (bias, weight)) or weight.ndim != 2:
            return None
        values = torch.cat([bias.detach().reshape(-1).float().cpu(), weight.detach()[0, :_FINGERPRINT_ROW].float().cpu()])
        bits = values.to(torch.bfloat16)
        if not torch.equal(bits.float(), values):
            return None  # not bfloat16 values: not an official release
        return hashlib.sha256(bits.view(torch.int16).numpy().tobytes()).hexdigest()[:16]
    except (RuntimeError, TypeError, ValueError):
        return None


def fibo1_max_references(path: os.PathLike | str | None = None, metadata: Mapping[str, str] | None = None, state_dict: Mapping[str, object] | None = None) -> int:
    """How many images an edit model takes: Fibo-Edit 1.0 one (its card is single-image, and on
    real weights a second image leaves the result unchanged), Fibo-Edit 1.5 base / turbo four.
    By the fingerprint of an official release, else by the name: an edit model named without
    1.5 (``Fibo-Edit``, ``briaai/fibo-edit-dev-...``) is 1.0."""

    if state_dict is not None and (release := FIBO1_RELEASES.get(fibo1_fingerprint(state_dict) or "")):
        return FIBO1_EDIT10_REFERENCES if release[0] == "Fibo-Edit" else FIBO1_MAX_REFERENCES
    meta = dict(metadata or {})
    names = [_path_name(path), str(meta.get("fibo1_name_or_path", ""))]
    if any(_V15_RE.search(n) or _TURBO_RE.search(n) for n in names):
        return FIBO1_MAX_REFERENCES
    return FIBO1_EDIT10_REFERENCES


_EDIT_RE = re.compile(r"(?:^|[-_ .])edit(?:$|[-_ .])", re.IGNORECASE)
_TURBO_RE = re.compile(r"(?:^|[-_ .])(?:turbo|4[-_]?steps?)(?:$|[-_ .])", re.IGNORECASE)
_LITE_RE = re.compile(r"(?:^|[-_ .])lite(?:$|[-_ .])", re.IGNORECASE)
_V15_RE = re.compile(r"(?:^|[-_ .])(?:v)?1[._]5(?:$|[-_ .])", re.IGNORECASE)


def _path_name(path: os.PathLike | str | None) -> str:
    """The file or folder name; its parent's for a ``transformer`` subfolder, the repo's for a Hugging Face snapshot."""

    if not path:
        return ""
    parts = os.path.normpath(os.fspath(path)).split(os.sep)
    if parts and parts[-1] == "transformer":
        parts = parts[:-1]
    if len(parts) >= 3 and parts[-2] == "snapshots":
        parts = parts[:-2]
    name = parts[-1] if parts else ""
    return name[len("models--") :].replace("--", "/") if name.startswith("models--") else name


def detect_fibo1_variant(path: os.PathLike | str | None = None, metadata: Mapping[str, str] | None = None, state_dict: Mapping[str, object] | None = None) -> str:
    """``base`` (FIBO 1.0), ``1.5`` (FIBO 1.5: DMD-distilled, 6 steps), ``lite`` (Fibo-lite:
    CFG-distilled, 8 steps), ``edit`` (Fibo-Edit 1.0, Fibo-Edit 1.5 base) or ``edit-turbo``
    (Fibo-Edit 1.5 turbo).

    The ``fibo1_variant`` a single file or folder declares; else an official release by the
    fingerprint of its weights, whatever it is called; else the pipeline class of a Diffusers folder
    (``BriaFiboEditPipeline``) and its ``_name_or_path``, else the name."""

    meta = dict(metadata or {})
    if meta.get("fibo1_variant") in FIBO1_VARIANTS:
        return meta["fibo1_variant"]
    if state_dict is not None and (release := FIBO1_RELEASES.get(fibo1_fingerprint(state_dict) or "")):
        return release[1]
    names = [_path_name(path), str(meta.get("fibo1_name_or_path", ""))]
    pipeline = str(meta.get("fibo1_pipeline", ""))
    edit = pipeline == EDIT_PIPELINE_CLASS or any(_EDIT_RE.search(n) for n in names)
    turbo = any(_TURBO_RE.search(n) for n in names)
    if edit:
        return "edit-turbo" if turbo else "edit"
    if any(_LITE_RE.search(n) for n in names) or turbo:
        return "lite"
    return "1.5" if any(_V15_RE.search(n) for n in names) else "base"


# endregion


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
    """A ``briaai/FIBO`` family Diffusers folder (``BriaFiboPipeline`` or ``BriaFiboEditPipeline``)."""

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


def _read_model_index(root: str) -> dict:
    try:
        with open(os.path.join(root, "model_index.json"), encoding="utf-8") as file:
            index = json.load(file)
    except (OSError, ValueError):
        return {}
    return index if isinstance(index, dict) else {}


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
    index = _read_model_index(root) if is_pipeline else {}
    if index.get("_class_name"):
        metadata.setdefault("fibo1_pipeline", str(index["_class_name"]))
    if index.get("_name_or_path"):
        metadata.setdefault("fibo1_name_or_path", str(index["_name_or_path"]))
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


# region Workflow advice

FIBO1_LABELS = {"base": "Bria FIBO", "1.5": "Bria FIBO 1.5", "lite": "Bria Fibo-lite", "edit": "Bria Fibo-Edit", "edit-turbo": "Bria Fibo-Edit 1.5 Turbo"}
FIBO1_DISTILLED = ("1.5", "lite", "edit-turbo")  # CFG 1, few steps
FIBO1_SAMPLING = {"base": {"steps": 30, "cfg": 5.0}, "1.5": {"steps": 6, "cfg": 1.0}, "lite": {"steps": 8, "cfg": 1.0}, "edit": {"steps": 30, "cfg": 5.0}, "edit-turbo": {"steps": 4, "cfg": 1.0}}


def fibo1_workflow_advice(p, *, opts=None) -> list[str]:
    """Non-blocking advice for the FIBO v1 family: the distilled (FIBO 1.5: 6 steps, Fibo-lite: 8,
    Fibo-Edit 1.5 Turbo: 4, CFG 1) against the undistilled (30-50 steps, CFG 5), and the images to edit."""

    sd_model = getattr(p, "sd_model", None)
    if sd_model is None or not getattr(sd_model, "is_fibo1_engine", False):
        return []

    from backend.nn.fibo import parse_vgl_prompt
    from remi.ui.sentence import Sentence

    variant = getattr(sd_model, "fibo1_variant", None) or "base"
    label, rec = FIBO1_LABELS.get(variant, FIBO1_LABELS["base"]), FIBO1_SAMPLING.get(variant, FIBO1_SAMPLING["base"])
    steps, cfg = getattr(p, "steps", None), getattr(p, "cfg_scale", None)
    advice: list[str] = []
    if variant in FIBO1_DISTILLED:
        if (isinstance(steps, (int, float)) and steps > 2 * rec["steps"]) or (isinstance(cfg, (int, float)) and cfg > 1.5):
            advice.append(Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the distilled checkpoint works best at {{rec_steps}} steps with CFG 1.0.", label=label, steps=steps, cfg=cfg, rec_steps=rec["steps"]))
    elif isinstance(steps, (int, float)) and steps <= 12 and isinstance(cfg, (int, float)) and cfg <= 1.2:
        advice.append(Sentence("{{label}} detected with steps={{steps}}, cfg={{cfg}}: the undistilled checkpoint needs ~30-50 steps and CFG 5.0.", label=label, steps=steps, cfg=cfg))

    refs = len(getattr(sd_model, "ref_latents", None) or ()) + (1 if getattr(sd_model, "ini_latent", None) is not None or getattr(p, "init_images", None) else 0)
    if variant in ("edit", "edit-turbo"):
        do_ref = bool(getattr(opts, "fibo1_do_reference", True)) if opts is not None else True
        if refs and not do_ref:
            advice.append("Bria Fibo-Edit: an image to edit is attached while [FIBO Edit] Enable Reference is off: it runs plain img2img.")
        elif do_ref and getattr(p, "init_images", None) and isinstance(strength := getattr(p, "denoising_strength", None), (int, float)) and strength < 1.0:
            advice.append(Sentence("Bria Fibo-Edit edits from noise: Denoising strength {{strength}} keeps part of the input image's latent; set it to 1.0.", strength=strength))
        limit = getattr(sd_model, "fibo1_max_references", FIBO1_MAX_REFERENCES)
        if refs > limit == FIBO1_EDIT10_REFERENCES:
            advice.append(Sentence("Bria Fibo-Edit 1.0 edits one image: the other {{count}} attached are not used (Fibo-Edit 1.5 takes up to {{max}}).", count=refs - limit, max=FIBO1_MAX_REFERENCES))
        elif refs > limit:
            advice.append(Sentence("Bria Fibo-Edit supports at most {{max}} images to edit; {{count}} are attached.", max=limit, count=refs))
        prompt = getattr(p, "prompt", None)
        if isinstance(prompt, str) and prompt.strip():
            parsed = parse_vgl_prompt(prompt)
            if parsed is None or "edit_instruction" not in parsed:
                advice.append("Bria Fibo-Edit was trained on VGL JSON prompts with an \"edit_instruction\" field (the edited image's caption, then the instruction).")
    return advice


# endregion
