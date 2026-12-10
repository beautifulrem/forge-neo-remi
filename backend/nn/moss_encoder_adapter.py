"""Smaller Qwen3.5 text encoder (0.8B / 2B / 4B) and feature-projection adapter
support for MOSS-Image.

Supports both community MOSS smaller-encoder projection ecosystems cleanly
through one unified structural loader:

1. **PotatoForge / bakapotatolord** (``potatoforge_moss_encoder_projection_v1``,
   ``moss_qwen35_{4b,2b,08b}_to_9b_1600_train.safetensors``): single final
   normalized hidden state (``taps=(-1,)``) projected via standardized linear
   ridge regression ``(((x - mean_in) / std_in) @ weight * std_out + mean_out)``
   with reference FP16 output rounding.
2. **1cyberlangke1 / moss-image-mini-encoder** (same ``format`` tag plus
   ``metadata["taps"]``, e.g. ``"2,4,8,12,16,-1"``, and optional teacher
   token-0 ``sink`` tensor): multi-layer hidden-state concatenation projected
   into MOSS-Image's 4096-dim Qwen3.5-9B conditioning space, with optional
   token-0 sink replacement.

Reuses ``backend.nn.llm.llama.Qwen35Transformer`` (zero duplicated LLM blocks
and zero edits to the protected 9B ``Qwen35_9B`` path).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from backend.nn.llm.llama import BaseLlama, Qwen35_9BConfig, Qwen35Transformer, _qwen35_layer_types

logger = logging.getLogger("moss_encoder_adapter")

ADAPTER_FORMAT = "potatoforge_moss_encoder_projection_v1"
MOSS_TEXT_DIM = 4096
ADAPTER_KEY_PREFIX = "moss_encoder_adapter."
ADAPTER_META_KEY = f"{ADAPTER_KEY_PREFIX}__meta__"

REQUIRED_TENSORS: tuple[str, ...] = ("weight", "mean_in", "std_in", "mean_out", "std_out")
OPTIONAL_TENSORS: tuple[str, ...] = ("sink",)
ALLOWED_TENSORS: frozenset[str] = frozenset((*REQUIRED_TENSORS, *OPTIONAL_TENSORS))

_QWEN35_PREFIXES: tuple[str, ...] = ("model.language_model.", "language_model.", "model.", "")
_QWEN35_DROP_PREFIXES: tuple[str, ...] = ("visual.", "model.visual.", "mtp.", "nextn.", "lm_head.", "model.lm_head.")


@dataclass(frozen=True)
class Qwen35StudentSpec:
    name: str
    slug: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    transformer_type: str


QWEN35_STUDENT_SPECS: dict[int, Qwen35StudentSpec] = {
    1024: Qwen35StudentSpec(
        name="0.8B",
        slug="08b",
        hidden_size=1024,
        intermediate_size=3584,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        transformer_type="qwen35_08b",
    ),
    2048: Qwen35StudentSpec(
        name="2B",
        slug="2b",
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        transformer_type="qwen35_2b",
    ),
    2560: Qwen35StudentSpec(
        name="4B",
        slug="4b",
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        transformer_type="qwen35_4b",
    ),
}


def qwen35_size_name(hidden_size: int) -> str:
    """Human-readable Qwen3.5 size label for diagnostics."""

    if hidden_size == MOSS_TEXT_DIM:
        return "9B"
    spec = QWEN35_STUDENT_SPECS.get(hidden_size)
    return spec.name if spec is not None else f"{hidden_size}d"


def detect_qwen35_hidden_size(state_dict: Mapping[str, Any]) -> int | None:
    """Detect Qwen3.5 hidden size (1024 / 2048 / 2560 / 4096) structurally."""

    for prefix in _QWEN35_PREFIXES:
        if f"{prefix}layers.0.linear_attn.A_log" not in state_dict:
            continue
        norm = state_dict.get(f"{prefix}layers.0.input_layernorm.weight")
        if norm is not None and getattr(norm, "ndim", 0) >= 1:
            return int(norm.shape[0])
        emb = state_dict.get(f"{prefix}embed_tokens.weight")
        if emb is not None and getattr(emb, "ndim", 0) >= 2:
            return int(emb.shape[1])
    return None


def is_qwen35_student_state_dict(state_dict: Mapping[str, Any]) -> bool:
    """True when ``state_dict`` holds a smaller Qwen3.5 student (0.8B / 2B / 4B)."""

    return detect_qwen35_hidden_size(state_dict) in QWEN35_STUDENT_SPECS


def normalize_qwen35_student_key(key: str) -> str | None:
    """Normalize any Qwen3.5 student safetensors/GGUF key into ``model.language_model.*``.

    Drops vision tower, MTP, and ``lm_head`` keys because smaller MOSS text
    encoders are text-only feature extractors.
    """

    if key.startswith(_QWEN35_DROP_PREFIXES):
        return None
    for prefix in ("model.language_model.", "language_model.", "model."):
        if key.startswith(prefix):
            bare = key[len(prefix) :]
            if bare.startswith(("visual.", "mtp.", "nextn.", "lm_head.")):
                return None
            return f"model.language_model.{bare}"
    return f"model.language_model.{key}"


def parse_taps(raw: str | Sequence[int] | None) -> tuple[int, ...]:
    """Parse transformers-convention hidden-state tap indices (default ``(-1,)``)."""

    if raw is None:
        return (-1,)
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            raise ValueError(f"MOSS encoder adapter has an empty taps list: {raw!r}")
        try:
            return tuple(int(part) for part in parts)
        except ValueError as err:
            raise ValueError(f"MOSS encoder adapter has invalid taps metadata: {raw!r}") from err
    taps = tuple(int(v) for v in raw)
    if not taps:
        raise ValueError("MOSS encoder adapter taps list cannot be empty.")
    return taps


def is_moss_encoder_adapter(state_dict: Mapping[str, Any], metadata: Mapping[str, Any] | None = None) -> bool:
    """Structural check for a PotatoForge or cyberlangke MOSS encoder projection adapter."""

    if not isinstance(state_dict, Mapping):
        return False
    keys = set(state_dict.keys())
    if not set(REQUIRED_TENSORS).issubset(keys) or not keys.issubset(ALLOWED_TENSORS):
        return False
    weight = state_dict.get("weight")
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return False
    d_in, d_out = int(weight.shape[0]), int(weight.shape[1])
    if d_out != MOSS_TEXT_DIM:
        return False
    expected = {"mean_in": (d_in,), "std_in": (d_in,), "mean_out": (MOSS_TEXT_DIM,), "std_out": (MOSS_TEXT_DIM,)}
    for name, shape in expected.items():
        tensor = state_dict.get(name)
        if tensor is None or tuple(tensor.shape) != shape:
            return False
    if "sink" in state_dict:
        sink = state_dict["sink"]
        if sink is None or int(sink.numel()) != MOSS_TEXT_DIM:
            return False
    if isinstance(metadata, Mapping):
        fmt = metadata.get("format")
        if fmt and fmt != ADAPTER_FORMAT:
            return False
    if d_in in QWEN35_STUDENT_SPECS:
        return True
    if isinstance(metadata, Mapping) and metadata.get("taps"):
        try:
            taps = parse_taps(metadata["taps"])
        except ValueError:
            return False
        return d_in % len(taps) == 0 and (d_in // len(taps)) in QWEN35_STUDENT_SPECS
    return False


def _encode_meta_tensor(meta: Mapping[str, Any]) -> torch.Tensor:
    payload = json.dumps(dict(meta), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return torch.tensor(list(payload), dtype=torch.uint8)


def _decode_meta_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    raw = bytes(tensor.detach().cpu().to(torch.uint8).tolist())
    parsed = json.loads(raw.decode("utf-8"))
    return parsed if isinstance(parsed, dict) else {}


def pack_adapter_state_dict(
    adapter_sd: Mapping[str, torch.Tensor],
    metadata: Mapping[str, Any] | None = None,
    *,
    source_path: str | None = None,
) -> dict[str, torch.Tensor]:
    """Pack adapter tensors and metadata under ``moss_encoder_adapter.*`` keys."""

    packed: dict[str, torch.Tensor] = {}
    for name in (*REQUIRED_TENSORS, *OPTIONAL_TENSORS):
        if name in adapter_sd:
            packed[f"{ADAPTER_KEY_PREFIX}{name}"] = adapter_sd[name]
    meta_out: dict[str, Any] = {}
    if isinstance(metadata, Mapping):
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta_out[str(k)] = v
    if source_path:
        meta_out["_source_path"] = str(source_path)
    packed[ADAPTER_META_KEY] = _encode_meta_tensor(meta_out)
    return packed


def extract_adapter_from_state_dict(state_dict: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, Any]] | None:
    """Pop any ``moss_encoder_adapter.*`` entries out of ``state_dict``."""

    adapter_keys = [k for k in state_dict if k.startswith(ADAPTER_KEY_PREFIX)]
    if not adapter_keys:
        return None
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {}
    for k in adapter_keys:
        val = state_dict.pop(k)
        if k == ADAPTER_META_KEY:
            if isinstance(val, torch.Tensor):
                meta = _decode_meta_tensor(val)
        else:
            tensors[k[len(ADAPTER_KEY_PREFIX) :]] = val
    return tensors, meta


def preserve_adapter_entries(sd: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Snapshot existing packed adapter keys under ``prefix`` before replacing TE weights."""

    full = f"{prefix}{ADAPTER_KEY_PREFIX}"
    return {k: v for k, v in sd.items() if k.startswith(full)}


class MossEncoderProjection:
    """Validated per-token linear projection from Qwen3.5 0.8B/2B/4B to 9B (4096-dim)."""

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        meta = dict(metadata or {})
        fmt = meta.get("format", "")
        if fmt and fmt != ADAPTER_FORMAT:
            raise ValueError(f"Unsupported MOSS encoder adapter format {fmt!r}; expected {ADAPTER_FORMAT!r}.")
        for layer_key in ("source_layer", "target_layer"):
            layer_val = meta.get(layer_key)
            if layer_val is not None and layer_val != "last_normalized":
                raise ValueError(f"MOSS encoder adapter requires {layer_key}='last_normalized', got {layer_val!r}.")

        missing = [name for name in REQUIRED_TENSORS if name not in tensors]
        if missing:
            raise ValueError(f"MOSS encoder adapter is missing required tensors: {missing}")

        loaded: dict[str, torch.Tensor] = {}
        for name in (*REQUIRED_TENSORS, *OPTIONAL_TENSORS):
            if name not in tensors:
                continue
            t = tensors[name]
            if not isinstance(t, torch.Tensor) or not t.is_floating_point():
                raise ValueError(f"MOSS encoder adapter tensor {name!r} must be a floating-point tensor.")
            t_cpu = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if not bool(torch.isfinite(t_cpu).all()):
                raise ValueError(f"MOSS encoder adapter tensor {name!r} contains NaN or Inf; re-download the adapter.")
            loaded[name] = t_cpu

        weight = loaded["weight"]
        if weight.ndim != 2 or int(weight.shape[1]) != MOSS_TEXT_DIM:
            raise ValueError(f"MOSS encoder adapter weight must have shape [d_in, {MOSS_TEXT_DIM}], got {tuple(weight.shape)}.")
        d_in = int(weight.shape[0])
        for name in ("mean_in", "std_in"):
            if tuple(loaded[name].shape) != (d_in,):
                raise ValueError(f"MOSS encoder adapter {name!r} must have shape ({d_in},), got {tuple(loaded[name].shape)}.")
        for name in ("mean_out", "std_out"):
            if tuple(loaded[name].shape) != (MOSS_TEXT_DIM,):
                raise ValueError(f"MOSS encoder adapter {name!r} must have shape ({MOSS_TEXT_DIM},), got {tuple(loaded[name].shape)}.")
        for name in ("std_in", "std_out"):
            if not bool((loaded[name] > 0).all()):
                raise ValueError(f"MOSS encoder adapter {name!r} must be strictly positive; re-download the adapter.")
        if "sink" in loaded:
            if int(loaded["sink"].numel()) != MOSS_TEXT_DIM:
                raise ValueError(f"MOSS encoder adapter 'sink' must have {MOSS_TEXT_DIM} elements, got {int(loaded['sink'].numel())}.")
            loaded["sink"] = loaded["sink"].reshape(MOSS_TEXT_DIM)

        taps = parse_taps(meta.get("taps"))
        if d_in % len(taps) != 0 or (d_in // len(taps)) not in QWEN35_STUDENT_SPECS:
            raise ValueError(
                f"MOSS encoder adapter input width {d_in} with taps {list(taps)} does not match Qwen3.5 0.8B (1024), 2B (2048), or 4B (2560)."
            )

        self.student_hidden_size: int = d_in // len(taps)
        self.student_name: str = QWEN35_STUDENT_SPECS[self.student_hidden_size].name
        self.taps: tuple[int, ...] = taps
        self.metadata: dict[str, Any] = meta
        self._cpu_tensors: dict[str, torch.Tensor] = loaded
        self._device_cache: dict[str, dict[str, torch.Tensor]] = {}
        self.cache_token: str = self._compute_cache_token()

    @property
    def has_sink(self) -> bool:
        return "sink" in self._cpu_tensors

    @property
    def is_multi_tap(self) -> bool:
        return len(self.taps) > 1 or self.taps != (-1,)

    def _compute_cache_token(self) -> str:
        digest = hashlib.sha256()
        digest.update(f"{self.student_hidden_size}:{self.taps}:{self.has_sink}".encode())
        for name in sorted(self._cpu_tensors):
            t = self._cpu_tensors[name]
            digest.update(name.encode())
            # Hash shape + boundary/stride samples for a fast, deterministic fingerprint
            flat = t.reshape(-1)
            step = max(1, flat.numel() // 1024)
            digest.update(flat[::step].contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()[:16]

    def comfy_tap_plan(self, num_layers: int) -> tuple[str | list[int], tuple[int, ...] | None]:
        """Compute ``(SDClipModel.layer, gather_order)`` for ``Qwen35Transformer``.

        - For single final-layer PotatoForge adapters (``taps == (-1,)``), returns
          ``("last", None)`` so ``Qwen35Transformer`` runs its standard fast path.
        - For multi-tap cyberlangke adapters (e.g. ``(2, 4, 8, 12, 16, -1)``),
          converts transformers-convention indices to ``Qwen35Transformer``
          intermediate indices and returns the exact gather order (preserving
          arbitrary tap ordering and supporting taps without ``-1``).
        """

        comfy_indices: list[int] = []
        for tap in self.taps:
            idx = num_layers + 1 + tap if tap < 0 else tap
            if idx < 0 or idx > num_layers:
                raise ValueError(
                    f"MOSS encoder adapter tap {tap} is out of range for a {num_layers}-layer Qwen3.5-{self.student_name} encoder."
                )
            comfy_indices.append(idx)

        if comfy_indices == [num_layers]:
            return "last", None

        inner_layers = sorted({idx for idx in comfy_indices if idx < num_layers})
        captured = [*inner_layers, num_layers]
        gather_order = tuple(captured.index(idx) for idx in comfy_indices)
        return inner_layers, gather_order

    def _tensors_on(self, device: torch.device) -> dict[str, torch.Tensor]:
        if device.type == "cpu":
            return self._cpu_tensors
        key = str(device)
        cached = self._device_cache.get(key)
        if cached is not None:
            return cached
        if len(self._device_cache) >= 4:
            self._device_cache.clear()
        moved = {name: t.to(device=device, dtype=torch.float32) for name, t in self._cpu_tensors.items()}
        self._device_cache[key] = moved
        return moved

    def clear_device_cache(self) -> None:
        self._device_cache.clear()

    @torch.inference_mode()
    def project(self, features: torch.Tensor, *, gather_order: Sequence[int] | None = None) -> torch.Tensor:
        """Project ``[B, T, H]`` or ``[B, n_captured, T, H]`` features to ``[B, T, 4096]``."""

        orig_dtype = features.dtype
        if features.ndim == 4:
            if gather_order is not None:
                idx = torch.tensor(list(gather_order), device=features.device, dtype=torch.long)
                features = features.index_select(1, idx)
            batch, n_taps, n_tok, hidden = features.shape
            flat = features.permute(0, 2, 1, 3).reshape(batch, n_tok, n_taps * hidden)
        elif features.ndim == 3:
            flat = features
        else:
            raise ValueError(f"Expected 3D or 4D text encoder features for MOSS projection, got {tuple(features.shape)}.")

        expected_in = int(self._cpu_tensors["weight"].shape[0])
        if int(flat.shape[-1]) != expected_in:
            raise ValueError(
                f"MOSS encoder adapter expects {expected_in} features per token (Qwen3.5-{self.student_name}, taps={list(self.taps)}), "
                f"got {int(flat.shape[-1])}."
            )
        if not bool(torch.isfinite(flat).all()):
            raise ValueError("The smaller Qwen3.5 text encoder returned non-finite features.")

        w = self._tensors_on(flat.device)
        flat_f32 = flat.float()

        if self.has_sink and flat_f32.shape[1] > 0:
            head = w["sink"].view(1, 1, MOSS_TEXT_DIM).expand(flat_f32.shape[0], 1, MOSS_TEXT_DIM)
            if flat_f32.shape[1] == 1:
                out = head
            else:
                body = flat_f32[:, 1:, :]
                z = (body - w["mean_in"]) / w["std_in"]
                proj = ((z @ w["weight"]) * w["std_out"] + w["mean_out"]).half().float()
                out = torch.cat([head, proj], dim=1)
        else:
            z = (flat_f32 - w["mean_in"]) / w["std_in"]
            out = ((z @ w["weight"]) * w["std_out"] + w["mean_out"]).half().float()

        if not bool(torch.isfinite(out).all()):
            raise ValueError("MOSS encoder projection produced non-finite values.")
        return out.to(dtype=orig_dtype)


def validate_qwen35_adapter_pair(
    hidden_size: int,
    adapter_raw: tuple[dict[str, torch.Tensor], dict[str, Any]] | None,
    *,
    num_layers: int,
) -> MossEncoderProjection | None:
    """Validate that the selected Qwen3.5 encoder and MOSS adapter match cleanly."""

    if adapter_raw is None:
        if hidden_size != MOSS_TEXT_DIM:
            spec = QWEN35_STUDENT_SPECS.get(hidden_size)
            name = spec.name if spec is not None else qwen35_size_name(hidden_size)
            slug = spec.slug if spec is not None else name.lower().replace(".", "")
            raise ValueError(
                f"MOSS-Image with Qwen3.5-{name} requires a matching projection adapter in VAE / Text Encoder "
                f"(e.g. PotatoForge 'moss_qwen35_{slug}_to_9b_1600_train.safetensors' or cyberlangke "
                f"'qwen3.5-{name.lower()}_*_linear.safetensors')."
            )
        return None

    tensors, meta = adapter_raw
    projection = MossEncoderProjection(tensors, meta)
    if hidden_size == MOSS_TEXT_DIM:
        raise ValueError(
            f"The selected MOSS encoder adapter is built for Qwen3.5-{projection.student_name}; "
            "the native Qwen3.5-9B encoder needs no adapter. Remove the adapter from VAE / Text Encoder."
        )
    if projection.student_hidden_size != hidden_size:
        raise ValueError(
            f"MOSS encoder adapter mismatch: adapter is for Qwen3.5-{projection.student_name} "
            f"({projection.student_hidden_size}d), but the selected text encoder is Qwen3.5-{qwen35_size_name(hidden_size)} "
            f"({hidden_size}d). Select a matching adapter and encoder pair."
        )
    # Validate tap bounds against this student's actual layer count immediately at load time.
    projection.comfy_tap_plan(num_layers)
    return projection


def build_qwen35_student_config(hidden_size: int) -> Qwen35_9BConfig:
    """Construct a ``Qwen35_9BConfig`` parameterized for Qwen3.5 0.8B / 2B / 4B."""

    spec = QWEN35_STUDENT_SPECS.get(hidden_size)
    if spec is None:
        raise ValueError(f"Unsupported Qwen3.5 student hidden size: {hidden_size}")
    return Qwen35_9BConfig(
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_hidden_layers=spec.num_hidden_layers,
        num_attention_heads=spec.num_attention_heads,
        num_key_value_heads=spec.num_key_value_heads,
        linear_num_key_heads=spec.linear_num_key_heads,
        linear_num_value_heads=spec.linear_num_value_heads,
        layer_types=_qwen35_layer_types(spec.num_hidden_layers),
        transformer_type=spec.transformer_type,
    )


class Qwen35Student(BaseLlama, nn.Module):
    """Text-only Qwen3.5 0.8B / 2B / 4B backbone for MOSS-Image with projection adapter."""

    def __init__(self, config_dict: dict[str, Any] | None = None, *, hidden_size: int):
        super().__init__()
        config = build_qwen35_student_config(hidden_size)
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.student_hidden_size = config.hidden_size
        self.has_vision = False
        self.moss_encoder_adapter: MossEncoderProjection | None = None
        self.model = Qwen35Transformer(config)

    def _apply(self, fn):
        if self.moss_encoder_adapter is not None:
            self.moss_encoder_adapter.clear_device_cache()
        return super()._apply(fn)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        embeds=None,
        num_tokens=None,
        intermediate_output=None,
        final_layer_norm_intermediate=True,
        dtype=None,
        embeds_info=(),
        **kwargs,
    ):
        position_ids = kwargs.pop("position_ids", None)
        return self.model(
            input_ids,
            attention_mask=attention_mask,
            embeds=embeds,
            num_tokens=num_tokens,
            intermediate_output=intermediate_output,
            final_layer_norm_intermediate=final_layer_norm_intermediate,
            dtype=dtype,
            position_ids=position_ids,
            embeds_info=embeds_info,
            **kwargs,
        )
