"""HuggingFace Diffusers format & sharded safetensors support for Anima.

Handles ``circlestone-labs/Anima-Base-v1.0-Diffusers`` (both as a complete
Diffusers directory containing ``modular_model_index.json`` / ``model_index.json``
and as standalone Diffusers component files: ``transformer``, ``text_conditioner``,
``text_encoder``, ``vae``), plus sharded HuggingFace safetensors checkpoints
(e.g. ``Qwen/Qwen3.5-4B`` with ``model.safetensors.index.json``).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import safetensors
import torch

_SHARD_FILE_RE = re.compile(r"^(.*)-\d{5}-of-\d{5}\.safetensors$", re.IGNORECASE)
_DIFFUSERS_INDEX_FILES = ("modular_model_index.json", "model_index.json")
_SHARD_INDEX_FILES = ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json")
_SINGLE_WEIGHT_FILES = ("diffusion_pytorch_model.safetensors", "model.safetensors")

_TRANSFORMER_BASIC_MAP: tuple[tuple[str, str], ...] = (
    ("patch_embed.proj.", "x_embedder.proj.1."),
    ("time_embed.t_embedder.linear_1.", "t_embedder.1.linear_1."),
    ("time_embed.t_embedder.linear_2.", "t_embedder.1.linear_2."),
    ("time_embed.norm.", "t_embedding_norm."),
    ("norm_out.linear_1.", "final_layer.adaln_modulation.1."),
    ("norm_out.linear_2.", "final_layer.adaln_modulation.2."),
    ("proj_out.", "final_layer.linear."),
)

_TRANSFORMER_BLOCK_MAP: tuple[tuple[str, str], ...] = (
    ("norm1.linear_1.", "adaln_modulation_self_attn.1."),
    ("norm1.linear_2.", "adaln_modulation_self_attn.2."),
    ("norm2.linear_1.", "adaln_modulation_cross_attn.1."),
    ("norm2.linear_2.", "adaln_modulation_cross_attn.2."),
    ("norm3.linear_1.", "adaln_modulation_mlp.1."),
    ("norm3.linear_2.", "adaln_modulation_mlp.2."),
    ("attn1.to_q.", "self_attn.q_proj."),
    ("attn1.to_k.", "self_attn.k_proj."),
    ("attn1.to_v.", "self_attn.v_proj."),
    ("attn1.to_out.0.", "self_attn.output_proj."),
    ("attn1.norm_q.", "self_attn.q_norm."),
    ("attn1.norm_k.", "self_attn.k_norm."),
    ("attn2.to_q.", "cross_attn.q_proj."),
    ("attn2.to_k.", "cross_attn.k_proj."),
    ("attn2.to_v.", "cross_attn.v_proj."),
    ("attn2.to_out.0.", "cross_attn.output_proj."),
    ("attn2.norm_q.", "cross_attn.q_norm."),
    ("attn2.norm_k.", "cross_attn.k_norm."),
    ("ff.net.0.proj.", "mlp.layer1."),
    ("ff.net.2.", "mlp.layer2."),
)

_WAN_RESNET_MAP: tuple[tuple[str, str], ...] = (
    ("norm1.", "residual.0."),
    ("conv1.", "residual.2."),
    ("norm2.", "residual.3."),
    ("conv2.", "residual.6."),
    ("conv_shortcut.", "shortcut."),
)


def is_diffusers_anima_transformer(state_dict: dict) -> bool:
    """True for Diffusers ``CosmosTransformer3DModel`` (Anima) state dicts."""

    return (
        "patch_embed.proj.weight" in state_dict
        and "time_embed.t_embedder.linear_1.weight" in state_dict
        and "transformer_blocks.0.attn1.to_q.weight" in state_dict
        and "transformer_blocks.0.norm1.linear_1.weight" in state_dict
    )


def convert_diffusers_anima_transformer(state_dict: dict[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor]:
    """Convert Diffusers ``CosmosTransformer3DModel`` keys to native Anima DiT keys."""

    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        mapped = None
        if key.startswith("transformer_blocks."):
            parts = key.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                idx, rest = parts[1], parts[2]
                for src, dst in _TRANSFORMER_BLOCK_MAP:
                    if rest.startswith(src):
                        mapped = f"blocks.{idx}.{dst}{rest[len(src) :]}"
                        break
        else:
            for src, dst in _TRANSFORMER_BASIC_MAP:
                if key.startswith(src):
                    mapped = f"{dst}{key[len(src) :]}"
                    break
        out[f"{output_prefix}{mapped or key}"] = value
    return out


def is_diffusers_anima_text_conditioner(state_dict: dict) -> bool:
    """True for Diffusers ``AnimaTextConditioner`` (``LLMAdapter``) weights."""

    return (
        "embed.weight" in state_dict
        and "out_proj.weight" in state_dict
        and "blocks.0.cross_attn.q_proj.weight" in state_dict
        and "blocks.0.self_attn.q_proj.weight" in state_dict
    )


def is_diffusers_wan_vae(state_dict: dict) -> bool:
    """True for Diffusers ``AutoencoderKLWan`` / ``AutoencoderKLQwenImage`` weights
    (excludes ``AutoencoderKLQwenImage21``, which uses nested ``down_blocks.*.resnets``
    and singular ``upsampler`` containers)."""

    return (
        "decoder.mid_block.resnets.0.norm1.gamma" in state_dict
        and "decoder.up_blocks.0.resnets.0.conv1.weight" in state_dict
        and "decoder.norm_out.gamma" in state_dict
        and "encoder.down_blocks.0.resnets.0.conv1.weight" not in state_dict
        and "decoder.up_blocks.0.upsampler.resample.1.weight" not in state_dict
    )


def _map_wan_resnet(rest: str) -> str:
    for src, dst in _WAN_RESNET_MAP:
        if rest.startswith(src):
            return dst + rest[len(src) :]
    return rest


def _map_wan_vae_common_key(key: str) -> str | None:
    """Map shared Diffusers Wan/Qwen21 VAE keys (quant convs, conv_in/out, norm_out, mid_block)."""

    if key.startswith("quant_conv."):
        return "conv1." + key[len("quant_conv.") :]
    if key.startswith("post_quant_conv."):
        return "conv2." + key[len("post_quant_conv.") :]
    if not key.startswith(("encoder.", "decoder.")):
        return None
    side, rest = key.split(".", 1)
    if rest.startswith("conv_in."):
        return f"{side}.conv1.{rest[len('conv_in.') :]}"
    if rest.startswith("norm_out."):
        return f"{side}.head.0.{rest[len('norm_out.') :]}"
    if rest.startswith("conv_out."):
        return f"{side}.head.2.{rest[len('conv_out.') :]}"
    if rest.startswith("mid_block."):
        mid = rest[len("mid_block.") :]
        if mid.startswith("resnets.0."):
            return f"{side}.middle.0.{_map_wan_resnet(mid[len('resnets.0.') :])}"
        if mid.startswith("attentions.0."):
            return f"{side}.middle.1.{mid[len('attentions.0.') :]}"
        if mid.startswith("resnets.1."):
            return f"{side}.middle.2.{_map_wan_resnet(mid[len('resnets.1.') :])}"
    return None


def convert_diffusers_wan_vae(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert Diffusers 3D Wan/QwenImage VAE keys (194 keys) to native ``WanVAE`` keys."""

    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = _map_wan_vae_common_key(key)
        if new_key is None:
            new_key = key
            if key.startswith("encoder.down_blocks."):
                parts = key.split(".", 3)
                if len(parts) == 4 and parts[2].isdigit():
                    new_key = f"encoder.downsamples.{parts[2]}.{_map_wan_resnet(parts[3])}"
            elif key.startswith("decoder.up_blocks."):
                parts = key.split(".", 4)
                if len(parts) == 5 and parts[2].isdigit():
                    stage = int(parts[2])
                    kind, tail = parts[3], parts[4]
                    if kind == "resnets" and "." in tail:
                        r_idx, sub = tail.split(".", 1)
                        if r_idx.isdigit():
                            new_key = f"decoder.upsamples.{stage * 4 + int(r_idx)}.{_map_wan_resnet(sub)}"
                    elif kind == "upsamplers" and "." in tail:
                        _, sub = tail.split(".", 1)
                        new_key = f"decoder.upsamples.{stage * 4 + 3}.{sub}"
        out[new_key] = value
    return out


_PROBE_CACHE: contextvars.ContextVar[dict[tuple[str, str], Any] | None] = contextvars.ContextVar("_probe_cache", default=None)


@contextlib.contextmanager
def dir_probe_cache() -> Iterator[None]:
    """Reuse JSON and primary-file lookups across Diffusers capability probes within one call."""

    if _PROBE_CACHE.get() is not None:
        yield
        return
    tok = _PROBE_CACHE.set({})
    try:
        yield
    finally:
        _PROBE_CACHE.reset(tok)


def _cached_probe(kind: str, key: str, loader: Callable[[], Any]) -> Any:
    cache = _PROBE_CACHE.get()
    if cache is not None and (kind, key) in cache:
        return cache[(kind, key)]
    value = loader()
    if cache is not None:
        cache[(kind, key)] = value
    return value


def _read_json(path: str) -> dict | None:
    def _load() -> dict | None:
        if not os.path.isfile(path):
            return None
        try:
            with open(path, encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    return _cached_probe("json", path, _load)


def is_anima_diffusers_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is a local Diffusers directory for an Anima pipeline."""

    path = os.fspath(path)
    if not os.path.isdir(path):
        return False
    transformer_dir = os.path.join(path, "transformer")
    if not os.path.isdir(transformer_dir):
        return False
    if anima_diffusers_primary_file(path) is None:
        return False
    for index_name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(path, index_name))
        if not index:
            continue
        cls_name = str(index.get("_class_name", ""))
        transformer_entry = index.get("transformer")
        if "Anima" in cls_name:
            return True
        if isinstance(transformer_entry, list) and len(transformer_entry) >= 2 and transformer_entry[1] == "CosmosTransformer3DModel" and "text_conditioner" in index:
            return True
    t_cfg = _read_json(os.path.join(transformer_dir, "config.json"))
    return bool(t_cfg and t_cfg.get("_class_name") == "CosmosTransformer3DModel" and os.path.isdir(os.path.join(path, "text_conditioner")))


_COSMOS_PREDICT2_PIPELINES = ("Cosmos2TextToImagePipeline", "Cosmos2VideoToWorldPipeline")


def unsupported_anima_dir_name(path: os.PathLike | str) -> str | None:
    """Return ``"Cosmos-Predict2"`` when ``path`` is an unsupported Cosmos-Predict2
    Diffusers pipeline or standalone ``CosmosTransformer3DModel`` directory."""

    root = os.fspath(path)
    if not os.path.isdir(root) or is_anima_diffusers_dir(root):
        return None
    for index_name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(root, index_name))
        if not index:
            continue
        cls_name = str(index.get("_class_name", ""))
        if cls_name in _COSMOS_PREDICT2_PIPELINES:
            return "Cosmos-Predict2"
        if "Anima" in cls_name or "text_conditioner" in index:
            return None
    if os.path.isdir(os.path.join(root, "text_conditioner")):
        return None
    transformer_dir = os.path.join(root, "transformer")
    if os.path.isdir(transformer_dir):
        t_cfg = _read_json(os.path.join(transformer_dir, "config.json"))
        if t_cfg and t_cfg.get("_class_name") == "CosmosTransformer3DModel":
            return "Cosmos-Predict2"
    cfg = _read_json(os.path.join(root, "config.json"))
    if cfg and cfg.get("_class_name") == "CosmosTransformer3DModel":
        return "Cosmos-Predict2"
    return None


def is_rejected_anima_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is an unsupported Cosmos-Predict2 Diffusers folder
    that checkpoint scanning should prune instead of listing individual shards."""

    return unsupported_anima_dir_name(path) is not None


def _component_weight_source(component_dir: str) -> str | None:
    for name in _SHARD_INDEX_FILES:
        candidate = os.path.join(component_dir, name)
        if os.path.isfile(candidate):
            return candidate
    for name in _SINGLE_WEIGHT_FILES:
        candidate = os.path.join(component_dir, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def _dir_primary_safetensors(directory: str) -> str | None:
    def _find() -> str | None:
        if not os.path.isdir(directory):
            return None
        for name in _SINGLE_WEIGHT_FILES:
            if os.path.isfile(candidate := os.path.join(directory, name)):
                return candidate
        for name in _SHARD_INDEX_FILES:
            index = _read_json(os.path.join(directory, name))
            weight_map = index.get("weight_map") if index else None
            if isinstance(weight_map, dict) and weight_map and os.path.isfile(candidate := os.path.join(directory, min(weight_map.values()))):
                return candidate
        return None

    return _cached_probe("primary", directory, _find)


def diffusers_primary_file(directory: os.PathLike | str, *, allow_root: bool = True) -> str | None:
    """Primary safetensors weight file inside a Diffusers pipeline or sharded transformer folder."""

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    if os.path.isdir(transformer_dir) and (primary := _dir_primary_safetensors(transformer_dir)):
        return primary
    return _dir_primary_safetensors(root) if allow_root else None


def is_pipeline_diffusers_dir(
    path: os.PathLike | str,
    *,
    class_tokens: tuple[str, ...],
    transformer_class: str,
) -> bool:
    """True when ``path`` is a local Diffusers pipeline directory matching ``transformer_class``."""

    root = os.fspath(path)
    transformer_dir = os.path.join(root, "transformer")
    if not os.path.isdir(root) or not os.path.isdir(transformer_dir) or _dir_primary_safetensors(transformer_dir) is None:
        return False
    for index_name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(root, index_name))
        if not index:
            continue
        cls_name = str(index.get("_class_name", ""))
        entry = index.get("transformer")
        if any(token in cls_name for token in class_tokens):
            return True
        if isinstance(entry, list) and transformer_class in entry:
            return True
    cfg = _read_json(os.path.join(transformer_dir, "config.json"))
    return bool(cfg and cfg.get("_class_name") == transformer_class)


def is_sharded_transformer_dir(
    path: os.PathLike | str,
    *,
    transformer_class: str | None = None,
    weight_map_pred: Callable[[dict], bool] | None = None,
) -> bool:
    """True when ``path`` is a standalone sharded transformer directory."""

    root = os.fspath(path)
    if not os.path.isdir(root) or os.path.isdir(os.path.join(root, "transformer")) or _dir_primary_safetensors(root) is None:
        return False
    if transformer_class is not None:
        cfg = _read_json(os.path.join(root, "config.json"))
        if cfg and cfg.get("_class_name") == transformer_class:
            return True
    if weight_map_pred is not None:
        for name in _SHARD_INDEX_FILES:
            index = _read_json(os.path.join(root, name))
            weight_map = index.get("weight_map") if index else None
            if isinstance(weight_map, dict) and weight_map_pred(weight_map):
                return True
    return False


def normalize_qwen_vl_key(key: str) -> str:
    """Normalize Diffusers/Unsloth Qwen3-VL / Qwen3.5 keys (``language_model.*``,
    ``visual.*``) into ``model.language_model.*`` / ``model.visual.*``."""

    if key.startswith(("language_model.", "visual.")):
        return f"model.{key}"
    return key


def anima_diffusers_primary_file(directory: os.PathLike | str) -> str | None:
    """A concrete safetensors file inside an Anima Diffusers folder (for hashing/metadata)."""

    return diffusers_primary_file(directory, allow_root=False)


def is_sharded_hf_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is a HuggingFace model folder with a safetensors shard index
    (e.g. ``Qwen/Qwen3.5-4B`` downloaded via ``huggingface-cli download``)."""

    path = os.fspath(path)
    if not os.path.isdir(path):
        return False
    return any(os.path.isfile(os.path.join(path, name)) for name in _SHARD_INDEX_FILES)


def find_sharded_index(path: os.PathLike | str) -> str | None:
    """Resolve ``path`` (a folder, an ``*.safetensors.index.json``, or a shard file
    ``*-00001-of-0000N.safetensors``) to its safetensors shard index JSON, if any."""

    text = os.fspath(path)
    if os.path.isdir(text):
        for name in _SHARD_INDEX_FILES:
            candidate = os.path.join(text, name)
            if os.path.isfile(candidate):
                return candidate
        return None
    if text.lower().endswith(".safetensors.index.json") and os.path.isfile(text):
        return text
    if match := _SHARD_FILE_RE.match(os.path.basename(text)):
        directory = os.path.dirname(text)
        stem = match.group(1)
        for candidate_name in (f"{stem}.index.json", f"{stem}.safetensors.index.json", *_SHARD_INDEX_FILES):
            candidate = os.path.join(directory, candidate_name)
            if os.path.isfile(candidate):
                return candidate
    return None


def load_sharded_safetensors(
    index_path: os.PathLike | str,
    *,
    device: torch.device | str | None = None,
    disable_mmap: bool = False,
    key_filter: Callable[[str], bool] | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Load tensors referenced by a HuggingFace ``*.safetensors.index.json``.

    When ``key_filter`` is supplied, shards whose keys are all rejected are not
    even opened (avoiding loading unused vision/MTP weights on ``Qwen3.5-4B``).
    """

    index_path = os.fspath(index_path)
    index = _read_json(index_path)
    if not index or not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"Invalid safetensors index: {index_path}")

    base_dir = os.path.dirname(os.path.abspath(index_path))
    shard_keys: dict[str, list[str]] = {}
    for key, shard_name in index["weight_map"].items():
        if key_filter is not None and not key_filter(key):
            continue
        shard_keys.setdefault(str(shard_name), []).append(str(key))

    dev = torch.device(device or "cpu")
    sd: dict[str, torch.Tensor] = {}
    metadata: dict = {}
    for shard_name in sorted(shard_keys):
        shard_path = os.path.join(base_dir, shard_name)
        if not os.path.isfile(shard_path):
            raise FileNotFoundError(f"Missing safetensors shard {shard_name!r} referenced by {index_path}")
        with safetensors.safe_open(shard_path, framework="pt", device=str(dev)) as handle:
            if not metadata and handle.metadata():
                metadata = dict(handle.metadata())
            for key in shard_keys[shard_name]:
                tensor = handle.get_tensor(key)
                if disable_mmap:
                    tensor = tensor.to(device=dev, copy=True)
                sd[key] = tensor
    return sd, metadata


def strip_diffusers_prefix(key: str) -> str:
    """Strip common checkpoint/Diffusers transformer wrapper prefixes."""

    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _load_component_sd(component_dir: str, *, device=None) -> tuple[dict[str, torch.Tensor], dict]:
    from backend.utils import DISABLE_MMAP, load_torch_file

    source = _component_weight_source(component_dir)
    if source is None:
        return {}, {}
    if source.lower().endswith(".safetensors.index.json"):
        return load_sharded_safetensors(source, device=device, disable_mmap=DISABLE_MMAP)
    sd, meta = load_torch_file(source, return_metadata=True, device=device)
    return sd, dict(meta or {})


def load_diffusers_transformer_dir(
    directory: os.PathLike | str,
    label: str,
    *,
    allow_standalone: bool = True,
) -> tuple[dict[str, torch.Tensor], dict, bool, str]:
    """Load transformer weights from a Diffusers pipeline folder (or standalone
    sharded transformer folder when ``allow_standalone`` is true).

    Returns ``(raw_state_dict, metadata, is_pipeline, transformer_dir)``.
    """

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline and allow_standalone:
        transformer_dir = root
    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"{label} Diffusers directory has no transformer weights: {transformer_dir}")
    return raw, metadata, is_pipeline, transformer_dir


def load_diffusers_component_dir(
    root: str,
    subdir: str,
    prefix: str,
    sd: dict[str, torch.Tensor],
    *,
    normalize: Callable[[str], str] | None = None,
) -> None:
    """Load ``root/subdir`` when present and insert prefixed tensors into ``sd``."""

    component_dir = os.path.join(root, subdir)
    if not os.path.isdir(component_dir):
        return
    comp_sd, _ = _load_component_sd(component_dir)
    for key, value in comp_sd.items():
        sd[f"{prefix}{normalize(key) if normalize is not None else key}"] = value


def prefix_anima_adapter_key(key: str) -> str:
    """Ensure an Anima text-conditioner (``LLMAdapter``) key starts with ``llm_adapter.``."""

    return key if key.startswith("llm_adapter.") else f"llm_adapter.{key}"


def normalize_diffusers_vae_sd(
    state_dict: dict[str, torch.Tensor],
    *,
    convert_sd_vae: bool = False,
    unwrap_quant_conv: bool = False,
) -> dict[str, torch.Tensor]:
    """Normalize Diffusers VAE state dicts (Flux2 quant_conv, Qwen-Image-2.1 4ch RGBA,
    Wan/QwenImage 3D, or 2D SD/SDXL) into Forge's native key layout."""

    from backend.nn.qwen21_diffusers import convert_diffusers_qwen21_vae, is_diffusers_qwen21_vae

    out = state_dict
    if unwrap_quant_conv and ("decoder.post_quant_conv.weight" in out or any(k.startswith(("decoder.post_quant_conv.", "encoder.quant_conv.")) for k in out)):
        out = {
            (
                "post_quant_conv." + k.removeprefix("decoder.post_quant_conv.")
                if k.startswith("decoder.post_quant_conv.")
                else ("quant_conv." + k.removeprefix("encoder.quant_conv.") if k.startswith("encoder.quant_conv.") else k)
            ): v
            for k, v in out.items()
        }
    if is_diffusers_qwen21_vae(out):
        out = convert_diffusers_qwen21_vae(out)
    elif is_diffusers_wan_vae(out):
        out = convert_diffusers_wan_vae(out)
    if convert_sd_vae and "decoder.up_blocks.0.resnets.0.norm1.weight" in out:
        from modules_forge.packages.huggingface_guess.diffusers_convert import convert_vae_state_dict

        out = convert_vae_state_dict(out)
    return out


def load_diffusers_vae_dir(
    root: str,
    sd: dict[str, torch.Tensor],
    *,
    prefix: str = "vae.",
    convert: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
    convert_sd_vae: bool = False,
    unwrap_quant_conv: bool = False,
) -> None:
    """Load ``root/vae`` when present, optionally convert, and insert into ``sd``."""

    vae_dir = os.path.join(root, "vae")
    if not os.path.isdir(vae_dir):
        return
    vae_sd, _ = _load_component_sd(vae_dir)
    if not vae_sd:
        return
    if convert is not None:
        vae_sd = convert(vae_sd)
        if unwrap_quant_conv:
            vae_sd = normalize_diffusers_vae_sd(vae_sd, unwrap_quant_conv=True)
    else:
        vae_sd = normalize_diffusers_vae_sd(vae_sd, convert_sd_vae=convert_sd_vae, unwrap_quant_conv=unwrap_quant_conv)
    for key, value in vae_sd.items():
        sd[f"{prefix}{key}"] = value


def maybe_convert_wan_vae(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert Diffusers Wan/QwenImage VAE keys when detected, else return as-is."""

    return convert_diffusers_wan_vae(state_dict) if is_diffusers_wan_vae(state_dict) else state_dict


@dataclass(frozen=True, slots=True)
class DiffusersDirSpec:
    """Declarative detector and loader for a Diffusers pipeline or sharded transformer folder."""

    label: str
    class_tokens: tuple[str, ...]
    transformer_classes: tuple[str, ...] = ()
    sharded_transformer_classes: tuple[str, ...] | None = None
    weight_map_pred: Callable[[dict], bool] | None = None
    strict_index_transformer_class: bool = False
    convert_transformer: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None
    strip_prefix: bool = False
    components: tuple[tuple[str, str, Callable[[str], str] | None], ...] = ()
    vae_kwargs: Mapping[str, Any] | None = None
    allow_standalone: bool = True
    post_transformer: Callable[[str, str, bool, dict[str, torch.Tensor], dict], None] | None = None
    post_pipeline: Callable[[str, dict[str, torch.Tensor], dict], None] | None = None

    def is_pipeline(self, path: os.PathLike | str) -> bool:
        if not any(is_pipeline_diffusers_dir(path, class_tokens=self.class_tokens, transformer_class=cls) for cls in self.transformer_classes):
            return False
        if self.strict_index_transformer_class:
            index = _read_json(os.path.join(os.fspath(path), "model_index.json")) or {}
            entry = index.get("transformer")
            if isinstance(entry, list) and len(entry) > 1 and entry[1] not in self.transformer_classes:
                return False
        return True

    def is_sharded(self, path: os.PathLike | str) -> bool:
        classes = self.transformer_classes if self.sharded_transformer_classes is None else self.sharded_transformer_classes
        if not classes:
            return is_sharded_transformer_dir(path, weight_map_pred=self.weight_map_pred)
        return any(is_sharded_transformer_dir(path, transformer_class=cls, weight_map_pred=self.weight_map_pred) for cls in classes)

    def is_checkpoint(self, path: os.PathLike | str) -> bool:
        return self.is_pipeline(path) or self.is_sharded(path)

    def load(self, directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
        root = os.fspath(directory)
        raw, metadata, is_pipeline, transformer_dir = load_diffusers_transformer_dir(
            root, self.label, allow_standalone=self.allow_standalone
        )
        if self.convert_transformer is not None:
            raw = self.convert_transformer(raw)
        if self.strip_prefix:
            sd: dict[str, torch.Tensor] = {f"model.diffusion_model.{strip_diffusers_prefix(k)}": v for k, v in raw.items()}
        else:
            sd = {(k if k.startswith("model.diffusion_model.") else f"model.diffusion_model.{k}"): v for k, v in raw.items()}
        del raw
        metadata = dict(metadata or {})
        if self.post_transformer is not None:
            self.post_transformer(root, transformer_dir, is_pipeline, sd, metadata)
        if not is_pipeline:
            return sd, metadata
        if self.post_pipeline is not None:
            self.post_pipeline(root, sd, metadata)
        for subdir, prefix, normalize in self.components:
            load_diffusers_component_dir(root, subdir, prefix, sd, normalize=normalize)
        if self.vae_kwargs is not None:
            load_diffusers_vae_dir(root, sd, **self.vae_kwargs)
        return sd, metadata


def _anima_post_pipeline(root: str, sd: dict[str, torch.Tensor], _metadata: dict) -> None:
    te_dir = os.path.join(root, "text_encoder")
    if os.path.isdir(te_dir):
        te_sd, _ = _load_component_sd(te_dir)
        if te_sd:
            has_model_prefix = any(k.startswith("model.") for k in te_sd)
            for key, value in te_sd.items():
                target = key if has_model_prefix or key.startswith("lm_head.") else f"model.{key}"
                sd[f"text_encoders.qwen3_06b.transformer.{target}"] = value


_ANIMA_DIR_SPEC = DiffusersDirSpec(
    label="Anima",
    class_tokens=("Anima",),
    transformer_classes=("CosmosTransformer3DModel",),
    allow_standalone=False,
    convert_transformer=lambda raw: convert_diffusers_anima_transformer(raw) if is_diffusers_anima_transformer(raw) else raw,
    components=(("text_conditioner", "model.diffusion_model.", prefix_anima_adapter_key),),
    vae_kwargs={"convert": maybe_convert_wan_vae},
    post_pipeline=_anima_post_pipeline,
)

load_anima_diffusers_dir = _ANIMA_DIR_SPEC.load


_DIT_LORA_PREFIXES = ("", "diffusion_model.", "transformer.", "base_model.model.", "base_model.model.diffusion_model.", "base_model.model.transformer.")


def register_dit_lora_key(key_map: dict[str, object], bare: str, target: object) -> None:
    """Register every common DiT LoRA trainer's key aliases for ``bare`` onto ``target``."""

    flat = bare.replace(".", "_")
    for prefix in _DIT_LORA_PREFIXES:
        key_map[f"{prefix}{bare}"] = target
    key_map[f"lora_unet_{flat}"] = target
    key_map[f"lycoris_{flat}"] = target
    key_map[f"lora_transformer_{flat}"] = target


def register_fused_dit_lora_slices(
    key_map: dict[str, object],
    tensor_key: str,
    full_dim: int,
    part_names: Sequence[str],
) -> None:
    """Map split LoRA keys onto equal slices along dim 0 of a fused checkpoint weight."""

    chunk = full_dim // len(part_names)
    for i, name in enumerate(part_names):
        register_dit_lora_key(key_map, name, (tensor_key, (0, i * chunk, chunk)))


def register_split_dit_lora_key(
    key_map: dict[str, object],
    sd: Mapping[str, torch.Tensor],
    fused_bare: str,
    part_keys: Sequence[str],
) -> None:
    """Map a fused LoRA weight key onto split checkpoint tensors via ``SplitTargets``."""

    if not all(k in sd for k in part_keys):
        return
    from modules_forge.packages.comfy.lora import SplitTargets

    offset = 0
    targets = []
    for k in part_keys:
        dim = int(sd[k].shape[0])
        targets.append((k, offset, dim))
        offset += dim
    register_dit_lora_key(key_map, fused_bare, SplitTargets(targets=tuple(targets), slice_dim=0, full_dim=offset))


def dit_lora_key_map(sd: Mapping[str, Any]) -> dict[str, object]:
    """Map standard ``diffusion_model.*.weight`` tensors across all common DiT LoRA trainers."""

    key_map: dict[str, object] = {}
    for k in sd:
        if k.startswith("diffusion_model.") and k.endswith(".weight"):
            register_dit_lora_key(key_map, k[len("diffusion_model.") : -len(".weight")], k)
    return key_map


def anima_lora_key_map(sd: Mapping[str, Any]) -> dict[str, object]:
    """Map Anima LoRA keys across ComfyUI, kohya, PEFT/SimpleTuner, LyCORIS, OneTrainer,
    native Cosmos (``net.``), and bare keys."""

    key_map = dit_lora_key_map(sd)
    for k in sd:
        if k.startswith("diffusion_model.") and k.endswith(".weight"):
            key_map[f"net.{k[len('diffusion_model.') : -len('.weight')]}"] = k
    return key_map
