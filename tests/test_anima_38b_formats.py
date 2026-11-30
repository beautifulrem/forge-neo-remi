"""Anima-3.8B in its other released forms, without checkpoints: the separate v1 progressive
adapter (beside the v1 DiT), the MXFP8 bundle (kefallrain/Anima-3.8B-v1.1-MXFP8) and GGUF files.

The manifests in ``tests/fixtures`` are the tensor names, dtypes and shapes of the real files
(read from their safetensors headers), so the loader's front half (file → split state dicts →
model config) runs on their exact layout with meta tensors; the tiny models below run the back
half (quantized ops, forward) on the CPU."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend.nn.anima import Anima, LLMAdapter
from backend.nn.anima_connector import SemanticConnector, connector_config, connector_state_keys, progressive_adapter_keys
from backend.operations import using_forge_operations

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DTYPES = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}
V1_CONFIG = {"adapter_blocks": 6, "model_dim": 1024, "adapter_heads": 16, "source_dim": 2560, "layers": (7, 15, 23, 31), "version": 1}


def manifest(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def meta(shape, dtype=torch.bfloat16) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="meta")


def v1_adapter() -> tuple[dict, dict]:
    release = manifest("anima_3_8b_v1_adapter_manifest.json")
    return {key: meta(shape, DTYPES[dtype]) for key, (dtype, shape) in release["adapter_tensors"].items()}, dict(release["adapter_metadata"])


def bundle_tensors(quantized: bool) -> dict[str, torch.Tensor]:
    """The v1.1 bundle's tensors under ``net.``: as the MXFP8 file stores them, or (``quantized``
    False) as bf16 with the same names and shapes (the bf16 release, or a GGUF's names)."""

    release = manifest("anima_3_8b_mxfp8_manifest.json")
    sd: dict[str, torch.Tensor] = {}
    for index in range(release["blocks"]):
        for name, (dtype, shape) in release["block_tensors"].items():
            if not quantized and name.endswith((".comfy_quant", ".weight_scale")):
                continue
            if name.endswith(".comfy_quant"):
                sd[f"net.blocks.{index}.{name}"] = torch.tensor(list(release["comfy_quant"].encode()), dtype=torch.uint8)
            else:
                sd[f"net.blocks.{index}.{name}"] = meta(shape, DTYPES[dtype] if quantized else torch.bfloat16)
    for name, (dtype, shape) in release["other_tensors"].items():
        sd[f"net.{name}"] = meta(shape, DTYPES[dtype])
    for name, shape in manifest("anima_3_8b_connector_manifest.json")["tensors"].items():
        sd[f"net.{name}"] = meta(shape)
    return sd


# ------------------------------------------------------------------ the v1 progressive adapter


def test_the_v1_adapter_is_recognised_and_renamed_onto_the_quality_anchor():
    tensors, metadata = v1_adapter()
    release = manifest("anima_3_8b_v1_adapter_manifest.json")
    assert release["dit_blocks"] == 52 and not release["dit_has_connector"]

    mapped = progressive_adapter_keys(tensors, metadata)
    assert set(mapped) == {f"anima_v2_connector.quality_anchor.{key}" for key in tensors}
    # the same answer without metadata (a file re-saved without it)
    assert set(progressive_adapter_keys(tensors, {})) == set(mapped)

    config = connector_config(mapped)
    assert config == V1_CONFIG
    with torch.device("meta"):
        connector = SemanticConnector(**config)
    assert {f"anima_v2_connector.{key}": list(value.shape) for key, value in connector.state_dict().items()} == {key: list(value.shape) for key, value in mapped.items()}
    assert connector.semantic_resampler is None and connector.v2_attentions is None


def test_only_the_v1_adapter_is_taken_for_one_and_its_training_variants_are_refused():
    tensors, metadata = v1_adapter()

    qwen35 = {key: meta(shape) for key, shape in manifest("anima_qwen35_4b_manifest.json")["tensors"].items()}
    connector = {key: meta(shape) for key, shape in manifest("anima_3_8b_connector_manifest.json")["tensors"].items()}
    assert progressive_adapter_keys(qwen35, {}) is None
    assert progressive_adapter_keys(connector, {"architecture": "anima_3_8b_semantic_connector_v2_bundle"}) is None
    assert progressive_adapter_keys({**tensors, "other.weight": meta(4)}, {}) is None  # no metadata: the key set decides
    assert progressive_adapter_keys(tensors, {"architecture": "anima_qwen35_quality_anchored_semantic_connector_v2"}) is None

    for extra in ("timestep_gates.0", "anchor_deviation_scale", "dit_blocks.3.mlp.layer1.weight"):
        with pytest.raises(ValueError, match="training variant"):
            progressive_adapter_keys({**tensors, extra: meta(4)}, metadata)
    with pytest.raises(ValueError, match="layers"):
        progressive_adapter_keys(tensors, {**metadata, "layer_indices": "[3, 7, 11, 15]"})


def _dit_state_dict(blocks: int, v2: bool = False) -> dict[str, torch.Tensor]:
    sd = {f"net.blocks.{index}.mlp.layer1.weight": meta((8, 8)) for index in range(blocks)}
    if v2:
        sd["net.anima_v2_connector.semantic_resampler.query_tokens"] = meta((1, 64, 2048))
    return sd


def test_the_v1_adapter_module_joins_the_dit_and_is_ignored_beside_a_v2_bundle(monkeypatch):
    from backend import loader

    warnings: list[str] = []
    monkeypatch.setattr(loader.logger, "warning", lambda message, *a, **k: warnings.append(str(message)))
    tensors, metadata = v1_adapter()
    guess = SimpleNamespace(unet_key_prefix=["net."], vae_key_prefix=["vae."], text_encoder_key_prefix=["text_encoders."])
    name = "models/text_encoder/Anima-3.8B-expanded_adapter.safetensors"

    sd = loader.replace_state_dict(_dit_state_dict(52), dict(tensors), metadata, guess, name)
    assert {key for key in sd if "anima_v2_connector" in key} == {f"net.anima_v2_connector.quality_anchor.{key}" for key in tensors}
    assert not warnings

    bundle = loader.replace_state_dict(_dit_state_dict(52, v2=True), dict(tensors), metadata, guess, name)
    assert not any("quality_anchor" in key for key in bundle)
    assert len(warnings) == 1 and "bundles its own Semantic Connector v2" in warnings[0]

    shallow = loader.replace_state_dict(_dit_state_dict(28), dict(tensors), metadata, guess, name)
    assert any("quality_anchor" in key for key in shallow) and "52-block" in warnings[-1]


def _reference_progressive(adapter: LLMAdapter, anchor, source, ids, semantic_layers):
    """``ProgressiveQwen35CrossAdapter.forward`` of GumGum10/comfyui-anima-3-8B (MIT), on our modules."""

    x = adapter.in_proj(adapter.embed(ids))
    rope = lambda length: adapter.rotary_emb(x, torch.arange(length).unsqueeze(0))  # noqa: E731
    query_rope, native_rope, semantic_rope = rope(x.shape[1]), rope(source.shape[1]), rope(semantic_layers[0].shape[1])
    mix = anchor.layer_mix_logits.float().softmax(dim=-1).to(x.dtype)
    for index, block in enumerate(adapter.blocks):
        x = block(x, source, position_embeddings=query_rope, position_embeddings_context=native_rope)
        mixed = sum(state * mix[index, layer] for layer, state in enumerate(semantic_layers))
        x = x + anchor.semantic_attentions[index](anchor.query_norms[index](x), context=anchor.source_norms[index](mixed), position_embeddings=query_rope, position_embeddings_context=semantic_rope)
    return adapter.norm(adapter.out_proj(x))


@torch.inference_mode()
def test_the_v1_connector_is_the_reference_adapter_and_ignores_the_timestep():
    torch.manual_seed(0)
    adapter = LLMAdapter().eval()
    model = SemanticConnector(source_dim=96, version=1).eval()
    for module in (adapter, model):
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.05)
    generator = torch.Generator().manual_seed(1)
    source = torch.randn(1, 13, 1024, generator=generator)
    ids = torch.randint(0, 32128, (1, 9), generator=generator)
    semantic = torch.randn(1, 4, 11, 96, generator=generator)

    want = _reference_progressive(adapter, model.quality_anchor, source, ids, list(semantic.unbind(1)))
    with torch.enable_grad():  # no static cache
        uncached = model(adapter, source, ids, semantic, torch.tensor([0.9])).detach()
    early = model(adapter, source, ids, semantic, torch.tensor([0.9]))
    late = model(adapter, source, ids, semantic, torch.tensor([0.1]))
    native = model(adapter, source, ids, semantic, torch.tensor([0.5]), include_inserted_blocks=False)

    assert torch.allclose(uncached, want, atol=1e-5)
    assert torch.allclose(early, want, atol=1e-5) and torch.equal(early, late)
    assert len(model._static_cache) == 1
    assert torch.allclose(native, adapter(source, ids), atol=1e-6) and (early - native).abs().max() > 1e-3


# ------------------------------------------------------------------ the loader's front half on the real layouts


def _split(monkeypatch, files: dict[str, tuple[dict, dict]], main: str, extra: list[str] | None = None):
    from backend import loader

    monkeypatch.setattr(loader, "load_torch_file", lambda path, return_metadata=False, **kw: (dict(files[path][0]), dict(files[path][1])))
    return loader.split_state_dict(main, additional_state_dicts=extra)


def test_the_mxfp8_bundle_is_read_as_anima_3_8b_with_its_connector(monkeypatch):
    from backend.state_dict import detect_quantization

    release = manifest("anima_3_8b_mxfp8_manifest.json")
    state_dicts, guess = _split(monkeypatch, {"mxfp8.safetensors": (bundle_tensors(quantized=True), release["metadata"])}, "mxfp8.safetensors")

    assert "Anima" in guess.huggingface_repo and guess.unet_config["num_blocks"] == 52
    connector = guess.unet_config["semantic_connector"]
    assert connector["resampler_blocks"] == 6 and "version" not in connector
    dit = state_dicts["transformer"]
    assert connector_state_keys(connector) <= dit.keys()
    assert sum(key.endswith(".comfy_quant") for key in dit) == 520
    assert detect_quantization(dit, is_unet=True)["layout"] == "TensorCoreMXFP8Layout"
    assert dit["blocks.0.mlp.layer1.weight_scale"].shape == (8192, 2048 // 32)
    assert any(key.startswith("llm_adapter.") for key in state_dicts["text_encoder"])


@pytest.mark.parametrize("prefix", ["net.", ""])
def test_a_v1_dit_with_the_adapter_module_is_read_with_a_v1_connector(monkeypatch, prefix):
    """``net.`` as the release safetensors, none as a GGUF conversion (city96's tools)."""

    tensors, metadata = v1_adapter()
    dit = {f"{prefix}{key.removeprefix('net.')}": value for key, value in bundle_tensors(quantized=False).items() if ".anima_v2_connector." not in key}
    files = {"v1.dit": (dit, {}), "adapter.safetensors": (tensors, metadata)}

    _, alone = _split(monkeypatch, files, "v1.dit")
    assert "semantic_connector" not in alone.unet_config

    state_dicts, guess = _split(monkeypatch, files, "v1.dit", ["adapter.safetensors"])
    assert guess.unet_config["num_blocks"] == 52 and guess.unet_config["semantic_connector"] == V1_CONFIG
    assert connector_state_keys(V1_CONFIG) <= state_dicts["transformer"].keys()


# ------------------------------------------------------------------ the back half on tiny models

TINY = dict(in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1, model_channels=256, crossattn_emb_channels=1024, adaln_lora_dim=32, num_blocks=3, num_heads=2)
TINY_V2 = dict(adapter_blocks=6, model_dim=1024, adapter_heads=16, source_dim=96, layers=(7, 15, 23, 31), num_queries=8, resampler_blocks=2, resampler_dim=256, resampler_heads=16, mlp_hidden_dim=512)
TINY_V1 = dict(adapter_blocks=6, model_dim=1024, adapter_heads=16, source_dim=96, layers=(7, 15, 23, 31), version=1)
MXFP8_LINEAR = re.compile(r"blocks\.\d+\.(self_attn|cross_attn)\.(q|k|v|output)_proj\.weight$|blocks\.\d+\.mlp\.layer[12]\.weight$")


@pytest.fixture
def cpu_loader(monkeypatch):
    import backend.args
    from backend import memory_management

    cpu = torch.device("cpu")
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(memory_management, "unet_offload_device", lambda: cpu)
    monkeypatch.setattr(memory_management, "unet_initial_load_device", lambda parameters, dtype: cpu)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda *args, **kwargs: True)
    monkeypatch.setattr(backend.args.dynamic_args, "anima_quant", None)
    monkeypatch.setattr(backend.args.dynamic_args, "forge_unet_storage_dtype", None)
    monkeypatch.setattr(backend.args.dynamic_args, "ops", None)

    def load(state_dict: dict, connector: dict) -> torch.nn.Module:
        from backend import loader

        backend.args.dynamic_args.ops = None
        guess = SimpleNamespace(unet_config={**TINY, "semantic_connector": connector}, nunchaku=False, supported_inference_dtypes=[torch.bfloat16, torch.float32])
        return loader.load_huggingface_component(guess, "transformer", "diffusers", "CosmosTransformer3DModel", "/unused", state_dict)

    return load


def tiny_state_dict(connector: dict) -> dict[str, torch.Tensor]:
    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        shapes = {key: value.shape for key, value in Anima(**TINY, semantic_connector=connector).state_dict().items()}
    generator = torch.Generator().manual_seed(3)
    sd = {key: (torch.randn(shape, generator=generator) * 0.05).to(torch.bfloat16) for key, shape in shapes.items()}
    return {key: torch.ones_like(value) if key.endswith("norm.weight") or "norms." in key else value for key, value in sd.items()}


def denoise(model: torch.nn.Module, timestep: float = 0.6) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 16, 1, 16, 16, generator=generator).to(torch.bfloat16)
    kwargs = {
        "anima_source": torch.randn(1, 7, 1024, generator=generator).to(torch.bfloat16),
        "anima_ids": torch.randint(0, 32128, (1, 9), generator=generator),
        "anima_weights": torch.ones(1, 9, dtype=torch.bfloat16),
        "anima_semantic": torch.randn(1, 4, 11, 96, generator=generator).to(torch.bfloat16),
        "anima_semantic_mask": torch.ones(1, 11, dtype=torch.long),
    }
    with torch.inference_mode():
        return model(x, torch.tensor([timestep]), torch.zeros(1, 512, 1024, dtype=torch.bfloat16), **kwargs).float()


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().mean() / b.abs().mean()).item()


def test_a_tiny_v1_dit_loads_runs_and_refuses_a_missing_anchor_weight(cpu_loader):
    sd = tiny_state_dict(TINY_V1)
    model = cpu_loader(dict(sd), TINY_V1)
    assert model.anima_v2_connector.version == 1
    assert torch.equal(denoise(model, 0.9)[:, :, :1], denoise(model, 0.9)[:, :, :1])

    del sd["anima_v2_connector.quality_anchor.semantic_attentions.2.v_proj.weight"]
    with pytest.raises(ValueError, match="semantic connector weights"):
        cpu_loader(sd, TINY_V1)


def mxfp8_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """As kefallrain's bake: the blocks' attention and MLP projections in MXFP8, scales as uint8."""

    from backend.quant_ops import TensorCoreMXFP8Layout_

    out = dict(sd)
    for key in [key for key in sd if MXFP8_LINEAR.match(key)]:
        qdata, params = TensorCoreMXFP8Layout_.quantize(sd[key], scale="recalculate")
        stem = key.removesuffix("weight")
        out[key] = qdata
        out[f"{stem}weight_scale"] = params.scale.view(torch.uint8)
        out[f"{stem}comfy_quant"] = torch.tensor(list(b'{"format": "mxfp8"}'), dtype=torch.uint8)
    return out


def test_an_mxfp8_3_8b_loads_into_mixed_precision_ops_and_matches_bf16(cpu_loader, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from backend import operations, operations_mixed_precision
    from backend.utils import load_torch_file

    sd = tiny_state_dict(TINY_V2)
    reference = denoise(cpu_loader(dict(sd), TINY_V2))

    path = tmp_path / "tiny-mxfp8.safetensors"
    save_file({key: value.contiguous() for key, value in mxfp8_state_dict(sd).items()}, str(path))
    stored = load_torch_file(str(path))
    warnings: list[str] = []
    monkeypatch.setattr(operations_mixed_precision.logger, "warning", lambda message, *a, **k: warnings.append(str(message)))
    model = cpu_loader(dict(stored), TINY_V2)
    # the connector check no longer reads the state dict of ops that get their weights at load
    assert not [message for message in warnings if "uninitialized op" in message]

    layer = model.blocks[1].mlp.layer1.weight
    assert isinstance(layer, operations.QuantizedTensor) and layer._layout_cls == "TensorCoreMXFP8Layout"
    connector_weight = model.anima_v2_connector.v2_attentions[0].q_proj.weight
    assert not isinstance(connector_weight, operations.QuantizedTensor) and connector_weight.dtype == torch.bfloat16
    assert relative(denoise(model), reference) < 0.08

    del stored["anima_v2_connector.semantic_resampler.blocks.1.mlp_out.weight"]
    with pytest.raises(ValueError, match="semantic connector weights"):
        cpu_loader(stored, TINY_V2)


HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


@pytest.mark.skipif(not HAS_MPS, reason="needs an MPS device")
def test_an_mxfp8_3_8b_runs_on_mps(cpu_loader, tmp_path, monkeypatch):
    """No MXFP8 kernels on Apple silicon: the layers dequantize (through the CPU where MPS cannot
    cast the FP8 storage) and the model runs."""
    from safetensors.torch import save_file

    import backend.args
    from backend import memory_management, operations
    from backend.utils import load_torch_file

    sd = tiny_state_dict(TINY_V2)
    reference = denoise(cpu_loader(dict(sd), TINY_V2))
    path = tmp_path / "tiny-mxfp8.safetensors"
    save_file({key: value.contiguous() for key, value in mxfp8_state_dict(sd).items()}, str(path))

    mps = torch.device("mps")
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: mps)
    monkeypatch.setattr(memory_management, "unet_offload_device", lambda: mps)
    monkeypatch.setattr(memory_management, "unet_initial_load_device", lambda parameters, dtype: mps)
    from backend import loader

    backend.args.dynamic_args.ops = None
    guess = SimpleNamespace(unet_config={**TINY, "semantic_connector": TINY_V2}, nunchaku=False, supported_inference_dtypes=[torch.bfloat16, torch.float32])
    model = loader.load_huggingface_component(guess, "transformer", "diffusers", "CosmosTransformer3DModel", "/unused", load_torch_file(str(path)))
    model.to(mps)
    assert isinstance(model.blocks[1].mlp.layer1.weight, operations.QuantizedTensor)

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, 16, 1, 16, 16, generator=generator).to(torch.bfloat16)
    kwargs = {
        "anima_source": torch.randn(1, 7, 1024, generator=generator).to(torch.bfloat16),
        "anima_ids": torch.randint(0, 32128, (1, 9), generator=generator),
        "anima_weights": torch.ones(1, 9, dtype=torch.bfloat16),
        "anima_semantic": torch.randn(1, 4, 11, 96, generator=generator).to(torch.bfloat16),
        "anima_semantic_mask": torch.ones(1, 11, dtype=torch.long),
    }
    with torch.inference_mode():
        out = model(x.to(mps), torch.tensor([0.6], device=mps), torch.zeros(1, 512, 1024, dtype=torch.bfloat16, device=mps), **{k: v.to(mps) for k, v in kwargs.items()})
    assert relative(out.float().cpu(), reference) < 0.08


def write_gguf(path: Path, sd: dict[str, torch.Tensor], qtype) -> None:
    """As city96's converter and llama.cpp's quantize leave an Anima: no ``net.``, 2D ``.weight``
    tensors quantized, small and 1D ones F32, the rest (3D parameters) BF16."""

    import gguf

    writer = gguf.GGUFWriter(str(path), "cosmos")
    for key, value in sd.items():
        array = value.float().numpy()
        if value.ndim == 2 and key.endswith(".weight") and value.shape[-1] % 32 == 0 and value.numel() > 1024:
            data, kind = gguf.quants.quantize(array, qtype), qtype
        elif value.ndim <= 1 or value.numel() <= 1024:
            writer.add_tensor(key, array)
            continue
        else:
            data, kind = gguf.quants.quantize(array, gguf.GGMLQuantizationType.BF16), gguf.GGMLQuantizationType.BF16
        writer.add_tensor(key, data, raw_shape=data.shape, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize(("qtype", "per_weight", "output"), [("Q8_0", 0.01, 0.05), ("Q4_0", 0.12, 0.35)])
@pytest.mark.parametrize("connector", [TINY_V2, TINY_V1], ids=["v1.1", "v1+adapter"])
def test_a_gguf_3_8b_keeps_its_connector_and_its_copy_of_the_llm_adapter(cpu_loader, tmp_path, qtype, per_weight, output, connector):
    import gguf

    from backend import memory_management
    from backend.loader import process_anima
    from backend.operations_gguf import dequantize_tensor
    from backend.utils import load_torch_file

    sd = tiny_state_dict(connector)
    reference = denoise(cpu_loader(dict(sd), connector))
    path = tmp_path / f"tiny-{qtype}.gguf"
    write_gguf(path, sd, getattr(gguf.GGMLQuantizationType, qtype))

    stored = load_torch_file(str(path))
    assert connector_config(stored) == connector
    text_encoder: dict[str, torch.Tensor] = {}
    process_anima(stored, text_encoder, keep_in_dit=True)
    assert all(not hasattr(value, "gguf_cls") and value.shape == sd[key].shape for key, value in text_encoder.items())
    model = cpu_loader(stored, connector)
    memory_management.bake_gguf_model(model)

    for name, parameter in model.named_parameters():
        if name in sd and name.startswith(("llm_adapter.", "anima_v2_connector.")):
            weight = (dequantize_tensor(parameter) if hasattr(parameter, "gguf_cls") else parameter).as_subclass(torch.Tensor).float()
            assert relative(weight.reshape(sd[name].shape), sd[name].float()) < per_weight, name
    for name in ("llm_adapter.blocks.0.self_attn.q_proj.weight", "llm_adapter.embed.weight"):
        assert relative(text_encoder[name].float(), sd[name].float()) < per_weight
    assert relative(denoise(model), reference) < output
