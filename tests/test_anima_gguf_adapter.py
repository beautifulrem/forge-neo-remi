import numpy as np
import torch
from gguf import GGMLQuantizationType, quants

from backend.loader import process_anima
from backend.operations_gguf import ParameterGGUF
from backend.utils import weight_dtype


def test_gguf_adapter_is_dequantized_when_moved_to_the_text_encoder():
    weight = np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32)
    raw = torch.from_numpy(quants.quantize(weight, GGMLQuantizationType.Q8_0))
    dit = {
        "llm_adapter.proj.weight": ParameterGGUF(raw, tensor_type=GGMLQuantizationType.Q8_0, tensor_shape=torch.Size((64, 64))),
        "blocks.0.mlp.weight": ParameterGGUF(raw, tensor_type=GGMLQuantizationType.Q8_0, tensor_shape=torch.Size((64, 64))),
    }
    enc = {"model.embed_tokens.weight": torch.zeros(8, 4, dtype=torch.bfloat16)}

    process_anima(dit, enc)

    adapter = enc["llm_adapter.proj.weight"]
    assert not hasattr(adapter, "gguf_cls") and adapter.shape == (64, 64)
    assert torch.allclose(adapter.float(), torch.from_numpy(weight), atol=0.05)
    assert weight_dtype(enc) != "gguf" and list(dit) == ["blocks.0.mlp.weight"]


def test_unquantized_gguf_adapter_tensors_and_the_dit_copy_of_a_3_8b():
    """An F32 GGUF tensor (the adapter's norms, as city96's converter stores them) dequantizes to a
    plain Parameter (upstream ``dequantize_as_pytorch_parameter`` handed a ParameterGGUF to
    ``torch.nn.Parameter``, which refuses it); with ``keep_in_dit`` (Anima-3.8B) the DiT keeps its
    quantized tensor unbaked (baking it for the text encoder's copy corrupted the DiT's)."""
    norm = torch.linspace(0.5, 1.5, 64)
    weight = np.random.default_rng(1).standard_normal((64, 64)).astype(np.float32)
    raw = torch.from_numpy(quants.quantize(weight, GGMLQuantizationType.Q8_0))
    quantized = ParameterGGUF(raw.clone(), tensor_type=GGMLQuantizationType.Q8_0, tensor_shape=torch.Size((64, 64)))
    dit = {
        "llm_adapter.norm.weight": ParameterGGUF(norm.clone(), tensor_type=GGMLQuantizationType.F32, tensor_shape=torch.Size((64,))),
        "llm_adapter.proj.weight": quantized,
    }
    enc = {}

    process_anima(dit, enc, keep_in_dit=True)

    assert type(enc["llm_adapter.norm.weight"]) is torch.nn.Parameter and torch.equal(enc["llm_adapter.norm.weight"].data, norm)
    assert torch.allclose(enc["llm_adapter.proj.weight"].float(), torch.from_numpy(weight), atol=0.05)
    assert dit["llm_adapter.proj.weight"] is quantized and not quantized.baked and torch.equal(quantized.data, raw)


def test_a_gguf_that_repeats_the_header_fields_as_keys_loads(tmp_path):
    """vanes430's Anima-2.9B GGUFs carry ``GGUF.version`` / ``GGUF.tensor_count`` /
    ``GGUF.kv_count`` as key-value entries too; gguf's own reader refuses them as duplicates."""
    import gguf
    import pytest

    from backend.utils import load_torch_file

    path = tmp_path / "dup.gguf"
    writer = gguf.GGUFWriter(str(path), "cosmos")
    writer.add_uint32("GGUF.version", 3)
    writer.add_uint64("GGUF.tensor_count", 2)
    writer.add_uint64("GGUF.kv_count", 3)
    weight = np.random.default_rng(2).standard_normal((64, 64)).astype(np.float32)
    writer.add_tensor("blocks.0.mlp.weight", quants.quantize(weight, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
    writer.add_tensor("blocks.0.norm.weight", np.linspace(0.5, 1.5, 64, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with pytest.raises(KeyError, match="Duplicate GGUF.version"):
        gguf.GGUFReader(str(path))
    sd, metadata = load_torch_file(str(path), return_metadata=True)

    assert sd["blocks.0.mlp.weight"].shape == (64, 64) and torch.allclose(sd["blocks.0.norm.weight"].as_subclass(torch.Tensor), torch.linspace(0.5, 1.5, 64))
    assert metadata["GGUF.tensor_count"] == 2 and metadata["GGUF.kv_count"] == 4 and metadata["general.architecture"] == "cosmos"


def test_an_anima_gguf_quantized_from_bf16_bytes_is_refused_by_name():
    """vanes430's Anima-2.9B GGUFs: each quantized tensor twice as wide as the model (the LLM
    adapter's embedding 2048 wide beside its 1024-wide norms)."""
    import pytest

    from backend.loader import UnsupportedModelError, refuse_unsupported_layouts

    def gguf(rows, cols, kind=GGMLQuantizationType.Q4_0):
        raw = torch.from_numpy(quants.quantize(np.zeros((rows, cols), dtype=np.float32), kind))
        return ParameterGGUF(raw, tensor_type=kind, tensor_shape=torch.Size((rows, cols)))

    norm = ParameterGGUF(torch.ones(64), tensor_type=GGMLQuantizationType.F32, tensor_shape=torch.Size((64,)))
    with pytest.raises(UnsupportedModelError, match="Anima-2.9B-preview-v1-Q4_0.gguf: a broken GGUF conversion"):
        refuse_unsupported_layouts({"llm_adapter.embed.weight": gguf(32, 128), "llm_adapter.norm.weight": norm}, "/m/Anima-2.9B-preview-v1-Q4_0.gguf")
    refuse_unsupported_layouts({"llm_adapter.embed.weight": gguf(32, 64), "llm_adapter.norm.weight": norm}, "/m/ok.gguf")
    refuse_unsupported_layouts({"net.llm_adapter.embed.weight": torch.zeros(32, 128), "net.llm_adapter.norm.weight": torch.ones(64)}, "/m/ok.safetensors")
