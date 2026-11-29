# Forge Neo Remi Backend (`backend/`)

Core diffusion inference engine, model loaders, quantization ops, memory management, and samplers shared across all supported model families.

## Layout

| Path | Responsibility |
| --- | --- |
| `loader.py`, `loader_gguf.py`, `state_dict.py` | Checkpoint, Diffusers/sharded, and GGUF weight loading & key detection |
| `diffusion_engine/`, `nn/` | Per-family diffusion engines and DiT/UNet/VAE neural network modules |
| `operations.py`, `operations_gguf.py`, `operations_mixed_precision.py`, `quant_ops.py` | Quantized linear/conv layers (FP8, INT8-ConvRot, NVFP4, GGUF) and Apple Silicon MPS dequantized-weight caching; SVDQuant (Nunchaku) models live in `nn/svdq.py` |
| `attention.py`, `memory_management.py`, `stream.py` | Attention dispatch (SDPA, Sage, Flash, Comfy-Kitchen), VRAM / unified-memory offload budgets, CUDA/MPS stream management |
| `patcher/`, `sampling/` | Model/LoRA/ControlNet patchers, K-diffusion & flow-matching samplers (DiT control patches: `nn/dit_control_patch.py`, `DiTControlPatch`) |
| `text_processing/`, `huggingface/` | Tokenizers, prompt encoding, and bundled Hugging Face configs/tokenizer archives |
| `args.py`, `shared.py`, `float.py`, `utils.py`, `misc/`, `modules/` | Backend CLI flags, numeric utilities, and shared helpers |

See [WebUI architecture](../docs/remi-webui/architecture.md) and [Anima feature seams](../docs/remi-architecture-notes.md) for how `remi/` integrates with `backend/`.
