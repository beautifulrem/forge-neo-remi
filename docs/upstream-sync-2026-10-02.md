# Upstream Sync — 2026-10-02

Selective port from Forge Neo baseline `710f1e25fcac84d880cbccf27d11b2e3276e589e`, preserving Remi's Anima attention hooks, script cleanup, FP8 fast path, and offload stream handling.

## Ported Commits

| Upstream commit | Integration |
| --- | --- |
| [3a3dea7 — param](https://github.com/Haoming02/sd-webui-forge-classic/commit/3a3dea7ff781f525dd227c0f6f9ed2790ad00a35) | Ignore non-tensor checkpoint metadata when detecting weight dtype. |
| [ad88b6b — draw](https://github.com/Haoming02/sd-webui-forge-classic/commit/ad88b6b484bc28a3c8c993d7d1e97d7fa0bcf506) | Canvas single-click drawing and frequent-read context hint. |
| [21886f4 — Rewrite TextProcessingEngine](https://github.com/Haoming02/sd-webui-forge-classic/commit/21886f41e0515453e3d29a5f77621b0c58291a61) | Adopted shared `SDClipModel` encoder core for Anima via `Qwen06Engine`; non-Anima engines deferred. |
| [ceff516 — ck](https://github.com/Haoming02/sd-webui-forge-classic/commit/ceff5168f77b88a575b8bdcc58038b606a7c0795) | W6A8 INT8 registry/loader, packed-width validation, unsupported INT8 backend fallback, `comfy-kitchen` 0.2.36. |

## Key Changes

- **Launcher**: Prefers Python 3.13 for new Unix installs, preserves existing venvs and explicit `PYTHON` / `TORCH_COMMAND`, resolves config relative to repo root, and selects native PyTorch wheels on macOS without CUDA fallback.
- **Adapted Anima text engine**: Uses upstream `SDClipModel` via `Qwen06Engine` (`AnimaTextProcessingEngine` kept as alias) while retaining Remi's prompt parser, raw Qwen/T5 tokenizers, `tokenize_line()`, and `PromptChunk` alignment for NegPiP and FreeFuse.
- **Conditioning & device policy**: `Ignore` emphasis neutralizes all weights (including negatives); per-call T5 caching avoids re-encoding repeated prompts; Qwen outputs stay on-device; execution uses `memory_management.text_encoder_device()` to support offloaded weights.
- **Deferred**: Follow-up `46365871` ([issue #1506](https://github.com/Haoming02/sd-webui-forge-classic/issues/1506)) and non-Anima text-engine migration (resolved in the [2026-10-14 sync](upstream-sync-2026-10-14.md)).

## Validation

- **Passed**: 53 dependency-free unit tests (launcher stubs, MPS/XPU/DirectML fallback policy, Anima tokenizer/emphasis/cache/device behavior), plus shell/JS syntax and CRLF checks.
- **Pending GPU/PyTorch**: PyTorch-dependent tests and end-to-end checkpoint checks (NegPiP, FreeFuse, Regional, Artist Mixer, Hires, NeverOOM) were deferred in this offline checkout.
