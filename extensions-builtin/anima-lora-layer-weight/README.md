# Anima LoRA/LoKR Layer Weight

English | [中文](README_zh.md)

Built-in Forge Neo Remi extension (expand **Anima LoRA/LoKR Layer Weight** in txt2img or img2img) for weighting Anima LoRA and LoKR patches by DiT block, module type, and Qwen text-encoder layer.

## Features

- Separate tabs for regular LoRA and LoKR, targeting all detected Anima adapters or specific filenames/aliases.
- Block weights across 2B (28), 2.9B (40), and 3.8B (52) models (2B LoRAs keep their own block indices on deeper models).
- Module weights for `self_attn`, `cross_attn`, `mlp`, and `adaln` (Anima LayerNorms have no weights, so there is no `norm` module).
- Optional Qwen text-encoder layer weights, named presets with **Apply preset to prompt**, inline prompt syntax, and automatic LoRA cache invalidation.
- Panel text follows the WebUI's active language (`localizations/zh_CN.json`).

## Weight Syntax

| Kind | Example |
|---|---|
| Block ranges | `0-9=0.6,10-18=1.0,19-27=0.75` |
| Modules | `self_attn=1.0,cross_attn=1.0,mlp=0.8,adaln=1.0` |
| Preset line | `Balanced=blocks=0-9=0.6,10-18=1.0,19-27=0.75;modules=self_attn=1.0,mlp=0.8` |
| Inline prompt | `<lora:name:blocks=0-9=0.8,10-18=1.0,19-27=0.7;modules=self_attn=1.0,mlp=0.8>` |

Presets store blocks and modules only; Qwen layer weights always come from the panel. Typical Anima 2B bands: `0-9` (composition/pose), `10-18` (character identity/outfit), `19-27` (style/lighting/detail).

## Infotext & Pasting

When either tab is enabled, PNG infotext records `Anima LoRA layer lora ...` and `Anima LoRA layer lokr ...` keys (`enabled`, `targets`, `blocks enabled`, `blocks`, `modules enabled`, `modules`, `qwen enabled`, `qwen`; disabled tabs write only `enabled: False`, and empty or disabled text fields are omitted). Pasting or API infotext restores both tabs across EN/ZH UIs without touching preset controls; legacy summary-only infotext leaves the panel unchanged.

## Settings of the old extension

### Not carried over

Checked by `tests/test_remi_extension_settings.py`:

| Setting | Why |
|---|---|
| `anima_lora_layer_weight_language` | The panel's own language radio (`zh` / `en`, default `zh`, applied on Reload UI). The panel now follows the WebUI's language like every other panel: pick English or 简体中文 in the header (Appearance → Language), which switches without a reload; the setting *Language* (`localization`) is the default for browsers that have not picked one. Its Chinese texts are in `localizations/zh_CN.json`, and infotext pastes between the two languages. |

## Notes

- Missing blocks, modules, or Qwen layers (including adapters without text-encoder weights) are skipped safely.
- Inline prompt block/module syntax overrides the panel's block/module settings for that adapter.
- While a tab is enabled, prompt weights of adapters it controls are normalized to `1.0` (`<lora:name:0.6:0.3>` runs as `1.0`). Control overall strength in the panel instead (e.g. `all=0.6` for DiT blocks plus non-block modules like `final_layer`/`x_embedder`/`t_embedder`, and Qwen layer weights for the text encoder). Uncontrolled adapters keep their prompt weights.
- License: see [LICENSE](LICENSE) and [LICENSE_zh.md](LICENSE_zh.md).
