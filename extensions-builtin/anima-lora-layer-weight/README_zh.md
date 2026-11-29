# Anima LoRA/LoKR 分层权重

[English](README.md) | 中文

内置于 Forge Neo Remi 的扩展（在 txt2img 或 img2img 展开 **Anima LoRA/LoKR 分层权重**），用于按 DiT block、模块类型与 Qwen 文本编码器层分别控制 Anima LoRA / LoKR 的 patch 权重。

## 功能

- 普通 LoRA 与 LoKR 独立分标签控制，可作用于全部已检测 Anima 适配器或指定文件名/别名。
- 支持 2B（28 层）、2.9B（40 层）与 3.8B（52 层）模型的 block 权重（2B LoRA 在更深模型上保持自身层编号）。
- 支持 `self_attn`、`cross_attn`、`mlp`、`adaln` 模块权重（Anima 的 LayerNorm 无权重，故无 `norm` 模块）。
- 支持可选 Qwen 文本编码器层权重、命名预设与 **应用预设到提示词**、提示词内联语法，以及权重签名变化时自动刷新 LoRA 缓存。
- 面板文本跟随 WebUI 当前界面语言（`localizations/zh_CN.json`）。

## 权重语法

| 类型 | 示例 |
|---|---|
| Block 范围 | `0-9=0.6,10-18=1.0,19-27=0.75` |
| 模块权重 | `self_attn=1.0,cross_attn=1.0,mlp=0.8,adaln=1.0` |
| 预设行 | `平衡=blocks=0-9=0.6,10-18=1.0,19-27=0.75;modules=self_attn=1.0,mlp=0.8` |
| 提示词内联 | `<lora:name:blocks=0-9=0.8,10-18=1.0,19-27=0.7;modules=self_attn=1.0,mlp=0.8>` |

预设仅包含 blocks 与 modules，Qwen 层权重始终来自面板。常用 2B 分段经验：`0-9`（构图/姿态）、`10-18`（人物身份/服装）、`19-27`（画风/光影/细节）。

## Infotext 与粘贴

任一标签页启用时，PNG infotext 会以 `Anima LoRA layer lora ...` 与 `Anima LoRA layer lokr ...` 键记录控件（`enabled`、`targets`、`blocks enabled`、`blocks`、`modules enabled`、`modules`、`qwen enabled`、`qwen`；未启用标签页仅记录 `enabled: False`，空或关闭的文本框不写入）。粘贴参数或 API 传入 infotext 可在中英文界面间互相恢复面板，不改动预设控件；仅含摘要行的旧版图片不会改动面板。

## 旧版设置

### 未保留

由 `tests/test_remi_extension_settings.py` 检查：

| 设置 | 原因 |
|---|---|
| `anima_lora_layer_weight_language` | 面板自己的语言选项（`zh` / `en`，默认 `zh`，Reload UI 后生效）。面板现在和其他面板一样跟随 WebUI 的界面语言：在页面顶部（外观 → 语言）选择 English 或 简体中文，无需重新加载即可切换；设置 *Language*（`localization`）是尚未选择语言的浏览器的默认值。中文文本在 `localizations/zh_CN.json` 中，infotext 可在两种语言之间互相粘贴。 |

## 注意

- 适配器中不存在的 block、模块或 Qwen 层（含未训练文本编码器的文件）会安全跳过。
- 提示词内联 block/module 语法会覆盖该适配器对应的面板设置。
- 标签页启用时，受其控制的适配器在提示词中的权重会被归一化为 `1.0`（`<lora:name:0.6:0.3>` 均按 `1.0` 运行）。请在面板中设置强度（如 DiT 用 `all=0.6`，同时作用于 `final_layer`/`x_embedder`/`t_embedder` 等非 block 模块；文本编码器用 Qwen 层权重）。不受控制的适配器保留原提示词权重。
- 许可：见 [LICENSE](LICENSE) 与 [LICENSE_zh.md](LICENSE_zh.md)。
