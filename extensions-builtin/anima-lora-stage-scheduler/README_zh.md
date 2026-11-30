# Anima LoRA 阶段介入

[English](README.md) | 中文

内置于 Forge Neo Remi 的扩展（在 txt2img 或 img2img 展开 **Anima LoRA 阶段介入**），用于控制 Anima LoRA 在采样过程中的介入阶段（构图、人物特征或画风），支持底图与高分辨率修复独立调度。

## 功能

- **阶段调度**：支持仅阶段内介入或阶段内禁止，内置构图、人物特征、画风模板，并支持自定义模板的保存、重命名、删除与组合（内置模板不可修改或删除）。
- **目标范围**：自动识别 Anima LoRA、提示词中的全部 LoRA，或仅目标列表。
- **Shift 自适应**：读取 Forge 的 Shift / Distilled CFG，Shift 越高自动窗口越偏后。
- **Shift 3 时的阶段窗口**：构图 `0`–`0.32`（前强后弱）、人物特征 `0.20`–`0.74`（平滑）、画风 `0.05`–`1` 全程保持满强度。Anima 上 LoRA 的画面观感（线条、上色、配色）在调度的前十分之一就已定型，所以画风阶段从这里开始。上游的 `0.62`–`1` 窗口两端平滑归零，画风 LoRA 的观感完全没有保留；从 `0.30` 开始保持的窗口也只保留了很少一部分。禁止画风的模板（**仅禁止画风阶段介入**、**防画风过拟合**）改为从第一步禁止到 `0.40`（随 Shift 后移，最多到 `0.55`），也就是决定 LoRA 观感的那几步：用画风 LoRA 实测（2B、3.8B，真实权重），只剩 `0.00`–`0.10` 的观感，画面接近不加该 LoRA 的结果；只禁止画风窗口本身时还剩约一半。这一段覆盖了整个构图窗口和人物特征窗口的开头，所以 **防画风过拟合** 只保留人物特征窗口 `0.40` 之后的部分（`0.40`–`0.74`）：在 Anima 上无法靠时间窗口保留 LoRA 的内容而去掉它的画风。
- **高分辨率修复控制**：继承底图调度、使用独立面板，或在 Hires. fix 阶段禁用全部/指定完整 LoRA 标签。
- **单 LoRA 模板覆盖**：每行一条规则（`lora_name=模板名` 或 `<lora:name:0.8>=模板名`），未列出的 LoRA 使用面板模板。
- **界面语言**：跟随 WebUI 当前语言（`localizations/zh_CN.json`）。

## 时间参数

- **开始 / 结束比例（`0`–`1`）**：完整噪声调度中的进度位置（高分修复与图生图约从 `1 - 重绘幅度` 起步）。关闭 **根据 Shift 自动设置介入时间** 时，由该单一窗口取代模板各阶段。
- **峰值比例与强度曲线**：支持平滑、保持、线性三角、前强后弱、后强前弱（用于手动窗口或无阶段自定义模板；自动模板使用各阶段自带曲线）。
- **阶段强度倍率**：在激活窗口内乘以最终 LoRA 强度（自动时间下同样生效）。

## Infotext 与 API

- **Infotext**：以固定内部代码（`auto`/`all`/`targets`、曲线名、`none`/`all`/`selected`）写入 `Anima LoRA stage ...` 键，中英文界面可互相粘贴恢复。非 0 面板权重单独记录且保留原提示词 `<lora:...>` 标签；缺失的自定义模板仅在控制台警告，不改动下拉框。
- **API（`alwayson_scripts`）**：按面板顺序传入 16 个参数 — `enabled`、底图 6 项（`base_target_mode`、`base_target_loras`、`base_panel_weight`、`base_template`、`base_lora_templates`、`base_timing`）、`hr_independent`、对应 6 个 `hr_*` 参数、`hr_disable_mode`、`hr_disable_tags`。`*_timing` 为 `{"auto", "start", "end", "peak", "strength", "curve"}` 对象。不再接受旧版 Gradio 的 26 位参数布局。

## 旧版设置

### 未保留

由 `tests/test_remi_extension_settings.py` 检查：

| 设置 | 原因 |
|---|---|
| `anima_lora_stage_scheduler_language` | 面板自己的语言选项（`zh` / `en`，默认 `zh`，Reload UI 后生效）。面板现在和其他面板一样跟随 WebUI 的界面语言：在页面顶部（外观 → 语言）选择 English 或 简体中文，无需重新加载即可切换；设置 *Language*（`localization`）是尚未选择语言的浏览器的默认值。中文文本在 `localizations/zh_CN.json` 中，infotext 可在两种语言之间互相粘贴。 |

## 注意

- 为兼容已有模板，内置模板 key 保持稳定，英文界面下部分内部名仍为中文。
- 启用时本次生成会临时切换为在线（on-the-fly）LoRA（采样速度较合并 LoRA 慢），结束后自动恢复原设置；不会修改模型文件。
- 许可：见 [LICENSE](LICENSE) 与 [LICENSE_zh.md](LICENSE_zh.md)。
