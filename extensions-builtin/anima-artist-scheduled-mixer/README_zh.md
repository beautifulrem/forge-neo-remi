# Anima 画师串调度混合

[English](README.md) | 中文

内置于 Forge Neo Remi 的扩展（位于 txt2img 与 img2img），用于实现接近 SDXL 风格的 Anima 画师标签混合。每个画师行独立编码并在采样时的 Anima cross-attention 中混合，核心思路参考 [An1X3R/Anima-Artist-Mixer](https://github.com/An1X3R/Anima-Artist-Mixer) 与 **汐浮尘/utowo**，避免将多个画师混在同一条 LLM 提示词中相互干扰。

## 功能

- **按行控制画师**：每行独立设置画师提示词、权重（与 `(wlop:1.2)`、`[wlop:0.8]`、`wlop:1.2` 等行内倍率相乘）、层数范围、开始/结束步数比例、峰值、曲线与阶段预设。
- **提示词编辑与高分修复**：每个画师分支均逐步解析 `[a:b:N]` 与 `[a|b]`；支持高分辨率修复独立画师串，或在 Hires. fix 阶段关闭混合。
- **混合模式与预设**：默认 `输出平均 + 插值融合`（需要更保守效果时可切 `保真增量`），内置 `性能` / `平衡`（默认）/ `质量` 优化预设及文本编码缓存。
- **状态与模板**：自动将标签页状态保存在浏览器的页面草稿中（不写入设置文件），模板保存至 `<数据目录>/extension-data/anima-artist-scheduled-mixer/artist_mixer_templates.json`（使用与语言无关的内部值）。点击 `全部恢复默认` 只重置当前状态，不删除模板。
- **界面语言**：跟随 WebUI 当前语言（`localizations/zh_CN.json`）。

## 行控制与推荐默认

- 建议每行填写一个画师以获得可预测的调度效果（逗号分隔的旧画师串仍兼容）。
- **层数**：统一按 28 层（2B）布局填写。在 2.9B（40 层）与 3.8B（52 层）加深模型上，每个 2B 层会自动包含其复制插入层（`10-18` 对应 2.9B 的 `15-27`、3.8B 的 `20-36`）。大于 27 的序号会被忽略（`0-51` 选中全部层）；留空取预设默认值（平衡/质量为 `0-51`，性能为 `10-18`）；无有效层时跳过该行并在控制台警告。
- **阶段 + Shift + 自动Shift**：构图偏早、人物居中、画风从最初几步到结束（与 LoRA 阶段调度器的画风窗口相同，见其说明）。选择非自定义阶段会立即刷新开始/结束/峰值；手动微调前请关闭自动Shift。
- **推荐默认值**：`平衡`、`输出平均`、`插值融合`、全局画师强度 `0.70`、默认层数 `0-51`（性能预设为 `10-18`）。

## Infotext 与 API

- **Infotext**：在 `Anima Artist Mixer` 摘要旁以 JSON 内部值记录 `Anima Artist Mixer options`、`Anima Artist Mixer base`（每行 `[artist, weight, blocks, start, end, peak, curve, stage, auto_shift]`）与 `Anima Artist Mixer hires`（独立高分修复时）。中英文界面可互相粘贴恢复面板，且不改动模板或缓存开关。
- **API（`alwayson_scripts`）**：按面板顺序传入 15 个参数 — `enable`、`hires_independent`、`disable_hires_mixing`、`global_strength`、`optimization`、`combine_mode`、`fusion_mode`、`apply_uncond`、`enable_cache`、`base_rows`、`hires_rows`，及可省略的模板参数（`template`、`template_target`、`template_name`、`rename_to`，运行时忽略）。行元素支持字典或同序列表；未给曲线的行按“保持”处理，与面板新增的行相同（平滑曲线从零开始：Anima 2B 上画风阶段的行用平滑只留下 wlop 画风的 0.09，用保持则完整保留）；Shift 读取请求的 `distilled_cfg_scale` / `hr_distilled_cfg`。不再接受旧版 Gradio 的 653 位参数布局。

## 旧版设置

### 未保留

由 `tests/test_remi_extension_settings.py` 检查：

| 设置 | 原因 |
|---|---|
| `anima_artist_scheduled_mixer_language` | 面板自己的语言选项（`zh` / `en`，默认 `zh`，Reload UI 后生效），它也决定面板说明上方 English / 中文 切换的初始语言。面板现在和其他面板一样跟随 WebUI 的界面语言：在页面顶部（外观 → 语言）选择 English 或 简体中文，无需重新加载即可切换；设置 *Language*（`localization`）是尚未选择语言的浏览器的默认值。说明和所有选项标签随之翻译（`localizations/zh_CN.json`），因此单独的说明语言切换也已移除。模板和 infotext 保存内部值，可在两种语言之间互相应用和粘贴。 |

## 注意与许可

- 不支持含 `AND` 的多子提示词：该遍会跳过混合并正常出图，infotext 记录 `Anima Artist Mixer: disabled: AND prompts are not supported`。
- 仅在每次模型调用期间临时覆盖 cross-attention forward，调用结束（含异常）立即还原，不修改文本编码器层或模型文件。
- Anima 使用非线性的 LLM 文本编码器，因此无法做到 SDXL 画师混合那种近似无损；目标是降低画师标签之间的干扰，让风格混合更可控。
- 许可：见 [LICENSE](LICENSE) 与 [LICENSE_zh.md](LICENSE_zh.md)。
