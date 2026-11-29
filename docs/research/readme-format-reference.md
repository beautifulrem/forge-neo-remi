# Forge Neo Remi README 格式参考

> 调研日期：2026-08-17 · 对照样本：Forge Neo 上游、ComfyUI（含双语文档仓）、AUTOMATIC1111 WebUI、Diffusers、Fooocus 官方 README。

## 1. 核心规范

- **双语对等**：`README.md`（英文主源）与 `README.zh-CN.md`（完整简体中文镜像，不混排），顶部互链 `[English](README.md) | [简体中文](README.zh-CN.md)`，章节层级、表格列与链接目标一一对应，每次面向用户的变更同提交同步。
- **职责边界**：README 只承担**定位、核心差异、安装与文档入口**；Anima 完整参数、互斥规则与调优细节留在 `docs/`。

## 2. 标杆项目观察

| 项目 | 可借鉴设计 | 规避点 |
| --- | --- | --- |
| [Forge Neo 上游](https://github.com/Haoming02/sd-webui-forge-classic/blob/neo/README.md) | 居中标题、分支说明、截图与清晰的模型/命令行信息 | 功能清单过长，缺双语切换与明确治理入口 |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/master/README.md) / [docs](https://github.com/Comfy-Org/docs/blob/main/README.md) | 短标语、少量真实徽章、靠前的 Get Started、英文主源 + 独立 `zh-CN` 文件镜像 | 首页安装与平台说明过长 |
| [A1111 WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui/blob/master/README.md) | 朴素结构，详细说明下沉至独立文档 | 超长扁平特性列表（应按用途分组） |
| [Diffusers](https://github.com/huggingface/diffusers/blob/main/README.md) | 紧邻安装的最小可运行路径；徽章直接链接真实治理文件 | 库级 Quickstart 代码不适合 GUI 产品 |
| [Fooocus](https://github.com/lllyasviel/Fooocus/blob/main/readme.md) | 用户导向，用表格对比能力与硬件，`<details>` 折叠高阶内容 | 技术参数全文偏长 |

## 3. 推荐章节顺序（12 节）

1. **Hero**：居中标题、一句话定位、语言导航、当前 WebUI 截图、3–5 个可验证徽章。
2. **Overview**：说明基于 Forge Neo、受众与边界（非新底模、非节点运行器）。
3. **Highlights**：5–7 条面向用户结果的核心差异（用动词描述，不罗列内部模块名）。
4. **Quick Start**：最短可运行路径、模型放置位置与首次启动预期。
5. **Installation**：按 Windows / Linux / macOS 分列，简表说明 GPU/后端要求，平台细节外链。
6. **Anima Support**：简表列 Base / Aesthetic / Turbo / 2.9B+ 预设入口，详情外链生成指南。
7. **Built-in Features & Extensions**：按用途分组（采样/引导/LoRA/区域/高分/加速/工作流），仅列「名称、用途、默认状态、限制」。
8. **Compatibility**：模型家族、平台、实验开关默认关闭与互斥简表。
9. **Documentation**：指南、启动参数、模型目录、Troubleshooting 与 API 文档入口。
10. **Contributing**：最小 Issue/PR 复现信息要求（不链接不存在的文件）。
11. **Credits**：致谢 A1111 / Forge / Forge Neo / ComfyUI 与移植作者，完整许可清单外链。
12. **License**：主协议 AGPL-3.0 链接根目录 `LICENSE`，提示内置扩展各自许可。

## 4. 徽章与写作纪律

- **仅放可核验徽章**：`License: AGPL-3.0`、`Branch: remi`、`Upstream: Forge Neo`、`Python`（有稳定 CI/Release 后再加对应徽章）；拒绝虚构 `build passing` 或主观标签。
- **事实克制**：第一屏回答「是什么、为何用、怎么跑」；不在 README 宣称未经目标 GPU 固定 seed 验证的画质或速度提升；版本敏感清单附日期或指向持续维护文档；表格做并列对比，`<details>` 仅折叠可选高阶参数。
