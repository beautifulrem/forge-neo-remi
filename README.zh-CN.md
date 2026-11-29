<div align="center">

# Forge Neo Remi

**基于 Forge Neo 的零节点、冲突安全 AI 图像创作工作台 —— 以 Anima 为先、覆盖多族 DiT、彻底移除 Gradio（FastAPI + React 19 单页应用）。**

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Branch: remi](https://img.shields.io/badge/branch-remi-8A2BE2)](https://github.com/beautifulrem/forge-neo-remi/tree/remi)
[![Upstream: Forge Neo](https://img.shields.io/badge/upstream-Forge%20Neo-2ea44f)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)

<img src="docs/images/readme/hero-zh.webp" alt="Forge Neo Remi 的生成页，结果区是生成的 Forge Remi 标志" width="100%">

</div>

Forge Neo Remi 是 [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)（源自 [Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) 与 [AUTOMATIC1111 WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui)）的独立下游发行分支。它以 FastAPI + SQLite 持久队列 + React 19 SPA 替代 Gradio，将能力驱动的声明式控件（`remi.ui` v1）、非节点可组合工作流与深度 Anima / 多族 DiT 支持融合一体，面向 8–24 GB 消费级 GPU 与 Apple Silicon 统一内存。

> [!IMPORTANT]
> 这是独立的下游分支，并非 Forge Neo 官方发行版。旧版第三方 Gradio 扩展需移植至 `remi.ui`（见[从 Gradio 界面迁移](docs/remi-webui/usage.zh-CN.md#从-gradio-界面迁移)）。

## 核心特性

- **无 Gradio 的 React 19 工作台**：浅色/深色主题、手机布局、完整键盘操控、无刷新 EN / 简体中文切换、`ModelCapability` 自动收纳面板、量化徽章与一键**工作流建议**修正。
- **非节点可组合工作流**：跨模型 **Recipes（配方）**（冲突校验参数子集）与**线性多阶段管线**（`提示词扩写 → 生成 → 精修 → 后处理`），自动命中上游内容哈希缓存。
- **端到端创作闭环**：**图库看板（Boards）**、**资产血缘（Lineage）**、像素滑块 + 结构化**参数 Diff**、RGBA 四色底板（`B`）、模型感知**参考图槽位**、**画布原地 Staging**、**提示词扩写（PUP）** 与 **JSON Builder**（MOSS-Image、FLUX.3、Fibo 2.0 VGL）。
- **Anima 深度集成与冲突安全**：完整支持 2B / 2.9B / 3.8B（28/40/52 层 + 原生 `qwen35_4b` 连接器）、跨深度 LoRA 与 ControlNet-LLLite 重映射、Control-LoRA、原生采样器/引导及 **Anima Remi 预设**，采样前自动锁定互斥功能（[Anima 集成](docs/remi-webui/usage.zh-CN.md#anima-集成)）。
- **Apple Silicon 与预览 Worker**：有界 MPS 反量化权重缓存、统一内存感知、`tools/perf/bench_inference.py` 跨平台基准，以及预览期 `--worker-process` / `--worker-gpus` / `--worker-mlx` 监控（队列仍全量进程内执行）。
- **扩展 API v1 与开箱即用**：显式版本化 `remi.ui`（`REMI_API_VERSION = "1.0"`）、Manifest 清单、健康诊断、`remi.testing` 契约工具包与精选[内置扩展](docs/remi-webui/usage.zh-CN.md#内置扩展)。

## 界面截图

| | |
| --- | --- |
| <img src="docs/images/readme/themes-zh.webp" alt="生成页，一半为浅色主题，一半为深色主题"> | <img src="docs/images/readme/anima-zh.webp" alt="生成页中的 Anima 面板"> |
| 浅色与深色主题，三栏可调整宽度 | Anima Remi 预设与能力驱动面板 |
| <img src="docs/images/readme/editor-zh.webp" alt="图生图的图像编辑器与重绘蒙版"> | <img src="docs/images/readme/gallery-zh.webp" alt="图库页"> |
| 图像编辑器：蒙版、图层、选区与原地 Staging | 图库：看板、血缘、搜索、星标与参数 Diff |
| <img src="docs/images/readme/queue-zh.webp" alt="队列页"> | <img src="docs/images/readme/phone-zh.webp" alt="手机布局下的三个页面"> |
| 队列：实时预览、优先级、线性管线与配方 | 手机布局：生成、图库与队列 |

全部页面说明见[使用指南](docs/remi-webui/usage.zh-CN.md#remi-webui-界面)。

## 快速开始

**环境要求：** [Git](https://git-scm.com/downloads)、[Python 3.13](https://www.python.org/downloads/) 或 [uv](https://docs.astral.sh/uv/)、受支持的 PyTorch 设备（NVIDIA GPU 或 Apple Silicon MPS），以及用于构建前端的 [Node.js](https://nodejs.org/) 22.18+ 或 24.11+。

```bash
git clone --branch remi https://github.com/beautifulrem/forge-neo-remi.git forge-neo-remi
cd forge-neo-remi
./webui.sh          # Linux / macOS（Windows 请运行 webui-user.bat）
```

首次启动会自动安装 Python 依赖、构建 `webui/dist` 并在 `http://127.0.0.1:7860/` 提供服务。将 checkpoint、VAE 与文本编码器放入 `models/` 对应子目录后，即可在模型栏选择。首次生成 Anima 图像时，展开 **Anima Remi 预设** 应用 **Official Base/Aesthetic — Safe (Recommended)**（Turbo 模型选 **Official Turbo**）。

详见使用指南中的[详细安装](docs/remi-webui/usage.zh-CN.md#快速开始)（`uv`、无 Node.js 环境、Docker）、[启动参数](docs/remi-webui/usage.zh-CN.md#启动参数)、[数据存储位置](docs/remi-webui/usage.zh-CN.md#数据存储位置)、[键盘快捷键](docs/remi-webui/usage.zh-CN.md#键盘快捷键)、[安全与远程访问](docs/remi-webui/usage.zh-CN.md#安全与远程访问)和[故障排查](docs/remi-webui/usage.zh-CN.md#故障排查)。

## 支持的模型家族

| 家族 | 能力与格式支持 |
| --- | --- |
| **Anima 与 Anima Edit** | 2B / 2.9B / 3.8B（28/40/52 层 + `qwen35_4b` 连接器）、跨深度 LoRA 与 ControlNet-LLLite 重映射、Control-LoRA、[Anima RGBA](https://huggingface.co/localai0301/Anima-RGBA)（[详见](docs/remi-webui/usage.zh-CN.md#anima-29b-与-38b-checkpoint)） |
| **Qwen-Image / 2.1 / Edit** | Base 与 8 步 Turbo；Diffusers/FP8/INT8-ConvRot/GGUF、前缀 KV 缓存、原生 RGBA 编辑、`Qwen-Image-2.1-Fun-Controlnet-Union`、逐块编译与 Spectrum |
| **FLUX.3 / FLUX.2 / Kontext** | 多参考图编辑（`ref_image_{i}`）、单文件/Diffusers/FP8/INT8/GGUF、多模态 PUP、JSON Builder BBox 布局 |
| **Z-Image 与 ERNIE-Image** | Base/Turbo/Omni/Edit 与 ERNIE 8B（Apache 2.0）；Diffusers/分片加载、敏感层量化保护、文本/RoPE 缓存、`Z-Image-Turbo-Fun-Controlnet-Union` |
| **MOSS-Image / Kromoss** | JSON Builder 结构化排版与 8 步 DMD2 LoRA 工作流建议 |
| **Krea 2 与 Identity Edit** | 步不变文本/参考/RoPE 缓存、SLG 挂接与 Spectrum 接缝 |
| **Bria Fibo 2.0** | 8.1B Dev 与 4 步 Edit Turbo；JSON Builder 与 PUP 集成 VGL 2.0 模式 *（权重采用 CC BY-NC 4.0，仅限非商业用途）* |
| **经典与视频模型** | SD 1.x、SDXL 变体、PiD 1.5、Mugen、Lumina Image 2、Chroma、Wan 2.2 |
| **量化与加速栈** | GGUF（Triton K-quant）、FP8（含 Anima scaled）、INT8-ConvRot、NVFP4、SVDQuant、逐块 `torch.compile`、Spectrum（Chebyshev / TaylorSeer / MagCache） |

详见 [DiT 模型家族与加速](docs/remi-webui/usage.zh-CN.md#dit-模型家族controlnet-union-与推理加速)及上游[模型下载指南](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [使用指南](docs/remi-webui/usage.zh-CN.md) · [文档索引](docs/remi-webui/README.md) | 全部页面、安装、启动参数、数据目录、快捷键、迁移与故障排查 |
| [Anima 生成与参数指南](docs/remi-anima-generation-guide.zh-CN.md) | 预设、采样器、引导、空间控制、LoRA 调度与兼容性矩阵 |
| [API 指南](docs/remi-webui/api.md) · [安全](docs/remi-webui/security.md) · [Docker](docker/README.md) | REST `/api/v2`、WebSocket、`/sdapi/v1`、威胁模型与 NVIDIA/ROCm 容器 |
| [扩展开发指南](docs/remi-webui/extension-guide.md) · [WebUI 架构](docs/remi-webui/architecture.md) · [Anima 接入点](docs/remi-architecture-notes.md) | `remi.ui` v1、Manifest、`remi.testing`、分层架构与运行时挂接 |
| [运行时谱系与解耦](docs/remi-webui/upstream-absorption.md) · [变更审计](docs/remi-webui/upstream-pr-candidates.md) | Neo 解耦映射、固定测试预算与代码重构优先级 |
| [推理性能基准](docs/research/inference-performance.md) · [UI 性能实测](docs/research/ui-performance.md) | 跨平台 CUDA/MPS/CPU 基准与前端包体/交互实测 |
| [演进路线图](docs/research/roadmap-2026-q4.zh-CN.md) · [竞品与架构调研](docs/research/competitive-and-architecture-research-2026-11.zh-CN.md) · [Anima 优化调研](docs/research/anima-generation-optimizations.md) | 路线图、架构审计与 Anima 优化技术笔记 |

上游参考：[Forge Neo Wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki) · [模型下载](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) · [推理参考](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References)（部分开发者文档目前为英文）。

## 问题反馈与贡献

提交问题前，请在当前 `remi` 分支关闭第三方扩展后复现，并在 [Remi Issues](https://github.com/beautifulrem/forge-neo-remi/issues) 附带 commit hash、系统/GPU/Python/PyTorch 版本、模型与量化格式、启动参数及完整报错日志。请**不要**就 Remi 的行为向上游仓库提交 Issue 或 PR。

提交 PR 时：通过 `ModelCapability` / `remi.ui` 声明模型能力，在 `tools/upstream_forks.py` 登记共享来源修复（`python tools/upstream_forks.py budget`），保留已追踪的 CRLF 换行（`tools/check_line_endings.py`），并运行 `tools/check.sh`。

## 上游致谢与许可证

Remi 建立在 [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui)、[lllyasviel](https://github.com/lllyasviel/stable-diffusion-webui-forge)、[Haoming02](https://github.com/Haoming02/sd-webui-forge-classic)、[ComfyUI](https://github.com/Comfy-Org/ComfyUI) 及内置扩展作者的工作之上；第三方声明见**设置 → 许可证**（`THIRD-PARTY-NOTICES.txt`）。

主项目采用 [GNU AGPL-3.0](LICENSE)；内置扩展与第三方模型权重（如 CC BY-NC 4.0 的 Bria Fibo 2.0）遵循各自许可。依据 AGPL-3.0 第 13 条，界面在登录页与设置中提供源码链接——若对外提供修改后的网络服务，请公开源码并通过 `--source-url` 指定地址。详见 [docs/remi-webui/licensing.md](docs/remi-webui/licensing.md)。
