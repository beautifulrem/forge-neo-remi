<div align="center">

# Forge Neo Remi

**基于 Forge Neo 的图像生成 WebUI：React 网页界面、持久化任务队列，并支持当前主流的 DiT 模型。**

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Latest release](https://img.shields.io/github/v/release/beautifulrem/forge-neo-remi?label=release&color=8A2BE2)](https://github.com/beautifulrem/forge-neo-remi/releases/latest)
[![Upstream: Forge Neo](https://img.shields.io/badge/upstream-Forge%20Neo-2ea44f)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)

<img src="docs/images/readme/hero-zh.webp" alt="Forge Neo Remi 的生成页，结果区是生成的 Forge Remi 标志" width="100%">

</div>

Forge Neo Remi 是 [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) 的下游分支，而 Forge Neo 又源自 [Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) 和 [AUTOMATIC1111 WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui)。Remi 保留了 Forge Neo 的生成引擎、模型目录、设置和 `/sdapi/v1` API，把 Gradio 界面换成了 FastAPI 服务端加 React 网页应用。任务经由保存在磁盘上的队列执行，重启后历史记录和排队中的任务都还在。

> [!IMPORTANT]
> Remi 是独立项目，不是 Forge Neo 官方发行版。会构建 Gradio 界面的第三方扩展需要先移植到 Remi 的扩展 API 才能加载；只挂接生成流程的脚本可以照常使用。详见[从 Gradio 界面迁移](docs/remi-webui/usage.zh-CN.md#从-gradio-界面迁移)。

## 功能

- **网页界面**：浅色和深色主题、手机布局、键盘快捷键和命令面板，English / 简体中文切换无需刷新。面板只在当前模型支持时出现，**工作流建议**会针对已加载的模型推荐设置。
- **队列与管线**：任务可以重新排序、暂停、编辑和复制，历史记录可搜索。**Recipes（配方）**保存可复用的参数组合，**线性管线**把提示词扩写、生成、精修和后处理串成一个任务。打开某次运行即可查看该次运行的缓存预览。可从队列菜单导入旧队列。WebSocket 重连后，实时任务进度不会被旧的轮询结果清除。默认在服务器进程内生成；`--worker-process` / `--worker-gpus` 可选择受监督的 Forge 子进程 Worker，`--worker-mlx` 可启用 Apple Silicon MLX Sidecar（任务以 `mlx_model` 逐任务指定）。
- **图库与编辑**：搜索和筛选输出，归入**看板（Boards）**，追溯一张图的生成来源（**血缘**），并排比较两张图及其参数差异。图生图编辑器支持图层、蒙版和选区，结果直接显示在画布上。按最新排序时，新输出会自动显示。
- **提示词工具**：标签补全、历史和收藏、**提示词扩写（PUP）**，以及面向布局类模型（MOSS-Image、FLUX.3、Bria Fibo 2.0）的 **JSON Builder**。浏览器无法复制生成的提示词时，模型网络编辑器会提示。模型摘要会忽略超出范围的训练数值。
- **Anima**：支持 2B、2.9B 和 3.8B checkpoint，LoRA 与 ControlNet-LLLite 可跨模型尺寸复用，提供专用采样器和引导方法；**Anima Remi 预设**会在采样前关闭互相冲突的选项（[详情](docs/remi-webui/usage.zh-CN.md#anima-集成)）。
- **Apple Silicon**：在 MPS 上运行，并为统一内存限制反量化权重缓存的大小。
- **扩展与 API**：带版本号的扩展 API（`remi.ui` v1），包括 manifest、诊断页面和测试工具；有文档的 REST 和 WebSocket API（`/api/v2`）；以及 ADetailer、ControlNet、Detail Daemon、Anima 工具等[内置扩展](docs/remi-webui/usage.zh-CN.md#内置扩展)。

## 截图

| | |
| --- | --- |
| <img src="docs/images/readme/themes-zh.webp" alt="生成页，一半为浅色主题，一半为深色主题"> | <img src="docs/images/readme/anima-zh.webp" alt="生成页中的 Anima 面板"> |
| 浅色与深色主题，三栏可调整宽度 | Anima Remi 预设与按模型显示的面板 |
| <img src="docs/images/readme/editor-zh.webp" alt="图生图的图像编辑器与重绘蒙版"> | <img src="docs/images/readme/gallery-zh.webp" alt="图库页"> |
| 图像编辑器：蒙版、图层、选区 | 图库：看板、血缘、搜索、对比 |
| <img src="docs/images/readme/queue-zh.webp" alt="队列页"> | <img src="docs/images/readme/phone-zh.webp" alt="手机布局下的三个页面"> |
| 队列：实时预览、优先级、管线、配方 | 手机布局：生成、图库、队列 |

[使用指南](docs/remi-webui/usage.zh-CN.md#remi-webui-界面)介绍了每个页面。

## 安装

**环境要求**

- [Git](https://git-scm.com/downloads)
- [Python 3.13](https://www.python.org/downloads/)，或用 [uv](https://docs.astral.sh/uv/) 提供
- [Node.js](https://nodejs.org/) 22.18+ 或 24.11+，首次启动时用来构建网页界面
- NVIDIA GPU 或 Apple Silicon Mac；AMD GPU 可通过 ROCm [Docker 镜像](docker/README.md)使用

**Linux 和 macOS**

```bash
git clone --branch v0.1.0 https://github.com/beautifulrem/forge-neo-remi.git
cd forge-neo-remi
./webui.sh
```

**Windows**：同样克隆仓库，然后运行 `webui-user.bat`。

请使用[最新正式版](https://github.com/beautifulrem/forge-neo-remi/releases/latest)的标签。`v0.1.0` 仍处于 Alpha 阶段，主要变化见[更新日志](CHANGELOG.md)。从 `v0.0.1` 升级时，Remi 会先保存数据库和设置的快照。回滚前请先用新版恢复快照。详见[更新与回滚](docs/remi-webui/usage.zh-CN.md#更新与回滚)，其中也介绍了 Nightly 和 `remi` 开发分支。

列出备份和轮换备份时会跳过无法读取或格式错误的快照清单，不会删除这些目录。

首次启动会创建虚拟环境、安装 Python 依赖、构建网页界面，并在 `http://127.0.0.1:7860/` 提供服务。把 checkpoint、VAE 和文本编码器放到 `models/` 下（也可以用 `--forge-ref-a1111-home` 指向已有的安装），然后在页面顶部的模型栏中选择。

第一次生成 Anima 图像时，打开 **Anima Remi 预设**并应用 **Official Base/Aesthetic — Safe (Recommended)**；Turbo checkpoint 则用 **Official Turbo**。

使用指南还介绍了[其他安装方式](docs/remi-webui/usage.zh-CN.md#快速开始)（uv、Docker、没有 Node.js 的无界面服务器）、[启动参数](docs/remi-webui/usage.zh-CN.md#启动参数)、[数据存储位置](docs/remi-webui/usage.zh-CN.md#数据存储位置)、[远程访问](docs/remi-webui/usage.zh-CN.md#安全与远程访问)和[故障排查](docs/remi-webui/usage.zh-CN.md#故障排查)。

## 支持的模型

| 模型 | 说明 |
| --- | --- |
| **Anima、Anima Edit** | 2B、2.9B 和 3.8B（3.8B 需要额外的文本编码器；支持 bf16、MXFP8、GGUF，以及 v1 搭配其 progressive adapter）；LoRA 和 ControlNet-LLLite 跨尺寸重映射；Control-LoRA 与参考控制 LoRA（Scribble+Canny）；[Anima RGBA](https://huggingface.co/localai0301/Anima-RGBA)（[详情](docs/remi-webui/usage.zh-CN.md#anima-29b-与-38b-checkpoint)） |
| **Qwen-Image、Qwen-Image 2.1、Qwen-Image Edit** | Base 与 8 步 Turbo；Edit 2509 与 2511（最多 3 张图；单文件或 Diffusers 目录）及其 Lightning LoRA（[详情](docs/remi-webui/usage.zh-CN.md#dit-模型家族controlnet-union-与推理加速)）；RGBA 编辑；`Qwen-Image-2.1-Fun-Controlnet-Union` |
| **FLUX.3、FLUX.2、FLUX.1 Kontext** | 多参考图编辑；JSON Builder 中的布局框 |
| **FLUX.1 Fill、Depth、Canny** | Fill 对图生图的图片与蒙版做局部重绘，并通过“调整大小并填充”扩图；Depth 与 Canny（完整模型，或 FLUX.1 [dev] 加 Depth / Canny LoRA）使用 Model 为 "None" 的 ControlNet 单元的图片；可加载单文件、GGUF 或 Diffusers 目录（[详情](docs/remi-webui/usage.zh-CN.md#dit-模型家族controlnet-union-与推理加速)） *（FLUX.1 [dev] 非商业许可）* |
| **Z-Image、ERNIE-Image** | Z-Image Base 和 Turbo；ERNIE-Image 8B；`Z-Image-Turbo-Fun-Controlnet-Union` |
| **MOSS-Image、Kromoss** | JSON Builder 中的结构化布局；8 步 DMD2 LoRA 建议；官方 Color/Depth 控制与参考图编辑（**[Moss-Image] Reference Method**：默认 `Disable`——`ai-toolkit` 视觉+潜变量、`Moss-Image-Edit` 仅潜变量、`Vision Only` 仅视觉） |
| **Krea 2、Identity Edit** | 配合 Edit LoRA 的参考图编辑（**[Krea2] Enable Reference**） |
| **Bria Fibo 2.0** | 8.1B Dev 与 4 步 Edit Turbo；VGL 2.0 JSON 提示词 *（权重为 CC BY-NC 4.0，仅限非商业用途）* |
| **Bria FIBO、Fibo-Edit** | FIBO 1.0、6 步 FIBO 1.5 与 8 步 Fibo-lite；Fibo-Edit 1.0 与 1.5（base、4 步 Turbo）编辑图生图的输入图，支持局部重绘蒙版（**[FIBO Edit] 启用参考图**）；1.5 还可通过 ImageStitch 添加参考图；支持 Diffusers 文件夹与单文件；VGL JSON 提示词 *（权重为 CC BY-NC 4.0，仅限非商业用途）* |
| **Stable Diffusion 3.5、SD3** | SD 3.5 Large、4 步 Large Turbo、3.5 Medium（含其 Skip Layer Guidance）与 SD3 Medium；支持内置或不内置文本编码器的单文件、单独的 `clip_l` / `clip_g` / `t5xxl`（fp16 或 fp8，T5 可选）、Diffusers 文件夹、FP8 与 GGUF *（Stability AI Community License）* |
| **经典与视频模型** | SD 1.x、SDXL 及其变体、PiD 1.5、Mugen、Lumina Image 2、Chroma、Wan 2.2 14B（T2V / I2V；暂不支持 5B TI2V 模型） |

尚未支持的图片和视频模型列在[路线图](ROADMAP.zh-CN.md)中。

**格式与加速**：Diffusers 目录和单文件、GGUF、FP8、INT8-ConvRot、NVFP4 和 SVDQuant（以 `--nunchaku` 启动，需要 CUDA 13.0 版 PyTorch，即 NVIDIA 驱动 580+）；面向 NVIDIA CUDA 的全精度算法加速（无需权重压缩/量化），覆盖 Anima、FLUX、Qwen-Image、MOSS-Image、Z-Image 与 SDXL：无损跨步 RoPE/文本/交叉注意力 K/V 缓存与 CUDA/Triton 融合算子、Spectrum 跨步预测（`Chebyshev`、`TaylorSeer`、`MagCache`、`TeaCache`、`FirstBlock`、SDXL `DeepCache` 及 CPU 锁页历史卸载）、Comfy-Kitchen Hadamard INT8 / SageAttention / Tensor Core Sparse Attention / 2D 空间 Radial Attention、异步双缓冲块级预取（在 `--lowvram` 部分卸载模式下相对全驻留基线节省 40–75% 峰值显存且 0.0000 误差；全驻留模型不启用预取）以及 FasterCache 自适应无条件 CFG 缓存（通过 `REMI_ADAPTIVE_CFG_CACHE=1` 在符合条件的 CFG 采样中按需开启；基准脚本见 `tools/perf/bench_accel_suite.py`）；Anima、MOSS-Image、Krea 2、FLUX.3、Qwen-Image 2.1、Z-Image 和 ERNIE-Image 支持逐块 `torch.compile`。详见 [DiT 模型家族与推理加速](docs/remi-webui/usage.zh-CN.md#dit-模型家族controlnet-union-与推理加速)；下载地址见上游的[模型下载指南](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [使用指南](docs/remi-webui/usage.zh-CN.md) | 所有页面、安装、更新与回滚、启动参数、数据、快捷键、迁移、故障排查 |
| [Anima 生成指南](docs/remi-anima-generation-guide.zh-CN.md) | 预设、采样器、引导、区域工具、LoRA 调度、哪些选项互相冲突 |
| [API 指南](docs/remi-webui/api.md)（英文） | REST `/api/v2`、WebSocket 事件、`/sdapi/v1`、示例 |
| [安全](docs/remi-webui/security.md) · [Docker](docker/README.md)（英文） | 在网络上运行、登录与 TLS、NVIDIA 与 ROCm 镜像 |
| [扩展指南](docs/remi-webui/extension-guide.md) · [架构](docs/remi-webui/architecture.md)（英文） | 编写和移植扩展、服务端结构 |
| [CHANGELOG](CHANGELOG.md) · [发布流程](docs/remi-webui/releasing.md)（英文） | 每个版本的变更；正式版与 Nightly 如何发布 |
| [全部文档](docs/remi-webui/README.md)（英文） | 完整索引，包括测试和上游同步 |

## 参与贡献

问题请提交到 [issue 区](https://github.com/beautifulrem/forge-neo-remi/issues)。请先在最新正式版或 `remi` 分支上、禁用第三方扩展后复现，并附上 Remi 启动时打印的版本行（也显示在**设置 → 服务器与模型**中，例如 `0.1.0 (alpha), stable 1a2b3c4d5`）、操作系统、GPU、Python 和 PyTorch 版本、模型及其格式、启动参数和控制台输出。安全问题请按 [SECURITY.md](SECURITY.md) 私下报告。请不要把 Remi 的问题或 PR 提交到上游项目。

提交代码前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)，并在发起 PR 前运行 `tools/check.sh`。

## 许可证与致谢

Remi 以 [GNU AGPL-3.0](LICENSE) 授权。内置扩展和第三方模型权重各有自己的许可证（例如 Bria Fibo 2.0 为 CC BY-NC 4.0），完整列表见 **设置 → 许可证** 和 [licensing.md](docs/remi-webui/licensing.md)。如果你把修改过的版本作为网络服务运行，AGPL 要求你提供其源代码：请公开源代码，并用 `--source-url` 指向它启动 Remi，让登录页和设置页上的源码链接指向那里。

Remi 建立在 [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui)、[lllyasviel](https://github.com/lllyasviel/stable-diffusion-webui-forge)、[Haoming02](https://github.com/Haoming02/sd-webui-forge-classic)、[ComfyUI](https://github.com/Comfy-Org/ComfyUI) 以及各内置扩展作者的工作之上。
