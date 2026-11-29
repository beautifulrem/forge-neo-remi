# Forge Neo Remi 竞品、架构与生态调研摘要（2026-11）

> 基准日期：2026-11-23 · 代码基线：`remi` `8b1b749e`（已合并 Forge Neo 2.33 `5998fb39`，落地 `DiTCapability` 及 Anima / MOSS-Image / Krea 2 / FLUX.3 Image Klein / Qwen-Image-2.1 五大 Tier-1 引擎）· 配套路线图：[roadmap-2026-q4.zh-CN.md](roadmap-2026-q4.zh-CN.md)

## 1. 核心定位与战略风险

- **定位**：「**零节点、冲突安全、专业参数可控的现代图像创作工作台**」——面向 8–24 GB 消费级 GPU 与 Apple Silicon 统一内存，以表单交互成本提供接近 InvokeAI 级的流程管理与阶段复用，守住 Anima 垂直护城河。明确不做通用节点编辑器。
- **核心风险**：持续追逐新模型列表已推高上游分叉债（`FORKED` 6 处、`DIVERGED` 32 文件、CRLF 80 文件），挤占性能实证、创作闭环、全栈能力层、扩展契约与 Worker 隔离等真正护城河。

## 2. 七大主流方案对标矩阵

| 维度 | **Forge Neo Remi** | **ComfyUI** | **Forge Neo** | **InvokeAI** | **SD.Next** | **SwarmUI** | **Draw Things / mflux** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 架构与范式 | React 19 SPA + FastAPI（无 Gradio）；声明式表单 + Konva | Vue + 节点图 + Subgraphs / App Mode | Gradio 4.x 表单 | React 统一画布 + 节点工作流 + Form Builder | Gradio / ModernUI + Kanvas | 现代 WebUI + 多后端编排 | macOS/iOS 原生 Metal / MLX CLI |
| 冲突与参数安全 | **强项**（`remi.ui` + 互斥锁 + 服务端校验） | 弱（App Mode 仍易提交后报错/静默冲突） | 中（散落回调） | **强**（Pydantic + 画布动态置灰） | 中 | 依赖 Comfy 映射 | 强（封闭架构） |
| 流程复用与创作闭环 | 单 Job 固定管线，缺参数 Diff / 血缘 / Boards / Staging | **绝对统治**（DAG + 局部重执行） | 较弱 | **行业标杆**（Staging / Boards / `.invk`） | 中 | 强（网格 + Comfy） | 高（原生图层） |
| 模型与硬件 | 17 引擎（5 Tier-1）、**Anima 最深**、CUDA + MPS | Day-0 全模型 + 音视频 | 紧跟新 DiT（偏 NVIDIA） | 精选稳定模型 | Diffusers 长尾 + 多卡 | 继承 Comfy + 多 GPU 池 | **Apple Silicon 性能标杆** |
| 生态与维护 | 须迁移 `params()`；上游同步维护压力高 | 数千自定义节点；独立核心 | 传统 Forge 扩展 | 封闭独立核心 | 跟踪 Diffusers | 复用 Comfy 生态 | 封闭独立核心 |

- **竞品启示**：ComfyUI App Mode 压缩“仅不用连节点”的差异，但无法替代契约级冲突安全；InvokeAI 验证了画布原地 Staging、Boards 与元数据 Remix 的高频价值；SwarmUI 与 MLX 指向进程外 `WorkerProtocol` + 可选异构 Sidecar。

## 3. 代码级审计：五大资产 vs 五大短板

| 核心资产（固化） | 结构性短板（待补齐） |
| --- | --- |
| 1. **`remi.ui` 声明式契约**（[`remi/ui/`](../../remi/ui/)、`remi/core/conflicts.py`、[`test_remi_layers.py`](../../tests/test_remi_layers.py)） | 1. **上游分叉维护债**：`FORKED` 6、`DIVERGED` 32、7 周 5 次同步，新模型补丁持续侵入共享文件 |
| 2. **Anima 全栈冲突安全栈**：10+ 专用扩展 + `anima_feature_conflicts.py` | 2. **缺跨平台推理/显存基准**：`tools/perf/` 曾仅测 UI，缺对比 Neo / ComfyUI 的 it/s、VRAM、切模与 100-job 浸泡数据 |
| 3. **实测达标的无 Gradio SPA**（[ui-performance.md](ui-performance.md)：启动 4.37 s vs 12.02 s、60/144 fps、开销 ≤ 1 %） | 3. **`DiTCapability` 仅完成后端半程**：仅覆盖 5/17 引擎；10+ Anima 面板在非 Anima 模型下仍渲染；`processing.py` 仍有 15 处 `dynamic_args.*`；`PresetArch` 双轨分裂；`workflow_advice` 仅事后写日志 |
| 4. **`DiTCapability` 注册表骨架**（[`backend/nn/dit_registry.py`](../../backend/nn/dit_registry.py)，890 行） | 4. **创作闭环断层**：`CompareDialog` 缺参数 Diff、`library.py` 缺 Boards 与父子血缘、`ResultActions` 缺一键入参考图与 RGBA 四色底板、画布缺原地 Staging、队列缺多阶段缓存复用 |
| 5. **高密度门禁与吸收规范**（59 项门禁、1,929+ pytest / 1,345+ Vitest / 148+ Playwright、[`upstream_forks.py`](../../tools/upstream_forks.py)） | 5. **单进程主线程 Worker 与扩展 API 缺口**：崩溃/OOM 无法隔离、高负载 15–32 ms/step GIL 争用、阻断 MLX/多 GPU；缺 `REMI_API_VERSION`、扩展 Manifest 与公开 `remi.testing` |

## 4. 开源模型分层与准入闸门

| 分层 | 模型家族 | 策略 |
| --- | --- | --- |
| 核心护城河 | **Anima**（2B / 2.9B / 3.8B + RGBA） | 深耕回归与固定 seed 基准，抽象高阶控制复用至通用 DiT |
| 旗舰闭环 | **Qwen-Image-2.1**（7B）、**FLUX.3 Image Klein**（5.6B + 9B PUP） | 补齐通用 `DiTControlPatch`（`Fun-Controlnet-Union`）、RGBA 底板与多模态/本地 PUP |
| 轻量维护 / 高 ROI 升级 | **MOSS-Image / Kromoss**、**Krea 2**；**Z-Image**（6B Apache 2.0） | Kromoss + 8 步 DMD2 轻维护；能力层就绪后零侵入升级 Z-Image |
| 条件准入 / 上游跟随 / 不做 | **ERNIE-Image** / **Fibo 2.0**（按需）；**MiniMax-H3 (33B)** / **SDXL** / **Wan 2.2**（跟随上游）；**HunyuanImage-3.0 (80B)** / **Wan 2.5–2.6 闭源**（不做） | 聚焦 2B–12B 消费级甜点区 |

- **模型准入四闸门**：① 8–24 GB GPU / 24–64 GB Apple Silicon 流畅交互；② 通过能力注册表交付，上游共享文件侵入 **≤ 3 行**且不增 `FORKED`；③ 上游 30 天内合入则不抢跑；④ 随附基准数据、SPA 闭环、i18n 与 CPU 单测。

## 5. 下一阶段四大架构方向

1. **全栈能力驱动层**：`ModelCapability` 驱动 `scripts.Script.requires_capabilities` 面板显隐、统一 `PresetArch`、并将 `workflow_advice` 升级为可一键修正的 `AdviceItem(code, severity, message, patch)`。
2. **非节点式可组合工作流**：泛化跨模型 **Recipes** + 轻量 `JobChain`/`StageRun` 线性多阶段管线（上游签名未变则复用已落盘产物）+ `CompareDialog` 参数 Diff + 血缘/Boards + 画布原地 1–4 候选 Staging。
3. **进程外 `WorkerProtocol`**：先抽 `RuntimeBridge` 收敛 `shared.*` 直读，再以受监管子进程 `remi-worker` 隔离 OOM/崩溃、消除 GIL 争用，并以同一协议承接可选 Apple Silicon MLX Sidecar 与未来多 GPU。
4. **跨平台推理基准体系**：`tools/perf/bench_inference.py` + [inference-performance.md](inference-performance.md)，标准化对比 Remi / Forge Neo / ComfyUI 的加载、切模、it/s、峰值显存、量化/加速 20-seed 指标与 100-job 浸泡稳定性。

## 仓内关联文档

[roadmap-2026-q4.zh-CN.md](roadmap-2026-q4.zh-CN.md) · [ui-performance.md](ui-performance.md) · [inference-performance.md](inference-performance.md) · [anima-generation-optimizations.md](anima-generation-optimizations.md) · [architecture.md](../remi-webui/architecture.md) · [remi-architecture-notes.md](../remi-architecture-notes.md) · [upstream-absorption.md](../remi-webui/upstream-absorption.md) · [extension-guide.md](../remi-webui/extension-guide.md)
