# Remi WebUI 战略定位与演进路线图（2026 Q4 – 2027 Q2）

> 修订：2026-11-23（v2）· 基线：`remi` `8b1b749e`（Forge Neo 2.33 `5998fb39`）· 调研依据：[competitive-and-architecture-research-2026-11.zh-CN.md](competitive-and-architecture-research-2026-11.zh-CN.md)

## 1. 核心定位与研发资源配比

- **产品定位**：面向 **8–24 GB 消费级 GPU 与 Apple Silicon 统一内存** 的「**零节点、冲突安全、专业参数可控的现代图像创作工作台**」，守住 Anima 垂直护城河与完全无 Gradio 的 React SPA + FastAPI 架构。
- **战略重配**：从追逐新模型数量转向 **65% 平台与工作台护城河**（基准、创作闭环、非节点工作流、全栈能力层、扩展契约、Worker 隔离、解耦治理）**+ ≤35% 高 ROI 模型闭环**。

## 2. 五大硬约束（Guardrails）

1. **硬件甜点区**：聚焦 2B–12B 消费级流畅交互模型；30B+ 仅低成本跟随上游合并，不抢跑重度自研。
2. **新模型准入闸门**：须满足 ① 硬件甜点区；② 规则沉淀于能力注册表 + 独立模块，上游共享文件侵入 **≤ 3 行**；③ 30 天内上游不合入同类改动；④ 随附基准、SPA 闭环与回归单测。
3. **逐步与 `neo` 解耦及内聚治理**：所有运行时修复在 Remi 仓内独立落地（**不向上游提交任何 Issue/PR**），通过 `tools/upstream_forks.py budget` 保障 100% 磁盘 pinning test 存活。
4. **实测驱动优化**：加速与低比特特性须经统一基准证明速度、峰值显存与 20-seed 视觉指标（LPIPS/PSNR）净收益后方可合入。
5. **端到端闭环交付**：后端能力同步交付 SPA、en/zh-CN 文案、自动生成契约（`openapi.json` / `schema.d.ts`）与自动化测试。

## 3. 分阶段优先级总表（P0–P2）

| 阶段 | 编号 | 核心事项 | 收益/成本 | 周期 | 关键验收标准（DoD） |
| --- | --- | --- | --- | --- | --- |
| **P0** (2026.11–12) | **P0.1** | 跨平台推理与显存基准套件（`bench_inference.py` vs Neo / ComfyUI） | 5/5 · 2/5 | 1–2 周 | 可复现 CUDA/MPS 推理、VRAM、切模指标；归档 [inference-performance.md](inference-performance.md)；100-job 压测零泄漏；闭环 `smoke_real.py` 像素漂移根因。 |
| **P0** | **P0.2** | `DiTCapability` 升级全栈能力驱动层 | 5/5 · 3.5/5 | 2 周 | `requires_capabilities` 自动收纳非匹配模型面板；`workflow_advice` 升级为结构化一键修正芯片；Model Bar 展示格式徽章；消除 ≥50% `processing.py`/`image_stitch.py` 散落分支。 |
| **P0** | **P0.3** | 旗舰创作闭环 v1（参数 Diff、血缘、多参考图/RGBA、FLUX.3 PUP） | 4.5/5 · 3/5 | 2 周 | `CompareDialog` 参数 Diff 与一键应用；Lightbox 血缘链与一键入参考图；`<image_1>` 徽章/拖拽 + RGBA 四色底板；本地/多模态 PUP 扩写与 Diff 采纳。 |
| **P1** (2027 Q1) | **P1.1** | 非节点可组合工作流（Recipes + 多阶段链 + 画布 Staging + Boards） | 5/5 · 4/5 | 3 周 | 跨模型 Recipes CRUD/导入导出；2–4 阶段 `JobChain` 改动后段时命中上游缓存；画布原地 1–4 候选 Staging；Gallery Boards + e2e/axe 全绿。 |
| **P1** | **P1.2** | `remi.ui` 扩展 API v1 稳定化与契约治理 | 4/5 · 3/5 | 2 周 | `REMI_API_VERSION = "1.0"`、`remi-extension.json` 与 SemVer 政策；公开 `remi.testing` 与模板；Extensions 健康诊断与 `@ui.action` 超时隔离。 |
| **P1** | **P1.3** | 通用 `DiTControlPatch`（`Fun-Controlnet-Union`）+ `Z-Image` / `Kromoss` | 4.5/5 · 3/5 | 2 周 | 单文件支持 Qwen-2.1 / Z-Image 8 条件 + 129ch Inpaint；Z-Image 以 ≤3 行上游钩子升级；Kromoss + 8-step DMD2 提示与基准验收。 |
| **P1** | **P1.4** | 运行时解耦与内聚回归治理 | 4.5/5 · 2/5 | 持续 | 仓内独立闭环（零上游 Issue/PR）；`DIVERGED` 100% 具备 pinning test；`tools/check.sh` 零回归。 |
| **P2** (2027 Q1–Q2) | **P2.1** | 推理 Worker 进程隔离（`WorkerProtocol` + `remi-worker`） | 5/5 · 4/5 | 3–4 周 | `RuntimeBridge` 收敛 `shared.*` 访问；`--worker-process` 下 OOM/崩溃自动重启且队列不丢；消除高负载 GIL 步间抖动。 |
| **P2** | **P2.2** | Apple Silicon MPS 优化 + 可选 MLX Sidecar POC | 4/5 · 3.5/5 | 2–3 周 | 输出 MPS 反量化/内存热点优化对比数据；交付基于 `WorkerProtocol` 的 MLX Sidecar 原型与决策结论。 |
| **P2** | **P2.3** | 实证加速栈与高协同模型按需准入 | 3.5/5 · 3/5 | 按需 | Spectrum 扩展及 TaylorSeer/MagCache、SVDQuant/NVFP4 均以 P0.1 基准定取舍；按准入闸门跟进 ERNIE / Fibo 2.0 / Anima；GGUF 全回归绿灯。 |

## 4. 明确不做（Non-Goals）

- **通用节点图编辑器**（收益 3/5 · 成本 5/5，以 P1.1 Recipes + 线性多阶段管线替代）。
- **盲目模型数量竞赛**与 **~80B 超大模型自研**（如 `HunyuanImage-3.0`）。
- **闭源云端生图 API 代理**（如 `Wan 2.5/2.6`，仅 Prompt Tools 保留可选文本/VLM 扩写）。
- **过早引入复杂分布式集群调度**或**回退/恢复 Gradio 兼容层**。

## 5. 合并前七条工程守护基线

1. 新能力与建议统一声明于 [`backend/nn/dit_registry.py`](../../backend/nn/dit_registry.py) 与 `remi.ui`，接缝同步 [`remi-architecture-notes.md`](../remi-architecture-notes.md)。
2. 共享来源文件改动登记 [`tools/upstream_forks.py`](../../tools/upstream_forks.py) 与 [`upstream-absorption.md`](../remi-webui/upstream-absorption.md)，附 pinning test 并保持 CRLF（`tools/check_line_endings.py`）。
3. 推理/量化/加速/调度改动必须附带可复现基准或回归测试证据。
4. 路由/设置/参数变更后自动重生成 `openapi.json`、`schema.d.ts` 与各类契约快照。
5. 同步补齐 `localizations/zh_CN.json` 与 `webui/src/locales/zh-CN.json`，视觉变更通过 Playwright + axe 零违规。
6. 全仓零 `gradio` 导入（ruff `TID251`），遵循 [`tests/test_remi_layers.py`](../../tests/test_remi_layers.py) 单向分层，零 `ResourceWarning`。
7. 原子提交并通过 `tools/check.sh --strict`。

## 关联文档

[competitive-and-architecture-research-2026-11.zh-CN.md](competitive-and-architecture-research-2026-11.zh-CN.md) · [ui-performance.md](ui-performance.md) · [inference-performance.md](inference-performance.md) · [anima-generation-optimizations.md](anima-generation-optimizations.md) · [architecture.md](../remi-webui/architecture.md) · [scorecard.md](../remi-webui/scorecard.md) · [frontend.md](../remi-webui/frontend.md) · [upstream-sync-2026-11-22.md](../upstream-sync-2026-11-22.md)
