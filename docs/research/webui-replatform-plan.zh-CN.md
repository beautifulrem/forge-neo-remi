# Forge Neo Remi：WebUI 重构技术方案（历史归档）

> 原始规划日期：2026-10-14（分支 `remi`）。本文为重构启动前的架构选型归档；其中「保留 Gradio 4.40 作为 `/legacy` 与 P6 `grshim`」部分已被实际落地的完全无 Gradio 架构取代，当前实现以 [architecture.md](../remi-webui/architecture.md) 为准。

## 1. 核心结论与技术栈选型

放弃升级 Gradio 5/6 及 Python 原生 UI 框架（NiceGUI / Reflex / Streamlit），采用 **Python 声明式参数 Schema + 预构建 React SPA + FastAPI v2 API（具名参数、SQLite 队列、WebSocket 二进制预览）**。

| 层 | 选型（2026-10 核验版本） | 选型依据 |
| --- | --- | --- |
| 前端框架 | React 19.3 + React Compiler 1.0，TypeScript strict | 生态与 AI 协作最强；与 Enso、InvokeAI 同构 |
| 构建与包管理 | Vite 8（Rolldown）+ pnpm；CI 产出预构建资产 | 终端用户无需安装 Node |
| 样式与组件 | Tailwind 4 + shadcn/ui（Base UI 底座，源码入仓） | 组件归仓可控，避免重型库锁定 |
| 状态与路由 | Zustand 5 + TanStack Query 5 + TanStack Router + cmdk | 分离本地草稿与服务端缓存，无 SSR |
| 虚拟化 / 画布 / 提示词 | TanStack Virtual、Konva（经 `canvas/api.ts` 抽象）、CodeMirror 6 | 支撑 10k 图库 / 5k LoRA、蒙版画布与原生补全 |
| API 契约与 i18n | `@hey-api/openapi-ts`（锁版本）+ `react-i18next` | CI 契约校验，双语无刷新切换 |
| 后端 | 现有 FastAPI / Pydantic、标准库 `sqlite3`（WAL/FTS5）、Starlette WS、Pillow | 零新增服务进程，复用既有 `processing.py` |

## 2. 重构前痛点与方案对比

- **Gradio 4.40 耦合面**：核心 43 文件（743 处 `gr.*`）+ 扩展 56 文件（1,214 处 `gr.*`）、约 155 个 `.click` / 147 个 `.change` / 70 个 `_js`、423 个 `OptionInfo`、5 个核心模块顶层 `import gradio`（导致 `--nowebui` 也必须加载 Gradio 并构建整棵 UI 树以填充 `paste_fields` 与 `script_args`）。
- **性能与体验瓶颈**：3k–5k 组件全量挂载 DOM（含隐藏 tab）、62 个未打包脚本共 2.43 MB（agent-scheduler 1.33 MB、PAIO 708 KB）、500 ms 轮询 `/internal/progress` 传 base64 预览、token 计数排在 `queue_lock` 后引发上游 #1302 输入卡顿、全局 MutationObserver 触发全树回调。
- **有利接缝**：`processing.py` 管线、`anima_feature_conflicts.py`、`parse_generation_parameters` 均无 Gradio 依赖；Anima 扩展已有声明式 `SCRIPT_ARGS` 表。

| 备选路线 | 结论 | 核心原因 |
| --- | --- | --- |
| A. 升级 Gradio 6.30 + 换皮 | 淘汰 | 破坏全部扩展，组件树与同步成本无改善 |
| B/C. NiceGUI / Reflex / Streamlit / Flet | 淘汰 | 每次交互需 socket 往返或整页重跑，画布/图库仍需手写前端 |
| D1 Strangler / D2 Clean Rewrite | 吸收优点 | 吸收 D1 安全/兼容清单与 D2 契约分层测试，规避 D2 槽位错位 |
| **D3 Python Schema + 预构建 SPA（采纳）** | **胜出** | 兼顾美观、性能上限与 Python 主导日常开发 |

## 3. 关键子系统设计摘要

- **Schema 与 Infotext**：`ParamSpec` / `ArgLayout` 统一管理参数槽位、`paste_fields` 与预设；`POST infotext/apply` 复用服务端 `parse_generation_parameters`，SPA 不解析 infotext。
- **设置与资源库**：423 个 `OptionInfo` 映射为 Schema，`PATCH options` 触发服务端 `onchange`；`networks.db`（FTS5）+ `outputs.db` 分页游标查询，TanStack Virtual 仅挂载可视卡片。
- **实时协议**：单条 WebSocket 推送 JSON 事件与二进制预览帧（`[type][fmt][job_seq][step][ts]` + WebP/JPEG），独立限帧不阻塞采样线程。
- **画布与队列**：Konva 离屏蒙版图层 + `/uploads` 引用（淘汰 base64 `LogicalImage`）；SQLite `queue.db` 单 worker 经 `main_thread` + `queue_lock` 串行执行，吸收 agent-scheduler / prompt-queue / repeat-generate。
- **冲突与 i18n**：`anima_feature_conflicts` 保持服务端唯一权威，前端仅据 `exclusive_group` 乐观切换并防抖调用 `rules/derive`；`locales/{en,zh-CN}.json` + Schema 双语标签即时切换。

## 4. 原始规划路线与性能预算

| 阶段 | 原定目标 | 估算 |
| --- | --- | --- |
| P0 基线与速效优化 | Playwright/CDP 基准、rAF 批处理、初始化前端与 CI | 2 人周 |
| P1 Schema + v2 API + WS | 布局契约、ArgLayout、v2 作业队列、二进制预览、统一鉴权 | 6 人周 |
| P2 txt2img 日常可用 | 三栏布局、ParamRenderer、CodeMirror、图库灯箱、Anima 面板 | 7 人周 |
| P3–P4 编辑 / 资源库 / 队列 | Konva 局部重绘、Extras/PNG Info、FTS5 资产库、设置页、队列 UI | 13 人周 |
| P5–P6 扩展收敛与去 Gradio | ControlNet、ADetailer、XYZ、切换默认 UI、移除默认 Gradio | 11 人周 |

- **预算目标**：首屏 JS ≤ 300 KB gzip、单路由 ≤ 150 KB、Generate DOM ≤ 3,000、INP p95 ≤ 50 ms、预览延迟 p95 ≤ 150 ms、UI 推理开销 ≤ 1 % it/s、10k 图库 / 5k LoRA 滚动 60 fps（实测结果见 [ui-performance.md](ui-performance.md)）。

## 5. 关键约束与明确不做（Non-Goals）

- 不升级 Gradio 5/6，不做 Gradio 换皮，不引入 Next.js/SSR、Module Federation、RJSF 或需商业授权的 tldraw。
- 新 API/队列禁用位置参数、禁用 base64 传图、禁用前端复制冲突规则 DSL、禁用 DOM id 注入扩展钩子。
- 不移植 agent-scheduler 与 prompt-all-in-one 的遗留前端包；不破坏 `processing.py` 与 `/sdapi/v1` 响应兼容。
