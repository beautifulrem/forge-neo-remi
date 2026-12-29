# Forge Neo Remi 使用指南

[English](usage.md) | [简体中文](usage.zh-CN.md)

面向用户的完整参考：Remi WebUI 各页面、Anima 与 DiT 集成、安装、启动参数、数据目录、快捷键、迁移、安全与故障排查。简短概览见[项目 README](../../README.zh-CN.md)，全部文档见[文档索引](README.md)。

**目录：** [Remi WebUI 界面](#remi-webui-界面) · [Anima 集成](#anima-集成) · [快速开始](#快速开始) · [启动参数](#启动参数) · [数据存储位置](#数据存储位置) · [键盘快捷键](#键盘快捷键) · [从 Gradio 界面迁移](#从-gradio-界面迁移) · [内置扩展](#内置扩展) · [安全与远程访问](#安全与远程访问) · [故障排查](#故障排查) · [兼容性说明](#兼容性说明)

## Remi WebUI 界面

React 单页应用（`webui/`）仅通过 [`/api/v2`](api.md) 和 WebSocket（实时进度与预览）与服务器通信，服务器不渲染 HTML。添加 `--api` 后，同一服务器同时提供兼容 A1111 的 `/sdapi/v1`（交互式文档位于 `/docs`）。

| 区域 / 页面 | 功能说明 |
| --- | --- |
| **整体框架与顶栏** | 左侧窄导航栏（手机为底部栏）、**模型栏**（界面预设、带自动识别 `Diffusers`/`GGUF`/`INT8-ConvRot`/`NVFP4`/`SVDQuant`/`FP8`/`Turbo`/`RGBA`/`Control` 徽章的 checkpoint、VAE/文本编码器、低精度扩散）、**Worker 状态胶囊**、固定 ⚡ 快捷设置、**模型网络**按钮、**命令面板**（`Ctrl/⌘+K`）、连接指示与**外观**菜单（浅色/深色/系统、密度、强调色、中英切换）。 |
| **生成** | 统一文生图 / 图生图视图，宽屏分三栏：**参数**（运行控件、**Recipes 配方**、一键**工作流建议**芯片、带语法高亮/补全/token 计数/样式与多模态 **提示词扩写 PUP** 的编辑器、按 `ModelCapability` 自动收纳的不适用扩展抽屉、仅看已修改筛选及逐项重置圆点）、**舞台**（实时预览、结果操作、模型感知**参考图槽位** `<image_1>`/`ref_image_0`/`ref_0`，以及图生图**图像编辑器**——含图层、蒙版、选区、压感与 **画布原地 Staging** 1–4 候选审阅）与**历史**（虚拟化缩略图条 + 支持缩放、平铺与 **RGBA 四色底板** `B` 的全屏查看器）。图片拖入提示词即可解析参数。 |
| **后期处理与图片信息** | **后期处理**：单图/批量/目录/视频放大与后处理（含前后对比滑块）。**图片信息**：查看 PNG/EXIF/文本块并一键发送到各页面。 |
| **图库** | 索引输出目录：搜索提示词/文件名/模型；按表单、目录、模型、**项目看板（Boards）**、日期、星标筛选；批量星标/加入看板/送入参考图/打包/删除；**两张对比**（像素滑块 + 结构化 **参数 Diff** 一键复制）；**资产血缘**抽屉；RGBA 底板切换；文件管理器定位；按最新排序时无需重载所有分页即可显示新输出。 |
| **模型网络** | 整页或抽屉（`Alt+N`）统一管理 LoRA/LyCORIS、嵌入、checkpoint、VAE 与文本编码器：目录树、预设兼容筛选、图片/视频预览、用户元数据编辑（激活词、推荐权重、checkpoint 首选 VAE/文本编码器）与刷新重扫。浏览器拒绝访问剪贴板时，复制由训练标签生成的随机提示词会提示错误。训练数值超出支持的范围时，不会显示在摘要中。 |
| **队列** | 实时预览、可拖拽/设优先级队列（可编辑、复制任务）、暂停/继续、可搜索历史、**非节点线性多阶段管线**（`提示词扩写 → 生成 → 精修 → 后处理`，自动复用上游缓存，并预览所选运行的缓存：**Run pipeline** 重跑已打开的运行，**New run** 以相同阶段另起新运行，**Run from stage N** 强制所选阶段及其之后的后缀跳过缓存——服务器未确认的缓存计数带 **Estimate** 前缀；在 Worker 池上运行的生成阶段有意不查询缓存）、**Recipes 配方**库，以及旧 Agent Scheduler / Prompt Queue 导入。连接中断期间发出的队列状态轮询不会清除重连后更新的进度。若全部预期主输出都失败，任务即失败；部分保存会保留可用输出并附带警告，永久任务也不会再重复排队——索引失败后，刷新输出可重新发现已写入输出文件夹的文件。另外，`GET /api/v2/queue/storage` 与 `queue.storage_pending` 标识的是存储故障后仍在重试终态数据库写入的任务，与推理无关。 |
| **设置** | 虚拟化可搜索列表（`已修改`/`未保存`/`已固定`筛选、A1111 `config.json` 导入导出）与服务器工具（重载界面、重启、卸/重载模型、内存权重、计算哈希、系统信息、许可证与 `THIRD-PARTY-NOTICES.txt`）。`config.json` 中类型/选项错误的值启动时重置并告警；超滑块范围的数字在 Remi 中按边界读取并保留原值。 |
| **扩展** | 启停/更新/卸载、**健康诊断（Diagnostics）**（`remi-extension.json` 兼容、耗时、hook/action 报错、Worker 状态）、可搜索索引（默认第三方 [Forge Neo 索引](https://github.com/eduardoabreu81/forge-neo-extensions)，安装前请自行核验）、git 网址安装与配置备份恢复。 |
| **工具页面** | 核心页面 **模型融合（Checkpoint Merger）**，以及扩展页面 **JoyCaption**（单图/目录反推）、**Prompt Workshop** 与 **JSON Builder**（画布排布 **MOSS-Image Layout**、**FLUX.3 BBox** 与 **Bria Fibo 2.0 VGL 2.0**（含 CC BY-NC 4.0 提示），支持字段编辑器、底图参考与文生图/图生图双向同步）。 |
| **提示词工具** | 位于每个提示词下方：可拖拽/调权标签块、快捷标签组、历史、收藏夹、可选翻译服务与 OpenAI 兼容“AI 撰写提示词”。未配置服务前不对外发送任何数据。 |

**批量生成中断后**，若未开启**保存被中断的图像**（`save_incomplete_images`），图库只保留已完成的图片、对应蒙版和生成参数。普通网格由保留的图片组成。启用网格自动保存后，同一张网格也会写入设置中指定的目录。提示词矩阵缺少组合时，默认会省略带标注的网格。开启**保存被中断的图像**后，若剩余图片仍能匹配行列标注，就会保留网格。例如，四种组合生成了三张时，2×2 网格会留出一个空位。

## Anima 集成

| 领域 | 内置能力 |
| --- | --- |
| 采样 | Beta57、Flow Euler、UniPC2、PC3、SPEED（实验性前段半分辨率；切换 sigma 在设置中调整）、ER SDE、Dynamic Shift |
| 引导 | NAG、Momentum Guidance、Skimmed CFG、SMC、CFG-Zero*、APG、TCFG、FDG、DCW、CNS、CFG 生效区间（按 `percent_to_sigma` 模型时间换算，窗口外无其他 hook 时跳过负向前向）、CLIP Modulation（默认首次下载固定 adapter + CLIP-L，支持本地文件） |
| 空间与多样性 | Regional Conditioning、FreeFuse 多 LoRA 路由、Artist Scheduled Mixer、DAVE（前段 DC 衰减）、Cross-Attention Boost |
| LoRA 与稳定性 | 分层权重、阶段调度、2B/2.9B/3.8B 跨深度重映射、提示词缩放、冲突解析器、Hires Guard、安全回退 |
| 加速与低比特 | Spectrum 预测、per-block `torch.compile`（从首次调用起使用符号尺寸：同一尺寸无论任务先后都使用同一计算图；快几个百分点；Anima 图像与 eager 略有差异，构图相同，相对 fp32 参考的精度也相同，因为编译后的内核对 bf16 逐元素运算的舍入方式不同）、`float8-e4m3fn (scaled)`、`int8 (ConvRot)`（CUDA 13 或 `--enable-triton-backend`，SM 8.0+） |

叠加实验性功能前请先阅读 [Remi Anima 生成与参数指南](../remi-anima-generation-guide.zh-CN.md)。

### Anima 2.9B 与 3.8B checkpoint

Remi 自动识别 2B（28 层）、2.9B（40 层）与 3.8B（52 层）DiT 深度；分层权重、阶段调度层号与 FreeFuse 采集层在更深模型上仍按 28 层布局填写。

| 模型 | 文件 | 预设 |
| --- | --- | --- |
| Anima 2B（preview、base、aesthetic、turbo） | checkpoint 放 `models/Stable-diffusion`；`qwen_image_vae` + `qwen_3_06b_base` 作 VAE / 文本编码器 | Anima 预设 |
| [Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) preview-v1 | 同上 | Anima-2.9B（Euler、SGM Uniform、30 步、CFG 4） |
| [Anima-3.8B](https://huggingface.co/lylogummy/Anima-3.8B) v1.1（bf16、[MXFP8](https://huggingface.co/kefallrain/Anima-3.8B-v1.1-MXFP8)、GGUF） | 同上，**另加 `qwen35_4b.safetensors`** 放 `models/text_encoder`（第三模块） | Anima-3.8B（Res Multistep、Beta、32 步、CFG 5） |
| Anima-3.8B v1（`Anima-3.8B.safetensors`）+ v1 progressive adapter | 同上，另加 `qwen35_4b` **与 `Anima-3.8B-expanded_adapter.safetensors`** 放 `models/text_encoder`（第四模块）；不选 adapter 时 v1 DiT 按普通 52 层 Anima 运行 | Anima-3.8B |

- **Anima-3.8B 语义连接器：** 原生利用 `qwen35_4b` FP8 隐状态（第 7/15/23/31 层）逐步重写文本条件；未选 `qwen35_4b` 会中止并报错。负面提示词默认仅走 Anima 自身编码器（可在 **设置 → Stable Diffusion → [Anima 3.8B] 负面提示词也使用语义连接器** 开启）；Regional/Artist 附加提示词仅走 Anima 编码器。
- **Anima-3.8B v1 progressive adapter：** 独立的 `Anima-3.8B-expanded_adapter.safetensors`（v1 的 quality anchor：混合 Qwen3.5 四层隐状态并交叉注意到 Anima 条件上，每步相同）作为 VAE / Text Encoder 模块与 v1 DiT 一起选用，按训练强度 1.0 运行（没有强度调节）。v1.1 自带连接器，与其同选时 adapter 会被忽略并给出警告；与 28 或 40 层模型同选时仍会套用并警告（它是在 52 层 DiT 上训练的）。
- **Anima-3.8B MXFP8 与 GGUF：** MXFP8 checkpoint（逐层 `comfy_quant`，连接器保持 bf16）在 Blackwell（RTX 50 / B200）上原生 MXFP8 矩阵乘，其他 GPU 与 CPU 上逐层反量化（MPS 无法转换 FP8 时经 CPU 反量化）。city96 ComfyUI-GGUF 布局（arch `cosmos`，含连接器）的 3.8B GGUF 与其他 GGUF checkpoint 一样加载；DiT 与文本编码器各自保留一份 LLM adapter。
- **LoRA 跨深度重映射：** 自动跨 28/40/52 层重映射并写入 infotext（`Lora remap: name: 28→40`）；可用 `<lora:name:1:src=40>` 手动指定来源深度。插入层策略在 **设置 → 附加网络 → 更深的 Anima 模型上的 LoRA：插入块** 配置（默认 `copy` 或 `skip`）。无法套用的 LoRA 会记入任务警告；LLM adapter LoRA 会同步至 3.8B 连接器。
- **Anima 控制：** ControlNet 列表仅保留 Anima 兼容的 ControlNet-LLLite（支持跨深度重映射）与 **Control-LoRA**（如 [Anima-Control-Pose](https://huggingface.co/Claquasse/Anima-Control-Pose)，`anima_pose_preview2.safetensors` 放 `models/ControlNet`，非商业权重）。需黑底细骨架（含脸/手部点），1024 px 左右权重 1.0–1.5 效果最佳（配套 LoRA 全程以 1.0 生效）。**参考控制 LoRA** [Anima Scribble+Canny Variable Control LoRA](https://huggingface.co/CabalResearch/Anima-Canny-Scribble-Adjustable-Control-LoRA) 也放在 `models/ControlNet`：单元的控制图（canny、涂鸦或二者混合）作为参考帧叠加，权重按 Cosmos-Reference 的 `kv_gating` 控制其注意力（1.0 为训练设定，低于 1 更弱，最高 3 更强）；其 LoRA 以 1.0 生效。不要再在提示词中把它当作 LoRA 加载。

### DiT 模型家族、ControlNet-Union 与推理加速

- **`Fun-Controlnet-Union`（`DiTControlPatch`）：** 单文件零门控 `control_blocks` 支持 **Qwen-Image-2.1-Fun-Controlnet-Union**（16 层偶数层、64/129 通道）与 **Z-Image-Turbo-Fun-Controlnet-Union**（16/33 通道），按加载模型自动过滤。图生图中，union 单元会在该任务内关闭 Qwen-Image-2.1 的 **Enable Reference**，任务会注明这一点：把图生图的图像作为编辑参考时，任务变成对该图的编辑，控制图与局部重绘提示词都无法引导它（VideoX-Fun 的控制流程从不把该图交给文本编码器）。局部重绘中，没有自己图像且预处理器为 **None** 的 union 单元按 VideoX-Fun 的纯局部重绘处理：只用遮罩后的图像与遮罩，不用控制图（以前它把整张图生图图像当作控制图，蒙版区域会画回原来的内容）；要加控制图，请给单元提供自己的图像。union 单元按 VideoX-Fun 的方式读取局部重绘蒙版：以 0.5 为界二值化，再不经混合缩到潜空间网格，因此蒙版边缘不落在 8 像素网格上时，模型不会再收到一列标为保留、像素却已被灰色填充的输入。不做局部重绘时，Z-Image 2.x 的 union 单元在局部重绘通道里放入整张被遮罩的中灰图像，与 VideoX-Fun 的 Z-Image 控制示例和 ComfyUI 一致（以前这些通道为零，这不是模型训练时见过的输入；现在单元的输入与 VideoX-Fun 一致）。选用同一模型文件的多个单元共用一份权重（各自保留自己的权重、起止步），第二个单元不会再加载一次，也不会在内存中再占一份。
- **Qwen-Image-Edit 2509 与 2511：** 文件名包含 `qwen` 与 `edit` 的单文件（Comfy-Org bf16 / FP8 / fp8mixed、GGUF、Nunchaku SVDQuant、lightx2v 的 FP8 Lightning 融合模型），模块选 `qwen_2.5_vl_7b` + `qwen_image_vae`；或 Diffusers 目录 `Qwen/Qwen-Image-Edit-2509` / `Qwen/Qwen-Image-Edit-2511`，无需模块。图生图的图片是 Picture 1，ImageStitch 可再加最多两张，2509 与 2511 相同。提示词（"Picture 1: …"）、图片尺寸（文本编码器 384×384 像素面积，参考潜变量 1024×1024 面积）、负面提示词（同样看到这些图）以及 CFG > 1 时的 true-CFG 缩放都与 diffusers 的 `QwenImageEditPlusPipeline` 一致。在 1024×1024、相同噪声与调度下，在我们的基准种子上，Remi（加载目录）的图与该管线的平均差为 0.6 到 2.4 级（满 255；2509 与 2511；1、8、40 步；CFG 1 与 4），与文本编码器按 Remi 的方式以 float32 运行的该管线相比为 0.5 到 2.2 级；Comfy-Org 的 FP8 文件、GGUF Q8、lightx2v 融合模型与 Nunchaku 文件与 Remi 的 bf16 结果相差 0.5 到 4.7 级。有些种子处在微小差异就会改变构图的位置，diffusers 自身亦然（其提示词改用 float32 编码时，这些图变化 15 到 42 级）：在我们的 768×768 测试中，两者在部分种子上取景较近、在另一些种子上较远，在其中一个种子上取景相反。三张图是否都出现在结果里取决于提示词和种子，diffusers 与 Remi 相同：面包店作为 Picture 1、使用 8 步 LoRA 时，两者在我们的基准种子上都只返回面包店，在随后两个种子上都返回手捧茶壶的女子（2509 与 2511）；在 2511 的八个种子上，两者都在一些种子上让她站在面包店前、在另一些种子上让她站在店内，其中两个种子上两者的选择不同。2511 与 ComfyUI、diffusers 一样以时间步 0 嵌入参考图：Remi 依据 Comfy-Org 与 GGUF 文件中的 `__index_timestep_zero__` 键识别它（这样的文件无论文件名如何都按编辑模型加载），或依据 Nunchaku 文件元数据、目录配置中的 `zero_cond_t`，否则依据文件名中的 `2511`。**设置 → [Qwen-Image-Edit] 参考图时间步** 可为任一编辑模型文件改写这一选择。**设置 → [Qwen-Image] Shift 偏移** 是 ComfyUI 模型采样所用的 μ（sigma 按 e^μ 偏移）；默认 1.15（e^1.15 ≈ 3.16）接近 Lightning LoRA 的调度（shift 3，μ = ln 3 ≈ 1.10）。Qwen-Image 文生图同样与 diffusers 的 `QwenImagePipeline` 一致（rope 位置、true-CFG 缩放）：1024×1024 与 1328×1328 下三个种子相差 0.9 到 6.0 级（1 与 20 步，CFG 1 与 4）。推荐参数：40 步、CFG 4；使用 8 步 [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) 或其融合模型时 8 步、CFG 1。
- **Z-Image 与 ERNIE-Image：** Diffusers/分片目录加载、敏感层量化保护、跨步文本/RoPE 缓存、per-block `torch.compile` 与 Spectrum 接缝。
- **Bria FIBO 与 Fibo-Edit（v1）：** FIBO 1.0、FIBO 1.5、Fibo-lite、Fibo-Edit 1.0 与 Fibo-Edit 1.5（base、Turbo）可从 Diffusers 目录或单文件加载。按权重本身（bf16/fp16）识别版本，与文件名无关；FP8 与 GGUF 文件按文件名识别。开启 **[FIBO Edit] Enable Reference** 时，Fibo-Edit 编辑图生图的图片（可带重绘蒙版）；Fibo-Edit 1.5 另可接收最多 4 张 ImageStitch 参考图，Fibo-Edit 1.0 只接收一张 *（权重为 CC BY-NC 4.0 非商业许可）*。
- **Stable Diffusion 3 / 3.5：** SD 3.5 Large、Large Turbo、3.5 Medium 与 SD3 Medium 可从单文件（官方单文件含 DiT 与 VAE，Comfy-Org 的还内置文本编码器）、Diffusers 文件夹、FP8（scaled）与 GGUF 加载。不含文本编码器的文件需在 **VAE / Text Encoder** 中选择 `clip_l` 与 `clip_g`；`t5xxl`（fp16 或 fp8）可选，不选时其 token 以零填充，与模型训练时去掉文本编码器的方式一致（Diffusers 亦然）。按权重识别版本（Large Turbo 按 `modelspec.architecture` 或文件名），并按模型卡给出建议：Large 28 步 CFG 3.5、Medium 40 步 CFG 4.5、Large Turbo 4 步 CFG 1、SD3 Medium 28 步 CFG 7，shift 均为 3（**SD3** 预设为 Euler / SGM Uniform、28 步、CFG 3.5；未给出 `distilled_cfg_scale` 的 `/sdapi/v1` 请求同样使用 shift 3）。开启 **[SD 3.5 Medium] Enable Skip Layer Guidance** 且 CFG 大于 1 时，SD 3.5 Medium 使用 Stability 的 Skip Layer Guidance（第 7-9 块、强度 2.5、前 1-20 % 步数）。图生图时，shift 3 的调度比 SD 1.5 / SDXL 更久地保留输入图：**重绘幅度** 0.8 从 sigma 0.93 开始，仍保留照片的构图与色彩（Diffusers 的 `StableDiffusion3Img2ImgPipeline` 亦然），0.9 开始重新布局画面，0.95 才改变画风（在 SD 3.5 Medium 上实测）。支持 Diffusers / PEFT、OneTrainer、ai-toolkit 与 LyCORIS 格式的 LoRA，包括其文本编码器部分 *（Stability AI Community License：年收入低于 100 万美元可免费使用）*。
- **Krea 2 参考图：** 开启 **[Krea2] Enable Reference** 后，img2img 图像和 ImageStitch 参考图按 [comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit) v2 节点的方式加入序列（`Krea2 ref boost`、位置、适配、grounding）。编辑时请加载 Edit LoRA（Krea 2 General Edit 或 Identity Edit）：没有它，Krea 2 Turbo 会照搬参考图而忽略指令，在 ComfyUI 中使用这些节点也是如此。
- **MOSS-Image / Kromoss 参考图与控制：** **设置 → [Moss-Image] Reference Method** 决定参考图如何进入 DiT：`Disable`（默认）、`ai-toolkit`（Qwen3.5 视觉 token + VAE 参考潜变量；Edit-HQ v3/v5）、`Moss-Image-Edit`（仅 VAE 参考潜变量，因此也可配合较小的文本编码器）或 `Vision Only`（仅 Qwen3.5 视觉、无 VAE 潜变量；CharRef）。视觉模式需要 Qwen3.5-9B 视觉权重；**[Moss-Image] Vision Size** 是送入它的参考图最长边（默认 384 = Edit-HQ v3 / ai-toolkit；512 = Edit-HQ v5 / CharRef）。**[Moss-Image] Reference Strength** 对生成行分配给参考键的注意力做对数缩放：1 为中性的快速路径（完全不加偏置），小于 1 放宽布局锁定，大于 1 加强身份锁定，0 会大幅降低生成行对参考键的注意力（对数偏置下限按 1e-4 计算，并非硬遮罩）。**[Moss-Image] Cache Reference KV**（默认开启）每次生成只预计算一次参考 K/V；关闭则运行完整联合自注意力，可能改变语义——部分 Edit/CharRef LoRA 正是以那种方式训练的。**[Moss-Image] Pass Vision to Negative Prompt**（仅视觉模式且实际编码负向分支时，通常是 CFG > 1）确实把参考图编码进负面提示词，使 CFG 推动编辑差值而非推离主体。官方 Color/Depth Control（`moss_image_color_depth_control.safetensors`）以 ControlNet 单元形式走加宽的 concat 路径（`video_embedder` 增加 256 个输入通道）加载。
- **Bria Fibo 2.0 与 MOSS-Image / Kromoss：** Fibo 2.0 集成 VGL 2.0（JSON Builder/PUP）与 4 步 Edit Turbo 建议 *（权重为 CC BY-NC 4.0 非商业许可）*；MOSS-Image/Kromoss 内置 Layout JSON 与 8 步 DMD2 LoRA 建议（`steps=8, cfg=1.0`）。
- **SVDQuant（Nunchaku）：** 4 位 `svdq-int4_*` / `svdq-fp4_*` 的 Flux.1、Qwen-Image 与 Z-Image checkpoint（以 `--nunchaku` 启动）。FP4 文件需要 RTX 50 系列或 RTX PRO 6000 Blackwell GPU（sm_120/121），其他 NVIDIA GPU 使用 INT4 文件，用错的文件会被点名拒绝（任务的错误信息会说明原因；`/sdapi/v1` 以 `422` 返回原因）。RTX 50 系列请使用 FP4 文件：INT4 Flux 文件在其上会被拒绝（Nunchaku 的 Flux 引擎不接受），INT4 Z-Image / Qwen-Image 文件可以运行但更慢（RTX PRO 6000：Z-Image 1.7 而非 9.4 it/s，Qwen-Image 1.73 而非 1.01 s/it）。Nunchaku 内核每次运行都以不同顺序累加每层的一部分，因此以前同一种子每次会得到略有不同的图；**设置 → Nunchaku → 可复现结果**（默认 **Auto**）对 Z-Image 和 Qwen-Image 改为固定顺序累加，Qwen-Image 每步最多慢约 9%（L4、INT4：4.93 → 5.25 s/it；RTX PRO 6000、FP4：0.93 → 1.01 s/it），Z-Image 的差异在运行间波动范围内；选 **Off** 可换取极限速度。Flux 在 Nunchaku 的 Python Transformer 上可复现，LoRA、Kontext、ControlNet、CPU 卸载与缓存照常可用（**使用锁页内存**与 **常驻 GPU 的块数** 也对其生效）。Auto 在它更快之处使用它，即开启 **CPU 卸载** 并 **使用锁页内存** 时（L4、INT4、1024²：单步 836 ms，C++ 引擎为 1277 ms，C++ 引擎本身不提供锁页内存选项；经 WebUI 20 步：0.81 对 1.24 至 1.28 s/it）；其余情况 Auto 让 Flux 保留 C++ 引擎，其累加无法控制，因此 Flux 多次运行之间有细微差异。选 **On** 时处处使用 Python Transformer，在其余情况下代价更高（1024² 单步，模型常驻 GPU：L4、INT4 689 → 807 ms，经 WebUI 0.685 → 0.769 s/it；RTX PRO 6000、FP4 131 → 150 ms；从普通内存 CPU 卸载：L4 1277 → 1558 ms，RTX PRO 6000 0.228 → 0.292 s/it）。信息文本中的 `Nunchaku` 一项注明实际所用：`C++ engine`、`Python (repeatable)` 或 `Python`。SVDQuant Qwen-Image 的输出与 Nunchaku 自己的管线一致：同一固定输入下，Remi 的 Transformer 与 bf16 模型的差距不大于 Nunchaku 的。普通 SVDQuant Qwen-Image 文件上的 LoRA 以完整强度作用于注意力的 q / k / v 层（此前这些层只得到三分之一）。Qwen-Image-Lightning LoRA 用于普通文件时，与加载该 LoRA 的 bf16 模型的接近程度现已与 Nunchaku 预先融合的 Lightning 文件（`svdq-*_r32-qwen-image-lightningv1.0-4steps`）相当：A100、INT4、4 步，首步误差 0.25 对 0.24，各取六次运行平均（修复前在 L4 上为 0.28 对 0.23）。
- **Spectrum 与 Apple Silicon MPS：** Spectrum 在跳过的步数上预测模型输出，因此图像接近但不等同于关闭时的结果：默认 10 步预热（Anima base，30 步，CFG 4，A100）约快 1.35 倍，PSNR 23-26 dB，姿势、服装与构图不变（衣领或发饰等细节可能变化）；更少的预热步数（上游的 6 步）约快 1.44 倍，但会改变姿势与服装（12-19 dB）。除默认 **Chebyshev** 外提供 **TaylorSeer** 与 **MagCache**；内置有界 MPS 反量化权重缓存（`backend/operations_mixed_precision.py`）与统一内存预算感知（`backend/memory_management.py`）。运行 `python tools/perf/bench_inference.py --synthetic`（或对运行中的服务使用 `--real`）运行基准，`--help` 列出全部选项。
- **FLUX.1 Fill、Depth 与 Canny [dev]：** 这些 FLUX.1 [dev] 模型在噪声旁接收额外的 latent 通道（`backend/nn/flux_tools.py`）。**Fill** 对图生图“局部重绘”的图片与蒙版重绘（重绘幅度 1.0；官方配置为蒸馏 CFG 30、50 步）；扩图时把缩放模式设为**调整大小并填充**，并调大宽度 / 高度：新增的边框会并入蒙版（无论是否手绘蒙版；*重绘非蒙版内容* 会把两者一起反转），由 Fill 绘制新区域。通过 API 可发送同样的 `resize_mode: 2`，或发送四周已填充的图片并用蒙版覆盖新增边框（`init_images` + `mask`）。**Depth** 与 **Canny**（完整模型，或 FLUX.1 [dev] 加 `<lora:flux1-depth-dev-lora:0.85>` / `<lora:flux1-canny-dev-lora:0.85>`）从 Model 为 **None** 的 ControlNet 单元获取控制图：选择 `depth_anything_v2` 或 `canny` 预处理器，已有控制图时选预处理器 **None**。该单元的控制权重和引导介入/终止步数不起作用。若加载的模型不接收控制图（FLUX.1 [dev] 未加 LoRA），该单元会被跳过：生成信息中不再出现它的 `ControlNet N` 条目，并有一条提示（`/api/v2/jobs` 任务的 `warnings` 中也有）说明应加载什么。官方配置：Depth 蒸馏 CFG 10、30 步，Canny 30、50 步；蒸馏 CFG 偏差过大时生成信息会给出提示。支持单文件、GGUF 与 Diffusers 目录（BFL 的 `FLUX.1-Fill-dev` / `-Depth-dev` / `-Canny-dev` 仓库，或其中的 `transformer` 目录），目录与对应单文件出图一致；Nunchaku SVDQ FLUX.1 [dev] 也可加 Depth / Canny LoRA *（FLUX.1 [dev] 非商业许可）*。
- **Spectrum 与 Apple Silicon MPS：** 除默认 **Chebyshev** 外提供 **TaylorSeer** 与 **MagCache**；内置有界 MPS 反量化权重缓存（`backend/operations_mixed_precision.py`）与统一内存预算感知（`backend/memory_management.py`）。运行 `python tools/perf/bench_inference.py --synthetic`（或对运行中的服务使用 `--real`）运行基准，`--help` 列出全部选项。

## 快速开始

### 环境要求

- [Git](https://git-scm.com/downloads)
- [Python 3.13](https://www.python.org/downloads/) 或 [uv](https://docs.astral.sh/uv/)
- 受支持的 PyTorch 设备（NVIDIA GPU 测试最充分；Apple Silicon 支持 MPS）
- 网页界面需要：[Node.js](https://nodejs.org/) 22.18+ 或 24.11+（每次更新后构建一次，见[网页界面的构建](#网页界面的构建)）。优先使用已安装的 pnpm，否则通过 Node.js 24 及更早版本自带的 Corepack 或 `npx` 运行。
- 可选：用于视频导出的 [FFmpeg](https://ffmpeg.org/)

### 安装与运行

```bash
git clone --branch v0.1.0 https://github.com/beautifulrem/forge-neo-remi.git forge-neo-remi
cd forge-neo-remi
```

请使用[最新正式版](https://github.com/beautifulrem/forge-neo-remi/releases/latest)的标签（上面的 `v0.1.0` 只是示例）；Nightly 预发布版和开发分支（`remi`）见[更新与回滚](#更新与回滚)。

- **Windows：** 运行 `webui-user.bat`（在其中设置 `COMMANDLINE_ARGS`，或写入 Git 忽略的 `webui.settings.bat`；`webui.bat` 在 `webui-user.bat` 之后加载它，其中设置的 `COMMANDLINE_ARGS` 会替换 `webui-user.bat` 里的值）。如需使用 `uv`，先运行 `uv venv venv --python 3.13 --seed`，再在 `COMMANDLINE_ARGS` 添加 `--uv`。
- **Linux / macOS：** 运行 `./webui.sh`（优先 `python3.13`，否则自动用 `uv`；macOS 从 PyPI 安装原生 `torch`/`torchvision`）。个人配置写在 Git 忽略的 `webui.settings.sh`：

```bash
export PYTHON="/path/to/python3.13"
export COMMANDLINE_ARGS="--uv"
# export TORCH_COMMAND="pip install torch torchvision"
```

首次启动会自动安装依赖、构建 `webui/dist` 并输出 `Running on local URL:  http://127.0.0.1:7860/`（加 `--autolaunch` 自动打开浏览器）。把模型放进 `models/` 对应子目录（`Stable-diffusion`、`VAE`、`text_encoder`、`Lora` 等），在**模型网络**（`Alt+N`）点击刷新即可。平台系统包参考上游 [Unix 安装说明](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Unix)。

### 网页界面的构建

`launch.py` 在 `webui/dist` 缺失或源码更新时自动执行 `pnpm install --frozen-lockfile && pnpm build`（依次尝试 `pnpm`、Corepack、`npx pnpm@12`）。无 Node.js 时会沿用已有构建并给出过期警告，或仅启动 API 并在浏览器显示构建说明。可在其他机器构建后直接复制静态目录 `webui/dist`：

```bash
cd webui && pnpm install --frozen-lockfile && pnpm build
```

通过 `REMI_SKIP_WEBUI_BUILD=1`（`0`/`false`/`no`/`off`/空值不关闭）、`--skip-install` 或 `--skip-prepare-environment` 可跳过自动构建。

### Docker（NVIDIA 或 AMD GPU）

从仓库根目录构建（Node 阶段编译 `webui/dist`；运行镜像含 Python 3.13、启动器 PyTorch 版本，不含 Gradio）。全部数据存放在卷 `/home/remi/data`，入口脚本将 `REMI_DATA_DIR` 作为 `--data-dir` 传入（`launch.py` 本身不读取 `REMI_DATA_DIR`）。详见 [docker/README.md](../../docker/README.md)。

```bash
# NVIDIA
docker build --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile -t remi-webui .
docker run --gpus all -p 127.0.0.1:7860:7860 -v remi-data:/home/remi/data remi-webui
# AMD (ROCm)
docker build --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile.rocm -t remi-webui-rocm .
docker run --device /dev/kfd --device /dev/dri --group-add video -p 127.0.0.1:7860:7860 -v remi-data:/home/remi/data remi-webui-rocm
```

容器默认无登录且监听 `0.0.0.0`，因此上述命令仅绑定 `127.0.0.1`。对外访问请配置 `--auth-file`（见 [docker/README.md](../../docker/README.md#run)）并阅读[安全与远程访问](#安全与远程访问)。因启用了 `--listen`，界面禁止安装扩展：将扩展放入卷的 `extensions/` 目录重启容器，或在启用登录的同时添加 `--enable-insecure-extension-access`。

### 首次 Anima 生成建议

在模型栏选中 Anima checkpoint、文本编码器与 VAE，打开 **Anima Remi 预设** 应用 **Official Base/Aesthetic — Safe (Recommended)**（`ER SDE`、36 步、CFG 4.5）；Turbo 模型选 **Official Turbo**（`Euler`、10 步、CFG 1）或 **Turbo + NAG**。先生成干净基线，再固定 seed 逐项叠加高级功能。

## 启动参数

参数写入 `COMMANDLINE_ARGS` 或直接传给 `python launch.py`。运行 `python launch.py --help` 查看完整参数列表（含 `--agent-scheduler-sqlite-file`、`--controlnet-loglevel`、`--lora-dir` 等扩展参数）。

**服务器与访问**

| 参数 | 用途 |
| --- | --- |
| `--port N` | 监听端口（默认从 7860 起第一个空闲端口；`--nowebui` 为 7861） |
| `--listen` / `--server-name HOST` | 监听所有网卡（`0.0.0.0`）或指定地址/主机名 |
| `--subpath /sd` | 反向代理子路径前缀（代理是否剥离前缀均可） |
| `--forwarded-allow-ips 127.0.0.1` | 信任的代理 IP/网段（逗号分隔），用于 `X-Forwarded-For` / `X-Forwarded-Proto`，以及同源检查中的 `X-Forwarded-Host` / `Forwarded: host=` / `X-Forwarded-Port` |
| `--tls-keyfile KEY --tls-certfile CERT` | 启用 HTTPS（会话 cookie 标记 `Secure`） |
| `--auth user:pass[,…]` / `--auth-file PATH` | 为界面、`/api/v2`、文件与 WebSocket 启用登录（替代 `--gradio-auth*`） |
| `--source-url URL` | AGPL-3.0 第 13 条源码链接，显示于登录页与设置（环境变量回退 `REMI_SOURCE_URL`；修改版对外部署请设置，见 [licensing.md](licensing.md)） |
| `--api` / `--api-auth user:pass[,…]` | 启用兼容 A1111 的 `/sdapi/v1` 及可选 HTTP Basic 认证 |
| `--api-no-auth-on-localhost` | 启用 `--auth` 且未设 `--api-auth` 时，放行本机直连的 `/sdapi/v1` 与扩展 API |
| `--nowebui` | 仅启动 API（`/api/v2`、`/sdapi/v1`），默认端口 7861 |
| `--cors-allow-origins URLS`、`--cors-allow-origins-regex RE` | 放行跨域浏览器前端或本机监听时的额外主机名 |
| `--enable-insecure-extension-access` | 网络监听时允许从界面安装/更新扩展 |
| `--hide-ui-dir-config` | 隐藏服务器路径输入/设置、“在文件夹中显示”、空粘贴读 `params.txt` 与队列导入路径 |
| `--freeze-settings`、`--freeze-settings-in-sections`、`--freeze-specific-settings` | 设置只读 |
| `--autolaunch` / `--ngrok TOKEN` / `--timeout-keep-alive N` / `--api-server-stop` | 自动开浏览器 / ngrok 隧道 / keep-alive 秒数 / 启用 `/sdapi/v1/server-kill\|restart\|stop` |

**路径、安装、模型与 Worker**

| 参数 | 作用 |
| --- | --- |
| `--data-dir PATH` | 用户数据根目录：设置、样式、输出、扩展、`models/` 与 `remi-data/` |
| `--model-ref PATH` / `--ckpt-dirs PATH` | 集中模型目录 / 可重复的额外 checkpoint 目录 |
| `--forge-ref-a1111-home` / `--forge-ref-comfy-home` / `--forge-ref-comfy-yaml` | 复用 A1111/ComfyUI 模型目录或 `extra_model_paths.yaml` |
| `--uv`、`--uv-symlink`、`--uv-local-cache` | 使用 `uv` 安装 Python 依赖 |
| `--skip-install`、`--skip-prepare-environment` | 跳过依赖安装与前端构建 |
| `--sage` / `--flash` | 安装可选 attention 后端（原生 PyTorch attention 通常最兼容） |
| `--sparge` | 安装 RadialAttention 扩展所需的内核 SpargeAttn（`spas_sage_attn`）：Windows 使用预编译 wheel，Linux 从源码编译（需要 CUDA toolkit 的 `nvcc`）；`SPARGE_PACKAGE` 可指定其他 wheel |
| `--nunchaku` | 安装 [Nunchaku](https://huggingface.co/tonera/vitoom-nunchaku)，用于 SVDQuant checkpoint。其 wheel 只针对 CUDA 13.0 版 PyTorch 构建（NVIDIA 驱动 580+、CPython 3.11–3.13、Linux x86_64 与 Windows）；驱动低于 580 时启动器安装的 cu126 版 PyTorch 没有对应构建，此时启动器跳过安装并说明需要改什么：先升级驱动，再用 `--reinstall-torch --nunchaku` 重新启动。`NUNCHAKU_PACKAGE` 可指定其他 wheel |
| `--disable-extra-extensions` / `--disable-all-extensions` | 禁用用户扩展或全部扩展 |
| `--disable-preset sd xl …` / `--sort-preset` | 隐藏指定界面预设 / 按字母排序预设 |
| `--force-w4a8` / `--use-ck-attention` / `--enable-triton-backend` / `--pynvml` | `convrot_w4a4` 按 `w4a8` 加载 / Comfy-Kitchen attention / Triton 内核 / NVML 显存读取 |
| `--worker-process` | 在独立的 Forge Worker 子进程（`SubprocessWorker`）中执行队列任务：子进程在首个任务时才启动，生成中崩溃不会拖垮服务器。点击跳过可继续处理下一批。启用 `interrupt_after_current` 时，首次中断会等当前批次完成，再次中断会立即停止。`--worker-gpus` 也支持这两项操作 |
| `--worker-gpus 0,1` | 在 `WorkerPool` 中按 GPU 索引各启动一个 Forge Worker 子进程并执行任务；空条目（`0,,1`、`,0`）与非法标识会在启动时拒绝，重复的数字索引会去重（`0,00` 只算一个 Worker），不可用的设备会使该 Worker 子进程启动失败——这是启动期检查，并非对硬件实测的保证 |
| `--worker-mlx` | 启用可选 Apple Silicon MLX / `mflux` Sidecar Worker（需要 `mflux-generate` 命令在 PATH 上——仅安装 Python 包不够，`GET /api/v2/workers` 会如实报告不可用）；任务通过 `POST /api/v2/jobs` 的 `"mlx_model": "schnell"` 或 `"dev"` 显式选择（仅支持基础 txt2img 字段，绝不会自动改路由），Sidecar 不可用时返回 409，已入队的 `mlx_model` 任务在其消失时失败而非回落到 Forge |

无命令行参数时可用环境变量 `REMI_WORKER_PROCESS=1`、`REMI_WORKER_GPUS=0,1`、`REMI_WORKER_MLX=1`。在 Apple Silicon 上，`REMI_MPS_DEQUANT_CACHE_MB` 设置反量化权重缓存上限（MiB，`0` 关闭；默认取剩余统一内存扣除推理预留与 512 MiB 后的 1/4，上限 2 GiB）。

**低显存与可复现的图像。** `--lowvram` 会把扩散模型尽量放进显存，其余部分在每一步从内存流式传入；`--reserve-vram GB` 预留相应显存不用。能放进多少不会改变图像：流式传入的层与常驻显存的层计算结果完全相同，LoRA 也一样。但 `--lowvram` 会把文本编码器（CLIP、T5）移到 CPU 上运行，条件向量会略有不同，因此与不加该参数时的图像略有差异；加上 `--text-enc-device cuda:0` 让文本编码器留在 GPU 上后，只能部分装入显存的模型与完全装入时生成的图像相同。

**已变更的参数。** 移除的 Gradio 参数会直接拒绝启动：请将 `--gradio-auth` / `--gradio-auth-path` 换为 `--auth` / `--auth-file`，删除 `--gradio-debug`、`--gradio-allowed-path` 与 `--no-gradio-queue`。`--share` 仅输出警告（请改用 `--listen`、反向代理或 `--ngrok`）。`--use-textbox-seed`、`--ui-config-file`（不再读取 `ui-config.json`）、`--api-log`、`--ngrok-region` 与 `--add-stop-route` 不再起作用。`--theme light|dark|system` 设置初始浏览器主题（URL `?__theme=light` 优先）。`--agent-scheduler-sqlite-file` 指定旧 Agent Scheduler 数据库路径。安装 attention 后端前请参考上游[额外安装说明](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations)。

## 数据存储位置

路径均相对于 `--data-dir`（默认安装目录）：

| 内容 | 位置 |
| --- | --- |
| 设置与样式 | `config.json`（`--ui-settings-file`）、`styles.csv`、`user.css`、`notification.mp3`（缺失时回退安装目录） |
| 输出与模型 | `output/{txt2img,img2img,extras}-images`、`models/`（或 `--model-ref`） |
| 扩展与备份 | `extensions/`、`config_states/`（旧安装目录备份仍可恢复）、`extension-data/`（内置扩展预设与模板） |
| **Remi 数据**（`remi-data/`） | `jobs.db`（队列、历史、管线）、`files.db`（索引、星标、看板、血缘）、`recipes.db`、`prompt-tools.db`、`uploads/` 与 `outputs/`（超过 `remi_upload_retention_days` 自动清理，排队/加星/看板内项保留）、`thumbs/`、`networks/`、`secret.key` 与 `revoked-sessions.json`（仅在使用 `--auth` / `--auth-file` 时） |
| 浏览器本地 | 表单草稿、主题、语言、栏宽（生成菜单“重置所有参数”可恢复默认） |

迁移安装或 Docker 卷时请保留 `remi-data/`；删除它会清空队列/历史/星标/看板与提示词历史，不影响 `output/` 中的图片。

## 更新与回滚

Remi 通过三个渠道发布，检出哪个分支或标签就使用哪个渠道。当前版本会在启动时打印，并显示在**设置 → 服务器与模型**中（例如 `0.1.0 (alpha), stable 1a2b3c4d5`）。

| 渠道 | 检出 | 说明 |
| --- | --- | --- |
| **稳定版**（推荐） | 正式版标签 `vX.Y.Z` | 最新的正式版（见 [Releases](https://github.com/beautifulrem/forge-neo-remi/releases/latest) 和 [CHANGELOG](../../CHANGELOG.md)）。每个正式版都在通过包括 Windows 在内的全部检查后才会发布。阶段标为 *alpha* 期间，版本之间仍可能有较大变化。 |
| **Nightly** | 预发布标签 `vX.Y.Z-nightly.N` | `remi` 分支顶端提交在检查通过后发布的预发布版；同一时间只保留当前一个，且不会成为 GitHub 的 Latest release。用于在正式版之前试用修复。 |
| **开发版** | `remi` 分支 | 每个提交合入后即可用。 |

```bash
# 跟随正式版（已有 remi 检出也可以这样切换）
git fetch origin --tags
git switch --detach v0.1.0                   # 换成你想要的正式版标签，见 Releases
# 以后更新：再次 fetch，然后切换到更新的标签

# 试用 Nightly：把 NIGHTLY_TAG 换成 Releases 页上的当前 Nightly 标签
# git switch --detach NIGHTLY_TAG
git switch --detach v0.1.0

# 跟随开发版
git switch remi && git pull
```

**数据快照。** `remi-data/remi-version.json` 记录上一次打开数据的 Remi 版本。另一个版本启动时（更新、切换渠道、回滚），Remi 会先把 `jobs.db`、`files.db`、`recipes.db`、`prompt-tools.db` 和 `config.json` 复制到 `remi-data/backups/<时间>-<原版本>-to-<新版本>/`（保留最新三个），再按需迁移数据。输出图片、模型和扩展不会被复制。比数据布局更旧的 Remi 会给出提示并停止，而不是写入数据（设置 `REMI_ALLOW_NEWER_DATA=1` 可强制启动）。列出备份和轮换备份时会跳过无法读取或格式错误的清单，并保留相应目录。

**从 v0.1.0 回滚到 v0.0.1。** 先停止 Remi。保留 v0.1.0 代码，用它列出快照并恢复升级前的数据。将 `NAME` 替换为列表中从 `0.0.1` 升到 `0.1.0` 时保存的快照名。恢复成功后再切回旧版并启动。

```bash
# Windows 用户将下方的 venv/bin/python 替换为 venv\Scripts\python.exe
venv/bin/python -m remi.data_version list
venv/bin/python -m remi.data_version restore NAME
git switch --detach v0.0.1
```

如果启动时指定了 `--data-dir` 或 `--ui-settings-file`，请在 `list` 和 `restore` 前传入相同参数。`restore` 会先备份当前数据，随后将任务、图库索引、配方、提示词和设置恢复到升级前的状态。输出文件保留在磁盘上。如需保留升级后新增的记录，请另外保存恢复前的快照，避免后续轮换将其删除。

**Docker**：镜像由你的检出构建，按上面的方法切换渠道或版本后重新构建即可（[docker/README.md](../../docker/README.md)）。

## 键盘快捷键

`Ctrl/⌘+K` 打开命令面板；非输入状态下按 `?` 查看全局（或图像编辑器）快捷键列表。

| 场景 | 按键 |
| --- | --- |
| 全局 | `Ctrl/⌘+K` 命令面板 · `?` 快捷键 · `Alt+N` 模型网络抽屉 |
| 生成 | `Ctrl/⌘+Enter` 生成（运行中中止并重生成）· `Ctrl/⌘+Shift+Enter` 加入队列 · `Alt+Enter` 跳过 · `Esc` 中止 · `←`/`→` 选图、`Enter` 打开、`Delete` 移除 |
| 提示词编辑器 | `Ctrl/⌘+↑`/`↓` 调权 · `Alt+←`/`→` 移动标签 · `Tab`/`Enter` 接受补全 · `Ctrl/⌘+Z` 撤销 · `Ctrl+Y`/`⌘⇧Z` 重做 |
| 图像编辑器 | `B` 画笔 · `E` 橡皮 · `G` 填充 · `M` 矩形 · `L` 套索 · `I` 取色 · `H` 抓手 · `[`/`]` 笔刷大小 · `W`/`A`/`S`+滚轮 大小/透明度/柔度 · 按住 `Shift` 擦除 · `Ctrl/⌘+I` 反选蒙版 · `R`/`0` 适应 · `1` 100% · `+`/`−` 缩放 · `F` 最大化 · `空格`/右键 平移 · 暂存候选：`←`/`→`、`Enter`、`Esc` |
| 查看器 / 图库 | 查看器：`←`/`→`、`Home`/`End`、`+`/`−`/`0`/`1`、`S` 下载、`T` 平铺、`B` RGBA 底板、`Esc` · 图库：方向键、`Enter`、`空格` 多选、`F` 星标、`Ctrl/⌘+A`、`Delete` |
| 网络 / 队列 / 后期 / 设置 | 网络：`/` 搜索、`Enter` 应用、`I` 详情、`E` 编辑 · 队列：`空格` 拿起/放下、`↑`/`↓` 排序 · 后期：`Ctrl/⌘+Enter` / `Ctrl/⌘+Shift+Enter` / `Esc` · 设置：`/` 搜索、`Ctrl/⌘+S` 应用 |

## 从 Gradio 界面迁移

模型、`config.json`、`styles.csv`、`output/` 与 infotext 均原样沿用（不再读取 `ui-config.json`）。

| 旧 Gradio 界面 | Remi WebUI |
| --- | --- |
| 文生图/图生图标签与子标签 | **生成**页（顶栏切换文生图/图生图）+ **源图**模式选择与舞台**图像编辑器** |
| 顶部模型下拉框与快捷设置 | 顶栏**模型栏**与固定 ⚡ 快捷设置 |
| Extra Networks / PNG Info / 设置 / 扩展 / 模型合并 | **模型网络**抽屉（`Alt+N`）及独立**图片信息**、**设置**、**扩展**、**模型融合**页面 |
| Agent Scheduler / Prompt Queue / Repeat Generate | **队列**页与生成按钮菜单；旧设置去向见 [agent-scheduler README](../../extensions-builtin/agent-scheduler/README.md) |
| Prompt All-in-One / TagComplete / 括号检查 | 内置提示词工具栏（首次自动导入历史/收藏，见 [README](../../extensions-builtin/sd-webui-prompt-all-in-one-neo/README.md)）与内置标签补全（见 [README](../../extensions-builtin/sd-webui-tagcomplete-neo/README.md)） |
| `/file=` 与旧扩展 REST API | `/api/v2/files/{id}`、`/api/v2/jobs`、`/api/v2/queue/*`、`/api/v2/prompt-tools`（旧路由返回 `410 Gone`） |

- **导入旧队列：** 打开 **队列 → ⋯ → 从 Agent Scheduler 或 Prompt Queue 导入…**（只读可重入；读取 `extension-data/agent-scheduler/task_scheduler.sqlite3` 或 `--agent-scheduler-sqlite-file` 与 `extension-data/sd-webui-prompt-queue/queue.json`）。如果 Prompt Queue 文件含有 `items` 字段，该字段必须为 JSON 数组。
- **第三方扩展：** 无界面的纯处理脚本和 `/sdapi/v1` 客户端（加 `--api`）通常可直接运行；声明 Gradio `ui()` 或导入 Gradio 的扩展会被禁用并列于控制台和 `GET /api/v2/app`（`not_ported`），移植见 [extension-guide.md](extension-guide.md)。

## 内置扩展

所有内置扩展均已移植至 `remi.ui` 并通过测试覆盖：Agent Scheduler（即**队列**页）、ADetailer Neo、NegPiP、Detail Daemon、Prompt Anchor、Prompt Blacklist、Post Processing Suite、Lock img2img Steps、JoyCaption、Prompt Workshop、JSON Builder、提示词工具、TagComplete、语言包（Language Diffusion）、Extra Options 选项区、内置 LoRA 网络与 LoRA Control（按步 LoRA 调度）、Forge ControlNet（预处理器、ControlLLLite、IP-Adapter）、MultiDiffusion、Image Stitch、Soft Inpainting、Never OOM、Sparse/Radial attention、编译、PiD，以及完整 Anima 套件（引导、Regional、FreeFuse、Artist Mixer、DAVE、Cross-Attention Boost、LoRA 分层/分段、提示词缩放、分辨率、Dynamic Shift、Hires Guard、Spectrum 与预设）。

**RadialAttention**（Wan 2.1 / 2.2 视频）可以用 SpargeAttn（用 `--sparge` 启动一次即可安装），没有它时用内置的 Triton 内核：需要 RTX 30 系列或更新的显卡，以及 `triton` 包（PyTorch 的 Linux CUDA wheel 自带；L4 上 480p 49 帧：86 秒，稠密注意力为 90 秒）。两者都没有时面板保持隐藏；启动时控制台会说明用的是哪一个。Linux 没有已发布的 wheel，启动器会针对已安装的 PyTorch 编译 [woct0rdho/SpargeAttn](https://github.com/woct0rdho/SpargeAttn) 的固定提交；这需要与 PyTorch 的 CUDA 主版本一致的 CUDA toolkit，耗时约 20 分钟（Colab L4 上 21 分钟）。启用面板生成时，infotext 会写入 `RadialAttention: …`，日志会记录所用的掩码（潜空间帧数、token 数、保留的注意力比例）。帧数越多、画面越大，加速越明显，因为帧数少时掩码保留了大部分注意力。当掩码每个 query 跳过约 10,000 个 token（视频 token 数乘以被跳过的比例）时才开始有加速。在 A100 上用 Wan 2.1 1.3B、面板默认值，整个任务实测：
- 768x512（832x480 的 token 多 2%）：17 帧 0.95x，33 帧 1.06x，49 帧 1.10x，65 帧 1.17x，81 帧 1.22x。
- 1280x720：17 帧 1.03x，33 帧 1.18x，49 帧 1.31x。

因此 480p 约从 49 帧起、720p 约从 33 帧起使用。低于此长度时仍会运行（与参考实现一致），但任务会给出警告 `RadialAttention is no faster than dense …`，infotext 写入 `RadialAttention warning: too short to speed up (…)`。

**视频帧数**跟随界面预设：视频预设（`wan`）的帧数字段（`batch_size`）最多 241，图像预设的批次大小最多 8。超过预设上限的任务会被拒绝，错误信息会指出所用的预设（此前会按 8 运行，Wan 再截成 5 帧）；请先选择视频预设，通过 API 也一样（`PATCH /api/v2/options {"forge_preset": "wan"}`）。Wan 生成 4n + 1 帧：其他帧数会按不超过它的最近值运行，任务会给出警告说明。

- **ControlNet 模型与错误：** 服务运行期间放入 `models/ControlNet` 的文件，在任意一次模型刷新后即可列出（单元面板的刷新、**模型网络 → 全部刷新** 或 `POST /api/v2/models/refresh`）；单元指定的模型不在列表中时会先重新扫描文件夹。无法运行的单元（模型缺失、不是控制模型、属于其他模型家族，或指定了本版本没有的预处理器，例如上游 Forge 已移除的 A1111 `normal_bae`：请改用 `normal_midas`，或以 `None` 直接输入法线图）会被跳过，其余单元照常运行，任务会附带一条注明单元与原因的警告；采样中或采样后处理失败的单元同样如此（`/sdapi/v1` 也写在 `info.comments` 中）。
- **部分单元的预期效果**（均在相同权重、种子与设置下与 ComfyUI 或 VideoX-Fun 对照过）：SDXL 上的 **reference_only** 会带入参考图的主体、姿态与场景，但只带入部分颜色（ComfyUI-Advanced-ControlNet 的 `reference_attn` 并不更强）；要颜色与身份请用 IP-Adapter，且 **Style Fidelity** 保持在 1 以下，两者在常规 CFG 下到 1 都会画面过曝。Fun ControlNet-Union 的**局部重绘**按蒙版周围的内容填充：蒙版若把主体的一部分留在外面，主体会被重新长出来（ComfyUI 与 VideoX-Fun 相同），要替换主体请把整个主体都蒙住。Z-Image 2.1 上的**姿态**请用完整的 `dw_openpose` 图（含手与脸），权重约 0.9 到 0.95（VideoX-Fun 的示例用 0.90）：在 0.75 时模型常保留自己的姿态，到 1.0 时在部分种子上会把骨架图的颜色画进画面（VideoX-Fun 自己的管线用它自己的噪声也会，约八个种子中有一个）。只有躯干的骨架在任何权重下都很少能保持姿态，从 0.9 起就可能把颜色画进画面。同一张图上有两个及以上 Z-Image 2.1 单元时按 ComfyUI 的方式组合：每个单元只作用于图像；单个单元则与 VideoX-Fun 相同，也经由提示词起作用（VideoX-Fun 没有第二个单元）。因此加入第二个单元会改变第一个单元的效果；每个用 0.75 时结果与 ComfyUI 一致。Qwen-Image 2.1 **图生图**中的 canny 单元在重绘幅度低于 1 时，会在边缘图的轮廓旁保留原图的轮廓（0.8 时保留大部分，与 ComfyUI 相同）；只要边缘图的轮廓请用 1。设为**仅高分辨率**的单元只在高清修复阶段起作用，该阶段保留第一阶段的构图，因此其效果随高清修复的重绘幅度增大。局部重绘本身（无论有无单元）在每一步都用新的、按种子生成的噪声给蒙版外区域加噪，Forge 一直如此；ComfyUI 的 SetLatentNoiseMask 则沿用任务的初始噪声。因此同一种子在 Remi 中每次结果相同，但蒙版内与 ComfyUI 的结果不同（Z-Image 2.1 上平均像素差 8 到 27；改为沿用初始噪声后降到 1 到 2）。

## 安全与远程访问

默认仅监听 `127.0.0.1`。完整威胁模型与部署清单见 [security.md](security.md)。

- **认证与暴露：** `--auth` / `--auth-file` 统一保护界面、`/api/v2`、文件、WebSocket、`/internal`、`/docs` 及扩展路由（30 天会话、每分钟 10 次失败锁定、脚本支持 HTTP Basic）。使用 `--listen` 时务必同时启用 `--auth` 与 TLS（反向代理或 `--tls-keyfile`/`--tls-certfile`）。`/sdapi/v1` 使用 `--api-auth` 或 `--auth`，除非加 `--api-no-auth-on-localhost`。
- **来源与主机防护：** 默认拒绝跨站写请求/WebSocket 与 DNS 重绑定。外部浏览器前端须通过 `--cors-allow-origins` 精确放行（`*` 绝不携带凭据或允许写操作）。网络监听时须传 `--enable-insecure-extension-access` 才能在界面管理扩展。
- **文件与外联：** 文件通过不透明 ID 访问，上传校验类型与大小（`remi_upload_max_mb`），HTML/infotext 均经净化。仅在使用明确功能时产生外联（扩展索引、已配置翻译/LLM、CLIP Modulation / JoyCaption / ControlNet 预处理器 / ADetailer / ESRGAN 系放大器 / CodeFormer、GFPGAN 面部修复 / IP-Adapter 的 InsightFace 模型首次模型下载，以及从 GitHub 下载 Anima CNS 的 gamma 表）。

## 故障排查

| 现象 | 处理方法 |
| --- | --- |
| **提示“The web interface is not built”** / 构建失败 | 安装 Node.js 22.18+ 或 24.11+ 重启，或在 `webui/` 手动运行 `pnpm install --frozen-lockfile && pnpm build`（代理环境设 `HTTPS_PROXY`）并复制 `webui/dist`（[网页界面的构建](#网页界面的构建)）。 |
| **更新后页面仍是旧版** | 刷新页面；若无效，检查 `webui/dist` 为何未重新构建。 |
| **403 “Unknown host refused”** | 通过非本机主机名访问了仅监听回环的服务：加 `--listen`/`--server-name`，用 `--cors-allow-origins=https://your.host` 放行，或让代理发送 `Host: localhost`。 |
| **403 “Cross-site request refused”** | 用 `--cors-allow-origins` 放行前端来源；反向代理后须转发公开主机名到 `Host`、`X-Forwarded-Host` 或 `Forwarded: host=`（非默认端口须附带端口或 `X-Forwarded-Port`）；`X-Forwarded-Host`、`Forwarded: host=` 与 `X-Forwarded-Port` 仅在来自 `--forwarded-allow-ips` 所列代理时生效（见[反向代理](api.md#reverse-proxies)）。 |
| **红点无预览 / 子路径页面空白** | 代理须转发 `/api/v2/ws` 的 WebSocket 升级头（`Upgrade` / `Connection: upgrade`），检查设置中实时预览开关，并以 `--subpath /your/prefix` 启动。 |
| **端口占用 / 登录无法保持** | 未指定 `--port` 时自动尝试 7860–7879（`--nowebui` 为 7861–7880；看控制台 `Running on local URL:`）。HTTPS/TLS 下会话 cookie 带 `Secure` 且限 `--subpath`，请访问 HTTPS 地址。 |
| **扩展缺失 / “extension access is disabled”** | 查看控制台或 `GET /api/v2/app`（`not_ported`）确认是否因未移植 Gradio 被禁用；仅在可信网络使用 `--enable-insecure-extension-access`。 |
| **表单值异常 / 显存不足或变慢** | 通过生成菜单“重置所有参数”清理浏览器草稿；显存/速度问题可尝试 Never OOM、低精度扩散、减小批次与原生 PyTorch attention。 |

## 兼容性说明

- Forge Neo 已移除的训练功能与旧模型/组件不会在 Remi 中恢复。
- FlashAttention 等 CUDA 专用后端在 Apple Silicon / 非 CUDA 平台不可用。
- **Sparse Attention** 默认 Tau 1.3、时间步范围 0.3-1.0、额外 256 个 Token：在最初几步（旧的 0.15 起点）使用稀疏注意力会让主体重复。Token 越多收益越大（多数模型为像素数 / 256）：A100 上 1536² 约 1.1 倍，2048² 约 1.15-1.25 倍（Anima、Z-Image）；低于 Token 阈值（4,096）时注意力保持稠密。
- `torch.compile`（整模型与 **Anima per-block**）在 NAG、NegPiP、Regional、FreeFuse、Artist Mixer、DAVE、Cross-Attention Boost 或 Sparse Attention 生效步自动回退 eager，避免缓存图静默跳过功能。
- **Anima FlowMatch** 在非 flow 模型上自动回退 Simple；在 flow 模型（Anima、Flux）上使用 SD 噪声尺度调度（Karras、Exponential、Polyexponential、KL Optimal、Align Your Steps）会告警，DDIM、PLMS 与 Kohaku LoNyu Yog 直接拒绝；CFG++ 采样器在 CFG 1 下保留负向提示词。
- 真实 checkpoint 生成结果才是最终画质验证标准；单元测试不代表每种模型与量化的视觉效果。
