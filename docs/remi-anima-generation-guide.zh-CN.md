# Forge Neo Remi Anima 生成与参数指南

> 适用分支：`remi` · 本文“推荐”均为保守 A/B 起步值，严格区分“代码已实现”与“多卡 GPU 画质已普适验证”。

## 核心原则

1. **先建官方基线**：首次测试 checkpoint 时关闭所有 Remi 增强开关，确认底图正常后再开启扩展。
2. **固定单变量 A/B**：每次只改动一个参数，保持 checkpoint、prompt、seed、尺寸、步数、CFG 不变。
3. **提示词规范**（[Anima 官方模型卡](https://huggingface.co/circlestone-labs/Anima)）：标签用小写与空格（仅 `score_*` 保留下划线），画师名必须带 `@`，多人物明确区分各自外观；高阶 guidance 无法补救过短提示词。
4. **互斥路径不叠加**：`Beta57`、Dynamic Shift 与锁定 `Anima FlowMatch` 的采样器不可同时起效；NAG/SMC/FDG/DCW/CNS/Momentum 均为定向工具，切勿全开。
5. **速度与后处理分步加**：Spectrum、`torch.compile` 仅做提速；ADetailer、Detail Daemon、Hires 与 PiD 4× 应在底图稳定后再加。

## 内置预设与起步基线

在生成页展开 **Anima Remi Presets** 并点击 **Apply preset** 即可安全恢复基线（关闭所有可选增强并重置数值，但保留正/负提示词、Regional/Artist/LoRA/FreeFuse 文本及本地路径；LoRA Stage/Layer 仅关开关）。

| 场景 / 内置预设 | 适用模型 | 尺寸 | Steps | CFG | Sampler / Scheduler | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `Official Base/Aesthetic — Safe (Recommended)` | Base / Aesthetic | `1024²`（~1MP，64 倍数） | `36–40` | `4.5` | `ER SDE`（或 `Euler`） / `Automatic` | Base 更自由且依赖画师/质量标签；Aesthetic 勿堆叠大量 `score_*` |
| `Official Turbo — Fast (CFG 1 · 10 steps)` | 仅 Anima-Turbo | `1024²` | `10`（`8–12`） | `1.0` | `Euler`（或 `Anima Flow Euler`） / `Automatic` | 切勿套用 CFG 4–5；通常关闭 Spectrum |
| `Turbo + NAG negative prompt (CFG 1 · 10 steps)` | 仅 Anima-Turbo | `1024²` | `10` | `1.0` | 同上 + NAG（`scale 2.0 / tau 2.5 / alpha 0.5 / 0.0–0.5`） | 在 CFG 1 下让负面提示生效且不增模型前向 |
| 厚涂 / 强低噪声纹理（手动） | Base / Aesthetic | `1024²` | `36–45` | `4.0–4.5` | `ER SDE` 或 `Euler` / `Beta57` | 偏绘画纹理，平涂/线稿未必更好 |

## 采样器与 Scheduler

| 目标 | 入口 | 要点与限制 |
| --- | --- | --- |
| 官方基线 / 柔和变化 | `ER SDE` · `Euler a` / `Euler` | `ER SDE` 中性偏锐；`Euler a` 偏柔，`Euler` 多样性更高 |
| 官方 Diffusers flow 路径 | `Anima Flow Euler` | 易排错，支持 Momentum；锁定 `Anima FlowMatch` |
| Flow 预测-校正 | `Anima Flow UniPC2` / `PC3` | 锁定 `Anima FlowMatch`；UniPC2 保留 `bh2` 且关 thresholding；PC3 默认 `gamma 1.0 / tol 0.005`（过强先降 `gamma 0.5–0.8`） |
| ER-SDE 频谱噪声 | `Anima ER SDE CNS` | 在 Guidance 面板调强度（见下表） |
| 2–3 主体 LoRA 分离 | `Anima FreeFuse Euler` | 开启 FreeFuse 后自动选用 |
| txt2img 半分辨率提速实验 | `Anima SPEED` | 仅 txt2img 纯噪声起算；`Switch sigma` 默认 `0`（自动，1024²≈0.69），可在设置设为 `0.5–0.9`（越低越快但锐度/对比更高，非 0 写入 infotext） |

> 三个 `Anima Flow *` 与 `Anima SPEED` 锁定 `Anima FlowMatch`，`Beta57` 与 Dynamic Shift 均被忽略；测试 `Beta57` 或 Dynamic Shift 请用 `ER SDE` / `Euler` 等普通 K-diffusion 采样器。

## Anima Guidance & Corrections

面板默认关闭（仅调整 CNS / UniPC2 / PC3 或启用引导时开启）。**Standard / preserve existing** 为日常默认，按需叠加 NAG / Skim / DCW / Momentum / Active Range。

| 方法 | 适用问题 | 保守起步值 | 硬限制与注意点 |
| --- | --- | --- | --- |
| **NAG** | Turbo CFG 1 负向生效、高 CFG 防烧 | Turbo：`scale 2.0, tau 2.5, alpha 0.5, 0.0–0.5`；Base：`1.0–1.5 / 2.5 / 0.25–0.4 / 0.0–0.35` | 不增模型前向但增加 cross-attn 计算；范围按 sigma 时间比例；窗口内 Spectrum 强制 actual、compile 回退 eager；Regional/Artist 下仅作用主 prompt |
| **Momentum** | 平滑 Euler flow 轨迹 | `strength 0.5, EMA 0.6`（过强降 `0.2–0.35`） | 仅支持 `Euler` / `Anima Flow Euler` / `FreeFuse Euler`；非 Standard CFG 模式自动禁用；FreeFuse 收集后重置 |
| **Skimmed CFG** | 高 CFG 过饱和/烧焦 | `fallback 2.5`, Full skim/Disable flip 关, `0.0–1.0` | Base/Aesthetic 防烧首选；Turbo CFG 1 无需开启 |
| **SMC-CFG** | Standard 基线结构不稳 | `alpha 0.1–0.2, lambda 3–5`（默认 `0.2 / 5.0`） | 与 CFG-Zero*/APG/TCFG/FDG 互斥；禁用 Momentum；CFG 1 自动跳过 |
| **FDG（实验）** | 单独拉高频细节引导 | `detail guidance` 高于 CFG（默认 `12.0`，过锐降 `6–9`） | 与 SMC/CFG-Zero*/APG/TCFG 互斥；禁用 Momentum/DCW；选中 CNS 时禁用；勿叠加强锐化 |
| **CFG-Zero\*** | 按样本最优缩放无条件分支 | `zero-init steps = 1`（极少步设为 `0`） | Base CFG 4–7 有意义；Hires/img2img 不触发 zero-init；互斥同上并禁用 Momentum |
| **APG** | 减弱平行分量缓解过饱和 | `eta 0, momentum -0.5, norm threshold 0` | 在 x0 上计算，不增前向；互斥同上并禁用 Momentum；FreeFuse 收集后重置 |
| **TCFG** | 去除负向正交切向分量 | 无额外参数 | 在残差 `x − denoised` 计算，不增前向；CFG 1 直接跳过；互斥同上并禁用 Momentum |
| **CFG Active Range** | 仅在中段 sigma 施加 CFG | `0.10–0.80`（经 `percent_to_sigma` 换算） | 窗口外跳过负向前向（无其他 hook 读取时）；覆盖步数取决于 scheduler |
| **DCW** | 修正低频亮度/背景漂移 | `lambda -0.015`, `one_minus_sigma`, `LL`（勿选 `all`） | 仅支持单次求值采样器（Heun/DPM2/Restart 等自动禁用）；与 FDG 互斥 |
| **ER SDE CNS** | 重着色 ER-SDE 噪声频谱 | 先试 `0.5` 再试 `1.0` | 首次采样前下载 ~6 KiB 校准文件（失败回退白噪声）；不作用于 Flow 采样器；与 FDG 互斥 |
| **CLIP Modulation** | 沿指定正负语义方向调制 | `weight 3.0`（漂移降 `1–2`）, blocks `0..-1` | 自动模式首次下载 ~163 MiB adapter + 235 MiB CLIP-L；`Local file` 仅限 `models/` 内（`--hide-ui-dir-config` 时禁用） |

## 调度与推理加速

- **Dynamic Shift：** 替代普通 Schedule/Shift（高 shift 重构图、低 shift 重细节）。起步：`5.0 → 1.5 (Cosine)` 或温和 `3.0 → 1.0 (Linear)`；不要与 `Beta57` 叠加，且 `Anima Flow *` 会忽略它。
- **Spectrum Integrated：** 预测最终 DiT 层前特征跳步，仅作速度权衡。Turbo 8–12 步建议关闭；30–50 步保持默认（`weight 0.25, degree 4, reg 0.1, window 2, warmup 6, stop 0.9, tail 3, history 10, Window + Conservative`）；SEA 适合同配置批量出图；`Strict` 仅排错；NAG/Momentum/Regional/FreeFuse/PC3 probe 等会强制 actual forward 降低收益。
- **Torch Compile（Anima per-block）：** 28/40/52 层共享动态图，首编较慢，适合配置定型且具备 Triton/Inductor + C++ 工具链时开启。batch=1（CFG 1 或 CFG 窗口外）与参考图会各自多编一图；失败自动回退 eager 并写入元数据。与 Spectrum 组合收益不线性相加。

## 空间控制、多 LoRA 与后处理

Remi 自动识别 28（2B）/ 40（2.9B）/ 52（3.8B）层并将小深度 LoRA 映射到更深模型；**Regional、FreeFuse、Artist Mixer 与 DAVE 的层号统一按 28 层（`0–27`）填写**，深模型自动映射含插入层。

| 模块 | 起步配置 | 关键约束与注意事项 |
| --- | --- | --- |
| **Regional Conditioning** | `blocks 0-27`, `progress 0.0–0.65`（模型时间）, `feather 0.03`, `base preserve 0.15`, `strength 1.0` | 最多 3 区域；支持 `[a:b:N]`/`[a\|b]`；重叠自动归一化；与 FreeFuse/Artist Mixer 互斥；NAG 不作用于合成区域 |
| **Artist Scheduled Mixer** | 画师带 `@` 每行一个；`平衡`、`输出平均`、`插值融合`、全局强度 `0.70` | 时间按步数比例；过强切 `保真增量`；不支持含 `AND` 的正向 prompt（自动跳过并写 infotext）；与 Regional/FreeFuse 互斥 |
| **LoRA Stage Scheduler** | 开启“根据 Shift 自动设置介入时间”，先用构图/人物/画风内置模板 | LoRA 先用中等权重；Hires 先继承底图设置；可与 Layer Weight 组合（同 batch 冲突规则会中止） |
| **LoRA/LoKR Layer Weight** | `0–9` 构图、`10–18` 人物/主体、`19–27` 画风/细节（示例 `0-9=0.7, 10-18=1.0, 19-27=0.7`） | 优先降低不希望受影响的层而非拉高目标层 |
| **FreeFuse（多 LoRA）** | 保持默认（`collect 3 / block 18 / top-k 0.10 / temp 300 / bg 0.95 / balance 15 / suppress 6.0`） | 2–3 个主体 LoRA；trigger 须逐字出现在正向 prompt；不支持 `AND` 或改变 token 位置的编辑；`S-churn=0`；不与 Regional/Artist/Refiner 切换同跑；Spectrum 强制 actual |
| **Resolution Helper & Hires Guard** | 日常 Standard preset；开 Hires 时同步开 Guard（`Clamp unsafe values`, `Balanced`：base 1.2MP / Hires 2.1MP / 1.75×, 对齐 16px） | 低显存用 `Low VRAM`（0.9/1.5MP）；直出 2MP 底图时把 Guard 改 `Report only`；Send to img2img 须停留在 `Resize to` |
| **PiD Integrated（4× 后处理）** | 最终图再开：`Degrade Sigma 0.0`（微调 `0.05–0.15`）、开启 Color Correction | 必须关闭 Hires fix；需预装 PiD checkpoint + VAE + Gemma2 2B IT ELM；**权重仅限非商业研究/评估** |
| **Img2img Prompt-Schedule Rescaler** | 含 `[from:to:when]` 且低 denoise img2img 时开 Auto-rescale 并填原 `Source steps` | 普通/交替/加权提示词无需开启；多求值采样器可能偏一小步 |

## 兼容性速查矩阵

GUI 采用“最后选择获胜”并自动锁定冲突项；API/headless 采样前采用固定安全优先级（专用采样器/控制器 > FreeFuse > Regional > Artist Mixer），让位项跳过并记入 infotext。

| 组合 | 行为结论 |
| --- | --- |
| `Beta57` / Dynamic Shift + `Anima Flow *` 或 `Anima SPEED` | Flow 采样器锁定 `Anima FlowMatch`，`Beta57` 与 Dynamic Shift 被忽略；Dynamic Shift + `Beta57` 时前者接管 |
| SMC / CFG-Zero* / APG / TCFG / FDG 之间 | 同下拉框互斥；任一非 Standard 模式自动禁用 Momentum |
| Momentum + UniPC2/PC3/Heun/DPM2 | 自动禁用 Momentum |
| FDG + DCW / FDG + CNS / DCW + 多次求值采样器 | FDG 与 DCW 互斥（API 下 FDG 胜）；FDG + CNS 禁用 FDG；Heun/DPM2/Restart 等自动禁用 DCW |
| FreeFuse / Regional / Artist Mixer 之间 | 三者互斥（headless 优先级 FreeFuse > Regional > Artist Mixer）；FreeFuse 不支持 Refiner 切换 |
| FreeFuse / Artist Mixer + `AND` 正向 prompt | FreeFuse 中止采样；Artist Mixer 跳过并写入 infotext |
| `Anima SPEED` + img2img/Hires 第二遍/inpaint/全分辨率 patch（FreeFuse/Regional/Artist/ControlNet/Spectrum/MultiDiffusion/Edit 参考图）/小图（<~1024×768） | 自动回退 `Anima Flow Euler` 并记入 `Anima conflict resolution`（Modulation、CFG-Zero*、DAVE、Cross-Attention Boost 不触发回退） |
| DAVE / Cross-Attention Boost + Spectrum / `torch.compile` | 生效窗口步内 Spectrum 强制 actual、per-block compile 回退 eager；可与 Regional/FreeFuse/Artist/SPEED/NAG/NegPiP 组合 |
| PiD + Hires fix | PiD 自动跳过并写元数据 |
| Low Bits `Anima scaled`/`Anima ConvRot` + 已量化模型 / 非 Anima / 硬件不支持 | 已量化模型原样加载；非 Anima 退回普通 FP8 / Automatic；无 bf16 或无 INT8 GEMM（需 CUDA 13/`--enable-triton-backend` 且 SM 8.0+）退回普通 FP8 或全精度并告警 |

## 推荐调参顺序

1. 确定模型版本、prompt、尺寸、普通 sampler、steps 与 CFG 基线。
2. 针对单一痛点加一项：烧图用 Skim、负向控制用 NAG、低频漂移用 DCW、纹理实验用 CNS。
3. 固定 seed 对比单条采样路径（ER SDE / Euler / Beta57 / Flow Euler / UniPC2 / PC3）。
4. 多人物先优化 prompt；仍混淆再在 Regional / Artist Mixer / FreeFuse 中择一。
5. 底图稳定后再加 Hires（配 Guard）、ADetailer / Detail Daemon 或 PiD。
6. 最后开启 Spectrum / `torch.compile` 并同 seed 回归；画质变差按反序关闭，优先查看 PNG infotext 确认实际生效状态。

## 进一步文档

- [Anima 生成期优化技术调研](research/anima-generation-optimizations.md)
- [Anima Guidance & Corrections](../extensions-builtin/sd_forge_anima_guidance/README.md) · [Spectrum vNext](../extensions-builtin/sd_forge_spectrum/README.md) · [Anima FreeFuse](../extensions-builtin/sd_forge_anima_freefuse/README.md) · [Anima Regional](../extensions-builtin/sd_forge_anima_regional/README.md)
- [Anima LoRA 阶段介入](../extensions-builtin/anima-lora-stage-scheduler/README_zh.md) · [Anima LoRA/LoKR 分层权重](../extensions-builtin/anima-lora-layer-weight/README_zh.md) · [Anima 画师串调度混合](../extensions-builtin/anima-artist-scheduled-mixer/README_zh.md)
