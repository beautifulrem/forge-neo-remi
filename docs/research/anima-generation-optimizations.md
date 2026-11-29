# Anima 生成期优化技术调研与移植记录

> 调研跨度：2026-08-09（基线 `d940ce41`）至 2026-10-14 · 分支：`remi` · 范围：仅评估生成期质量、空间/提示控制、采样、加速与后处理（不含训练）。

## 1. 官方基线与既有内置能力

- **官方推荐基线**（[Anima 模型卡](https://huggingface.co/circlestone-labs/Anima)）：Base/Aesthetic 512²–1536²、30–50 步、CFG 4–5；Turbo CFG 1、8–12 步；采样器偏好 `er_sde`、`euler_a`、`dpmpp_2m_sde_gpu`、`euler` 与 RES4LYF `beta57` 调度；标签小写空格分隔、画师带 `@`。
- **调研前已内置能力**：`beta57`、Anima 原生 Flow Euler/UniPC2/PC3、ER-SDE + CNS、Skimmed/SMC-CFG/DCW/CLIP modulation、`sd_forge_spectrum`（特征预测 + SEA）、FreeFuse / Artist Mixer / LoRA Stage & Layer Weight、`sd_forge_anima_regional`、Anima LLLite v2、Hires Guard / MultiDiffusion / Tile、SageAttention 1/2/3、整模型 `torch.compile`、NegPiP。

## 2. 已落地优化与实现要点

所有已落地项遵循默认关闭、生成级状态隔离与显式互斥；均已通过 CPU 回归与 lint，**尚待 NVIDIA GPU 固定 seed 矩阵（≥20 seeds）实证画质与加速收益**。

| 优化项 | 状态与来源许可 | Remi 实现与关键约定 |
| --- | --- | --- |
| **Anima NAG**（[arXiv:2505.21179](https://arxiv.org/abs/2505.21179)） | 已实现（MIT） | 经可链式 `ANIMA_ATTENTION_MODIFIERS` 接入 cross-attention（不覆盖 Regional/Artist/FreeFuse），低显存拆批时投影负向 K/V；Turbo 推荐 `scale=2.0, tau=2.5, alpha=0.5`（前 50% 区间）。 |
| **Momentum Guidance**（[arXiv:2602.20360](https://arxiv.org/abs/2602.20360)） | 已实现（MIT） | Flow velocity 空间按生成隔离 EMA，先外推 `v + α·(v − m_prev)` 再更新 EMA；限单次评估 Euler/Flow Euler/FreeFuse Euler，与 CFG-Zero*/SMC/PC3/Spectrum 隔离。 |
| **Anima per-block compile** | 已实现（MIT） | 集成进 `sd_forge_compile` 互斥预设，逐块编译 `diffusion_model.blocks.{i}` 并于 `finally` 恢复；Windows 预检 C++ 编译器，失败回退 eager；窗口外剔除 NAG modifier 避免回退。 |
| **CFG 模式：FDG / CFG-Zero* / APG / TCFG** | 已实现（纯 PyTorch / clean-room） | 同一下拉框互斥模式：**FDG** 两层纯 PyTorch Laplacian（无 `kornia`，默认 `detail=12`）；**CFG-Zero*** 残差空间逐样本 `s*` + 纯噪声首 N 步 zero-init；**APG**（[arXiv:2410.02416](https://arxiv.org/abs/2410.02416)）x0 空间平行/正交分解 + 范数上限 + 反向 momentum；**TCFG**（[arXiv:2503.18137](https://arxiv.org/abs/2503.18137)）2×2 Gram 闭式主奇异向量投影（残差空间，无 SVD 同步）。 |
| **SMC-CFG 修复 & Guidance Active Range** | 已实现（Apache-2.0 思路） | SMC switching gain 改为逐样本计算；CFG/NAG 区间按 `percent_to_sigma` 映射模型去噪时间比例（Anima shift 3 下 0.5 对应 σ=0.75）。 |
| **SPEED**（[arXiv:2605.18736](https://arxiv.org/abs/2605.18736)） | 已实现（MIT） | `Anima SPEED` 采样器：两阶段 0.5→1 DCT 频谱切换（Wan 2.1 VAE 拟合 A=219.48, β=2.4227，复用截断 seed 噪声）；新增 `[Anima SPEED] Switch sigma`（`0` 自动，或 `[0.5, 0.9]` 覆盖，写 infotext）；遇到 Hires/img2img/Regional/ControlNet/Spectrum 等自动回退 Flow Euler。 |
| **DAVE**（[arXiv:2606.06813](https://arxiv.org/abs/2606.06813)） | 已实现（MIT） | `sd_forge_anima_dave`：前 `tau`（默认 0.10）步在 block 8–18 衰减空间 DC 分量（`s=0.30`）提升构图多样性，自动映射 28/40/52 层，排除 edit 参考帧，兼容 SPEED。 |
| **Cross-Attention Boost** | 已实现（MIT） | `sd_forge_anima_xattn_boost`：高噪声段（σ≥0.85）仅对条件分支放大 cross-attention 残差（λ=2.0）并做每图 token 范数匹配（ρ=0.5），1× NFE，兼容 SPEED/NAG/Regional。 |
| **加载时低比特量化 & PiD 4× & Extras DeGrid** | 已实现 | `backend/nn/anima_quant.py` 支持加载时 scaled FP8 / INT8 ConvRot；`sd_forge_pid` 修复多批次/隔离并明示 Hires 互斥与非商业权重许可；Extras DeGrid（`scripts/degrid.py`）随 [2026-10-14 同步](../upstream-sync-2026-10-14.md)合入。 |

## 3. 已覆盖、推迟与拒绝项目

| 分类 | 项目 | 结论与核心理由 |
| --- | --- | --- |
| **已覆盖** | ComfyUI-Anima-LLLite、TeaCache / MagCache / EasyCache / TaylorSeer / FoCa、SageAttention、PPM AttentionCouple / NegPiP、Rectified-CFG++ | 与现有 LLLite v2、Spectrum SEA、SageAttention、Regional/NegPiP、Flow PC3 高度重叠，叠加缓存易冲突。 |
| **许可禁止** | `ANIMA_BOOSTER`、`ComfyUI-BSS_FLSampler` | 无 LICENSE 且 README 声明保留全部权利，禁止复制；所需逐块 compile 已有 MIT 来源。 |
| **不可交付 / 拒绝** | `comfyui-anima-ipadapter`（缺权重且代码报错）、`AnimaDynamicCFG`（非尺度不变范数与非确定性噪声）、`Anima Native Reference`（需专用权重）、**FSG**（1.8× NFE 逊于 xattn_boost，高噪声发散）、**AG**（σ<0.85 余弦已 0.997 误关 CFG）、**T-GATE**（cross-attn 仅占 3.5–5% 且从不锁定）、**Foveated / Token Merging**（固有外围模糊）、**HeadHunter/SoftPAG**（无 LICENSE 且需多卡逐模型搜 head） | 缺乏 Anima 同 NFE 收益或引入结构/许可缺陷。 |
| **推迟（附实施条件）** | **Layer Replay**（缺 LICENSE，须 20-seed 证明后 clean-room）、**SLG/STG**（缺 Anima block 测量且增 NFE）、**flow CFG++**（`w_eff` 随步数漂移）、**CJK 词表包**（preview 阶段缺中文对照）、**OSS**（缺 Anima 校准表）、**Bottleneck / RALU**（无可用许可且与 SPEED 重叠）、**SesquiLSR**（仅有重建指标，缺 Hires 对照）、**DyPE**（专利待审，且收益在 >1536² 原生范围外）、**CADS**（与 DAVE 目标重叠且 Anima padding 为 attention sink）、**加载时 4-bit/MXFP8**（预量化件已可加载，RTN 缺 Blackwell 实测）、**ERG**（无官方代码）、**解码/Hires 前 DeGrid**（CPU 实测 10 张 Qwen-VAE 往返中位格纹仅 0.35–0.38/255，低于 0.5 阈值）、**PLADIS**（显式注意力矩阵开销大且与 xattn_boost/NAG 重叠） | 须在目标硬件通过 ≥20 seeds 固定 seed 同 NFE 对照（并确认许可/专利无碍）后方可进入队列。 |

## 4. GPU 固定 Seed 验证矩阵要求

在得出画质或速度结论前，每项功能须至少覆盖：

- **模型 / 参数**：Base、Aesthetic、Turbo；采样器 ER-SDE、Euler、Flow Euler/UniPC2/PC3 + beta57；Turbo 8/12 步 CFG 1、Base/Aesthetic 30/40 步 CFG 4.5；尺寸 768²、1024²、1536² 及非正方形。
- **组合与指标**：单开及叠合 Spectrum、LLLite、Regional、Artist Mixer、Hires、batch 2；记录固定 seed 像素/latent 差异、耗时、峰值显存及 ≥20 seeds 盲选或结构错误统计。
