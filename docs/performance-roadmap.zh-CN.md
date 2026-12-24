# 性能优化路线图

调研日期：2026-12-24。代码基准：`remi` 分支 `6f7a7b48f`。

数字分三种，文中都会标明：

- **实测**：本仓库在真实模型上测过的结果。
- **论文 / 社区**：别人报告的结果，本仓库没有复现。
- **估算**：按实测基线推算，动手前必须先验证。

## 1. 结论

1. **单步计算已经很难再靠小修小补变快。** 本仓库的测量显示，矩阵乘和注意力约占模型时间的 88%。`torch.compile` 只快 1% 到 5%，融合 AdaLN / RMSNorm 不到 1%。继续做这类工作不会带来大幅加速。
2. **大幅加速只能来自四个方向**：少算高分辨率的步、少走步数、换更便宜的矩阵乘（INT8 / 4-bit）、多卡分担 CFG。
3. **最值得先做的是多分辨率分段采样（MrFlow）。** 先低分辨率出构图，再超分，最后在高分辨率补一步。本仓库的高清修复已有整条链路，改动小，估算能让 30 步级别的模型快 3 倍左右。
4. **第二是把 INT8 ConvRot 补到还没有的模型上。** 载入时量化目前覆盖 8 个模型族，但不含 FLUX.1、FLUX.2 klein、Qwen-Image v1、Chroma、SD3.5 和 Wan，其中有最慢的几个。
5. **能接受蒸馏模型的用户，换权重就是最大的加速。** 多数模型族已有 4 到 8 步的权重，仓库要做的是让人容易选到、参数不会设错。

## 2. 时间花在哪

一次出图的时间可以写成：

```
总时间 = 固定开销（文本编码、VAE、载入、保存）
       + 步数 × 每步前向次数（CFG 为 2，否则为 1） × 单次前向时间
```

**不同项上的加速可以相乘，同一项上的会互相抢空间。** 例如步缓存、改调度、蒸馏都在减少步数：模型已经只走 4 步时，步缓存基本没有余地。

实测基线，1024²，整个请求，单卡 L4：

| 模型 | 设置 | 基线 | 现有步缓存 | 现有 CFG 缓存 |
| --- | --- | --- | --- | --- |
| Anima | 30 步，CFG | 23.6 s | 15.1–16.9 s | 18.3 s |
| FLUX.2 klein base 4B | 30 步，CFG | 46 s | 33.7–36.5 s | 42.2 s |
| Qwen-Image FP8 | 24 步，CFG | 84 s | 64–69 s | 66.5 s |
| SDXL | 30 步，CFG | 12.2–12.9 s | 9.4 s（DeepCache） | 10.2 s |
| Z-Image Turbo | 8 步，无 CFG | 约 10 s | 未测 | 不适用 |
| Wan 2.1 1.3B | 49 帧 832×480，12 步 | 约 90 s | 未测 | 未测 |

现有步缓存只有 1.3 到 1.6 倍，主要原因是预热：默认前 10 步都完整计算，30 步里最多跳过 9 到 12 步。

论文的倍数通常以 40 到 50 步为基准，本仓库常用 24 到 30 步，**直接套用会高估**。

## 3. 优先级总表

| 序号 | 方向 | 适用模型 | 预期（估算，除非注明） | 改动规模 | 主要风险 |
| --- | --- | --- | --- | --- | --- |
| P0 | 分阶段计时与画质评分 | 全部 | 不直接加速，是后面所有工作的前提 | 约 200 行 | 低 |
| P1 | 多分辨率分段采样 | 流匹配 DiT，30 步级别收益最大 | 3–4.7 倍 | 约 250 行 | 小字、小脸变差 |
| P2 | INT8 ConvRot 补全 | klein、Qwen v1、FLUX.1、Chroma、Wan 等 | 相对 FP8 约 1.3–1.6 倍 | 每族约 30–80 行 | 个别层对量化敏感 |
| P3 | 蒸馏权重一键配方 | 大多数模型族 | 3–10 倍 | 约 150 行 | 多样性下降、许可限制 |
| P4 | 旋转等量调度（TORS） | 流匹配 DiT | 约 1.5–2 倍 | 约 80 行加离线脚本 | 与部分采样器不合 |
| P5 | 步缓存换判断方式 | 24 步以上的模型 | 由 1.3–1.6 倍到约 2 倍 | 约 200 行，删除部分旧模式 | 构图变化 |
| P6 | 少步模型的缓存 | 8 步 Turbo 类 | 约 1.4 倍 | 约 100 行 | 细节变化明显 |
| P7 | 双卡 CFG 并行 | 用 CFG 的模型 | 最高 1.95 倍（官方数据） | 约 400 行 | 需要两张同型号卡 |
| P8 | 4-bit 扩展 | klein、FLUX.3、Krea 2 | 相对 BF16 约 1.5–3 倍（社区） | 约 300–500 行 | 画质、依赖版本 |
| P9 | Apple GPU 内核 | 只有 M5 | 约 2 倍（社区，M5）；M4 实测没有收益 | 约 400 行 | 缺 M5，无法验证 |
| P10 | 按需换页的显存管理 | 装不下显存的模型 | 视显存而定 | 1000 行以上 | 改动底层，风险最高 |

建议顺序：P0 → P1 和 P2 → P3 → P4 → P5 → 其余按硬件需求挑选。

## 4. 各方向方案

### P0 先补测量

**为什么先做**：现在只有整个请求的耗时，不知道文本编码、VAE、载入各占多少。DiT 变快 3 倍后，固定开销会成为新瓶颈。

**画质判断也要换。** 步缓存和量化画的是同一张图，可以用 PSNR 对比。改调度、分段采样、蒸馏会画出另一张图，PSNR 没有意义，要用提示词符合度和人眼盲评。

做法（用法见 [testing.md](remi-webui/testing.md)）：

1. `tools/perf/serve_traced.py` 加 `REMI_PERF_STAGES=1`：记录文本编码、载入、DiT（含每步）、VAE 编码、VAE 解码、放大、保存各段时间和显存峰值，每段前后都同步 GPU。
2. `tools/perf/prompts.json`：12 条固定提示词，覆盖人像、多人、小脸、长文字、短文字、动漫、复杂构图、数量、位置关系、手、风景，默认每条两个种子。
3. `tools/perf/bench_models.py`：基准和变体交替运行，丢掉每个进程的第一张，中断后可续跑。之前“先跑基准”曾造成虚假加速。
4. `tools/perf/score_images.py`：同图对比用 PSNR、SSIM、LPIPS；异图对比让 Qwen3-VL-8B 逐条回答“图里有没有某项内容”，取回答“是”的概率平均（0 到 1），再加并排图人工盲评。没有用 ImageReward 和 GenEval 1：两者依赖多年前的库版本；ImageReward 的分数没有固定范围，“下降不超过 3%”没有意义。

实测，Anima base，1024²，30 步，CFG 4.5，中位数：

| 显卡 | 整个请求 | DiT | 每步 | 文本编码 | VAE 解码 | 保存 | 其他 | 两轮相差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L4 | 23.42 s | 22.86 s | 763 ms | 0.03 s | 0.19 s | 0.05 s | 0.12 s | 0.5% |
| T4 | 69.07 s | 67.99 s | 2266 ms | 0.03 s | 0.57 s | 0.05 s | 0.14 s | 0.1% |

固定开销不到 1 秒，低于 P1 估算所用的 3 秒。

L4 必须先预热几分钟再计时：它受 72 W 功耗上限限制，冷卡的频率更高。冷卡开始的那次两轮相差 4.5%（第一轮快、第二轮慢），卡热之后都在 1% 以内。

**完成标准**：同一配置连跑两轮，中位数相差不超过 3%。

### P1 多分辨率分段采样

**原理**：低分辨率走完主要步数 → 解码 → Real-ESRGAN 放大 2 倍 → 重新编码 → 加少量噪声 → 高分辨率只走 1 步。边长减半，token 变成四分之一，大部分计算便宜约 4 倍。

**论文结果**（[MrFlow](https://arxiv.org/html/2607.01642)，[代码，Apache-2.0](https://github.com/Xingyu-Zheng/MrFlow)）：

| 模型 | 设置 | 加速 | GenEval |
| --- | --- | --- | --- |
| Qwen-Image | 20+1 | 6.98 倍 | 0.88 → 0.87 |
| Qwen-Image | 12+1 | 10.3 倍 | 0.88 → 0.86 |
| FLUX.2 klein base 4B | 20+1 | 5.16 倍 | 0.78 → 0.75 |
| Z-Image（base） | 20+1 | 6.66 倍 | 0.75 → 0.68 |
| Z-Image Turbo | 8+1 | 对原生 Turbo 约 2 倍 | 0.76 → 0.75 |
| FLUX.2 klein 4B（4 步） | 4+1 | 没有加速 | 0.84 → 0.83 |

基准都是 50 步。Z-Image base 掉分明显，4 步模型没有收益，这两种默认不启用。

**在本仓库的估算**（L4，1024²；假设低分辨率步耗时为原来的 1/3.5，固定开销加超分共约 3 秒）：

| 模型 | 现在 | 20+1 | 12+1 |
| --- | --- | --- | --- |
| Anima | 23.6 s | 约 8 s | 约 6 s |
| klein base 4B | 46 s | 约 13 s | 约 10 s |
| Qwen-Image FP8 | 84 s | 约 26 s | 约 18 s |

**接入点**：`modules/processing.py` 的 `sample_hr_pass` 已经包含解码、超分、编码、加噪、再采样。缺的是**直接指定最后一步噪声强度**的办法。

现在的强度由重绘幅度间接决定。`setup_img2img_steps` 先算出虚拟总步数，再取最后几步。只走 1 步时，按 Simple 调度计算：

| 重绘幅度 | shift 3 时的实际 σ | μ=1.15 时的实际 σ |
| --- | --- | --- |
| 0.35 | 0.750 | 0.760 |
| 0.16 | 0.376 | 0.388 |
| 0.065 | 0.177 | 0.185 |
| 0.05 | 0.136 | 0.143 |

作者建议 σ 取 0.12，带文字的图取 0.16 到 0.20。用户若照着填 0.16，实际噪声会是建议值的两倍多。

**不改代码就能先验证**：宽高 512×512，高清修复 2 倍，超分选 ESRGAN 类模型，调度器 Simple，高清步数 1，重绘幅度 0.06 或 0.07。

**实施步骤**：

1. 用上面的设置在 Anima、klein base、Qwen-Image 上跑 P0 的提示词集。画质不合格就停在这里。
2. 在 `StableDiffusionProcessingTxt2Img` 增加一个可选的末段 σ。设置后 `sample_img2img` 直接用 `[σ, 0]`，不再换算重绘幅度。
3. 增加一个“快速出图”开关：用户仍填最终尺寸，内部自动折半并对齐到模型要求的倍数。
4. 在 `DiTCapability` 增加一个字段，记录该模型族的低分辨率下限；没填就不显示开关。
5. 生成信息写入低分辨率尺寸、超分模型和末段 σ，保证可复现。

**各模型注意点**：

- Anima 模型卡写明支持 512² 到 1536²，折半可行。
- Qwen-Image 2.1 的目标分辨率是 2048 级，应从 1024² 放大到 2048²，不要从 512² 起步。
- SDXL 不是流匹配模型，512² 质量也差。可试 768² 起步，收益会小很多，放在最后。
- 图生图、重绘、ControlNet、参考图编辑第一版不支持，遇到时按原流程运行并在生成信息里说明。
- Real-ESRGAN 会改变手绘质感，动漫模型要单独试动漫版超分。

**同类方法**：[RALU](https://github.com/ignoww/RALU)、[JiT](https://openaccess.thecvf.com/content/CVPR2026/papers/Sun_Just-in-Time_Training-Free_Spatial_Acceleration_for_Diffusion_Transformers_CVPR_2026_paper.pdf)、[AViTS](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/973.pdf) 在潜空间混合分辨率，加速接近，但要改每个模型的位置编码和 token 组织，维护成本高得多。先不做。

### P2 INT8 ConvRot 补全

**原理**：权重和激活都用 INT8，量化前做 Hadamard 旋转以分散离群值，用显卡的整数矩阵单元计算。它直接作用于占比最大的矩阵乘。

**社区结果**（[Krea 2 Turbo，RTX 4060 Ti，1024²，8 步](https://huggingface.co/datasets/Merserk/Krea-2-Turbo-Checkpoint-Format-Benchmark/blob/main/TECHNICAL_REPORT.md)）：

| 格式 | 采样时间 | LPIPS（对 BF16，越低越好） |
| --- | --- | --- |
| BF16 | 25.8 s | 0 |
| FP8 scaled | 19.5 s | 0.094 |
| **INT8 ConvRot** | **12.4 s** | **0.042** |
| NVFP4（该卡无硬件支持） | 24.9 s | 0.205 |
| W4A4 ConvRot | 9.5 s | 0.315 |

INT8 比 FP8 快 1.57 倍，而且更接近原图。BF16 权重为 24.5 GB，超过这张 16 GB 卡的显存，所以对 BF16 的倍数里混有换入换出的影响，只宜参考对 FP8 的倍数。

**本仓库现状**：

- `backend/nn/anima_quant.py` 能在载入时把 BF16 转成 INT8 ConvRot。
- 已登记 `int8_convrot_filter` 的有 Anima、MOSS-Image、Krea 2、FLUX.3、Qwen-Image 2.1、Z-Image、ERNIE-Image、FIBO 2、FLUX.2。
- 没有的是 FLUX.1、Qwen-Image v1、Chroma、SD3.5、Wan、FIBO 1。
- 之前测到“L4 上几乎没收益”的是 INT8 **注意力**，不是 INT8 **线性层**。两者要分开测。

**实测**（L4，1024²，交替运行两轮，两轮相差都在 2% 以内；画质对 BF16）：

| 模型 | 格式 | 每步 | 整个请求 | 加速 | PSNR 中位数 | LPIPS 中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| Z-Image Turbo，8 步 | BF16 | 1175 ms | 12.95 s | 1 | – | – |
| Z-Image Turbo，8 步 | FP8 | 1192 ms | 10.77 s | 1.20 倍 | 19.5 dB | 0.177 |
| Z-Image Turbo，8 步 | **INT8 ConvRot** | **742 ms** | **7.15 s** | **1.81 倍** | **26.1 dB** | **0.058** |
| Anima，30 步，CFG | BF16 | 769 ms | 23.84 s | 1 | – | – |
| Anima，30 步，CFG | FP8 | 746 ms | 23.18 s | 1.03 倍 | 18.4 dB | 0.262 |
| Anima，30 步，CFG | **INT8 ConvRot** | **628 ms** | **19.61 s** | **1.22 倍** | **26.4 dB** | **0.051** |
| klein base 4B，30 步，CFG | BF16 | 1527 ms | 47.71 s | 1 | – | – |
| klein base 4B，30 步，CFG | FP8 | 1511 ms | 47.16 s | 1.01 倍 | 15.7 dB | 0.347 |
| klein base 4B，30 步，CFG | FP8 (scaled) | 1765 ms | 54.88 s | 0.87 倍 | 22.1 dB | 0.095 |
| klein base 4B，30 步，CFG | **INT8 ConvRot** | **1020 ms** | **32.45 s** | **1.47 倍** | **27.0 dB** | **0.036** |

FP8 不加快计算，只省显存；Z-Image 的 BF16 每张还要花 2.3 秒换入换出权重。INT8 又快又更接近原图。T4 不支持：INT8 矩阵乘需要 SM 8.0 以上，T4 会按原精度载入，所以第二张卡改用 A100。

**实施步骤**：

1. ~~先在已支持的 Z-Image 和 Anima 上对比 BF16、FP8、INT8~~：已完成，收益真实存在。
2. ~~补 klein~~：已完成。双流块和单流块的线性层做 INT8，输入输出投影、调制、时间和文本嵌入保持高精度。
3. 补 Qwen-Image v1，然后 Wan、FLUX.1、Chroma。每个模型族单独一个 PR。
4. ~~选项改名为通用的 “int8 (ConvRot)”，保留旧值的读取~~：已完成。
5. 量化结果缓存到磁盘，避免每次载入重算。先测量化耗时，不明显就不做。
6. 对没有量化文件的 BF16 大模型，在界面建议里推荐该选项。

**融合内核**：上游有把归一化、调制和 QKV 投影并成一个 INT8 算子的提案，Z-Image 在 AMD 卡上每步快 [13%](https://github.com/Comfy-Org/ComfyUI/pull/16674)，查到的页面显示该提案尚未合并（页面抓取于 12 月初）。等它进入正式版再评估，不要自己写。

**INT8 之后重测编译**：矩阵乘变快后，其余运算占比上升，`torch.compile` 的收益可能变大。社区在一台 GB10 上测到 Krea 2 INT8 从 13.2 s 降到 [10.0 s](https://github.com/Comfy-Org/comfy-kitchen/issues/280)。

### P3 蒸馏权重一键配方

**原理**：蒸馏后的模型用 4 到 8 步、不需要 CFG，就能接近原模型 30 到 50 步的效果。30 步带 CFG 是 60 次前向，4 步是 4 次。

| 模型族 | 可用权重 | 步数 | 许可 |
| --- | --- | --- | --- |
| Anima | [Anima-Turbo](https://huggingface.co/circlestone-labs/Anima) | 8–12 | 非商用 |
| FLUX.2 klein | [klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 4 | 4B 为 Apache-2.0，9B 非商用 |
| FLUX.2 klein | [Sana-Sprint LoRA](https://huggingface.co/radames/FLUX.2-klein-Sana-Sprint) | 1–2 | Apache-2.0 |
| FLUX.2 dev | [Turbo LoRA](https://huggingface.co/fal/FLUX.2-dev-Turbo) | 8 | FLUX dev 非商用 |
| FLUX.3 klein | [官方蒸馏版](https://docs.bfl.ai/flux_3/flux3_image_klein) | 16 | FLUX Kommunity |
| FLUX.3 klein | [PDD LoRA](https://huggingface.co/NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps) | 4 / 8 | FLUX Kommunity |
| Qwen-Image / 2512 / Edit | [Lightning](https://github.com/ModelTC/Qwen-Image-Lightning) | 4 / 8 | Apache-2.0 |
| Qwen-Image 2.1 | [官方 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | 8 | Qwen Research（非商用） |
| Qwen-Image 2.1 | [Lightning v2](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning-v2-RL) | 4 | Qwen Research（非商用） |
| Krea 2 | [Turbo](https://github.com/krea-ai/krea-2) | 8 | Krea 社区许可 |
| ERNIE-Image | [Turbo](https://huggingface.co/baidu/ERNIE-Image-Turbo) | 8 | Apache-2.0 |
| MOSS-Image SFT | [Turbo v1](https://huggingface.co/kefallrain/moss-sft-turbo-v1) | 8 | Apache-2.0 |
| Wan 2.2 14B | [4 步 LoRA](https://huggingface.co/lightx2v/Wan2.2-Distill-Loras) | 4 | Apache-2.0 |
| SDXL | [DMD2](https://github.com/tianweiy/DMD2) | 4 | 非商用 |

**实施步骤**：

1. 在 `backend/nn/dit_advice.py` 的现有建议机制里补配方：步数、CFG、采样器、调度器、shift。
2. 按文件名和元数据识别 Turbo / Lightning 权重，参数不匹配时给出“一键应用推荐设置”。
3. 识别 LoRA 自带的 σ 表并优先使用。许多蒸馏权重只在训练用的 σ 上有效，用错会明显变差。
4. FLUX.3 的 PDD LoRA 带有按步切换的输出头，不能当普通 LoRA 载入，要单独支持，否则应明确拒绝。
5. 界面标出许可，并提醒蒸馏会降低多样性。

不建议自己训练蒸馏模型：成本高，而且主要模型族已有现成权重。

### P4 旋转等量调度

**原理**：采样轨迹有的地方弯、有的地方直。[TORS](https://github.com/zju-pi/TORS)（Apache-2.0）按曲率和挠率分配步数，每步转过的角度相同。

**论文结果**：FLUX.1-dev 用 10 步，GenEval 由普通 10 步的 0.57 升到 0.67，50 步为 0.65。Qwen-Image 直接套用 FLUX 的调度，10 步的 ImageReward 由 0.91 升到 1.12，50 步为 1.18。作者自己的总结是 10 步接近普通 20 步。

**对本仓库的意义**：稳妥的目标是把 24–30 步降到 12–15 步。

**实施步骤**：

1. 写一个离线脚本，每个模型族采集约 100 条 100 步轨迹，算出累计旋转曲线。论文在一张 A6000 上对 FLUX 用了约 3 小时，对 SD3.5 约 1 小时。
2. 只把曲线作为小型数值表放进仓库，在 `modules/sd_schedulers.py` 注册一个调度器，按步数插值。
3. 先用论文公开的 FLUX 调度在 Qwen-Image 和 klein 上试，效果好再采集自己的数据。
4. 与 Euler、DPM++ 2M、UniPC、Res Multistep 分别测试；它依赖平滑轨迹，不推荐配合 SDE 类采样器。

它和 P1 可以叠加：低分辨率段用这种调度，把 20 步降到 10–12 步。

### P5 改进步缓存

**现状的问题**：预热步数固定，跳步主要按计划执行，没有判断“这一步能不能跳”。

**近期结果**（[AutoCache 论文](https://arxiv.org/html/2612.03856v2) 的对比，H100，1024²）：

| 方法 | Qwen-Image 2.1，40 步 | FLUX.3 klein base，50 步 |
| --- | --- | --- |
| TeaCache | 2.13 倍，20.1 dB | 1.85 倍，22.5 dB |
| MagCache | 2.99 倍，25.6 dB | 1.86 倍，26.7 dB |
| DiCache | 2.81 倍，28.8 dB | 1.88 倍，29.0 dB |
| SeaCache | 2.85 倍，27.9 dB | 1.90 倍，31.9 dB |
| AutoCache | 3.14 倍，29.4 dB | 1.99 倍，32.8 dB |

共同点是**先判断误差再决定是否跳步**，而且跳步时复用残差，而不是外推很远。

**实施步骤**：

1. 在 `lib_spectrum/modes.py` 上加误差判断：用现有 SEA 滤波后的输入变化量累计误差，超过阈值才重算。仓库已有 `sea.py`，只需接到判断上。
2. 把固定预热 10 步改为“误差阈值加较小的最低预热”。之前把预热降到 5 或 6 会改变构图，所以最低值必须逐模型标定，不能统一调低。
3. 加入 DiCache 的探针：每步只跑前几个块，用浅层变化估计整体变化。`FirstBlock` 模式已有相同结构，可以扩展。
4. 正负提示词两路分别累计误差，但同一步必须一起跳，否则 CFG 差值会失真。
5. 用 P0 的提示词集比较所有模式。**被新方法全面超过的旧模式要删掉**，目前模式已经偏多。
6. 省显存可参考 [LiteCa](https://arxiv.org/pdf/2612.06318)：用低秩形式保存历史，论文报告缓存减少 90% 以上。

目标：30 步模型达到约 2 倍，PSNR 不低于现有模式。

### P6 少步模型的缓存

8 步 Turbo 模型目前几乎用不上步缓存，因为默认预热就占了 10 步。

[少步缓存研究](https://arxiv.org/html/2611.25248v1) 在 Qwen-Image-Lightning 8 步上，第 0、1、3、5、7 步完整计算，其余复用：

| 方法 | 加速 | PSNR |
| --- | --- | --- |
| 整体残差复用（TeaCache） | 1.42 倍 | 19.2 dB |
| 分支复用加标定（CalibCache） | 1.51 倍 | 19.5 dB |

4 步模型只有 1.2 到 1.3 倍。

两种方法差距很小，所以**先用现有的整体接缝**，不要为分支级缓存去改每个模型的块：

1. 步数不超过 10 时，改用固定模式：前两步和最后一步完整计算，中间隔步复用。
2. 适用 Z-Image Turbo、Krea 2 Turbo、ERNIE Turbo、Qwen Lightning 8 步、Anima Turbo。
3. 默认关闭。约 19 dB 意味着细节会明显不同，要在界面说明。

### P7 双卡 CFG 并行

**原理**：正负提示词两次前向互不依赖，各放一张卡。每步只交换一次输入和输出，普通 PCIe 就够。

ComfyUI 的 [CFG Split 节点](https://docs.comfy.org/built-in-nodes/MultiGPU_WorkUnits) 报告最高 1.95 倍，要求两张同型号的 Ampere 或更新的显卡。

**实施步骤**：

1. 在 `backend/sampling/sampling_function.py` 的 `calc_cond_uncond_batch` 处，把两路任务分给两份模型副本。
2. 启动参数显式开启，检测到两张同型号卡才生效。
3. 第一版只支持普通文生图和图生图；遇到 ControlNet、会改模型的扩展、放不下的模型时退回单卡并说明原因。
4. 与 CFG 缓存互斥：负提示词一路被跳过时，第二张卡会闲着。

对不用 CFG 的蒸馏模型没有帮助。这类用户应该一张卡跑一个任务，吞吐量直接翻倍，画质零损失。

序列并行（[xDiT](https://github.com/xdit-project/xDiT)、Ulysses）两卡约 1.4 到 1.8 倍，也能用于无 CFG 模型，但每个模型都要改注意力。只有视频成为重点时才值得做。

### P8 4-bit 量化扩展

**社区结果**：

- [Nunchaku Lite](https://nunchaku-lite.readthedocs.io/en/latest/benchmarks)：klein 4B 快 1.54 倍，klein 9B 快 1.79 倍，Z-Image Turbo 快 1.68 倍，Qwen-Image 快 1.59 倍，都对 BF16。
- [FLUX.3 klein FP4](https://huggingface.co/tonera/flux-3-image-klein-nunchaku)：RTX 5090 上快 3.1 倍。
- [Krea 2 Turbo W4A4](https://huggingface.co/felipesztutman/Krea-2-Turbo-W4A4-Nunchaku)：快 1.44 倍。

**现状**：仓库只支持 FLUX.1、Qwen-Image 和 Z-Image 的 SVDQuant，而且依赖单独的 Nunchaku 安装包：它只支持 NVIDIA，并且必须与 PyTorch、CUDA 版本严格对应。

**实施步骤**：

1. comfy-kitchen 已提供 `scaled_mm_svdquant_w4a4`，支持 NVIDIA 和 AMD。先验证它能否替代 Nunchaku 内核跑现有 Z-Image 文件，对比速度和误差。
2. 能替代的话，就不再需要与 PyTorch 版本绑定的额外安装包，AMD 用户也可能用上。
3. 然后加 klein 和 FLUX.3 的 SVDQuant 权重映射。
4. 不推荐纯 W4A4 ConvRot 作默认：上面的测试里 LPIPS 为 0.315，图像差别明显，只适合草稿或显存极小的机器。

### P9 Apple GPU

**社区结果**（[M5 测试](https://rootonchair.github.io/2026-11-16-nunchaku-lite-apple-silicon)）：

- PyTorch 在 MPS 上的注意力约 3.5 TFLOPS，MLX 的注意力内核约 13 TFLOPS。同一次注意力由 74 ms 降到 20 ms。
- 该项目在 PyTorch 里直接编译 MLX 的 Metal 内核（MIT 许可），不需要安装 MLX。
- klein 4B 每步由 BF16 的 4.94 s 降到 INT8 的 2.22 s，快 2.23 倍。

**结论：M4 上不采用；M5 没有机器可测。** 本机实测（M4 10 核，macOS 27.2，PyTorch 2.14.0，MLX 0.33.0，BF16，中位数）：

| 单次运算 | 仓库默认 | PyTorch SDPA | MLX |
| --- | --- | --- | --- |
| 注意力，24 头 × 4608 token（klein） | 95–104 ms | 77–80 ms | 80–81 ms |
| 注意力，16 头 × 4096 token（Anima） | 50–54 ms | 41–42 ms | 43 ms |
| 注意力，30 头 × 4128 token（Z-Image） | 97–106 ms | 79–82 ms | 81–82 ms |
| 线性层 3072 → 9216，4608 token | 68 ms | 72 ms | 71 ms，8-bit 权重 77 ms |

- MLX 的注意力内核和 PyTorch 自带的 SDPA 一样快，都约 3.3 TFLOPS，已经是这块芯片的上限。上面 3.5 与 13 TFLOPS 的差距来自 M5 的神经加速器。
- 8-bit 权重比 BF16 慢约 10%，INT8 线性层在 M4 上只省显存。
- 仓库默认路径比 SDPA 慢约 20%，但注意力占比不大：Anima 1024²、8 步整张图由 94.9 s 降到 92.7 s，只快 1.02 倍。环境变量 `REMI_MPS_SDPA=1` 已经能打开 SDPA，不需要再改。

要在 M5 上继续，需要一台 M5 和 macOS 26 以上。不建议整体迁移到 MLX，那等于重写所有模型。

### P10 按需换页的显存管理

**原理**：[comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo) 先为权重预留虚拟地址，用到时才分配显存，紧张时按优先级回收。ComfyUI 已在 NVIDIA 上默认启用。

**对本仓库的意义**：模型装得下显存时没有加速。它的价值在于 Wan 2.2 双模型、大文本编码器和小内存机器，免去手动设置保留显存。

**代价**：必须在导入 PyTorch 之前初始化，要求 PyTorch 2.8+ 和 CUDA 12.8+，会接管 `memory_management.py`、`patcher/base.py` 的大部分职责，并与刚做好的 `block_prefetch.py` 重叠。

建议先用实测回答一个问题：Wan 2.2 14B 在 16 GB 卡上，现有预取与 ComfyUI 差多少。差距小于 15% 就不做。

## 5. 较小但值得顺手做的项目

| 项目 | 做法 | 依据 |
| --- | --- | --- |
| 尾段关闭 CFG | 正负两路接近时停止计算负提示词。已有早段跳过和 NGMS，补一个按相似度触发的尾段 | [Adaptive Guidance](https://ojs.aaai.org/index.php/AAAI/article/download/32192/34347) 报告省 25% 计算 |
| 视频用轻量 VAE | 支持 LightVAE / LightTAE 解码，作为可选项 | Wan 480p 81 帧解码由 1.85 s 降到 [0.14 s](https://github.com/sgl-project/sglang/pull/44018)，38 dB |
| FLUX.2 小解码器 | 载入器已能识别，界面里推荐即可 | [官方](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) 称解码快约 1.4 倍，Apache-2.0 |
| 参考图 K/V 缓存 | 支持 klein 9B KV 专用权重 | [官方](https://github.com/black-forest-labs/flux2/blob/main/docs/flux2_klein_kv_cache.md) 1 张参考图快 1.4 倍，4 张快 2.2 倍。普通权重不能直接用 |
| 流水线重叠 | 上一张在 VAE 解码和保存时，下一个任务先做文本编码 | 只提高连续任务的吞吐量，收益待 P0 数据确认 |
| 分段采样留在 GPU | 高清修复目前经过 CPU 和 PIL 图像往返 | P1 上线且测到往返占比明显后再做 |

## 6. 不建议做

| 方向 | 原因 |
| --- | --- |
| 继续融合 AdaLN、RMSNorm 等小算子 | 实测不到 1%，还改变图像 |
| 把 `torch.compile` 当主要手段 | 实测 1% 到 5%。论文的 1.5 倍以未优化的 diffusers 为基准 |
| 1024² 图像用稀疏注意力 | 实测约 0；1536² 也只有 4% 到 13% |
| 合并 token（ToMA 一类） | 论文在 FLUX 上只有 1.05 到 1.13 倍 |
| TensorRT | 每种尺寸和 LoRA 都要重新导出，与 LoRA、ControlNet、扩展生态冲突 |
| 自行训练蒸馏模型 | 成本高，已有现成权重 |

## 7. 组合方案

| 用户目标 | 推荐组合 | 说明 |
| --- | --- | --- |
| 最快出图 | P3 蒸馏 + P2 INT8 | 步数和单步成本相乘，8 步模型可再试 P1 |
| 保留原模型的多样性和 CFG | P1 分段采样 + P2 INT8 | klein、Qwen 估算共约 4–5 倍 |
| 尽量与原图一致 | P2 INT8 + P5 步缓存 | 估算约 2.5–3 倍，构图基本不变 |
| 视频 | 4 步 LoRA + INT8 + 轻量 VAE | 长视频可再加现有 Radial Attention |
| 两张同型号卡 | P7，或每卡一个任务 | 无 CFG 时选后者 |

不要叠加：P1、P4、P5 全开。三者都减少有效步数，误差会累加。最多两个，并重新验证画质。

## 8. 验收标准

每个方向合并前都要满足：

1. **默认关闭**，关闭时输出与改动前逐像素一致。
2. **真实模型**、至少两种显卡，L4 必测，另一张从 T4、A100 中选。
3. **速度**：交替运行，报告中位数。整个请求少于 10% 的提升不合并，除非改动很小。
4. **画质**：
   - 同图类方法（P2、P5）：构图不变，PSNR 不低于现有同类选项。
   - 异图类方法（P1、P3、P4）：提示词符合度下降不超过 3%，盲评中选原图的比例不超过 60%。
5. **兼容性**：LoRA、ControlNet、图生图、重绘、高清修复逐项说明支持或自动退回，不能静默出错。
6. **可复现**：生效的加速项和参数写入生成信息。
7. **替换旧代码**：新方法全面更好时删除旧模式。

## 9. 分阶段计划

**第一阶段：验证**

- P0 计时与评分。
- 用现有功能验证 P1，不改代码。
- 在已支持的模型上测 INT8 线性层。

这一阶段决定后面投入多少。P1 画质不合格，就把 P4 和 P5 提前。

**第二阶段：主要收益**

- P1 做成正式功能。
- P2 补 klein 和 Qwen-Image v1，再补其余模型。
- P3 配方与自动识别。

**第三阶段：进一步压缩步数**

- P4 调度，P5 步缓存，P6 少步缓存。
- 清理被取代的缓存模式。

**第四阶段：按硬件需求选做**

- P7 双卡，P8 4-bit，P9 Apple，P10 显存管理。

每项单独一个 PR，互不依赖，可以随时停下。

## 10. 尚未确认的事项

- 所有估算都没有在本仓库跑过。
- 固定开销只在 Anima 上测过，不到 1 秒；P1 的估算仍按 3 秒假设。
- 代码许可（2026-12-24 核对）：AutoCache 为 MIT，comfy-aimdo 为 GPL-3.0，TORS 为 Apache-2.0。DiCache 和 SeaCache 的仓库没有许可文件，只能参考论文，不能抄代码；SeaCache 在 diffusers（Apache-2.0）里另有实现。
- `scaled_mm_svdquant_w4a4` 在仓库所用的 comfy-kitchen 0.2.43 里已有接口，但没有运行过，速度和误差未知。
- FLUX.2 使用专用调度器，P1 中的 σ 换算表不适用，要单独计算。
- Nunchaku Lite 的基准没有核对显卡型号，不能直接推到 L4 或 T4。
