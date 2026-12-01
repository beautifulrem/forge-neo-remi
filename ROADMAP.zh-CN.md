# 路线图

Remi 尚未支持的模型，每组内大致按优先级排列。许可证信息取自模型卡，不构成法律意见：使用权重前请阅读各模型的许可证。

在支持之前，加载列表中的模型会报错。文件结构与 Remi 已支持家族相近的模型会被点名拒绝：LongCat-Image、Ovis-Image 和 Chroma1-Radiance（FLUX.1 / Chroma 结构），Qwen-Image-Layered 和 Mage-Flow（Qwen-Image 结构），NewBie-Image（Lumina 2 结构），Cosmos-Predict2（Anima 的 DiT，但没有 LLM adapter），以及 Wan 2.2 TI2V-5B、VACE、Fun Control、Fun Camera、Animate、S2V 和 Wan-Dancer（Wan 2.1 / 2.2 结构）。Ming-Image Design 是去掉两个 pad token 的 Z-Image DiT，所有已发布的文件和文件夹都能据此认出；Ming 的 Layer DiT 和 Wan Animate 2 的键和形状与 Z-Image、Wan 2.1 I2V 14B 完全相同，因此按文件自带的模型名（ComfyUI 元数据或 GGUF 名称）拒绝，不带这些信息另存的副本仍会按 Z-Image 或 Wan 加载。HiDream-I1 / E1、Ideogram 4、MiniMax-H3、OmniGen2、Boogu-Image、HunyuanImage 2.1、HunyuanVideo、Kandinsky 5、LTX-2、PixArt-Sigma、Sana、AuraFlow 和 FLUX.1 Redux 也会被点名；其余已检查的文件报未点名的 "Failed to recognize model" 错误。

## 图片模型

| 模型 | 权重 | 许可证 | 说明 |
| --- | --- | --- | --- |
| MiniMax-H3-Image（及 P-Image-OSS） | `MiniMaxAI/MiniMax-H3-Image`、`Comfy-Org/MiniMax-H3-Image` | MiniMax H3 Image Community License（据报有营收和地区限制，请先阅读原文） | 新的约 20B DiT 和 VAE；文本编码器为 Qwen3-VL-32B。同一权重支持文生图和多参考图编辑。 |
| LongCat-Image、LongCat-Image-Edit / Edit-Turbo | `meituan-longcat/LongCat-Image*`、`Comfy-Org/LongCat-Image` | Apache-2.0 | FLUX 式 DiT，文本编码器 Qwen2.5-VL-7B 和 FLUX VAE 都已在 Remi 中。 |
| Qwen-Image-Layered | `Qwen/Qwen-Image-Layered`、`Comfy-Org/Qwen-Image-Layered` | Apache-2.0 | 把图片拆成多个 RGBA 图层；需要分层 VAE 和多图层输出。 |
| HiDream-I1（Full、Dev、Fast）、HiDream-E1.1 | `HiDream-ai/HiDream-I1-*`、`HiDream-ai/HiDream-E1-1`、`Comfy-Org/HiDream` | MIT | 17B 混合专家 DiT；四个文本编码器（CLIP-L、CLIP-G、T5-XXL、Llama-3.1-8B）。 |
| Ideogram 4 | `ideogram-ai/ideogram-4-fp8`、`Comfy-Org/Ideogram-4` | 非商用 | 新的 9.3B DiT；Qwen3-VL-8B 文本编码器和 FLUX.2 VAE 已在 Remi 中。 |
| Mage-Flow、Mage-Flow-Edit（base、turbo） | `Comfy-Org/Mage-Flow` | MIT（据 Comfy-Org 模型卡） | 约 4B DiT；文本编码器 Qwen3-VL-4B（与 Krea 2 相同），FLUX.2 潜空间格式。 |
| OmniGen2、Boogu-Image（base、turbo、edit） | `OmniGen2/OmniGen2`、`Boogu/Boogu-Image-0.1-*`、`Comfy-Org/OmniGen-2`、`Comfy-Org/Boogu-Image` | Apache-2.0 | 两者共用一个 DiT；支持参考图编辑和上下文生成。 |
| Ovis-Image 7B | `ATH-MaaS/Ovis-Image-7B`、`Comfy-Org/Ovis-Image` | 见模型卡 | FLUX 变体，自带文本编码器；文字渲染能力强。 |
| PixelDiT 文生图 1.3B | `Comfy-Org/PixelDiT` | 见模型卡 | 像素空间 DiT；网络已随 PiD 在 Remi 中。 |
| Cosmos-Predict2 Text2Image 2B / 14B | `nvidia/Cosmos-Predict2-*`、`Comfy-Org/Cosmos-Predict2` | NVIDIA Open Model License | 与 Anima 同一 DiT；需要旧版 T5-XXL v1.0 文本编码器和 14B 宽度。 |
| Chroma1-Radiance | `lodestones/Chroma1-Radiance` | Apache-2.0 | 像素空间的 Chroma（无 VAE）；上游仍在训练。 |
| FLUX.1 Redux | `black-forest-labs/FLUX.1-Redux-dev` | FLUX.1 [dev] Non-Commercial | FLUX.1 的图像提示适配器；需要 SigLIP 图像编码器。 |
| NewBie-Image Exp0.1 | `NewBie-AI/NewBie-image-Exp0.1` | 非商用 | 基于 Lumina 2 DiT 的动漫模型；文本编码器为 Gemma-3-4B 和 Jina-CLIP-v2。 |
| Ming-Image 0.2 Design | `inclusionAI/Ming-Image-0.2-Design`、`Comfy-Org/Ming-Image` | MIT | 源自 Z-Image 的 DiT，配新的混合专家文本编码器（Ling）。 |
| HiDream-O1-Image、SenseNova U1.5 / U1.6 | `HiDream-ai/HiDream-O1-Image`、`sensenova/SenseNova-U1.6-8B-MoT` | MIT、Apache-2.0 | 像素空间的统一语言模型生成器（无 VAE）。 |
| Microsoft Lens | `microsoft/Lens`、`Comfy-Org/Lens` | MIT | 文本编码器 GPT-OSS-20B；FLUX.2 VAE。 |
| HunyuanImage 2.1 | `tencent/HunyuanImage-2.1` | Tencent Hunyuan Community | 与下方 HunyuanVideo 1.5 共用 DiT；原生 2K。 |
| Kandinsky 5 Image Lite | `kandinskylab/*` | 见模型卡 | 文本编码器 Qwen2.5-VL-7B + CLIP-L 和 FLUX VAE 都已在 Remi 中。 |
| PixArt-Sigma、Sana / Sana-Sprint、AuraFlow、Kolors | 官方仓库 | 各不相同 | 较老或需求较低的模型。 |
| GLM-Image、Nemotron-Labs-Image 30B-A3B、HunyuanImage 3.0 | 官方仓库 | 各不相同 | 自回归生成器；HunyuanImage 3.0（80B）目前超出本地 WebUI 的承受范围。 |

## 视频模型

视频模型要等前端工作：起始图和控制视频输入、帧率和时长控制，以及视频播放器。

| 模型 | 权重 | 许可证 | 说明 |
| --- | --- | --- | --- |
| Wan 2.2 TI2V-5B | `Wan-AI/Wan2.2-TI2V-5B`、`Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | Apache-2.0 | 720p 文生视频和图生视频；Wan 2.2 的 48 通道 VAE 已在 Remi 中（Bria FIBO 在用）。 |
| Wan 2.1 / 2.2 Fun Control、InP、Camera | `alibaba-pai/Wan2.*-Fun-*`、Comfy-Org 的 Wan 仓库 | Apache-2.0 | 控制视频、重绘和首尾帧输入；Fun Control 目前匹配不到任何 Wan 模型类。 |
| Wan 2.1 VACE、Wan 2.2 Fun VACE | `Wan-AI/Wan2.1-VACE-*` | Apache-2.0 | VACE 控制模块。 |
| Wan 2.2 Animate / Wan Animate 2、SCAIL-2 | `Wan-AI/Wan2.2-Animate-14B`、`Comfy-Org/Wan-Animate-2`、`zai-org/SCAIL-2` | Apache-2.0、MIT | 由姿态和面部视频驱动的角色动画。 |
| Wan 2.2 S2V、Wan-Dancer | `Wan-AI/Wan2.2-S2V-14B`、`Wan-AI/Wan-Dancer-14B` | Apache-2.0 | 音频驱动视频；需要音频编码器和音频输入。 |
| LTX-2 / 2.3 / 2.5 | `Lightricks/LTX-2*` | LTX-2 Community License | 带音频的视频；新的 DiT、Gemma 文本编码器、视频和音频 VAE。 |
| HunyuanVideo 1.5、HunyuanVideo 1.0 | `tencent/HunyuanVideo-1.5`、`tencent/HunyuanVideo` | Tencent Hunyuan Community | 1.5 同时为 HunyuanImage 2.1 铺路。 |
| MiniMax H3（视频和音频） | `MiniMaxAI/MiniMax-H3` | MiniMax H3 Community License | 与 MiniMax-H3-Image 共用 DiT 和文本编码器。 |
| Cosmos-Predict2 Video2World、Kandinsky 5 Video、SANA-Video、Mochi 1、CogVideoX、PAN 2、Bernini-R | 官方仓库 | 各不相同 | 优先级较低。 |
| 视频放大：SeedVR2、RelayVSR | 官方仓库 | 各不相同 | 作为独立的放大功能。 |
