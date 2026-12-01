# Roadmap

Models Remi does not run yet, in rough order of priority within each group. Licences were taken from the model cards and are not legal advice: read each model's licence before you use its weights.

Until a model on this list is supported, loading it stops with an error. The ones whose files resemble a family Remi runs are refused by name: LongCat-Image, Ovis-Image and Chroma1-Radiance (FLUX.1 / Chroma layout), Qwen-Image-Layered and Mage-Flow (Qwen-Image layout), NewBie-Image (Lumina 2 layout), Cosmos-Predict2 (Anima's DiT without its LLM adapter), and Wan 2.2 TI2V-5B, VACE, Fun Control, Fun Camera, Animate, S2V and Wan-Dancer (Wan 2.1 / 2.2 layout). Ming-Image Design is Z-Image's DiT without its two pad tokens, which tells it apart in every published file and folder; Ming's Layer DiT and Wan Animate 2 have exactly the keys and shapes of Z-Image and Wan 2.1 I2V 14B, so they are refused by the model name their file carries (ComfyUI's metadata or a GGUF's name), and a copy saved without it loads as Z-Image or Wan. HiDream-I1 / E1, Ideogram 4, MiniMax-H3, OmniGen2, Boogu-Image, HunyuanImage 2.1, HunyuanVideo, Kandinsky 5, LTX-2, PixArt-Sigma, Sana, AuraFlow and FLUX.1 Redux are named too; the other files checked stop with the unnamed "Failed to recognize model".

## Image models

| Model | Weights | Licence | Notes |
| --- | --- | --- | --- |
| MiniMax-H3-Image (and P-Image-OSS) | `MiniMaxAI/MiniMax-H3-Image`, `Comfy-Org/MiniMax-H3-Image` | MiniMax H3 Image Community License (revenue and territory limits reported; read it first) | New ~20B DiT and VAE; Qwen3-VL-32B text encoder. Text-to-image and multi-reference editing in one checkpoint. |
| LongCat-Image, LongCat-Image-Edit / Edit-Turbo | `meituan-longcat/LongCat-Image*`, `Comfy-Org/LongCat-Image` | Apache-2.0 | FLUX-style DiT with the Qwen2.5-VL-7B text encoder and the FLUX VAE, all already in Remi. |
| Qwen-Image-Layered | `Qwen/Qwen-Image-Layered`, `Comfy-Org/Qwen-Image-Layered` | Apache-2.0 | Splits an image into RGBA layers; needs a layered VAE and multi-layer output. |
| HiDream-I1 (Full, Dev, Fast), HiDream-E1.1 | `HiDream-ai/HiDream-I1-*`, `HiDream-ai/HiDream-E1-1`, `Comfy-Org/HiDream` | MIT | 17B mixture-of-experts DiT; four text encoders (CLIP-L, CLIP-G, T5-XXL, Llama-3.1-8B). |
| Ideogram 4 | `ideogram-ai/ideogram-4-fp8`, `Comfy-Org/Ideogram-4` | Non-commercial | New 9.3B DiT; Qwen3-VL-8B text encoder and FLUX.2 VAE are in Remi. |
| Mage-Flow, Mage-Flow-Edit (base, turbo) | `Comfy-Org/Mage-Flow` | MIT (per the Comfy-Org card) | ~4B DiT; Qwen3-VL-4B text encoder (as Krea 2) and the FLUX.2 latent format. |
| OmniGen2, Boogu-Image (base, turbo, edit) | `OmniGen2/OmniGen2`, `Boogu/Boogu-Image-0.1-*`, `Comfy-Org/OmniGen-2`, `Comfy-Org/Boogu-Image` | Apache-2.0 | One DiT for both; editing and in-context generation with reference images. |
| Ovis-Image 7B | `ATH-MaaS/Ovis-Image-7B`, `Comfy-Org/Ovis-Image` | See the model card | FLUX variant with its own text encoder; strong text rendering. |
| PixelDiT text-to-image 1.3B | `Comfy-Org/PixelDiT` | See the model card | Pixel-space DiT; its network is already in Remi for PiD. |
| Cosmos-Predict2 Text2Image 2B / 14B | `nvidia/Cosmos-Predict2-*`, `Comfy-Org/Cosmos-Predict2` | NVIDIA Open Model License | Same DiT as Anima; needs the old T5-XXL v1.0 text encoder and the 14B width. |
| Chroma1-Radiance | `lodestones/Chroma1-Radiance` | Apache-2.0 | Pixel-space Chroma (no VAE); still training upstream. |
| FLUX.1 Redux | `black-forest-labs/FLUX.1-Redux-dev` | FLUX.1 [dev] Non-Commercial | Image-prompt adapter for FLUX.1; needs a SigLIP image encoder. |
| NewBie-Image Exp0.1 | `NewBie-AI/NewBie-image-Exp0.1` | Non-commercial | Anime model on the Lumina 2 DiT; Gemma-3-4B and Jina-CLIP-v2 text encoders. |
| Ming-Image 0.2 Design | `inclusionAI/Ming-Image-0.2-Design`, `Comfy-Org/Ming-Image` | MIT | Z-Image-derived DiT with a new mixture-of-experts text encoder (Ling). |
| HiDream-O1-Image, SenseNova U1.5 / U1.6 | `HiDream-ai/HiDream-O1-Image`, `sensenova/SenseNova-U1.6-8B-MoT` | MIT, Apache-2.0 | Unified language-model generators in pixel space (no VAE). |
| Microsoft Lens | `microsoft/Lens`, `Comfy-Org/Lens` | MIT | GPT-OSS-20B text encoder; FLUX.2 VAE. |
| HunyuanImage 2.1 | `tencent/HunyuanImage-2.1` | Tencent Hunyuan Community | Shares its DiT with HunyuanVideo 1.5 (below); 2K native. |
| Kandinsky 5 Image Lite | `kandinskylab/*` | See the model card | Qwen2.5-VL-7B + CLIP-L text encoders and FLUX VAE, all in Remi. |
| PixArt-Sigma, Sana / Sana-Sprint, AuraFlow, Kolors | official repos | Various | Older or low-demand models. |
| GLM-Image, Nemotron-Labs-Image 30B-A3B, HunyuanImage 3.0 | official repos | Various | Autoregressive generators; HunyuanImage 3.0 (80B) is beyond a local WebUI for now. |

## Video models

Video models wait for front-end work: start-image and control-video inputs, frame-rate and duration controls, and a video player.

| Model | Weights | Licence | Notes |
| --- | --- | --- | --- |
| Wan 2.2 TI2V-5B | `Wan-AI/Wan2.2-TI2V-5B`, `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` | Apache-2.0 | Text and image to video at 720p; the Wan 2.2 48-channel VAE is already in Remi (Bria FIBO uses it). |
| Wan 2.1 / 2.2 Fun Control, InP, Camera | `alibaba-pai/Wan2.*-Fun-*`, Comfy-Org Wan repos | Apache-2.0 | Control video, inpaint and first/last-frame inputs; Fun Control matches no Wan class today. |
| Wan 2.1 VACE, Wan 2.2 Fun VACE | `Wan-AI/Wan2.1-VACE-*` | Apache-2.0 | VACE control blocks. |
| Wan 2.2 Animate / Wan Animate 2, SCAIL-2 | `Wan-AI/Wan2.2-Animate-14B`, `Comfy-Org/Wan-Animate-2`, `zai-org/SCAIL-2` | Apache-2.0, MIT | Character animation from pose and face videos. |
| Wan 2.2 S2V, Wan-Dancer | `Wan-AI/Wan2.2-S2V-14B`, `Wan-AI/Wan-Dancer-14B` | Apache-2.0 | Audio-driven video; needs an audio encoder and audio input. |
| LTX-2 / 2.3 / 2.5 | `Lightricks/LTX-2*` | LTX-2 Community License | Video with audio; new DiT, Gemma text encoder, video and audio VAEs. |
| HunyuanVideo 1.5, HunyuanVideo 1.0 | `tencent/HunyuanVideo-1.5`, `tencent/HunyuanVideo` | Tencent Hunyuan Community | 1.5 also unlocks HunyuanImage 2.1. |
| MiniMax H3 (video and audio) | `MiniMaxAI/MiniMax-H3` | MiniMax H3 Community License | Shares its DiT and text encoder with MiniMax-H3-Image. |
| Cosmos-Predict2 Video2World, Kandinsky 5 Video, SANA-Video, Mochi 1, CogVideoX, PAN 2, Bernini-R | official repos | Various | Lower priority. |
| Video upscalers: SeedVR2, RelayVSR | official repos | Various | A separate upscaling feature. |
