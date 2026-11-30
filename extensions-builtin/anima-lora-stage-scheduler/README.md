# Anima LoRA Stage Scheduler

English | [中文](README_zh.md)

Built-in Forge Neo Remi extension (expand **Anima LoRA Stage Scheduler** in txt2img or img2img) for scheduling when Anima LoRAs take effect during sampling — composition, character-feature, or style stages — with independent Base and Hires. fix schedules.

## Features

- **Stage scheduling**: allow-only or block-only intervention with built-in composition, character, and style templates, plus custom template save/rename/delete/combine management (built-in templates are read-only).
- **Target scopes**: auto-detect Anima LoRAs, all prompt LoRAs, or an explicit target list.
- **Shift-aware timing**: higher Forge Shift / Distilled CFG values shift automatic stage windows later.
- **Stage windows at Shift 3**: composition `0`–`0.32` (front-loaded), character `0.20`–`0.74` (smooth), style `0.05`–`1` held at full strength. On Anima a LoRA's look (line work, shading, palette) is set in the first tenth of the schedule, so the style stage starts there. Upstream's `0.62`–`1` window, eased to zero at both ends, kept none of a style LoRA's look, and a window held from `0.30` kept little of it. The style-ban templates (**仅禁止画风阶段介入**, **防画风过拟合**) block the LoRA from the first step to `0.40` instead (later with Shift, up to `0.55`), the steps that set its look: measured with a style LoRA (2B, 3.8B, real weights), they leave `0.00`–`0.10` of its look and the image is close to the one without the LoRA, where blocking the style window itself left about half. The block covers the whole composition window and the start of the character one, so **防画风过拟合** keeps only the character window from `0.40` on (`0.40`–`0.74`): timing cannot keep a LoRA's subject on Anima while dropping its style.
- **Hires. fix controls**: inherit Base schedule, define an independent Hires schedule, or disable all/selected LoRA tags during Hires. fix.
- **Per-LoRA overrides**: assign different templates per LoRA with one rule per line (`lora_name=template_name` or `<lora:name:0.8>=template_name`); unlisted LoRAs use the panel template.
- **Localization**: follows the WebUI's active language (`localizations/zh_CN.json`).

## Timing Controls

- **Start / End ratio (`0`–`1`)**: position on the full noise schedule (Hires. fix / img2img passes start around `1 - denoising strength`). Turning **Auto timing from Shift** off replaces template stages with this single window.
- **Peak ratio & Strength curve**: `smooth`, `hold`, `triangle`, `front`, or `back` (used on manual windows or stage-less custom templates; auto templates carry per-stage curves).
- **Stage strength multiplier**: scales final LoRA strength inside the active window (including with auto timing).

## Infotext & API

- **Infotext**: records active panel settings as `Anima LoRA stage ...` keys using fixed internal codes (`auto`/`all`/`targets`, curve names, `none`/`all`/`selected`) so EN/ZH UIs paste interchangeably. Non-zero panel weight is recorded separately while leaving prompt `<lora:...>` tags intact; missing custom templates warn in the console without changing the dropdown.
- **API (`alwayson_scripts`)**: 16 args in panel order — `enabled`, base (`base_target_mode`, `base_target_loras`, `base_panel_weight`, `base_template`, `base_lora_templates`, `base_timing`), `hr_independent`, matching six `hr_*` args, `hr_disable_mode`, `hr_disable_tags`. Each `*_timing` is `{"auto", "start", "end", "peak", "strength", "curve"}`. Legacy 26-arg Gradio payloads are rejected.

## Settings of the old extension

### Not carried over

Checked by `tests/test_remi_extension_settings.py`:

| Setting | Why |
|---|---|
| `anima_lora_stage_scheduler_language` | The panel's own language radio (`zh` / `en`, default `zh`, applied on Reload UI). The panel now follows the WebUI's language like every other panel: pick English or 简体中文 in the header (Appearance → Language), which switches without a reload; the setting *Language* (`localization`) is the default for browsers that have not picked one. Its Chinese texts are in `localizations/zh_CN.json`, and infotext pastes between the two languages. |

## Notes

- Built-in template keys stay stable for compatibility, so some internal template keys remain Chinese.
- While enabled, Forge temporarily switches to on-the-fly (online) LoRA for the run (slower than merged LoRAs) and restores the previous setting afterward. Model files are never modified.
- License: see [LICENSE](LICENSE) and [LICENSE_zh.md](LICENSE_zh.md).
