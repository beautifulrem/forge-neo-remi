<h1 align="center">Language Diffusion</h1>

<p align="center">
<sup>Multilingual UI catalogs, originally for <a href="https://github.com/Haoming02/sd-webui-forge-classic">Stable Diffusion WebUI Forge — Neo</a>, bundled with Forge Neo Remi</sup>
</p>

<p align="center">
🇮🇹  🇪🇸  🇫🇷  🇩🇪  🇨🇳  🇯🇵  🇧🇷  🇷🇺  🇰🇷  🇵🇱
</p>

<p align="center">
<sup>by <a href="https://github.com/xXIlRizzoXx">xXIlRizzoXx</a></sup>
</p>

---

Built-in Remi extension that ships ten UI translation catalogs. There is nothing to install: the catalogs in `localizations/` are served by `GET /api/v2/i18n/<locale>`, merged over the WebUI's core catalog (`localizations/<locale>.json` at the repository root), and the language is picked in the header (**Appearance → Language**), which lists every locale by its own name and switches without a page reload.

The **Language** setting (`localization`) sets the server's default language for browsers that have not picked one; [`scripts/language_diffusion_setup.py`](scripts/language_diffusion_setup.py) shows its choices in their own languages, re-scans the catalogs once extensions are loaded, and logs the active language. The Gradio-era parts of the original extension (flag icons in `javascript/`, `style.css`, the tooltip patch, the quicksettings pin and the reload on change) are gone: the SPA translates everything through the catalogs.

> [!Important]
> ### Native speakers — please help review
>
> The catalogs were **produced with machine-assisted translation** and lightly sanity-checked. They are functional but **not yet polished by native speakers**. Corrections are welcome as a Pull Request ([guide below](#contributing-translations)) or an [Issue](https://github.com/xXIlRizzoXx/sd-webui-language-diffusion/issues) listing the keys you would change.

## Locales

| Locale | File | Entries | Notes |
|---|---|---:|---|
| English (source) | _none — the source strings_ | — | always available |
| Italiano | [`it_IT.json`](localizations/it_IT.json) | 1,253 | seed translation |
| Español | [`es_ES.json`](localizations/es_ES.json) | 1,253 | seed translation |
| Français | [`fr_FR.json`](localizations/fr_FR.json) | 1,253 | seed translation |
| Deutsch | [`de_DE.json`](localizations/de_DE.json) | 1,253 | seed translation |
| 简体中文 | [`zh_CN.json`](localizations/zh_CN.json) | 686 | only texts the core catalog does not translate: Simplified Chinese lives in the WebUI's core `localizations/zh_CN.json`, complete for every core string |
| 日本語 | [`ja_JP.json`](localizations/ja_JP.json) | 1,253 | seed translation |
| Português (BR) | [`pt_BR.json`](localizations/pt_BR.json) | 1,253 | seed translation |
| Русский | [`ru_RU.json`](localizations/ru_RU.json) | 1,253 | seed translation |
| 한국어 | [`ko_KR.json`](localizations/ko_KR.json) | 1,253 | seed translation |
| Polski | [`pl_PL.json`](localizations/pl_PL.json) | 1,253 | seed translation |

**Keys are the literal English UI strings.** There is no abstract key system: `"Generate"` translates to `"Genera"` because the catalog contains exactly that pair. Missing keys fall through to the English source, so a half-finished catalog still gives a working UI.

The catalogs were written against the Forge Neo UI and also carry keys for a few third-party Forge extensions (ADetailer Ultimate, Metadata Removal, Image Browser). Those keys are harmless in Remi; a third-party extension only shows a UI here once it is ported to `remi.ui`.

## What is translated

- **Translated:** page and section names, labels, choices, buttons, settings labels and descriptions, hints, and static error and status messages.
- **Kept in English on purpose:** the shared Stable Diffusion vocabulary used in tutorials and model cards, for example CFG, VAE, LoRA, ControlNet, IP-Adapter, Hires, txt2img / img2img, Sampler, Scheduler, Seed, Steps, sampler names (Euler, DPM++, UniPC…), model family names (Flux, Qwen-Image, Z-Image, Anima, Chroma…), precision names (fp8, nvfp4, bf16…), and attention back ends (SageAttention, FlashAttention, xformers).
- **Untouched:** filenames, model names, paths, your prompts, logs, and PNG infotext (generation metadata stays in English, so images stay compatible with other tools).
- **Not covered:** strings built at runtime with `.format()` / f-strings, and extensions whose authors ship no catalog.

## Contributing translations

> The full contributor guide is in [**CONTRIBUTING.md**](CONTRIBUTING.md).

1. Open the catalog you want to improve (for example `localizations/it_IT.json`).
2. **Change only the value, never the key** — keys are the English source strings and must stay byte-identical:
   ```diff
   - "Generate": "Generate",
   + "Generate": "Genera",
   ```
3. Reload the browser page: the server re-reads a catalog whose file changed.
4. Open a Pull Request, or an Issue titled with the locale (for example `[it_IT] fix Sampling description`). To maintain a locale long-term, open an Issue titled `[xx_XX] adoption`.

### Translation guidelines

- **Keep technical SD vocabulary in English** (see [What is translated](#what-is-translated)). If you would say it in English on a forum, keep it in English here.
- **Preserve HTML markup, format specifiers (`%s`, `{prompt}`…), emoji and symbols** exactly as in the source.
- **Match the tone**: concise and slightly informal, like the English UI.
- **Be consistent** with terminology within your locale.

## Adding a new language

1. Copy an existing catalog (`it_IT.json` has the complete key set) to `localizations/<xx_XX>.json` and translate the values.
2. Add `"xx_XX": "<name in that language>"` to `LOCALE_DISPLAY_NAMES` in [`scripts/language_diffusion_setup.py`](scripts/language_diffusion_setup.py) (the **Language** setting) and to `LOCALE_NAMES` in `remi/server/i18n.py` (the header's language menu; without it the menu falls back to the browser's name for the language).
3. Restart the WebUI: new catalog files are found at startup.
4. Add the locale to the table above and open a PR.

## Troubleshooting

- **A language is missing from the menu:** check that the file is `localizations/<xx_XX>.json` with a language-tag name (for example `pt_BR`), that it is a flat JSON object of strings, and that the WebUI was restarted after the file was added.
- **Some text stays in English:** the string is runtime-formatted, uses the shared SD vocabulary, or belongs to an extension without a catalog entry.

## Credits and license

**Author:** [xXIlRizzoXx](https://github.com/xXIlRizzoXx) — issues and PRs at [github.com/xXIlRizzoXx/sd-webui-language-diffusion](https://github.com/xXIlRizzoXx/sd-webui-language-diffusion). Built on the localization system of [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui), [Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) and [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic).

Released under the [MIT License](LICENSE). Translations are released for community use; please attribute and contribute back when you can.

### Translation contributors

Native-speaker reviewers are acknowledged here as they help improve the locale dictionaries.
