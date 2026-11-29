# Prompt Tools (Remi)

Built-in prompt helper bar under every Remi WebUI prompt editor, replacing Prompt All-in-One. This extension contributes the quick tag groups and `prompt_tools_*` settings; UI and backend live in `webui/src/features/prompt-tools` and `remi/prompt_tools` (`/api/v2/prompt-tools`). Legacy history and favorites import automatically on first use, and `/physton_prompt/*` returns `410 Gone` (see `docs/remi-webui/architecture.md`).

## Features

- **Tag chip view**: category-colored tags with translations; drag or `Alt+←/→` to reorder, click/Enter to edit text or weight, comment out, favorite, or delete.
- **Quick tag groups**: `group_tags/<locale>.yaml` (`custom.yaml` replaces defaults; `prepend.yaml` / `append.yaml` extend them).
- **History & favorites**: searchable/nameable prompt history from every queued job; favorite collections with JSON export/import.
- **On-demand translation**: configured in **Settings → Prompt Tools** via offline dictionary, LibreTranslate, OpenAI-compatible API (local or cloud), or DeepL. Nothing is sent externally until you configure a provider and trigger translation.
- **Write a prompt**: with an OpenAI-compatible provider, generate or revise a prompt from any language using editable instructions (`prompt_tools_generate_instructions`).
- **Tidy up separators**: normalizes tags to single `", "` separators while keeping line breaks, weights, and extra networks intact.

## Migration from Prompt All-in-One

| Old feature | In Remi |
|---|---|
| Tag chips, history, favorites, `group_tags/*.yaml` | Kept; legacy history and favorites import once. |
| "ChatGPT" prompt writing (`gen_openai.py`) | Kept as **Write a prompt** via the OpenAI-compatible provider. |
| 21 translation backends (`translator/*.py`) | Consolidated into DeepL, OpenAI-compatible API, LibreTranslate, and offline dictionary; vendor-specific scrapers and signed APIs dropped. |
| `mbart50` offline model, auto-translate while typing, translation blacklist | Dropped (avoids loading a 2.4 GB model alongside diffusion or sending keystrokes externally; translation is manual and English tags are skipped). |
| Keyword blacklist (`blacklist.vue`) | Replaced by **Prompt Blacklist** (`sd-forge-prompt-blacklist`, manual positive-prompt cleaning). |
| Quality presets (`qualityPresets.vue`) | Replaced by core **Styles** and **Prompt Anchor** (no CivitAI hash lookups or stale hardcoded tables). |
| Formatting options (`promptFormat.vue`), tag mouse hotkeys (`hotkey.vue`) | Replaced by lossless tag editing + **Tidy up separators** and unified keyboard-accessible controls (`Enter`, `Delete`, `Alt+←/→`, `Ctrl+Z`). |
| Highlighting, token counter, extra networks, CSVs, themes, language picker | Merged into the core prompt editor, Networks page, Tag Autocomplete, and WebUI themes/language. |
| Runtime `pip` install (`/install_package`) | Dropped; the WebUI never installs packages from browser requests. |

## Settings of the old extension

### Not carried over

Checked by `tests/test_remi_extension_settings.py`:

| Setting | Why |
|---|---|
| `paio_neo_civitai_api_key` | Only used by the quality presets' checkpoint detection, which sent the checkpoint's SHA-256 to CivitAI (see "Quality presets" above). Quality tags per model family are core Styles and Prompt Anchor blocks now, chosen by you, so nothing is sent to a third-party site and no key is needed. |

## License

Based on [sd-webui-prompt-all-in-one](https://github.com/Physton/sd-webui-prompt-all-in-one) (Physton) and its Forge Neo fork (eduardoabreu81), MIT — see `LICENSE`.
