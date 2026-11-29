# Tag Autocomplete (Remi)

Built-in tag, network, chant, and wildcard autocompletion for every Remi WebUI prompt editor. This extension provides the tag data and `tac_*` settings (**Settings → Tag Autocomplete**); completion runs in `webui/src/features/prompt-tools` against `/api/v2/prompt-tools` (`remi/prompt_tools`). Disabling the extension disables completion. Legacy usage counts (`tag_frequency.db`) import once automatically.

## Features

- **Booru & custom tags (`tags/*.csv`)**: Danbooru, e621, and custom CSVs (`name,category,count,"aliases"`), matching by prefix, word, alias, translation, `*substring`, and abbreviation (`detco` → `detached_collar`), ranked by match quality, post count, and usage.
- **Extra tags & translations**: supports `extra-quality-tags.csv` and translation CSVs (`tag,translation` or `tag,category,translation`, plus quick tag group labels).
- **Networks, chants & wildcards**: `<` LoRAs, `<e:` embeddings, `<c:` chants (`*.json`), and `__` wildcards (`scripts/wildcards`, extension `wildcards/`, Dynamic Prompts folders, nested YAML).
- **Controls & scope**: `↑`/`↓` choose, `Tab`/`Enter` accept, `Esc` closes, `Ctrl+Space` opens; individually toggleable for txt2img, img2img, negative prompts, extension prompt fields, and checkpoint allow/block lists.

## Settings of the old extension

Existing `tac_*` keys carry over; dotted keys are renamed with `_` (`tac_activeIn.txt2img` → `tac_activeIn_txt2img`) with saved values migrated. Behavior changes: `tac_delayTime` defaults to `40` ms (previously capped at 50 ms internally, with cached suggestions shown immediately); `tac_modelKeywordCompletion` treats `"Only user list"` as `"Always"` (using LoRA activation metadata); `tac_animaArtistPrefix` adds `"Always"`, and `"Auto"` detects Anima locally from the loaded checkpoint without calling CivitAI.

### Not carried over

Checked by `tests/test_remi_prompt_tools.py` and `tests/test_remi_extension_settings.py`:

| Setting | Why |
|---|---|
| `tac_slidingPopup` | The list always opens at the word being completed and follows the caret (the old default); a list pinned under the field would cover the next lines of a multi-line editor. |
| `tac_showAllResults` | Tags are ranked on the server (match, post count, your usage) and "Suggestions shown" goes up to 50; a whole tag list (over 100,000 rows) in a popup is not readable and costs typing latency. LoRA, embedding, chant and wildcard lists are longer than that limit already. |
| `tac_resultStepLength` | Only paged the "show all results" list. |
| `tac_useIndexedSearch` | The search always runs on the server's index of the whole list (`remi/prompt_tools/tags.py`, under 1.5 ms per lookup); the old full-scan mode worked around results missing from the browser-side index, which this search does not have. |
| `tac_skipWildcardRefresh` | Wildcard folders are rescanned in the background (never while you type, `WildcardCache`), so a large collection cannot hang the page. |
| `tac_forceRefreshEmbeddings` | Embeddings come from the live network index (the Networks page's), so new ones appear after its refresh without a forced reload. |
| `tac_refreshTempFiles` | There are no temp files: the browser does not read tag lists through `file=` URLs any more. The refresh buttons next to the tag list settings reload the lists, wildcards and chants (`POST /api/v2/prompt-tools/refresh`). |
| `tac_useLycos` | LyCORIS / LoHa files are loaded by Forge's LoRA network and listed with the LoRAs: "Complete LoRA names" covers them. |
| `tac_useLoraPrefixForLycos` | Always `<lora:`, the only prefix Forge understands (it has no `<lyco:` network). |
| `tac_modelSortOrder` | Completions are ordered by how well the name matches what you type, then by your usage; browsing by name or date is the Networks page's, which has those sort orders. |
| `tac_useStyleVars` | `$style` names only did something with the separate style-vars extension, which expands them when generating; Remi has no such expansion, so an inserted `$name` would go into the prompt as text. Styles are applied from the styles menu of the prompt. |
| `tac_modelKeywordCivitai` | Completion sends nothing to third-party sites (this sent the hash of every LoRA you completed to CivitAI). Activation text comes from the LoRA's metadata, editable in Networks → Edit metadata. |
| `tac_civitaiApiKey` | Only used by the CivitAI lookups above. |
| `tac_translation.oldFormat` | Detected per file: `tag,translation` and the old `tag,category,translation` both load. |
| `tac_translation.liveTranslation` | The tag view of the prompt tools bar shows every tag with its translation (and translates unknown ones on request); it replaces this experimental line under the prompt. |
| `tac_keymap` | The list uses the prompt editor's keys, shared by every completion source: ↑/↓, Page Up/Down, Enter or Tab accept, Esc closes, Ctrl+Space opens; Home/End move the caret as in any text field. Other bindings would collide with the editor's own shortcuts (Ctrl+↑/↓ weight, Alt+←/→ move a tag, Ctrl+Enter generates). |
| `tac_colormap` | Category colours are theme colours worked out for contrast in both the light and the dark theme (`webui/src/features/prompt-tools/completion/colors.ts`); the old named colours (lightblue, gold, whitesmoke, …) fail contrast in one of the two. |

## License

Based on [a1111-sd-webui-tagcomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete) (DominikDoom) and its Forge Neo fork (eduardoabreu81), MIT — see `LICENSE`.
