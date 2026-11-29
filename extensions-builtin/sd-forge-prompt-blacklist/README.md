# Prompt Blacklist

Built-in Forge Neo Remi extension (collapsible **Prompt Blacklist** panel below the prompt boxes in txt2img and img2img) that strips unwanted tags from the **positive prompt** on demand.

- Manual only — never runs automatically and never modifies the negative prompt.
- Blacklist persists to `<data>/extension-data/sd-forge-prompt-blacklist/`. Each tab keeps its own edits; click **Reload** on the other tab to sync after saving.

## Usage

1. Enter tags to strip (comma- or newline-separated) and click **Save Blacklist**.
2. Optionally tick **Also remove duplicate tags** (keeps the first occurrence).
3. Click **Clean Prompt** to strip matching tags from the positive prompt; the status line reports what was removed.

## Matching Rules

| Rule | Example |
|---|---|
| Case-insensitive | `Watermark` matches `watermark` |
| Underscore = space | `blue_hair` matches `blue hair` |
| Ignores weights/emphasis | `(watermark:1.4)` and `((watermark))` match `watermark` |
| Ignores escaped parens | `ganyu \(genshin impact\)` matches `ganyu (genshin impact)` |
| Wildcards (`*`) | `*_username` removes `xyz_username`; `bad *` removes `bad anatomy` |
| Exact tag match by default | `hair` does not match `blue hair` (use `*hair*` for substrings) |
| Structural keywords protected | `BREAK` and `AND` are never removed |

## License

MIT — do whatever you want with it.

As bundled in Forge Neo Remi it is distributed under the repository's AGPL-3.0; the extension ships no license file of its own (see [licensing.md](../../docs/remi-webui/licensing.md)).
