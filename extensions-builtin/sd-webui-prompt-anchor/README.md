# Prompt Anchor

Built-in Forge Neo Remi extension that adds a collapsible **Anchor prompt** editor directly above the main positive prompt on txt2img and img2img. Its contents are prepended to the positive prompt at generation time without altering the main prompt box, keeping reusable style/quality/LoRA tags separate from per-image subjects.

## Layout

```text
+-------------------------------------------------+
| > Anchor prompt                          [on]   |
|   score_9, score_8_up, masterpiece, ...         |
|   > Advanced (separator)                        |
+-------------------------------------------------+
| Prompt: 1girl, smile, ...                       |
| Negative Prompt: ...                            |
+-------------------------------------------------+
```

The anchor uses the full prompt editor (weights, LoRAs, tag completion), sits in script slot `prompt_before` (`section="prompt"`), and keeps independent drafts per tab in browser storage.

## Behavior

- **Isolated from prompt tools**: captioners, booru grabbers, and other extensions editing the main prompt do not overwrite the anchor.
- **Wildcards & Hires. fix**: prepends early so `__wildcard__` expanders see the joined text; also prepends to distinct Hires. fix prompts.
- **Smart joining**: trims trailing/leading commas and joins with `, ` by default (override per tab under **Advanced** or globally in **Settings → Prompt Anchor**).
- **Infotext round-trip**: PNG metadata stores the full joined `Prompt` (so images reproduce cleanly even without the extension) plus `Anchor prompt` (and `Anchor separator` if non-default). Pasting or **Send to** restores both boxes without duplicating the anchor.
- **Toggle**: turning the switch off skips prepending for that run while preserving the anchor text.

## Extension Author Contract

- Script name: `prompt_anchor`; params: `enabled`, `anchor`, `separator` (patchable via `"prompt_anchor.anchor"`).
- Infotext keys: `Anchor prompt` (JSON/double-quoted escaped string) and optional `Anchor separator`; an `on_infotext_pasted` callback strips the anchor prefix from pasted `Prompt`.

## License

AGPL-3.0, matching the host webui.
