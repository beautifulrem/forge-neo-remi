# `remi.ui` Schema Format (v1)

Binding contract between Python parameter declarations (`remi/ui/schema.py`, typed in `remi/ui/types.py`) and the SPA renderer (`webui/src/ui`). Snapshotted by `tests/test_remi_ui_schema.py` (`tests/fixtures/remi_ui_schema_snapshot.json`).

- **Localization:** User-facing strings (`label`, `info`, `hint`, `title`, `text`, choice `label`s, `choice_hints`, `notes`) are English source strings translated by the SPA catalog (falling back to English). `markdown` and `html` `text` values translate whole.
- **JSON conventions:** Plain JSON only (no `NaN` or `Infinity`). Absent optional keys mean default behavior.

## 1. Nodes

Every node has `"type"` and is either an **input** (has `"name"`, holds a value) or a **layout/display** node.

### 1.1 Common node keys

| key | type | meaning |
|---|---|---|
| `type` | string | Node kind (see §1.3–§1.4) |
| `visible_if` | Condition | Render node and subtree only when true |
| `enabled_if` | Condition | Inputs in subtree are interactive only when true |

### 1.2 Common input keys

| key | type | meaning |
|---|---|---|
| `name` | string | Unique param ID per owner (`[A-Za-z_][A-Za-z0-9_]*`) |
| `label` | string | Always present (`""` hides label) |
| `info` / `hint` | string? | Help text below control / tooltip on label (`aria-describedby`) |
| `default` | JSON | Resolved initial form value (never a callable) |
| `on_change` | string? | Action called after user edits, pastes, "Send to", or bulk resets |
| `on_input` | string? | Action called only after direct user edits (never pastes/presets/patches) |
| `width` | `"auto"` \| `"fill"` \| 1–12? | 12-column `row` sizing hint (absent = `"auto"`) |
| `hidden` | `true`? | Submitted, never rendered |
| `persist` | `false`? | Excluded from browser drafts; reloads start from `default` |
| `submit` | `false`? | Held for actions only; omitted from jobs (`arg=False` tool inputs export this) |
| `infotext` / `preset` | string? | Informational infotext key / Anima preset field |
| `exclusive` | `{"group": str, "member": str}`? | `toggle` one-of-N group resolved by `core.__conflicts__` |
| `inactive_if` | Condition? | Dims control as currently unused without blocking input |

### 1.3 Input kinds

| `type` | extra keys | wire value |
|---|---|---|
| `toggle` | `locks`? (`"owner.param"` or local param) | `boolean`. While `true`, blocks programmatic writes (paste, presets, Send to, patches); user edits/resets still apply |
| `slider` | `minimum`, `maximum`, `step`, `integer` (bool) | number (`integer` when bounds, step, and default are ints); clamped server-side |
| `number` | `minimum`?, `maximum`?, `step`?, `precision`?, `integer` | number; out-of-bounds values rejected |
| `text` | `lines` (>= 1), `max_lines`?, `placeholder`?, `prompt` (bool) | string (`prompt: true` mounts the CodeMirror prompt editor) |
| `choice` | `choices`, `style` (`"dropdown"`\|`"radio"`), `allow_custom`, `choice_hints`? | chosen `value` (or any string when `allow_custom`); `type="index"` stays server-side |
| `multichoice` | `choices`, `style` (`"dropdown"`\|`"checkboxes"`), `allow_custom`, `choice_hints`? | array of choice values |
| `seed` | – | int `-1` (random) or `0..2^63-1` (values > `2^53` lose JS precision) |
| `color` | – | `#rgb`, `#rrggbb`, or `#rrggbbaa` |
| `image` | `kind` (`"image"`\|`"mask"`\|`"sketch"`), `source`?, `mode`? (`"RGB"`\|`"RGBA"`\|`"L"`) | upload ID string (`POST /api/v2/uploads`) or `null` |
| `image_list` | `widget`?, `props`? | array of upload IDs (never restored from drafts) |
| `file` | `accept`? (e.g. `".safetensors,.pt"`) | upload ID string or `null` |
| `json` / `state` | – | any finite JSON (`state` is hidden and always submitted) |
| `custom` | `widget` (string), `props` (object) | any finite JSON owned by `webui/src/widgets/<widget>` |

- **`choices`:** `[{"value": string|number, "label": string}]`; callables resolve per schema request.
- **`RangeSlider`:** Exports as `custom` (`widget: "range-slider"`, `props: {minimum, maximum, step}`), wire value `[low, high]`, server clamps/orders; infotext accepts `"a, b"`, `"(a, b)"`, `"[a, b]"`.
- **Image layers:** `sketch` (RGBA) or `mask` with `source` paints over that image on one canvas (PNG). `mask` is alpha-coded (255 = masked, 0 = kept) with luminance fallback (white = masked) when opaque; `mask` without `source` is an uploaded mask (`mask_upload` in img2img; "Inpaint sketch" reads `sketch` alpha).

### 1.4 Layout and display nodes

| `type` | keys | meaning |
|---|---|---|
| `section` | `title`, `open` (bool), `enable`? (`toggle`), `children` | Collapsible panel; `enable` sits in header as first param (`InputAccordion`) |
| `group` | `title`?, `open` (bool), `children` | Visual group (collapsible when titled) |
| `row` / `column` | `children` (`column`: `width`?) | 12-col wrapping horizontal flow / vertical stack |
| `tabs` / `tab` | `tabs`: `bind`?, `children`; `tab`: `title`, `value`?, `children` | Tab strip; `bind` syncs selected tab `value` with a same-owner `choice` |
| `markdown` / `html` | `text` | CommonMark (no raw HTML) / trusted server HTML (sanitized in SPA) |
| `separator` | – | Horizontal rule |
| `button` | `label`, `action`, `variant` (`"primary"`\|`"secondary"`\|`"ghost"`\|`"tool"`\|`"danger"`) | Triggers owner action |
| `gallery` / `output` | `name`, `label`? (`output`: `kind` = `"text"`\|`"html"`\|`"image"`\|`"json"`) | Output-only slots populated by `__outputs__` or job results |
| `slot` | `section` | Core-form placeholder rendering scripts whose `section` matches (§4) |

## 2. Conditions

```jsonc
true | false
{"param": "mode"}                                // truthy (false, null, 0, "", [] are falsy)
{"param": "mode", "eq": "Inpaint"}               // also "ne", "in": [...]
{"param": "cfg_scale", "gt": 1}                  // also "gte", "lt", "lte" (finite numbers only)
{"all": [cond, ...]}  {"any": [cond, ...]}  {"not": cond}
```

`param` addresses a same-owner param by name, another script as `"<script_id>.<name>"`, or the generation form as `"core.<name>"`. Unknown params evaluate as `undefined` (falsy). `eq`/`ne`/`in` follow Python equality (`true == 1`, `"1" != 1`, deep array/object equality; mirrored by `remi/ui/conditions.py` and `webui/src/ui/conditions.ts`).

## 3. Values, validation and errors

Clients submit `{"core": {...}, "scripts": {"<script_id>": {"<name>": value}}}` (or positional arrays for scripts matching `args`). Omitted names take defaults.

- **Coercion:** `toggle` accepts bool, `0`/`1`, `"true"`/`"false"`; `slider` clamps finite numbers to bounds (except core `batch_size`, which refuses a value past its bounds: they follow the UI preset, 8 images or a video preset's frames); `number` rejects out-of-bounds; `seed` takes integers `-1..2^63-1`; `choice`/`multichoice` validate membership unless `allow_custom`; `text` stringifies numbers (`null` -> `""`); `color` checks `#rgb`/`#rrggbb`/`#rrggbbaa`; `json`/`custom`/`state` reject `NaN`/`Infinity`.
- **`null` handling:** Maps to empty (`false`, `""`, `[]`) for `toggle`/`text`/`multichoice`/`image_list`; preserved for `image`/`file`/`json`/`custom`/`state`; rejected for numbers/seeds/colors (and non-empty `choice`).
- **Cross-param rules (`core.required`):** `[{"param", "message", "when"}]` declares required inputs (img2img `init_img`/`mask`/`sketch`/`mask_upload`/`batch_upload`/`batch_input_dir`; Extras `image`/`image_batch`/`input_dir`/`video_input`). Under `--hide-ui-dir-config`, server-path inputs (`input_dir`, `video_input`, `batch_input_dir`) are refused; otherwise `video_input` must be an existing regular file (no URL/ffmpeg protocols).

A rejected request answers with

```json
{"errors": [{"owner": "core", "param": "width", "message": "expected a number, got 'abc'",
             "template": "expected a number, got {{value}}", "params": {"value": "'abc'"}}]}
```

`owner` is `"core"`, a script ID, `"settings"`, `"body"` (unpaired UTF-8 surrogates), or `null` (bad body shape); `param` is `null` for owner-level errors. Parameterized errors (`remi.ui.Sentence`) include `template` (`{{name}}` placeholders) and `params` for client translation (nested sentences add `<key>.template` and `<key>.<field>`). Scripts should raise `ui.ParamError(ui.Sentence(...))`, never f-strings.

## 4. Tab schema (`GET /api/v2/schema/{tab}`)

```jsonc
{
  "version": 1,
  "tab": "txt2img",                       // "txt2img" | "img2img" | "extras"
  "core": {"owner": "core", "layout": Node, "defaults": {name: value},
           "required": [{"param": "init_img", "message": "an image is required", "when": Condition}, ...]},  // §3
  "scripts": [Script, ...],                // in render order
  "conflict_params": ["sampler.sampler_name", "core.enable_hr", ...],  // txt2img/img2img only
  "capabilities": {...},                   // the loaded model's capabilities (architecture.md "Full-stack ModelCapability")
  "advice": [AdviceItem, ...],             // advice for the form as it is, before a run
  "advice_params": ["core.prompt", ...]    // "owner.param" references that affect live advice
}
Script = {
  "id": "seed",                            // owner id: unique per tab, stable (slug of the title); never "core" or "settings"
  "title": "Seed",
  "kind": "alwayson" | "selectable",
  "section": "seed" | null,                // slot to render in; null/unknown -> slot "scripts"
  "order": 0,                              // sort key inside a slot (ascending)
  "visible_if": Condition?,                // selectable scripts: {"param": "core.script", "eq": title}
  "layout": Node | null,                   // null: the script has no params
  "defaults": {name: value},
  "args": [name, ...],                     // positional order of the processing arguments
  "requires_capabilities": [name, ...]?,   // model capabilities the script needs
  "applicable": false?,                    // the loaded model lacks one: the panel is folded
  "inapplicable_reason": "..."?,           // why, in English; it names the model, so it comes with
  "inapplicable_template": "..."?,         // its catalog key ({{name}} placeholders)
  "inapplicable_params": {name: value}?    // and the values (a list holds catalog names)
}
AdviceItem = {
  "code": "...", "severity": "info" | "warning" | "error",
  "message": "...",                        // English; a sentence with values comes with
  "template": "..."?, "params": {...}?,    // its catalog key and the values
  "patch": Patch | null,                   // what the action applies (§5)
  "action_label": "..."?
}
```

- **Selectable scripts:** Chosen via core `script` param (`"None"` or script title) inside slot `"scripts"`. `extras` scripts are postprocessing operations.
- **Layout order & presets:** Core forms follow user category ordering (`prompt`, `image`, `inpaint`, `sampler`, `accordions`, `checkboxes`, `dimensions`, `cfg`, `denoising`, `seed`, `batch`, `override_settings`, extension sections, `scripts`; `Script.slot = "prompt_before"` places above prompt). UI presets (`forge_preset`) drive defaults, labels, bounds, and `distilled_cfg_scale` visibility.
- **Unported scripts:** Failing `params()` or Gradio-only `ui()` scripts are omitted and listed in bootstrap `not_ported`.

## 5. Actions

`POST /api/v2/actions/{owner}/{action}` accepts `{"tab", "values", "core"?, "scripts"?, ...extra}` and returns a patch:

```jsonc
{
  "<param>": {"value"?, "choices"?, "visible"?, "enabled"?, "label"?, "info"?, "hint"?, "minimum"?, "maximum"?, "step"?},
  "<other_owner>.<param>": {...},          // cross-owner patch (e.g. "core.width")
  "__toast__": {"level": "info" | "success" | "warning" | "error", "message": str | {"text": str, "params"?: {...}}, "parts"?: [...]},
  "__outputs__": {"<output name>": value},
  "__settings__": {"<setting>": value},    // server-saved settings (client updates cache only)
  "__refresh__": {"keys": ["<list>", ...]}, // server broadcasts options.changed; client ignores key
  "__advice__": [AdviceItem, ...],         // pre-submit workflow advice (merged by "code")
  "__capabilities__": ModelCapabilitySummary // active model capability summary (core.__advice__ / __conflicts__)
}
```

- Patch `visible`/`enabled` combine via logical AND with `visible_if`/`enabled_if` until the next patch or schema reload.
- `remi.ui.merge_patches` flattens merged toasts into `parts` (SPA translates each part and joins with `" · "`; `message` keeps English joined with `"; "`).
- **Built-in `core` actions:** `__conflicts__` (`selected` -> Anima exclusive/pairwise locks), `__preset__` (`label` -> Anima preset patch), `__forge_preset__` (`preset` -> switches model/modules/dtype + form patch + `__settings__`), `__advice__`, `swap_dimensions`, `hr_resolution`.

## 6. Settings schema (`GET /api/v2/options`)

Returns `{"version": 1, "categories": [{"id", "label", "sections": [{"id", "label", "items": [Node, ...]}]}], "quicksettings": [...], "values": {...}, "defaults": {...}}`.

Core settings use `OptionMarkdown` (`markdown` nodes; `tests/test_remi_ui_schema.py` forbids `html` nodes in core settings); third-party `OptionHTML` is sanitized in the SPA. Extra setting input keys: `notes` (plain strings), `links` (`[{label, url}]`), `choice_hints`, `default_order`, `html` (third-party only), `needs_restart`, `needs_reload_ui`, `refresh` (`POST /actions/settings/refresh:<key>`), `onchange`, `restricted` (blocked on `/sdapi/v1/options`), `locked` (sets `"enabled_if": false`).

## 7. Infotext parse (`POST /api/v2/infotext/parse`)

Request `{"text": str, "tab"?: "txt2img" | "img2img" | "extras" | null}` -> `{"tab", "core", "scripts", "params", "problems": [{"owner", "param", "message"}]}`. Empty `text` reads `params.txt` (disabled under `--hide-ui-dir-config` / `--no-prompt-history`). Omitting `tab` detects `img2img` from mask/image-CFG keys or non-Hires `Denoising strength`, else `txt2img`. Unclaimed differing settings populate `core.override_settings`.

## 8. Page schema (`GET /api/v2/pages/{id}`)

```jsonc
{
  "version": 1, "id": "toolbox", "title": "Toolbox", "icon": "wrench" | null,
  "owner": "page:toolbox", "widget": "json-builder" | null, "layout": Node | null,
  "defaults": {name: value}, "on_load": "status",
  "send_to": [{"kind": "image", "param": "image", "label": "JoyCaption"}]
}
```

Page actions receive `{"values": {...}}` (`tab` = `page:<id>`) and return §5 patches. Long-running work returns `{"__outputs__": {"task:<name>": Status}}` where `Status = {id, name, state ("queued"|"running"|"completed"|"failed"|"cancelled"), progress (0..1|null), text, error, errors, done, cancelling}`. Clients poll `__task__` (`{"task", "id"}` or `{"task", "resume": true}` on remount to collect unread results) and stop via `__cancel__` (`{"task"}`).
