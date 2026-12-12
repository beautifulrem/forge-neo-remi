# Writing Extensions for the Remi WebUI

Remi keeps A1111 / Forge runtime hooks (`scripts.Script`, `script_callbacks`, settings, extra networks, `/sdapi` routes) and replaces Gradio with a **declarative parameter model** (`params()`): one declaration drives the SPA, HTTP API, infotext paste, presets, queue validation, and `/sdapi/v1` positional args. See [architecture.md](architecture.md) and [schema-format.md](schema-format.md).

Contents: [1. Layout](#1-layout-of-an-extension) · [2. Scripts](#2-scripts-and-their-hooks) · [3. Inputs](#3-params-inputs) · [4. Layout nodes](#4-layout-nodes) · [5. Conditions](#5-conditions) · [6. Actions](#6-actions) · [7. Infotext & presets](#7-infotext-paste-presets-and-exclusive-groups) · [8. Extras](#8-extras-postprocessing-operations) · [9. Pages](#9-pages-the-former-on_ui_tabs) · [10. Settings](#10-settings) · [11. Custom widgets](#11-custom-widgets-frontend) · [12. Localization](#12-localization) · [13. Testing](#13-testing) · [14. Porting](#14-porting-an-a1111--forge-extension) · [15. Unsupported](#15-what-is-not-supported-and-what-to-do-instead)

## 1. Layout of an extension

```
extensions/prompt-suffix/
├── remi-extension.json          # optional manifest (api_version, min_remi_version, requires_capabilities, requires_widgets)
├── scripts/prompt_suffix.py     # scripts.Script subclasses, callbacks, pages
├── lib_prompt_suffix/           # optional helper package (extension root is on sys.path)
├── localizations/zh_CN.json     # English key -> translation
├── tests/test_prompt_suffix.py  # pytest suite
├── install.py / preload.py      # optional launcher pip hook / CLI parser hook
```

`javascript/` and `style.css` are **not loaded** ([§15](#15-what-is-not-supported-and-what-to-do-instead)); importing `gradio` fails.

- **Manifest & API versioning (`remi/ui/version.py`):** `REMI_API_VERSION = "1.0"` stays `1.0` for additive changes (probe newer helpers like `ui.Sentence` with `getattr` if supporting older 1.0 builds). Optional `remi-extension.json` accepts `api_version` (required when file exists; SemVer range e.g. `"^1.0"`), `min_remi_version` (compared against `REMI_VERSION`), `requires_capabilities`, `requires_widgets`, `name`, `version`, `license`, `author`, `homepage` (http(s) URL), `description`. Mismatches surface in **Extensions → Diagnostics** without blocking load.

## 2. Scripts and their hooks

Running example tested verbatim by `tests/test_remi_extension_guide.py` (with [§12](#12-localization) and [§13](#13-testing)):

<!-- guide-example: extensions/prompt-suffix/scripts/prompt_suffix.py -->
```python
from modules import scripts
from remi import ui


class PromptSuffix(scripts.Script):
    sorting_priority = 50          # position among the scripts of its slot (ascending)
    section = None                 # slot of the generation form to render in (see below)

    def title(self):
        return "Prompt Suffix"     # also the source of the script id: "prompt_suffix"

    def show(self, is_img2img):
        return scripts.AlwaysVisible   # or True: selectable in the "Script" dropdown; False: hidden

    def params(self, is_img2img):  # replaces ui(); one layout node, or None
        return ui.Section(
            self.title(),
            enable=ui.Toggle("enabled", False, label=self.title(), infotext="Suffix enabled"),
            children=[
                ui.Text("suffix", "", lines=2, prompt=True, label="Suffix", infotext="Suffix"),
                ui.Row(
                    ui.Choice("position", ["end", "start"], "end", style="radio", label="Position", infotext="Suffix position"),
                    ui.Slider("weight", 0.0, 2.0, 1.0, 0.05, label="Weight", infotext="Suffix weight", enabled_if={"param": "suffix", "ne": ""}),
                ),
                ui.Button("Use the prompt", "copy_prompt", "tool"),
            ],
        )

    @ui.action("copy_prompt")
    def copy_prompt(self, ctx, values):
        prompt = ctx.core.get("prompt", "")
        if not prompt:
            return ui.toast("The prompt is empty", "warning")
        return {"suffix": {"value": prompt}}

    def process(self, p, enabled, suffix, position, weight):
        if not enabled or not suffix:
            return
        text = suffix if weight == 1 else f"({suffix}:{weight:g})"
        p.all_prompts = [f"{text}, {prompt}" if position == "start" else f"{prompt}, {text}" for prompt in p.all_prompts]
        p.extra_generation_params.update({"Suffix enabled": True, "Suffix": suffix, "Suffix position": position, "Suffix weight": weight})
```

- **Positional args:** `ScriptLayout` walks `params()` depth-first (including `Section.enable`); set `param_order = (...)` when processing order differs from visual order.
- **Unchanged hooks:** `setup`, `before_process`, `after_model_load`, `process`, `before_process_batch`, `after_extra_networks_activate`, `process_before_every_sampling`, `process_batch`, `post_sample`, `on_mask_blend`, `postprocess*`, `before_hr`, `cleanup` (always runs in `finally`), and selectable `run(p, *args)`. Non-UI `script_callbacks` (`on_app_started`, `on_model_loaded`, `on_cfg_*`, `on_image_saved`, `on_infotext_pasted`, `on_ui_settings`, `on_before_ui`, etc.) all stay active.
- **ID, placement & capability gating:** Owner ID is the title slug (`prompt_suffix`; `core`/`settings` reserved). Set `section` to a form slot (`prompt`, `image`, `inpaint`, `sampler`, `dimensions`, `cfg`, `denoising`, `seed`, `batch`, `accordions`, `checkboxes`, `override_settings`, or custom); `slot = "prompt_before"` places above the main prompt. Declare `requires_capabilities = ("anima_hooks", ...)` so the SPA folds inapplicable panels automatically. Failing `params()` or Gradio-only `ui()` scripts are disabled and listed in bootstrap `not_ported` and Diagnostics.
- **Worker processes:** under `--worker-process` / `--worker-gpus`, each Forge worker child imports the same extension modules — hooks and `shared.opts` are per-process, and the child applies the parent's per-job opts snapshot (registered inference options only, secrets filtered) before running. The child runs **no web server**: `on_app_started` routes exist only on the server process. The worker IPC carries JSON scalars, opaque file IDs and binary preview frames only, so hand files between server and child through `ctx.files` IDs — never Python objects, PIL images stored on `p`, or filesystem paths.

## 3. `params()`: inputs

Every input takes a unique `name` (`[A-Za-z_][A-Za-z0-9_]*`) and English `label` (`choices`, `default`, and widget `props` may be per-request callables):

| Class | Value received by script | Notes |
|---|---|---|
| `ui.Toggle(name, default=False, locks=None)` | `bool` | `locks="owner.param"` blocks programmatic writes (paste/Send to/presets/patches) while true |
| `ui.Slider(name, min, max, default, step, integer=None)` | `int` or `float` (clamped) | Auto-int when bounds, step, and static default are `int` |
| `ui.RangeSlider(name, min, max, default=None, step=0.01)` | `[low, high]` | Clamped & ordered |
| `ui.Number(name, default, minimum=, maximum=, step=, precision=)` | `int` or `float` | Out-of-bounds rejected |
| `ui.Text(name, default="", lines=1, max_lines=, placeholder=, prompt=False)` | `str` | `prompt=True` mounts CodeMirror prompt editor |
| `ui.Choice` / `ui.MultiChoice` | value (or index if `type="index"`) / `list` | `style="dropdown"\|"radio"\|"checkboxes"`, `allow_custom`, `hints={}`, `same=ui.without_model_hash` |
| `ui.Seed` / `ui.Color` | `int` (`-1` or `0..2^63-1`) / `"#rgb"`, `"#rrggbb"` or `"#rrggbbaa"` | `Seed` adds dice & recycle buttons |
| `ui.Image(name, kind="image"\|"mask"\|"sketch", source=, mode=)` | `PIL.Image \| None` | `source=` layers over canvas; masks alpha-coded (`remi.ui.nodes.mask_channel` helper) |
| `ui.ImageList(name, widget=, props=)` / `ui.File(name, accept=)` | `list[PIL.Image]` / `str \| None` | `ImageList(..., widget="image-list")` adds gallery editing |
| `ui.Json(name, default=, validate=)` / `ui.Custom(name, widget, default=, props=)` / `ui.State` | finite JSON | `State` is hidden & always submitted; `Custom` renders `webui/src/widgets/<widget>` |

**Common kwargs:** `label`, `info`, `hint`, `visible_if`, `enabled_if`, `inactive_if` (dimmed but editable), `on_change`, `on_input` (user edits only), `infotext`, `paste`, `preset`, `exclusive=(group, member)`, `width` (`"auto"|"fill"|1..12`), `hidden=True`, `persist=False`, `submit=False`, `arg=False` (tool-only input excluded from `process()` args). All values are validated/coerced before hooks run.

## 4. Layout nodes

`ui.Section(title, *children, enable=None, open=False)` (`InputAccordion` replacement), `ui.Group(title=None, *children, open=True)`, `ui.Row(*children)`, `ui.Column(*children, width=None)`, `ui.Tabs(ui.Tab(title, *children, value=...), ..., bind="choice_param")`, `ui.Markdown(text)`, `ui.Html(text)` (sanitized), `ui.Separator()`, `ui.Button(label, action, variant="primary"|"secondary"|"ghost"|"tool"|"danger")`, `ui.Output(name, kind="text"|"html"|"image"|"json")`, `ui.Gallery(name)`. Containers accept positional args and/or `children=[...]` and skip `None`.

## 5. Conditions

Client-evaluated JSON predicates for `visible_if`, `enabled_if`, and `inactive_if`: `{"param": "x"}`, `eq`, `ne`, `in`, `gt`/`gte`/`lt`/`lte` (numbers only), `all`, `any`, `not`, `True`/`False` (helpers: `ui.param`, `ui.all_of`, `ui.any_of`, `ui.not_`). Address other owners via `"core.<param>"` or `"<script_id>.<param>"`. Use [actions](#6-actions) for server-dependent visibility.

## 6. Actions

Decorate methods with `@ui.action("name")` (add `gpu=True` to queue behind generation, or `timeout=15.0` for non-GPU timeouts):

```python
@ui.action("refresh_models")
def refresh_models(self, ctx: ui.ActionContext, values: dict) -> dict:
    models = list_models()
    return {
        "model": {"choices": models, "value": values["model"] if values["model"] in models else models[0]},
        "core.width": ui.update(value=1024),
        **ui.toast(ui.message("Found {{n}} models", n=len(models)), "success"),
    }
```

- `values` are raw JSON; validate with `self.layout.coerce(values, ui.Context(), unknown="ignore")` (or `self.values(ctx, values)` in a page). Read `ctx.core`, `ctx.scripts`, `ctx.tab`, `ctx.user`.
- **Files (`ctx.files`):** `image(id)`, `image_size(id)`, `get(id)`, `path(id)`, `store_image(img, name)`, `store_bytes(data, name)`. Never import `remi.server` or read `ctx.request.app.state` (`tests/test_remi_layers.py`).
- A patch entry is `{param: {"value"?, "choices"?, "visible"?, "enabled"?, "label"?, "info"?, "hint"?, "minimum"?, "maximum"?, "step"?}}`; `"owner.param"` patches another owner. Special keys: `__toast__` (`ui.toast`), `__outputs__`, `__settings__`, `__refresh__` (`{"keys": [...]}`), `__advice__` (a list of advice items), `__capabilities__` (the active model capability summary).
- **Errors & notes:** Raise `ui.ValidationError([ui.ParamError(ui.Sentence(...), param=..., owner=...)])` for per-field 422s; return warning toasts for expected issues; use `p.comment(ui.Sentence(...))` in hooks for job warnings. Action failures/timeouts record in `remi.ui.manifest.diagnostics`.

## 7. Infotext, paste, presets and exclusive groups

- Write to `p.extra_generation_params` as before; bind inputs with `infotext="Key"` or `paste=lambda params: ...` (return `None` to skip). `script_callbacks.on_infotext_pasted` runs beforehand for legacy migrations.
- `exclusive=(group, member)` on `ui.Toggle` resolves one-of-N conflicts via `core.__conflicts__` (`EXCLUSIVE_GROUPS` in `modules/anima_feature_conflicts.py`).
- `preset="dave.strength"` binds to `modules/anima_presets.py` (`preset=(field, value)` for localized choices).

## 8. Extras (postprocessing) operations

`ScriptPostprocessing` subclasses implement `params(self)` and receive keyword arguments (order-independent):

```python
from modules import scripts_postprocessing
from remi import ui


class ScriptPostprocessingDegrid(scripts_postprocessing.ScriptPostprocessing):
    name = "DeGrid"
    order = 900

    def params(self):
        return ui.Section(
            "DeGrid",
            enable=ui.Toggle("degrid_enabled", False, label="DeGrid"),
            children=[ui.Slider("degrid_threshold", 0.0, 1.0, 0.0, 0.05, label="Threshold", info="0.0 for Auto")],
        )

    def process(self, pp, degrid_enabled: bool = True, degrid_threshold: float = 0.0):
        ...
```

## 9. Pages (the former `on_ui_tabs`)

Register a top-level page at import time with `pages.register(Page(id, title, icon=None, *, params=None, actions=None, widget=None, send_to=(), on_load=None))`:

- The id is `[a-z0-9][a-z0-9_-]*`, at most 64 characters; owner ID is `page:<id>`. Icons come from `webui/src/app/icons.ts` (unknown -> puzzle icon).
- Subclass `pages.Page` (defining `params()` and `@ui.action` methods) or pass `params=`/`actions=`. Use `on_load="action"`, `send_to=[pages.SendTarget(param, label)]` (PNG Info send buttons), and shared widgets (`task-runner`, `send-button`, `secret-text`).
- Long work uses `self.start_task(ctx, "name", work, gpu=False)` (`task.check()`, `task.progress(frac, text, **params)`, `task.publish(**outputs)`), tracked via `__task__` / `__cancel__` / `Page.busy(*names)`. Dedicated React views set `widget="name"` (`webui/src/pages/custom/<name>/index.tsx`, e.g. `json-builder` from `sd_forge_json_builder`).

## 10. Settings

Register in `on_ui_settings` using `shared.OptionInfo(default, label, ui.<Class>, component_args, section=...)` (keep `.info()`, `.link()`, `.choice_info()`, `.needs_restart()`, `.needs_reload_ui()`, `refresh=`, `onchange=`, `restrict_api=True`; prefer `.info()` / `OptionMarkdown` over `.html()`). Non-`ui.*` component classes are ignored and fall back to the default's Python type.

## 11. Custom widgets (frontend)

Add `webui/src/widgets/<widget>/index.tsx` (default export accepting `WidgetProps<Value, Props>` from `@/ui/widgets`), `locales/zh-CN.json`, and `index.test.tsx`. `import.meta.glob` auto-discovers and lazy-loads it; optional `summary.ts` provides collapsed section badges. Unknown widget names fall back to the JSON editor. Prefer built-in widgets (`range-slider`, `image-list`, `text-file`, `task-runner`, `send-button`, `secret-text`, `sigma-curve`, `stage-timeline`, `block-weights`, `region-boxes`, `xyz-values`). See [frontend.md](frontend.md#adding-a-widget).

## 12. Localization

Put translations in `<extension>/localizations/<locale>.json` (merged flat with core at `GET /api/v2/i18n/<locale>`). Never contradict core translations or translate infotext keys or choice *values* (use `(label, value)` pairs).

<!-- guide-example: extensions/prompt-suffix/localizations/zh_CN.json -->
```json
{
 "Prompt Suffix": "提示词后缀",
 "Suffix": "后缀",
 "Position": "位置",
 "Weight": "权重",
 "Use the prompt": "使用提示词",
 "The prompt is empty": "提示词为空"
}
```

## 13. Testing

Use `tests/remi_port_harness.py` (Gradio-free) or `remi.testing.assert_extension_contract(ext_dir, script_classes=[...], check_manifest=True, check_locales=("zh_CN",))`:

<!-- guide-example: extensions/prompt-suffix/tests/test_prompt_suffix.py -->
```python
# extensions/prompt-suffix/tests/test_prompt_suffix.py
import importlib.util
import inspect
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("remi_port_harness", ROOT.parents[1] / "tests" / "remi_port_harness.py")
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
harness.prepare_imports()
SCRIPT = ROOT / "scripts" / "prompt_suffix.py"
module = harness.load_script(SCRIPT, "prompt_suffix_under_test")


@pytest.mark.parametrize("tab", ["txt2img", "img2img"])
def test_params_follow_the_processing_signature(tab):
    layout = harness.script_layout(module.PromptSuffix(), tab)
    hook = inspect.signature(module.PromptSuffix.process)
    assert layout.names == list(hook.parameters)[2:]  # after self, p
    assert layout.values_to_args({}) == [False, "", "end", 1.0]


def test_infotext_round_trip():
    layout = harness.script_layout(module.PromptSuffix())
    values, problems = layout.paste({"Suffix enabled": "True", "Suffix": "masterpiece", "Suffix position": "start", "Suffix weight": "0.5"})
    assert problems == [] and values == {"enabled": True, "suffix": "masterpiece", "position": "start", "weight": 0.5}


def test_schema_is_json_and_localized():
    schemas = [harness.script_layout(module.PromptSuffix(), tab).schema() for tab in ("txt2img", "img2img")]
    json.dumps(schemas, allow_nan=False)
    harness.assert_localized(ROOT, schemas, extra=["Prompt Suffix", "The prompt is empty"])


def test_copy_prompt_action():
    from remi import ui

    script = module.PromptSuffix()
    assert ui.call_action(script, "copy_prompt", ui.ActionContext(core={"prompt": "a cat"}), {}) == {"suffix": {"value": "a cat"}}
    assert ui.call_action(script, "copy_prompt", ui.ActionContext(core={}), {})["__toast__"]["level"] == "warning"


def test_imports_standalone():
    # a fresh interpreter with only the WebUI's dependencies (no Gradio): the script must import
    harness.assert_imports_standalone([SCRIPT])
```

- **Legacy `ui()` snapshot recording:** Build an isolated Gradio-era venv outside the checkout via `tools/legacy_ui_env.sh` (derives pins from git history with `tools/record_legacy_ui.py --requirements`—never install Gradio into the WebUI venv):
  ```bash
  python3 tools/record_legacy_ui.py --requirements > ../remi-gradio-requirements.txt
  tools/legacy_ui_env.sh                                              # builds ../remi-gradio-env + --self-test
  ../remi-gradio-env/bin/python tools/record_legacy_ui.py \
    extensions-builtin/<ext>/scripts/<script>.py --script-rev upstream/neo
  ../remi-gradio-env/bin/python tools/record_legacy_ui.py --fixtures --check
  ```
  Verify ports with `harness.assert_matches_snapshot(layout, snapshot, changes=...)` and register built-in fixtures in `tools/legacy_ui_recordings.py`.
- **Runtime / E2E tests:** Use `remi.testing.webui_state()`, `remi.server.testing.server_app()`, and `tools/tiny_anima.py serve --data-dir <dir> --cpu`. Built-in extensions must register in `CASES` (`tests/remi_extensions_e2e.py`) or `NOT_RUN` (`tests/test_remi_extensions_e2e.py`; [testing.md](testing.md#every-extension-end-to-end-on-a-tiny-model)) and document dropped settings in their README.

## 14. Porting an A1111 / Forge extension

| Gradio / Forge | Remi |
|---|---|
| `gr.Checkbox` / `gr.Slider` / `gr.Number` / `RangeSlider` | `ui.Toggle` / `ui.Slider` / `ui.Number` / `ui.RangeSlider` |
| `gr.Textbox` / hidden `Textbox` / `gr.State` | `ui.Text` (`prompt=True`) / `ui.State` or `hidden=True` (JSON only) |
| `gr.Dropdown` / `Radio` / `multiselect` / `CheckboxGroup` | `ui.Choice` (`style="radio"`, `allow_custom`, `type="index"`) / `ui.MultiChoice` |
| `gr.ColorPicker` / `gr.File` / `gr.Image` / `ForgeCanvas` / `gr.Gallery` | `ui.Color` / `ui.File` / `ui.Image` (+ `source=` layers) / `ui.ImageList` or `ui.Gallery` |
| `gr.Accordion` / `InputAccordion` / `gr.Tabs` / `gr.Button` | `ui.Section` (`enable=ui.Toggle(...)`) / `ui.Tabs(bind=)` / `ui.Button` |
| `.change` visibility / `.input` / `.click` / `gr.Info` | `visible_if` / `on_change` / `on_input` / `@ui.action` / `ui.toast` |
| `infotext_fields` / `on_after_component` / `on_ui_tabs` | `infotext=` & `paste=` / `"core.<param>"` & `Toggle(locks=)` / `pages.register(Page(...))` |

**Port checklist:** (1) Record legacy `ui()` snapshot; (2) write `params()` in exact positional order (`param_order` if visual order differs; new inputs after legacy args); (3) move infotext/paste onto inputs; (4) replace `.change`/JS callbacks with conditions, actions, or widgets; (5) move tabs to `remi.pages` and delete `javascript/`/`style.css`; (6) add `zh_CN` catalog; (7) add parity, paste, localization, and standalone-import tests.

## 15. What is not supported, and what to do instead

| Not supported | Replacement |
|---|---|
| `import gradio`, `ui()`, `gr.*`, `gr.Blocks` | `params()`, `@ui.action`, `remi.pages` |
| Extension `javascript/*.js`, `style.css`, `elem_id`, `on_{before,after}_component`, `user.js` | Conditions, cross-owner patches, `webui/src/widgets`, `remi.pages` (`user.css` in data dir is still loaded) |
| Unsanitized `<script>` HTML, `/file=` paths, Python objects in `gr.State` | `ui.Html` (sanitized), `ctx.files.store_image`/`store_bytes` (opaque IDs), server-side state keyed by ID |

Custom routes registered in `on_app_started` continue working and are automatically protected by `modules/extension_route_guard.py` (cross-site/rebinding checks + `--auth`/`--api-auth` via `app.auth_dependency`).
