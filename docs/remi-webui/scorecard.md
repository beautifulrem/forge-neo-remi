# Remi WebUI Rewrite — Scorecard

Acceptance bar: **100 on every dimension** verified independently with reproducible commands, outputs, screenshots, or `file:line` evidence. Deductions scale with user impact.

## Dimensions

### 1. Gradio removal and architecture
- Zero `gradio`, `gradio_client`, or `gradio_rangeslider` imports anywhere in the repo (including built-in extensions and tests); omitted from `requirements*.txt` and `modules/launch_utils.py`. WebUI boots and generates without Gradio installed.
- Strict layering from `architecture.md`: `remi.ui` declares parameters, `remi.server` serves REST/WS, SPA renders schemas; no server-rendered HTML UI or server/DOM coupling.
- Legacy UI code (`modules/ui*.py`, `javascript/`, `script.js`, `style.css`, Gradio `html/` templates, `forge_canvas`, `remi/ui/legacy*`) removed or explicitly justified for non-UI use; contract docs match code.

### 2. Built-in extension adaptation
- Every directory under `extensions-builtin/`, `scripts/`, and `modules/processing_scripts/` loads, exposes full UI functionality (params, pages, actions, widgets), and preserves processing behavior.
- Argument order and defaults match legacy snapshots (or intentional deltas are test-covered); infotext keys, paste, and presets work.
- JS-only extensions are reimplemented in the SPA or documented as core features; existing extension test suites run and pass (no silent 0-test collection).

### 3. Generation correctness
- Baseline `txt2img` is pixel-identical to `/tmp/remi-parity` with matching infotext; `img2img`, masked inpaint, sketch, extras, hires fix, refiner, and every Anima feature produce expected outputs and infotext.
- Interrupt, skip, queue order, repeat, forever, infotext paste round-trips, and `/sdapi/v1` compatibility (including `alwayson_scripts`) all hold.

### 4. Feature completeness (SPA)
- Every item in `inventory/core-frontend-features.md` §10 is implemented or replaced by a documented equivalent.
- All pages work against the real server: Generate (`txt2img`/`img2img`/canvas), Extras, PNG Info, Gallery, Networks, Queue, Settings, Extensions, and extension pages.

### 5. Performance (recorded in `docs/research/ui-performance.md`)
- Initial JS `<= 300 KB` gzip; route chunks `<= 150 KB` gzip (excluding justified lazy canvas/editor chunks).
- Generate view `<= 3,000` DOM nodes with all built-in extensions loaded; typing a 300-token prompt keeps INP p95 `<= 50 ms`.
- 5,000 network cards and 10,000 gallery items scroll at 60 fps; preview frame latency p95 `<= 150 ms`; UI overhead on generation `<= 1%`; server startup no slower than pre-rewrite.

### 6. Visual design and UX
- Verified in a real browser (light/dark, desktop and narrow): consistent spacing/typography/color, no overflow/clipping/wrapped tab strips, well-sized image stage at `1280×720` and `1920×1080`.
- Clear hierarchy, empty/loading/error/toast states, in-app keyboard shortcut reference, and zero console errors or warnings.

### 7. Accessibility and internationalization
- Zero serious or critical axe violations on any page; full keyboard operation, visible focus, proper labels/roles.
- `zh-CN` covers 100% of core and built-in-extension strings (test-verified), switches without reload, and avoids mixed-language labels outside technical terms.

### 8. Tests and quality gates
- Python, Vitest, Playwright mock e2e, and real-server smoke tests pass; `pnpm build`, `oxlint`, and `ruff` pass cleanly; single command (`tools/check.sh`) runs the full gate.

### 9. Security
- Auth guards REST, WS (with `Origin` check), files, and pages; files served only by opaque ID; uploads size- and type-capped.
- No path traversal, no XSS via infotext/markdown/metadata/extension HTML, no unconfigured external network calls, and strict validation of git/extension install inputs.

### 10. Documentation and upstream absorption
- `README` and `usage.md` (en + `zh-CN`) cover UI, installation (prebuilt SPA / Node), and launch flags.
- `docs/remi-webui/` documents architecture, schema format, frontend conventions, extension porting (`ui()` -> `params()`), API, and repeatable Forge Neo upstream absorption.
