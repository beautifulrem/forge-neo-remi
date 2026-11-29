# Remi WebUI Frontend (`webui/`)

React 19 (React Compiler) · Vite 8 (rolldown) · TypeScript 7 strict · Tailwind 4 · shadcn/ui (`base-nova` on Base UI) · Zustand 5 · TanStack Query 5 · i18next · CodeMirror 6 · Konva · Vitest + Testing Library + Playwright.

Binding contracts: [architecture.md](architecture.md) (API/WS) and [schema-format.md](schema-format.md) (`remi.ui` schema).

## Scripts

Run inside `webui/` (Python commands from repo root):

| Command | Purpose |
|---|---|
| `pnpm dev` | Vite dev server proxying `/api` (incl. WS), `/sdapi`, `/internal` to `REMI_BACKEND` (default `http://127.0.0.1:7860`) |
| `pnpm dev:mock` | Backend-free mock mode (`VITE_MOCK=1`) with fixture schemas, simulated jobs, and WebP previews |
| `pnpm build` / `pnpm preview` | `tsc -b` + production build into `webui/dist` / preview bundle on port 4173 with backend proxy |
| `pnpm typecheck` / `pnpm lint` | Type-check only / oxlint (`--deny-warnings`, must be silent) |
| `pnpm gen:api` | Regenerate `src/api/gen/schema.d.ts` from `src/api/openapi.json` (run after `$PYTHON tools/export_openapi.py`) |
| `pnpm test` / `pnpm test:watch` | Vitest (jsdom); requires Node.js 22.22.2+, 24.15+ or 26+ |
| `pnpm test:e2e` | Playwright mock-mode E2E + axe-core suite (port 5199) |
| `$PYTHON webui/tools/dump_schemas.py` | Refresh real tab schema contract fixtures (`src/api/mock/contract/*.json`; checked by `tools/check.sh`) |
| `python3 tools/shadcn_fetch.py <names>` | Add shadcn registry components via `curl` |

## Layout of `src/`

```
main.tsx              boot: auth status check, locale load, providers, <App/>
index.css             Tailwind @theme tokens, light/dark/accent palettes, forced-colors & focus rules
app/                  App shell, hash router, lazy routes, NavRail/BottomBar, Header + HeaderSlot,
                      command palette (⌘K), ShortcutsDialog (?), ws-bridge, toast-offset, user-stylesheet
api/                  openapi-fetch client (http.ts), endpoints.ts, gen/schema.d.ts, queries.ts,
                      ws.ts (Zustand), frames.ts, progress.ts, session.ts, mock/
ui/                   Schema renderer (Renderer.tsx, inputs/*, layout/*, Field.tsx, conditions.ts,
                      form-store.ts, locks.ts, actions.ts, uploads.ts, RichText.tsx, widgets.ts)
widgets/<name>/       Auto-discovered lazy custom widgets (+ optional summary.ts)
features/             Shared domains: prompt-editor, prompt-tools, gallery, library, lightbox, compare,
                      progress, queue, pipelines, recipes, networks, model-bar, quicksettings,
                      send-to, infotext, pnginfo, extras, auth, errors, server-control
canvas/               Imperative Konva image/mask/sketch editor (sole Konva importer)
pages/<page>/         Code-split pages; pages/ext/ (schema extension pages), pages/custom/<name>/
components/           App primitives + components/ui/ (vendored shadcn/Base UI)
i18n/ & locales/      i18next setup, RTL detection, chrome catalogs (zh-CN.json, en.json plurals)
lib/                  theme.ts, toast.ts, persist.ts, retryable-lazy.ts, lazy-module.ts, chunk-reload.ts,
                      modal-open.ts, safe-area.ts, motion.ts, use-pinned-bar.ts, use-scroll-fade.ts
```

## App Shell & Design System

- **Routing & layout:** Typed hash router (`app/router.ts`: `#/txt2img`, `#/img2img`, `#/extras`, `#/png-info`, `#/gallery`, `#/networks`, `#/queue`, `#/settings`, `#/extensions`, `#/ext/<id>`). All pages are code-split via `retryableLazy()` (`app/routes.tsx`, preloaded on hover/focus). Filter state syncs to URL params (`app/route-params.ts`) or persisted stores. Extensions and extension pages share `PAGE_CONTAINER`.
- **Header & navigation:** Neutral `--rail` left rail on desktop / bottom bar + More sheet below `md`. `<HeaderSlot>` portals page tabs/actions into the header alongside the unified 28 px `ModelBar` instrument strip (preset, checkpoint, VAE/TE, dtype + mono capability tags), `WorkerHealthPill`, `ConnectionDot` (sole green LED), `⌘K` palette, and appearance menu.
- **Appearance, `user.css` & persisted stores:** `lib/theme.ts` persists theme (`?__theme=` > user pick > `--theme` > dark), density (`[data-density=compact]`), and 7 WCAG AA accents (`>= 4.5:1`). `app/user-stylesheet.ts` links `user.css` at the end of `<body>`. Every Zustand `persist` store validates snapshots via `mergeTyped`/`keepEntries` (`lib/persist-stores.test.ts`).
- **Studio visual rules (`index.css`, `lib/design-guards.test.ts`):**
  - Neutral studio palettes (**Washi Paper** light / **Darkroom Graphite** dark) — always use semantic tokens, never raw Tailwind palette shades. Primary creation CTA uses `--glow` (one filled primary CTA per screen). Advice/warnings use 2 px left-accent strips (`border-l-2`), never pill-inside-box.
  - Responsive toolbars use CSS container queries (`@container/*`), `FitTabsList` (select fallback on narrow screens), and `useScrollFade`.
  - Self-hosted variable fonts (`@fontsource-variable`: Geist Sans, Geist Mono, Noto Sans SC) split by unicode range; tabular numerals for telemetry.
  - **Focus, modals & forced colors:** Every focus indicator is a 3 px `--focus-ring` (`ring-3` / `outline-3`, `>= 3:1` in both themes); `a11y.spec.ts` enforces zero browser default outlines. Modals set background `inert` (`modal-inert.tsx`), global keys check `modalOpen()`, pinned bars set scroll padding via `usePinnedBar`, positioned popups read safe-area `useCollisionPadding()`, and `@media (forced-colors: active)` draws 3 px `Highlight` focus and 1 px `CanvasText` popup/floating-bar edges.
  - **Motion & GPU budget:** Global `prefers-reduced-motion` + `scrollBehavior()`; zero infinite animations or `backdrop-filter` on live-updating generation overlays; `LivePreview.tsx` swaps decoded frames without fading.

## API layer (`src/api`)

- **OpenAPI types (`gen/schema.d.ts`):** Generated by `openapi-typescript` from `src/api/openapi.json` (`gen/gen.test.ts` guards drift). Because TypeScript 7 omits the JS compiler API, `tools/pnpmfile.cjs` wires `@typescript/typescript6` for `openapi-typescript` and AST tests.
- **Transport (`http.ts`, `endpoints.ts`, `queries.ts`):** `endpoints.ts` is the sole URL builder (`openapi-fetch` typed against `paths`). `unwrap()` throws `ApiError` (preserving Remi's `{"errors": [...]}` and `template`/`params`), `ROOT`/`apiUrl()` respect `window.__REMI_ROOT__` (`--subpath`), and `QueryClient` caches bootstrap/schemas with `staleTime: Infinity` (invalidated via WS).
- **Auth (`session.ts`, `features/auth`):** `main.tsx` calls `api.auth.status()` before render; signed-out visits render `AuthGate` only (linking AGPL §13 `source_url`); mid-session `401`s open a modal re-login overlay without unmounting state.
- **WebSocket & progress (`ws.ts`, `frames.ts`, `progress.ts`, `app/ws-bridge.ts`):** Single connection to `/api/v2/ws` with `hello`/`visibility` negotiation, exponential backoff reconnect (0.5 s -> 15 s), validated event dispatch (`events.ts`), and binary preview decoding (`<BBII` header -> object URL with previous URL revoked). `progress-gate.ts` + `paint-batch.ts` coalesce `job.progress` and preview frames to one paint per step. `ws-bridge.ts` invalidates queries on `queue.changed`, `options.changed`, `networks.changed`, `outputs.changed`, and `resync`.
- **Stale chunks & subpath:** Relative built URLs support `--subpath`; `lib/chunk-reload.ts` reloads once (<= 1/min) only if the shell's module scripts changed, and `lazyModule()` forgets failed fetches so retries recover.

## Schema renderer (`src/ui`)

`useFormLoader` loads tab schemas, preserves uploads across reloads, and re-derives `__conflicts__`. `CoreForm`, `ScriptsPanel`, and `RenderLayout` delegate to `RenderNode` (`Renderer.tsx`):

- **Stores & drafts (`form-store.ts`):** One store per form (`txt2img`, `img2img`, `extras`, `page:<id>`). Drafts persist to both `sessionStorage` (tab-local) and `localStorage` (latest tab), coalesced at 300 ms, validated/coerced on load (never persisting uploads, `state`, or `persist: false`).
- **Locks (`locks.ts`):** `setValues`/`applyPatches` skip params locked by an active `Toggle(locks=...)` and report them via `reportLocked` (unless `{ quiet: true }`, e.g. paths with their own toast using `lockNote`); `{ whole: true }` makes multi-field writes atomic.
- **Rules & actions (`conditions.ts`, `actions.ts`):** Mirrors Python condition semantics (`True == 1`); `inactive_if` dims controls without disabling them; `runChangeEffects` debounces discrete/continuous `on_change` (300 ms) and triggers `core.__conflicts__` for `conflict_params`, dropping stale responses. `on_input` runs only on direct user edits.
- **Errors & shortcuts:** 422 `errors` bind `aria-invalid`/`aria-describedby` and auto-open enclosing sections/tabs. Generate shortcuts: `Ctrl/Cmd+Enter` (generate / interrupt), `Ctrl/Cmd+Shift+Enter` (add to queue), `Alt+Enter` (skip), `Esc` (interrupt when no popup/editor claims it).

### Adding a widget

Create `src/widgets/<name>/index.tsx` exporting a default component receiving `WidgetProps<Value, Props>` from `@/ui/widgets`:

```tsx
import type { WidgetProps } from "@/ui/widgets"

export default function StageTimeline({ value, onChange, props, disabled, id, label }: WidgetProps<number[], { stages: string[] }>) {
  // Attach `id` to the primary focusable element so the field label targets it.
}
```

- Auto-discovered via `import.meta.glob` and lazy-loaded on first use; unknown widget names fall back to the JSON editor.
- Widgets can override native kinds via `widget` hints (e.g. `ui.ImageList(..., widget="image-list")`); async commits should read current store state (`store.getState().values[owner][node.name]`).
- Optional `src/widgets/<name>/summary.ts` (eagerly imported — keep lightweight) exports `sectionSummary(values, nodes)` for collapsed section badges.

### Adding a page

- **Built-in page:** Add `src/pages/<page>/index.tsx`, register route in `router.ts`, lazy loader in `routes.tsx`, and nav item in `BUILTIN_NAV`.
- **Custom extension page (`Page(..., widget="x")`):** Add `src/pages/custom/x/index.tsx` (e.g. `json-builder`).
- **Schema extension page (default):** Rendered by `pages/ext` (`PageView`) from `GET /api/v2/pages/{id}` with persistent form state, `on_load`, `sendToPage()` (`send_to` targets), and shared widgets (`task-runner`, `send-button`, `secret-text`). Core's Checkpoint Merger uses this mechanism.

## Key Pages & Features

- **Generate (`pages/generate`, `features/`):** Unified `txt2img`/`img2img` 3-pane resizable view (stacked on phones) with aspect-ratio darkroom viewfinder (`Stage.tsx`), `WorkflowAdviceBar`, inapplicable-script drawer, CodeMirror `PromptEditor` (attention `Ctrl/⌘+↑/↓`, tag move `Alt+←/→`, token counter, `registerCompletionSource()`, lazy `PupUpsamplerDialog`), client-driven forever/repeat runs, `Send to`, and client-side PNG/JPEG/WebP metadata parsing.
- **Image editor (`src/canvas`):** Imperative Konva engine (only `canvas/engine/renderer.ts` imports Konva) with memory-raster brush/eraser/fill/lasso, >= 32-state byte-budgeted per-layer undo, zoom/fit/fullscreen, mask alpha export, and hash-deduped background upload sync.
- **Library, Queue & Admin:** Virtualized Gallery + Boards + Lineage + Compare + PNG Info; Networks browser & `Alt+N` drawer; Queue + multi-stage Pipelines + cross-model Recipes; Settings (`⌘S` apply, search/filters, sysinfo, licenses); Extensions (installed, index, updates, config-state backups, Diagnostics).

## i18n, Mock Mode, Tests & Performance

- **i18n (`i18n/`, `locales/`):** English literal keys (`t("...")`) across `chrome` (bundled lazy chunks) and `server` (`/api/v2/i18n/{locale}`); `en.json` holds `_one` plurals only. `locales.test.ts` enforces 100% `zh-CN` coverage, placeholder parity, no concatenated colons (`{{label}}: `), and no raw modifier strings (use `formatShortcut`). Server sentences translate via `sentenceText`/`errorText`/`serverText` (always pass `i18n.language` so React Compiler re-renders on live switches). `activateLocale` sets `<html dir>` and Base UI `DirectionProvider` for RTL catalogs.
- **Mock mode (`api/mock/`):** `pnpm dev:mock` serves full fixture schemas, simulated WS/previews, validation 422s, gallery/queue/admin/auth mocks; stripped from production builds.
- **Tests (`pnpm test`, `pnpm test:e2e`, [testing.md](testing.md)):** Vitest unit + real-schema contract tests (`src/api/mock/contract/*.json`) with V8 coverage floors, plus Playwright mock E2E + axe-core WCAG 2.x A/AA & forced-colors checks. Strict `noUncheckedIndexedAccess`.
- **Performance ([ui-performance.md](../research/ui-performance.md#1-bundle)):** `perf:bundle` enforces `<= 300 KB` gzip initial JS and `<= 150 KB` per route (incl. Generate + form; canvas/CodeMirror exempt). First paint defers menus, popovers, selects, virtualized history, rare field views (`ui/lazy-views.tsx`), and dialogs using height-matched stand-ins and `retryableLazy()` (`retryable-lazy.test.tsx` bans bare `lazy()`).
- **Backend contract:** Relies on `GET /app`, `GET /pages/{id}` ([schema-format.md §8](schema-format.md#8-page-schema-get-apiv2pagesid)), cross-owner action bodies + `__settings__` patches ([schema-format.md §5](schema-format.md#5-actions)), paged `GET /jobs` ([api.md](api.md#conventions)), WS `job_id`/`seq` + binary previews ([api.md](api.md#websocket-apiv2ws)), and `/api/v2/files/{id}`.
