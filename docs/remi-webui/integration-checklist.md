# Remi WebUI — Browser Integration Checklist

End-to-end verification of the real server and production SPA (`pnpm build`) in Chrome and Playwright + axe-core (scorecard dimensions 2, 3, 4, 6, 7).

## Environment & Audit Commands

- **Server (2026-10-16):** `launch.py --skip-prepare-environment --skip-install --api --port 7860 --data-dir /tmp/remi-int/data --model-ref models` in a Gradio-free venv, running `anima-turbo-v1.1` + `qwen_image_vae` + `qwen_3_06b_base` on Apple Silicon MPS.
- **Automated audit suite:** `webui/tools/audit/real-server.mjs` visits all 12 views (9 core + 2 extension + 404) across `1280×720`, `1920×1080`, `420×860` × light/dark × en/`zh-CN` (**144 views**) with every collapsible section expanded (`--expand 1`), checking console errors/warnings, failed requests, axe serious/critical rules, overflow, wrapped tab strips, clipping, stray scrollbars, and untranslated text. Helpers: `tall-shot.mjs`, `axe-one.mjs`, `find-text.mjs`.

```sh
cd webui
node tools/audit/real-server.mjs --base http://127.0.0.1:7860 --out /tmp/audit --expand 1 --axe all
node tools/audit/tall-shot.mjs txt2img /tmp/t2i.png light zh-CN 1280 9000
```

## Results Summary

- **Automated 144-view sweep:** **0 findings** across all 144 views after resolving defects D1–D25 (remaining Latin tokens in `zh-CN` are technical identifiers: `LoRA`, `VAE`, `ControlNet`, `ADetailer`, sampler/model/booru names).
- **Stage geometry:** `563×612` at `1280×720`, `870×972` at `1920×1080`, `396×508` stacked at `420×860`.
- **Full quality gate (`tools/check.sh`):** **49/49 steps passed** (`pytest tests` 1,159 passed, all `extensions-builtin/*/tests`, ruff, OpenAPI/settings/i18n contracts, `pnpm build`, oxlint, Vitest 867 passed, Playwright e2e 70 passed).

| Area | Status | Verified Coverage |
|---|---|---|
| **Generation (Dim 3)** | Pass | Baseline `txt2img` pixel-identical to `/tmp/remi-parity/baseline_1.png`; live preview/ETA/reload recovery; `Esc` interrupt preserves partial; forever & queued batching (8 jobs); Hires. fix `512->768`; masked inpaint (`Only masked`); sketch; Extras Lanczos ×2 + compare slider; X/Y/Z grid; Send to img2img/inpaint/extras. (`/sdapi/v1` covered by `tools/smoke_real.py`.) |
| **Built-in extensions (Dim 2)** | Pass | Real-model 512×512 runs verified for Dynamic Shift, Detail Daemon (`Δ23.6`), Anima DAVE (`Δ52.4`), Cross-Attention Boost (`Δ57.9`), Anima Guidance, Spectrum, Sparse Attention (deterministic MPS reference `_deterministic_sol_attn`, `Δ44.4`, bit-exact paste round-trip in `docs/research/smoke/2026-10-26.json`), Post Processing Suite (`Δ19.3`), Hires Guard, X/Y/Z Plot, Anima Resolutions, Prompt Workshop, Extensions page. Weight-dependent extensions (LoRA, ControlNet, ADetailer, Refiner, FreeFuse, Regional, etc.) verified via expanded UI sweep + `tests/test_remi_extensions_e2e.py`. |
| **SPA features (Dim 4, §10)** | Pass | Prompt weight/move shortcuts & undo, token counters (`27/512`), paste/styles, Hires `inactive_if` dimming (`extras.spec.ts`), double-buffered `LivePreview`, lightbox keyboard nav, Networks drawer (`Alt+N`), Settings search/apply (`⌘S`)/sysinfo/licenses, canvas tools & inpaint overlay, reload-free `zh-CN` & RTL (`ar`), `user.css`, resizable panes, Gallery/PNG Info, Queue, `?` shortcuts dialog, Extensions mock-e2e flows (`extensions.spec.ts`). |
| **UX & a11y (Dim 6–7)** | Pass | Zero console errors/warnings, zero serious/critical axe issues in light/dark, zero overflow/clipping/wrapped tabs, full keyboard nav & `⌘K` palette, clean mobile (`420px`) stacked layout. |

## Defects Fixed (D1–D25) & Carried-Over Issues

| Group | Defects Resolved |
|---|---|
| **Accessibility & contrast** | Index-based radio IDs fixing `aria-toggle-field-name` (D1); `>= 4.5:1` light/dark tokens for `--destructive`/`--success`/`--warning`, key caps, and muted labels (D2, D24); underlined inline links (D3); `?` shortcuts dialog (D16). |
| **Layout & controls** | Non-wrapping segmented controls & settings filter (D4); horizontally scrolling tab strips with `useScrollFade` (D5); removed Extensions scrollbar (D8); `remi-cell-top` alignment (D10); `overflow-clip` on `<main>` to prevent screen-reader scroll jumps (D15); 2-line wrapped labels (D17); `danger` button variants (D18); count-neutral plural copy (D19); themed search-clear & wider gallery/networks toolbars (D20, D21, D23). |
| **Interaction & runtime** | Isolated `useQueueStatus` badge per nav item (D7); ignored `Alt+N` while lightbox open (D9); closed autocomplete on blur (D12); surfaced script-hook exceptions as job `warnings` + toast (D13); waited for `JobRef.begun` before preview/progress so new jobs show "Starting…" (D14); fixed `--api` redaction false-positive (D22). |
| **Localization (`zh-CN`)** | Completed core/extension catalogs & `translateHtml` comments (D6); migrated server toasts to `ui.message` keys (D11); localized ControlNet `None`, queue durations, Extras job titles, and ImageStitch tab names (D25). |
| **Carried-over (1–7)** | All 7 verified fixed: Artist Mixer built-in defaults (`test_panel_defaults.py`), localized server toasts, `zh_CN` core catalog precedence (`test_remi_core_zh_cn.py`), runtime test isolation, canvas `zh_CN` strings, `arg=False` tool inputs (`ScriptLayout.tools`), and Vitest worker timeouts. |

## Out of Scope Here

- Live inference for unbundled weights (LoRA, ControlNet, IP-Adapter, Refiner, JoyCaption, real ADetailer detectors) — covered by extension suites and `tests/test_remi_extensions_e2e.py`.
- Live GitHub extension installs, browser Notification/WakeLock permission prompts, and multi-user `--auth` (`test_remi_server_auth.py`, `test_remi_security.py`).
