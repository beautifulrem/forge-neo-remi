# Remi WebUI — UI Performance

Measurements against the performance budgets in [scorecard.md](../remi-webui/scorecard.md) on a real Gradio-free server with all built-in extensions loaded and Anima Turbo v1.1 (`qwen_image_vae` + `qwen_3_06b_base`, Euler/Simple, CFG 1, Shift 3.5, RGB JPEG previews every step, 6 fps cap). Tools live in `tools/perf/` and `webui/tools/perf/`; raw JSON and logs live in [`perf-data/`](perf-data/).

## Summary

| Budget | Final measured result | Verdict |
| --- | --- | --- |
| Initial JS ≤ 300 KB gzip | **188.2 KB** gzip (4 files; 163.0 KB brotli on the wire); txt2img first view 474.1 KB, img2img 572.0 KB (incl. exempt editors) | **Pass** |
| No route/lazy closure > 150 KB gzip (no exceptions) | Generate route + parameter form **140.7 KB** together (route 61.7 KB, form 103.1 KB; down from 198.8 KB); settings 113.4, extras 98.6, networks 98.2 KB; exempt editors CodeMirror 119.0 KB, Konva 107.9 KB; enforced by `tools/check.sh` (`perf:bundle`) | **Pass** |
| Generate view ≤ 3,000 DOM nodes | **1,222** elements (1,549 CDP nodes, 16.9 MB heap) txt2img; **1,292** / 1,662 (17.4 MB) img2img; heaviest single section (Anima Regional) 1,590; all 73 sections open 6,827 | **Pass** |
| INP p95 ≤ 50 ms (300-token prompt, autocomplete on) | Idle verify: **p95 16 ms**, INP 24 ms, max 32 ms; loaded runs **p95 24 ms** (INP 24 ms); 4× CPU throttle margin: p95 24–48 ms, INP 24–56 ms | **Pass** |
| 5,000 network cards scroll at 60 fps | Headless **60.0 fps** (p95 16.8 ms, 0/3,257 frames > 20 ms); headed Chrome 144 Hz **143.0 / 141.6 fps** (p95 8.4–8.5 ms) | **Pass** |
| 10,000 gallery items scroll at 60 fps | Headless **60.0 fps** (p95 16.8 ms, 0/5,725 > 20 ms); headed 144 Hz **144.0 fps** (p95 8.6 ms, 0 > 20 ms); cold wheel scroll (`gallery-wheel`, 18,750 px/s) **59.7 fps** (10–12/2,350 > 20 ms, 3 with page work) | **Pass** |
| Preview latency p95 ≤ 150 ms | **p95 35.1 ms** (768², 4×16 steps, 60/60 painted, 1.43 frames/step; down from polling 177.0 ms); batch count 3: **p95 35.6 ms** (42/42 painted, 7/image) | **Pass** |
| UI overhead on generation ≤ 1 % it/s | Whole-step interleaved (one-sided 95 % upper bound): idle 512² **−0.13 ± 0.85 %, upper 0.58 %** (251 pairs/20 jobs); idle 768² **+0.26 ± 0.84 %, upper 0.96 %** (168 pairs/10 jobs); loaded verify 512² **+0.50 ± 0.56 %, upper 0.96 %** (171 pairs/10 jobs). Direct server cost: **2.11 ms** (0.082 %) idle 512², **3.17 ms** (0.046 %) idle 768², 15–32 ms (0.4–0.9 %) under heavy CPU contention | **Pass** (idle & loaded verify) |
| Server startup ≤ pre-rewrite Gradio | Idle UI **4.37 s** vs 12.02 s (2.8× faster, 643 vs 1,160 MB RSS, −45 %); API-only **4.19 s** vs 6.58 s (1.6×). Offline loaded UI **10.38 s** vs 26.23 s (2.5×); heavy load UI **23.93 s** vs 67.95 s (2.8×) | **Pass** |

## Environment & Tooling

- **Host**: Fanless MacBook Air M4 (`Mac16,13`, 10 cores, 24 GB unified memory, macOS 27.0.1), Python 3.13.13 (Gradio-free, torch 2.14.1 MPS), Node 26.10.0, pnpm 12.6.0, Vite 8, Playwright 1.64 (headless Chromium 156 + headed Chrome 155 on 144 Hz display, 1920×1080 DPR 1). Old baseline: git ref `d23761c08` with Gradio 4.40.0.
- **Thermal control**: Because the fanless host drifts from 1.6 to 3.3 s/step (512²) and 3.6 to 7.9 s/step (768²), all speed comparisons interleave conditions (`on, off, off, on`) or alternate runs.

| Tool | Purpose |
| --- | --- |
| `tools/perf/fixtures.py` | Creates 5,000 metadata-only LoRAs (with 96×128 previews), 10,000 384×384 PNG outputs with infotext, and the 300-token `prompt300.txt`. |
| `tools/perf/serve_traced.py` | Wraps `launch.py` with JSONL step/preview/WS probes, mute-file toggle, `REMI_PERF_WS_ONLY=HeadlessChrome` client filter, `REMI_PERF_FAKE_SAMPLER`, and `REMI_PERF_DIST`. |
| `webui/tools/perf/bundle.mjs` | Computes initial JS and static-closure sizes per route/lazy entry (gzip -6 / brotli -11) from Vite `--manifest`; `--check` enforces `budget.json` (`perf:bundle` gate). |
| `webui/tools/perf/browser.mjs` | Playwright + CDP harness for `load`, `inp`, `networks`, `gallery`, `gallery-wheel`, `preview`, `overhead`, and adaptive `interleaved` (`--repeat`/`--max-repeat`, `longFrames`, `paintedShare`). |
| `tools/perf/step_segments.py`, `pool_interleaved.py`, `ws_interleave.py` | Direct per-step server cost from traces (`serverCost`/`gpuPart`), multi-run window pooling, and non-browser WS diagnostics. |
| `tools/perf/startup.py` | Alternating offline startup timer (`--ad-no-huggingface`, `HF_HUB_OFFLINE=1`, proxies stripped) comparing old Gradio vs Remi trees. |

```sh
# Reproduce core suite (set $PY to Gradio-free venv Python, $PERF to scratch dir)
$PY tools/perf/fixtures.py create $PERF && $PY tools/perf/fixtures.py prompt $PERF/out/prompt300.txt
(cd webui && pnpm exec vite build --manifest --outDir $PERF/dist --emptyOutDir)
REMI_PERF_WS_ONLY=HeadlessChrome REMI_PERF_TRACE=$PERF/trace.jsonl REMI_PERF_MUTE=$PERF/mute REMI_PERF_DIST=$PERF/dist \
  $PY tools/perf/serve_traced.py --skip-prepare-environment --skip-install --api --port 7861 \
  --data-dir $PERF/data --model-ref $PWD/models --lora-dirs $PERF/Lora &
cd webui && B="--base http://127.0.0.1:7861 --out $PERF/out --dist $PERF/dist --trace $PERF/trace.jsonl --mute $PERF/mute --prompt $PERF/out/prompt300.txt"
node tools/perf/browser.mjs $B --only load,inp,networks,gallery,gallery-wheel
node tools/perf/bundle.mjs $PERF/dist --check --load $PERF/out/browser-load-inp-networks-gallery-gallery-wheel.json
node tools/perf/browser.mjs $B --only preview --steps 16 --jobs 4
node tools/perf/browser.mjs $B --out $PERF/out/il512 --only interleaved --steps 150 --size 512x512 --window 15 --batch-count 1 --repeat 10 --max-repeat 40
$PY ../tools/perf/step_segments.py $PERF/trace.jsonl --run $PERF/out/il512/browser-interleaved.json
```

## 1. Bundle

`webui/tools/perf/bundle.mjs --check` checks three levels against `budget.json` (gzip -6, **no exceptions**):

- **Initial JS (≤ 300 KB)**: Scripts loaded by `index.html` and their static imports (`rolldown-runtime`, `react`, `vendor`, `shell`).
- **Per-route / lazy static closure (≤ 150 KB)**: Everything a first visit adds on top of initial JS; Generate is checked **together** with its first-render `ParamsPane.tsx` (`defaultRouteParts`). CodeMirror (`119.0 KB`) and Konva canvas (`107.9 KB`) are exempt editors (both under 150 KB).
- **First view (reported)**: Measured scripts fetched until txt2img/img2img is idle (`--load`).

| Metric | Before (`511bba80`) | Final (2026-10-26) | Budget |
| --- | --- | --- | --- |
| Initial JS | 188.2 KB | **188.2 KB** (163.0 KB br) | ≤ 300 KB |
| Generate route + parameter form (together) | 197.5 KB (route 90.8 + form 140.6) | **140.7 KB** (route 61.7, form 103.1) | ≤ 150 KB |
| Settings / Extras / Networks / Drawer | 141.4 / 132.7 / 120.3 / 121.4 KB | **113.4 / 98.6 / 98.2 / 99.3 KB** | ≤ 150 KB |
| Queue / Gallery / Ext pages / Extensions | 90.6 / 92.5 / 108.5 / 70.1 KB | **76.8 / 63.7 / 74.3 / 56.1 KB** | ≤ 150 KB |
| txt2img / img2img first view (resolved) | 531.2 KB / 624.1 KB | **474.1 KB** / **572.0 KB** | reported |

Key reductions: lazy-on-use stand-ins for Base UI selects/comboboxes/chips/popovers/dropdown menus (`select.tsx`, `SearchSelect.tsx`, `MultiChoice.tsx`, `popover.tsx`, `dropdown-menu.tsx`), replacing `react-resizable-panels` (14.5 KB) with `components/ui/resizable.tsx` (4 KB), loading TanStack Virtual in `HistoryPane.tsx` only once results exist, deferring `ConfirmDialog`, dropped-image metadata parsing, `ui/lazy-views.tsx`, `canvas/img2img/lazy.tsx`, and precompressing `.br`/`.gz` assets at build time.

## 2. DOM, INP & Scrolling

- **DOM (`load`)**: Collapsed extension accordions do not mount controls, holding txt2img at **1,222 elements** (1,549 nodes) and img2img at **1,292** (1,662 nodes). Next heaviest single sections after Anima Regional (+368): FreeFuse (+278), Spectrum (+183), Detail Daemon (+181), ADetailer (+131).
- **INP (`inp`, 1,203 keystrokes at 100 ms, 858 autocomplete queries)**: Unthrottled **p95 16 ms** (verify idle) to **24 ms** (loaded, load avg 13–16); 4× CPU throttle **p95 24–48 ms** (INP 24–56 ms).
- **Scrolling (`networks`, `gallery`, `gallery-wheel`)**: Virtualized grids hold DOM at 1,000–2,400 elements across 5k LoRAs / 10k gallery images. Idle headless runs achieve **60.0 fps** with **0 frames > 20 ms** at 2,400–9,600 px/s; headed 144 Hz Chrome holds **143–144 fps** (p95 8.4–8.6 ms). Memoising `NetworkCard` and `GalleryGrid` layout/virtualizer callbacks, adding `contain: strict`, sharing one i18n subscription, and fetching 4 screens ahead cut fast cold-wheel (`18,750 px/s`) frames > 20 ms from 22–38 (7–17 page work) down to **10–12 (3 page work)** at **59.7 fps**.

## 3. Preview Latency, Generation Overhead & Startup

- **Preview latency (`preview`)**: Switching `remi/realtime.py` from 6 Hz polling to `State.live_preview_listeners` cut total p95 from **177.0 ms -> 20.7 ms** (35.1 ms after adding off-thread `img.decode()` + 1-frame `paint-batch.ts`). Encoding small previews (`≤256²` JPEG / `≤96²` WebP) directly on the generation thread cut sampler->published p95 under load from 141 ms to **1.8–4.2 ms** (0.1–0.2 ms idle). Keeping newest arrival in `ws.ts` fixed batch jobs so all 42/42 frames across 6 batch images paint (**p95 35.6 ms**).
- **Generation overhead (`interleaved` & `step_segments.py`)**: Initial 4.5 % slowdown came from `animate-pulse` on NavRail (10–11 % core CPU), CSS progress transitions (~23 frames/step), a 150 ms preview fade (12.4 frames/step, 184 ms CPU/step), and `backdrop-blur` over the preview. Removing them and pairing `ProgressMonitor.publish_now` with each preview (1 event-loop wake-up/step, plus suppressing preview encodes when all tabs are hidden via `visibility` messages) brought steady work to **1.4–2.1 frames/step** and **0.4–0.7 %** core CPU:
  - Idle 512² (20 jobs, 251 pairs): **−0.13 ± 0.85 %** (upper 95 % **0.58 %**), direct server cost **2.11 ± 0.07 ms** (0.082 % of 2,577 ms step).
  - Idle 768² (10 jobs, 168 pairs): **+0.26 ± 0.84 %** (upper 95 % **0.96 %**), direct server cost **3.17 ± 0.29 ms** (0.046 % of 6,861 ms step).
  - Loaded verify 512² (load 10–28, 10 jobs, 171 pairs): **+0.50 ± 0.56 %** (upper 95 % **0.96 %**); direct server cost 32.2 ms (0.93 %) due to GIL scheduling contention.
- **Server startup (`startup.py`)**: Remi UI is **2.5–2.8× faster** than Gradio across idle (4.37 vs 12.02 s, 643 vs 1,160 MB RSS), offline loaded (10.38 vs 26.23 s), and heavy load (23.93 vs 67.95 s); API-only is **1.1–1.6× faster** (4.19 vs 6.58 s idle).

## 4. Key Optimizations Landed

| Optimization | Files | Impact |
| --- | --- | --- |
| Event-driven preview encoder + inline small encode + 1 wake-up/step + hidden-tab mute | `remi/realtime.py`, `remi/server/{services,ws}.py`, `modules/shared_state.py`, `webui/src/api/ws.ts` | Preview p95 177 -> 35.1 ms; sampler->publish ≤ 4.2 ms under load; zero preview work when hidden. |
| Single-frame step commit, no animations/transitions/fade/backdrop-blur | `progress-gate.ts`, `paint-batch.ts`, `LivePreview.tsx`, `NavRail.tsx`, `progress.tsx`, `Stage.tsx` | 23 -> 1.4–2.1 frames/step; Chromium CPU 10–11 % -> 0.4–0.7 % core; 184 -> 59 ms/step after removing fade. |
| Build-time `.br`/`.gz` precompression | `webui/vite.config.ts`, `remi/server/spa.py` | Eliminated 37 ms event-loop compression per load; 547 -> 488 KB wire on initial measurements. |
| Lazy popup controls, custom `resizable.tsx`, lazy `HistoryPane` & `ParamsPane` | `select.tsx`, `SearchSelect.tsx`, `MultiChoice.tsx`, `popover.tsx`, `dropdown-menu.tsx`, `resizable.tsx`, `pages/generate/*` | Generate route + form 198.8 -> 140.7 KB gzip; all entries ≤ 150 KB with zero exceptions. |
| Memoised grids, `contain: strict`, 4-screen fetch-ahead | `NetworkCard.tsx`, `NetworkGrid.tsx`, `GalleryGrid.tsx` | Cold wheel long frames 22–38 -> 10–12 (page work 7–17 -> 3); 60/144 fps steady scroll. |

## Raw Data & Caveats

Committed datasets under [`perf-data/`](perf-data/) (40–250 MB CDP traces omitted): `2026-10-15/` (baseline & startup), `2026-10-19/` & `2026-10-19-review/` (loaded INP/scroll/per-step A/B), `2026-10-20/final-real/` (idle real-model verify, headless & headed scroll, pooled interleaved, `step-segments-*.json`), `2026-10-20/third-review/`, `2026-10-21/verify/` (offline startup & loaded verify), `2026-10-21/fourth-review/` (cold wheel), and `2026-10-26/review/` (final 140.7 KB bundle).

- **Caveats**: Single fanless host shared with desktop processes (only interleaved/alternating ratios are comparable across dates); both overhead conditions decode the latent preview (`set_current_image`), so overhead measures serving/painting previews vs muted; preview `paint` records the first rAF after decode (up to 1 frame early).
