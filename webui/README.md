# Remi WebUI Frontend

React 19 + Vite 8 + Tailwind 4 + shadcn/ui (Base UI) single-page app served by the Python backend from `webui/dist`.

## Commands

```bash
pnpm install      # install dependencies (Node.js 22.18+ or 24.11+ for builds)
pnpm dev          # dev server proxying /api, /sdapi, /internal to REMI_BACKEND (default http://127.0.0.1:7860)
pnpm dev:mock     # fixture-backed UI without a Python backend (--mode mock; sets VITE_MOCK=1)
pnpm build        # type-check (tsc -b) + production bundle into dist/
pnpm test         # Vitest unit suite (jsdom)
pnpm lint         # oxlint
```

`pnpm test` requires **Node.js 22.22.2+, 24.15+ or 26+** (required by jsdom, Vitest, and Babel).

## Reference

Architecture, design tokens, API client, widget authoring, and i18n: [docs/remi-webui/frontend.md](../docs/remi-webui/frontend.md).
