# Security

Threat model, controls, exposed-deployment hardening, audit history, and dependency advisories. Verified by `tests/test_remi_security.py`, `tests/test_remi_server_auth.py`, `tests/test_extension_route_guard.py`, `tests/test_remi_server_files.py`, `tests/test_remi_server_runtime.py`, and `webui/src/ui/{rich-text,image-ref}.test.*`.

Contents: [Threat model](#threat-model) · [Controls](#controls) · [Running exposed](#running-exposed) · [Residual risks](#residual-risks) · [Audit record](#audit-record-2026-10--2026-11) · [Dependency advisories](#dependency-advisories)

## Threat model

Remi is single-tenant: every authenticated user is an administrator (can generate, change settings, manage the queue, and install code if extension access is enabled). Without `--auth`, any reachable client is trusted. Installed extensions and OS users with data-dir access are out of scope.

| Adversary | Capability | Defenses |
|---|---|---|
| Hostile web page visited by user | Cross-site requests/WS with cookies, DNS rebinding to `127.0.0.1`, clickjacking | `Origin`/fetch-metadata checks on writes, WS & subresource reads; loopback `Host` guard; `SameSite=Lax`; CSP `frame-ancestors` |
| Network peer (exposed server) | Arbitrary requests, credential stuffing | `--auth` on all endpoints, per-client login throttling, `--api-auth`, extension installs off by default |
| Untrusted content (images, infotext, metadata, HTML/MD) | Decompression bombs, path leaks, XSS, unsafe unpickling | Content sniffing, byte/pixel/frame caps, opaque file IDs, allow-list DOMParser sanitization (no `innerHTML`), CSP, safe unpickler |
| API client (`/api/v2`, `/sdapi/v1`) | Generation and config writes | Same auth/throttling; `restrict_api` settings locked out of `/sdapi`; public-IP-only URL fetching |

## Controls

### Authentication (`remi/server/auth.py`)
- `--auth user:pass[,…]` / `--auth-file` guards `/api/v2` (including `/api/v2/files/*` and `/api/v2/thumbs/*`), `/api/v2/ws`, `/internal`, the SPA shell, and `/docs`/`/redoc`/`/openapi.json` via session cookie or HTTP Basic. Public paths: `/api/v2/auth/*`, `/internal/ping`, `/favicon.svg`, and existing build files under `/assets/*` (missing paths return 404, never the shell).
- Unauthenticated browser loads receive the SPA shell with `401` and `Cache-Control: no-store`; the SPA renders the sign-in form and links AGPL §13 `source_url` (never leaking an auto-detected commit hash before login).
- Cookie `remi_session` (`user.expiry.nonce.HMAC`, `secret.key` mode `0600`): 30-day TTL, `HttpOnly`, `SameSite=Lax`, `Secure` on TLS/HTTPS, scoped to `--subpath`, server-side logout denylist (closes WS with 1008); password change invalidates all sessions.
- **Brute-force protection:** 10 failures per client (shared across login form and Basic) within a sliding 60 s window -> `429` until fewer than 10 remain in the window (so the block can be shorter than 60 s); constant-time password checks; credentials > 1,024 chars rejected unchecked (`422` from the login form, `401` for an over-long HTTP Basic header).
- **`/sdapi/v1` & extension routes (`/controlnet/*`, `/adetailer/*`):** Guarded by `--api-auth` (throttled independently) if set, else `--auth` on every bind (`remi/server/guard.py`, re-exported via `modules/extension_route_guard.py`). `--api-no-auth-on-localhost` exempts direct loopback clients with no proxy headers (`X-Forwarded-For`, `X-Forwarded-Host`, `X-Real-IP`, `Forwarded`) unless `--api-auth` is set.

### Browser protections (`remi/server/guard.py`, `remi/server/auth.py`)
- **CSRF / WS / subresource reads:** Cross-site mutations (`POST`/`PUT`/`PATCH`/`DELETE`), WS handshakes, and cross-site/same-site subresource `GET`s (`Sec-Fetch-Dest`) are refused (`403` / WS `1008`) unless allowed by exact `--cors-allow-origins` or a narrow `--cors-allow-origins-regex`. Wildcards (`*`, `.*`) never grant write access or `Access-Control-Allow-Credentials`.
- **DNS rebinding:** Loopback-only servers reject non-loopback `Host` headers (`403 Unknown host refused`) unless listed in `--cors-allow-origins` or matched by `--cors-allow-origins-regex`.
- **Response headers:** Every response carries `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, and `X-Robots-Tag: noindex, nofollow`. HTML responses add a strict hash-based CSP (no `'unsafe-inline'`/`'unsafe-eval'` scripts, `object-src 'none'`, `base-uri`/`form-action 'self'`, `frame-ancestors 'self'` + literal CORS origins, `connect-src 'self' https://raw.githubusercontent.com`, `img-src 'self' data: blob:` + validated `remi_image_hosts`).

### Files, uploads, paths & local actions
- **Opaque IDs only:** `/api/v2/files/{id}` and `/thumbs/{id}` (`^[A-Za-z0-9_-]{8,64}$`); SVG rejected; non-media served as `application/octet-stream`; fixed error messages never leak server paths.
- **Streaming & decode caps:** Uploads capped at `remi_upload_max_mb` (default 64 MB), content-sniffed, images capped at 179 MP / 2,000 frames before decode (independent of `Image.MAX_IMAGE_PIXELS`, applied to `/sdapi` and Agent Scheduler imports too). General request bodies capped at `max(16 MB, 2 × remi_upload_max_mb)` while streaming (`remi/server/limits.py`); unauthenticated public routes capped at 64 KB.
- **No unsafe deserialization:** Uploads never reach `pickle`/`torch.load`; `remi/jobs/importers.py` uses an allow-listed unpickler checking image sizes and numpy dtypes. Local Prompt Upsampler (`remi/prompt_tools/pup.py`) blocks configs requesting code execution (`refuse_own_code`: LightGlue, `trust_remote_code`, `auto_map`, Hub kernels).
- **Local actions & `--hide-ui-dir-config`:** Folder open/reveal requires a direct unproxied loopback peer (macOS `.app` bundles revealed, never launched). `--hide-ui-dir-config` blocks folder actions, `restricted_opts`, server-path job inputs (`input_dir`, `video_input`, `batch_input_dir`), `local_model_path`, empty `params.txt` paste, and import source paths. `video_input` must always be an existing regular file (no URL/ffmpeg protocol prefixes).

### Extensions, outbound network, XSS, errors & secrets
- **Extensions (`remi/extensions_admin.py`):** Admin writes and index fetches return `403` on exposed servers unless `--enable-insecure-extension-access`. Strict git URL/branch/dirname validation, `shell=False`, `--` separator, `GIT_ALLOW_PROTOCOL=https:http:ssh:git`, timeouts, 16 MB index cap, and public-IP-only redirect checks for custom index URLs.
- **Outbound network calls:** Zero network calls at startup (test-verified). External traffic occurs only on explicit user action: extension index/git ops, configured translation/prompt-gen providers (write-only API key), Prompt Workshop booru grabs (https + public-IP redirects + 64 MB cap), on-demand model downloads (ADetailer respects `--ad-no-huggingface`), `/sdapi` image URLs (DNS-pinned public IP per redirect hop + 64 MB cap; `api_enable_requests`/`api_forbid_local_requests` are `restrict_api`), and browser license-text fetches (`raw.githubusercontent.com`).
- **Self-hosted API docs (`remi/server/api_docs.py`):** `/docs` (Swagger UI) and `/redoc` (ReDoc 3.4.1) are vendored by the SPA build with CDN/telemetry URLs stripped and served under the shell CSP (`tests/test_remi_api_docs.py`).
- **XSS (`webui/src/ui/rich-text.tsx`):** Zero `innerHTML`/`dangerouslySetInnerHTML`; Markdown renders directly to React elements; HTML parses via inert `DOMParser` + tag/attribute allow-list + `safeUrl`/`safeImageUrl`.
- **Errors & secrets:** Unhandled errors return generic `500` with a log correlation ID (a checkpoint the loader refuses is the user's choice, not a fault: `422` with its reason, which names only the file); non-finite numbers (`NaN`/`1e999`), unpaired UTF-8 surrogates, and > 64-level nested settings (`MAX_NESTING`) return `422` before any write. `modules/redact.py` redacts `--auth`, `--api-auth`, `--ngrok`, `--ngrok-options`, URL credentials, and secret keys in logs, `sysinfo`, and `/sdapi/v1/cmd-flags`.

## Running exposed

1. **Require login:** `--auth user:pass` or `--auth-file` (startup warns if exposed without auth).
2. **Terminate TLS:** `--tls-keyfile`/`--tls-certfile` or an HTTPS reverse proxy (add HSTS at the proxy; Remi does not send HSTS).
3. **Protect `/sdapi`:** Set `--api-auth` with `--api`; avoid `--api-no-auth-on-localhost` on multi-user hosts or unheadered tunnels.
4. **Restrict writes:** Omit `--enable-insecure-extension-access`; use `--hide-ui-dir-config` and `--freeze-settings*` for shared access.
5. **Tight CORS:** Specify exact `--cors-allow-origins` only; never use `*` / `.*` on exposed servers.
6. **Reverse proxies:** Forward `Host` (or `X-Forwarded-Host`), WebSocket upgrades for `/api/v2/ws`, `--subpath` if prefixed, and set `--forwarded-allow-ips` so per-client login throttling reads `X-Forwarded-For` safely. (`--ngrok` counts as exposed.)

## Residual risks

- **Exposed without `--auth`:** Full control for any reachable peer and DNS-rebinding risk (loopback `Host` check applies only on loopback binds).
- **Headerless local tunnels (`ssh -L`):** Appear local to folder actions and `--api-no-auth-on-localhost`; pair with `--hide-ui-dir-config`.
- **Slow-header clients & concurrent large bodies:** Place a reverse proxy with header/body timeouts in front of exposed instances; each concurrent authorized body may buffer up to `2 × remi_upload_max_mb`.
- **Trusted code/weights:** Installed extensions run with WebUI privileges; upstream model downloads rely on TLS and `torch.load(weights_only=True)`.

## Audit record (2026-10 & 2026-11)

- **2026-10 (25 findings, all fixed):** Closed `/sdapi/v1/options` `is_api=True` bypass, `/sdapi` URL SSRF/redirects/size caps, exposed `/sdapi` & extension auth gaps, unthrottled HTTP Basic, credential leaks (`modules/redact.py`), cross-site subresource reads, `safeUrl` tab-character bypass, upload pixel-cap decoupling from Pillow global, CSP & base headers, remote open-folder & macOS `.app` launch, git protocol/option injection, docs auth, login length cap, exposure warnings, generic 500s, tightened CSP `connect-src`/`img-src`, custom index SSRF, ADetailer startup downloads, streaming body caps, non-finite JSON 500s, `/assets` shell fallback, upload path leaks, CDN API docs, and default loopback proxy trust.
- **2026-11 (10 findings, all fixed):** Fixed SPA shell file-identity bypass (case/trailing-slash/hardlink missing CSP), unpaired-surrogate `config.json` truncation on `/api/v2` and `/sdapi/v1`, quadratic infotext regex DoS, malformed `Origin`/non-ASCII cookie 500s, unthrottled `/auth/status` Basic check, 64 KB cap on public paths, `--ngrok` error token redaction, and `MAX_NESTING = 64` + atomic `Options.save`.

## Dependency advisories

`.github/dependabot.yml` tracks Remi-owned dependencies (`webui/`, pinned GitHub Actions SHAs, and Remi's `requirements.txt` pins: `fastapi`, `starlette`, `uvicorn`, `python-multipart`, `websockets`, `requests`, `pytz`, with an ignore rule keeping `fastapi` below `0.137`; verified by `tests/test_dependabot_config.py`). Because GitHub's dependency graph does not parse pnpm 12 multi-doc lockfiles, `.github/workflows/check.yml` runs `pnpm audit --audit-level=high` in the `webui` job and `pip-audit` (`--disable-pip --no-deps`) on Remi's 7 owned server pins plus `requirements-dev.txt` in the `python` job; run `pnpm audit` in `webui/` locally on dependency changes as well.

- **SPA / ReDoc (2026-12-24, Dependabot `61c90d1b0`):** Upgraded `/redoc` to `redoc` `3.4.1` (staying `<4`; `fast-xml-parser` `^5.12.0` resolves GHSA-474x-hrwr-fgx4) and `jsdom` `^31.3.0`; `pnpm audit` reports 0 advisories.
- **Server group bump (2026-12-24, Dependabot `e43358857`):** `starlette` `1.11.2`, `python-multipart` `0.0.37`, `uvicorn` `0.58.0`, `websockets` `17.4`, `pytz` `2026.6` (current `requirements.txt` pins; `pip-audit` reports 0 advisories on Remi's 7 server pins and `requirements-dev.txt`).
- **Starlette `1.3.1` floor & FastAPI `0.136.3` (2026-11-26, `tests/test_dependencies.py` enforces the floor):** Starlette 1.3.1 fixes `GHSA-82w8-qh3p-5jfq`, `GHSA-wqp7-x3pw-xc5r`, `GHSA-86qp-5c8j-p5mr`, `GHSA-x746-7m8f-x49c`, and `GHSA-jp82-jpqv-5vv3` while staying below FastAPI 0.137 (preserving `app.routes` visibility for extensions) with `strict_content_type=False` for A1111 clients.
- **`transformers==4.57.6`, `diffusers==0.37.1`, `Pillow==13.0.0`, & `diskcache==5.6.3` (shared Forge Neo runtime pins):** Kept on upstream pins; advisories checked against Remi code paths:

| Advisory | Upstream fix | Remi mitigation / status |
|---|---|---|
| `transformers` GHSA-29pf-2h5f-8g72 (Hub kernel `_attn_implementation_internal`) | 5.3.0 | `kernels` package not installed (`ImportError` before download); `refuse_own_code` blocks Hub kernels in local upsampler. |
| `transformers` GHSA-fgcw-684q-jj6r (LightGlue nested `trust_remote_code`) | 5.5.0 | `remi/prompt_tools/pup.py` `refuse_own_code` rejects LightGlue, `trust_remote_code`, `auto_map`, or deeply nested configs before `from_pretrained` (`tests/test_remi_pup.py`); `--hide-ui-dir-config` blocks `local_model_path`. |
| `transformers` GHSA-x9r9-c232-4q39, GHSA-xrqw-3rrv-vx5w, GHSA-69w3-r845-3855, PYSEC-2025-217 | 5.0–5.10 / none | Unused paths: no `custom_generate`/`trust_remote_code`, no `save_pretrained`, no `Trainer`, no X-CLIP conversion scripts; `weights_only=True`. |
| `transformers` CVE-2026-145808 (GHSA-p9cj-vqc4-6qf6, `transformers serve` CLI) | 5.25.0 | Unused path: the `transformers serve` CLI is never invoked in Remi. |
| `diffusers` GHSA-98h9-4798-4q5v, GHSA-7wx4-6vff-v64p, GHSA-j7w6-vpvq-j3gm | 0.38.0 | Remi never calls `DiffusionPipeline.from_pretrained`; loaders read JSON + safetensors directly. |
| `Pillow` CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9, `ImageMath`) | none | Unused path: `PIL.ImageMath` is never imported or called in the repository. |
| `diskcache` PYSEC-2026-2447 (CVE-2025-69872 / GHSA-w8v5-vhqr-4h9v, cache-dir pickle) | none | Out of threat model: requires local write access to the data/cache directory (single-tenant threat model treats OS users with data-dir access as out of scope). |
