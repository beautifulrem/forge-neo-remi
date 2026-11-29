# Prompt Workshop

Built-in Remi WebUI page (`#/ext/prompt-workshop`) for authoring [Anima](https://huggingface.co/circlestone-labs/Anima) prompts and pulling/normalizing tags from **Danbooru**, **Aibooru**, **Gelbooru**, and **Rule34**. In Forge Neo Remi this extension is preinstalled under `extensions-builtin/` (`scripts/prompt_workshop.py`, `localizations/zh_CN.json`). Visibility and ordering follow **Settings → User interface → UI Tab Order / Hide UI Tabs**.

## Prompt Builder

Anima expects tags ordered as `[quality/meta/year/safety] [subject] [character] [series] [artist] [general]`, lowercase, space-separated, `@`-prefixed artists, and `score_N` underscores preserved.

- **Six category editors**: full prompt editors (`ui.Text(..., prompt=True)`) with bundled TagComplete Neo autocompletion, weight shortcuts, and bracket checking.
- **Build Prompt**: merges all six sections in Anima order and deduplicates tags.
- **Send buttons**: **Send to txt2img Prompt** (append and open txt2img), **Replace txt2img Prompt**, and per-category append buttons (stay on page). **Clear All Fields** resets inputs and grabber state while keeping saved booru credentials.

## Booru Tag Grabber

Booru requests run server-side only when you click a grab or download button. Grabbed tags can be copied, distributed into the six category boxes, opened on the source site, or sent to JoyCaption.

| Control | Behavior |
|---|---|
| Source & Rating | Danbooru, Aibooru, Gelbooru, or Rule34; maps site ratings onto `safe` / `sensitive` / `nsfw` / `explicit` (Rule34 maps *Sensitive* to *Questionable*). |
| Search tag(s) | Comma-separated tags (Anima or booru style). Anonymous Danbooru/Aibooru searches allow at most **2 tags total** (including rating); Gelbooru/Rule34 have no cap. |
| Blacklist tags / categories | Drop specific tags or entire categories from grabbed output. |
| Post-count filter | Optional filter (`≥`, `≤`, `=`, `between`, `not between`) against reported `post_count`, globally or restricted to selected categories (ratings exempt; unknown tags count as 0). |
| Hunt mode | Requires count filter + ≥ 1 target category. Actively searches for a matching post (server-side `/tags.json` on Danbooru/Aibooru; client-side batch scan on Gelbooru/Rule34). |
| Grab by post ID | Fetches one exact post from the selected source (applies blacklists and count filter; ignores rating, search tags, and hunt mode). |

### Gelbooru & Rule34 API credentials

Gelbooru and Rule34 require a free `api_key` and `user_id` on every call (otherwise Gelbooru answers `401 Unauthorized` and Rule34 an error body; both show a credentials message). Copy them from [Gelbooru Account → Options](https://gelbooru.com/index.php?page=account&s=options) or [Rule34 Account → Options](https://rule34.xxx/index.php?page=account&s=options) (*API Access Credentials*; tick *Generate New Key* and save if the key is empty), paste into the respective credentials panel, and click **Save**. Credentials are stored separately under `<data>/extension-data/sd-forge-prompt-workshop/config.json` (owner-only on POSIX). Saved keys are write-only (never displayed again; leave blank to keep, **Clear** to delete) and only sent to their own booru.

## Tag Normalization Rules

| Input | Output | Rule |
|---|---|---|
| `Oomuro_Sakurako`, `long_hair` | `oomuro sakurako`, `long hair` | Lowercase, underscores → spaces |
| `score_7` | `score_7` | Underscore preserved for `score_N` |
| `nnn yryr` (Artist box), `@@artist` | `@nnn yryr`, `@artist` | Single leading `@` on artists |
| `mutsuki (blue archive)` | `mutsuki \(blue archive\)` | Parentheses escaped in grabbed tags |

Subject-count tags (`1girl`, `2boys`, `solo`, etc.) are automatically split from General into Subject, and leading/trailing whitespace is stripped from every tag. On Gelbooru, batched lookups (up to 40 tags/call) resolve tag categories; Rule34 returns each tag's category with the post.

## Notes & Troubleshooting

- **Anima prompt tips**: a single `@artist` tag is more reliable than stacking multiple; `(tag:1.2)` weighting behaves differently from SDXL; stripping leading spaces keeps style consistent.
- **Rate limits**: Danbooru/Aibooru allow 10 req/s (1–2 calls per click); Gelbooru/Rule34 rate-limit aggressive polling — avoid spamming Grab.
- **Page missing**: check **Extensions** (enabled), **Hide UI Tabs**, or server console / `GET /api/v2/app` (`not_ported`) for import errors.
- **Grab errors**: `401 Unauthorized` or a credentials message → re-save exact `api_key`/`user_id` for that specific booru; 2-tag limit → reduce search tags or set Rating to *All ratings*; empty Hunt on Gelbooru/Rule34 → retry or widen thresholds; network errors (`ConnectionError`/`Timeout`/`429`) → server-side connectivity/rate limit (details logged with `[prompt-workshop]`).

## Credits

Built for [Anima](https://huggingface.co/circlestone-labs/Anima) (tdrussell / circlestone-labs) on [Forge Classic / Neo](https://github.com/Haoming02/sd-webui-forge-classic) (Haoming02).
