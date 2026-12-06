"""
prompt_workshop.py
------------------
The "Prompt Workshop" page (``remi.pages``): structure prompts for the Anima
model (https://huggingface.co/circlestone-labs/Anima), which follows a
specific tag order:

    [quality/meta/year/safety] [1girl/1boy/1other] [character] [series] [artist] [general]

The page has:
  - One text box per tag-order category (plus eight manual extra categories).
  - "Build Prompt", which consolidates them in order into a copyable box,
    and buttons that append it to (or replace) the txt2img prompt.
  - A Booru random tag grabber (Danbooru, Aibooru, Gelbooru, Rule34) that
    fetches a random post (or one by id), normalises its tags into Anima
    format (lowercase, spaces, @ on artists, score_N kept with underscore) and
    either shows the result or pushes the tags into the category fields.
    Booru requests are only made when the user clicks a grab / download
    button.
  - A hand-off of the post image to the JoyCaption page.
"""

import io
import ipaddress
import json
import os
import re
import shutil
import socket
import threading
from typing import Tuple, List, Dict
from urllib.parse import parse_qs, urljoin, urlparse

import requests

from modules import paths_internal
from remi import pages, ui


from lib_prompt_workshop.booru import (
    _GrabCancelled,
    _grab_error,
    _grab_thread,
    _http_get as _http_get,
    grab_danbooru_family,
    grab_danbooru_family_by_id,
    set_credentials_provider,
)
from lib_prompt_workshop.gelbooru import (
    _HUNT_MAX_REQUESTS as _HUNT_MAX_REQUESTS,
    _HUNT_PAGE_SIZE as _HUNT_PAGE_SIZE,
    _gelbooru_request as _gelbooru_request,
    grab_gelbooru_family,
    grab_gelbooru_family_by_id,
)
from lib_prompt_workshop.tags import (
    EXT_TAG,
    USER_AGENT,
    _BOORU_SOURCES,
    _CATEGORY_LABELS,
    _COUNT_OP_CHOICES,
    _RATING_CHOICES,
    _SOURCE_CHOICES,
    build_prompt,
)

MAX_IMAGE_DOWNLOAD_BYTES = 64 * 1024 * 1024
IMAGE_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
MAX_IMAGE_REDIRECTS = 5


# Persisted booru API credentials live in Forge's user-data directory.
# Gelbooru has required api_key + user_id for ALL API access since mid-2022;
# Rule34 added the same requirement in August 2025. The credentials are free
# for both -- account holders can grab them from their site's account page:
#   Gelbooru: https://gelbooru.com/index.php?page=account&s=options
#   Rule34:   https://rule34.xxx/index.php?page=account&s=options
# Each source's creds are stored under prefixed keys ({source}_api_key,
# {source}_user_id) so adding more credentialled sources later doesn't
# require a config migration.
_EXT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATE_DIR = os.path.join(
    paths_internal.data_path, "extension-data", "sd-forge-prompt-workshop"
)
_CONFIG_PATH = os.path.join(_STATE_DIR, "config.json")
_LEGACY_CONFIG_PATH = os.path.join(_EXT_DIR, "config.json")


def _migrate_legacy_config() -> None:
    if os.path.exists(_CONFIG_PATH) or not os.path.isfile(_LEGACY_CONFIG_PATH):
        return
    try:
        os.makedirs(_STATE_DIR, exist_ok=True)
        shutil.copy2(_LEGACY_CONFIG_PATH, _CONFIG_PATH)
        os.chmod(_CONFIG_PATH, 0o600)
    except OSError as e:
        print(f"{EXT_TAG} could not migrate legacy config.json: {e}")


_migrate_legacy_config()


def _load_config() -> Dict[str, str]:
    path = _CONFIG_PATH if os.path.isfile(_CONFIG_PATH) else _LEGACY_CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"{EXT_TAG} could not read config.json ({e}); using defaults")
    return {}


def _save_config(cfg: Dict[str, str]) -> None:
    try:
        # This file contains API credentials. Create it owner-only instead of
        # relying on the process umask, then also repair an existing file's
        # mode on POSIX systems.
        os.makedirs(_STATE_DIR, exist_ok=True)
        tmp_path = _CONFIG_PATH + ".tmp"
        opener = lambda path, flags: os.open(path, flags, 0o600)
        with open(tmp_path, "w", encoding="utf-8", opener=opener) as f:
            json.dump(cfg, f, indent=2)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, _CONFIG_PATH)
        try:
            os.chmod(_CONFIG_PATH, 0o600)
        except OSError:
            pass
    except Exception as e:
        print(f"{EXT_TAG} could not write config.json: {e}")


def _get_credentials(source_key: str) -> Tuple[str, str]:
    """Return (api_key, user_id) for the given source key (e.g. 'gelbooru',
    'rule34'); ('', '') if not set."""
    cfg = _load_config()
    return _split_pasted_credentials(cfg.get(f"{source_key}_api_key", ""),
                                     cfg.get(f"{source_key}_user_id", ""))


def _split_pasted_credentials(api_key: str, user_id: str) -> Tuple[str, str]:
    """(api_key, user_id) from what was typed. Both sites' account pages show
    the credentials as one query string (``&api_key=...&user_id=...``), and
    that line is what people copy into the key box: take the key (and the
    user id, when the id box is empty) out of it."""
    api_key, user_id = str(api_key or "").strip(), str(user_id or "").strip()
    if "api_key=" in api_key:
        fields = parse_qs(api_key.split("?", 1)[-1].lstrip("&"))
        api_key = (fields.get("api_key") or [""])[0].strip()
        user_id = user_id or (fields.get("user_id") or [""])[0].strip()
    if user_id.startswith("user_id="):
        user_id = user_id[len("user_id="):].strip()
    return api_key, user_id


def save_credentials(source_key: str, api_key: str, user_id: str) -> str:
    """Persist credentials for a single source. Returns a status string for
    the UI Markdown box."""
    cfg = _load_config()
    api_key, user_id = _split_pasted_credentials(api_key, user_id)
    cfg[f"{source_key}_api_key"] = api_key
    cfg[f"{source_key}_user_id"] = user_id
    _save_config(cfg)
    pretty = {"gelbooru": "Gelbooru", "rule34": "Rule34"}.get(
        source_key, source_key.capitalize())
    if cfg[f"{source_key}_api_key"] and cfg[f"{source_key}_user_id"]:
        return f"✓ {pretty} credentials saved."
    return (f"{pretty} credentials cleared. {pretty} calls will now fail "
            "with 401.")



set_credentials_provider(_get_credentials)

def _dispatch_by_family(source: str, handlers: dict, *args):
    cfg = _BOORU_SOURCES.get(source)
    if not cfg:
        return _grab_error(f"[unknown source: {source}]")
    handler = handlers.get(cfg["family"])
    if handler is None:
        return _grab_error(f"[unsupported family for {source}]")
    return handler(source, *args)


def grab_random(source: str, rating_choice: str, search_tag: str,
                blacklist_tag_str: str, blacklist_cat_labels: List[str],
                count_filter_enabled: bool = False, count_op: str = "≥",
                count_threshold_low: int = 0, count_threshold_high: int = 0,
                count_target_labels: List[str] = None, hunt_mode: bool = False):
    """Dispatch to the appropriate family grabber based on the source name.

    Hunt mode works on every source: Danbooru-family sources search
    /tags.json server-side, Gelbooru-family sources scan pages of posts
    client-side (see _hunt_gelbooru_family).
    """
    return _dispatch_by_family(
        source, {"danbooru": grab_danbooru_family, "gelbooru": grab_gelbooru_family},
        rating_choice, search_tag, blacklist_tag_str, blacklist_cat_labels,
        count_filter_enabled, count_op, count_threshold_low, count_threshold_high,
        count_target_labels, hunt_mode,
    )


def grab_by_id(source: str, post_id: str, blacklist_tag_str: str,
               blacklist_cat_labels: List[str], count_filter_enabled: bool = False,
               count_op: str = "≥", count_threshold_low: int = 0,
               count_threshold_high: int = 0, count_target_labels: List[str] = None):
    """Dispatch by-id grab; hunt mode never applies here."""
    return _dispatch_by_family(
        source, {"danbooru": grab_danbooru_family_by_id, "gelbooru": grab_gelbooru_family_by_id},
        post_id, blacklist_tag_str, blacklist_cat_labels, count_filter_enabled,
        count_op, count_threshold_low, count_threshold_high, count_target_labels,
    )


# ----------------------------------------------------------------------------
# Post image download (the preview, and the hand-off to JoyCaption)
# ----------------------------------------------------------------------------
# A grab names the post's image on the "Image: <url>" line of its info. The
# server remembers that URL per user (the grabbed info shown in the page is
# never trusted), and downloads only over https from the source's own image
# hosts, re-checking every redirect. Downloads are stored in the server's
# upload store (pruned like any upload), so the preview and the JoyCaption
# page share one file id.

# Captures the "Image: <url>" line of grabbed_info. Both grab paths
# (danbooru/aibooru and gelbooru/rule34) write this line in the same format.
_IMAGE_URL_RE = re.compile(r"^Image:\s*(\S+)", re.MULTILINE)

# user -> (source, image URL, post id hint) of the user's last grab
_last_grabs: Dict[object, Tuple[str, str, str]] = {}
_last_grabs_lock = threading.Lock()


def _remember_grab(user, source: str, info: str) -> None:
    """Keep the image URL of ``user``'s last grab (a grab without one, e.g.
    an error, forgets the previous)."""
    url, pid_hint = _parse_image_url_from_info(info)
    with _last_grabs_lock:
        if url:
            _last_grabs[user] = (source, url, pid_hint or "")
        else:
            _last_grabs.pop(user, None)


def _last_grab(user):
    with _last_grabs_lock:
        return _last_grabs.get(user)


def _safe_image_filename(url: str, post_id_hint: str = "") -> str:
    """Picks a sensible local filename for a downloaded booru image.
    Uses the URL's basename when it looks like a real image filename,
    otherwise falls back to post-<id>.<ext>. Strips anything weird."""
    from urllib.parse import urlparse
    try:
        base = os.path.basename(urlparse(url).path)
    except Exception:
        base = ""
    # Sanitise: keep only alnum, dash, dot, underscore.
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base or "")
    # Reject totally degenerate names.
    if not base or "." not in base:
        ext = ".png"
        # Try to sniff an extension from the URL even if path was weird.
        m = re.search(r"\.(png|jpg|jpeg|webp|gif|bmp|tiff|avif|jxl|heif)\b",
                      url, re.IGNORECASE)
        if m:
            ext = "." + m.group(1).lower()
        pid = re.sub(r"[^A-Za-z0-9_-]", "", str(post_id_hint)) or "img"
        base = f"post-{pid}{ext}"
    return base


def _resolve_host(host: str):
    """The addresses ``host`` resolves to (a seam for tests)."""
    return {
        ipaddress.ip_address(info[4][0].split("%", 1)[0])
        for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    }


def _image_url_check(url: str, hosts):
    """Validate ``url`` and return ``("", (host_variants, ips))`` or ``(error, None)``."""
    from remi.net import addresses_are_public, host_variants

    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return "not a valid URL", None
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or not host:
        return "not an https URL", None
    if parsed.username or parsed.password or port not in (None, 443):
        return "unexpected credentials or port in the URL", None
    if not any(host == allowed or host.endswith("." + allowed) for allowed in hosts):
        return f"{host} is not an image host of this booru", None
    try:
        addresses = _resolve_host(host)
    except (OSError, ValueError) as e:
        return f"cannot resolve {host}: {e}", None
    if not addresses:
        return f"cannot resolve {host}", None
    if not addresses_are_public(addresses):
        return f"{host} resolves to a non-public address", None
    return "", (host_variants(host), tuple(str(a) for a in addresses))


def _image_url_problem(url: str, hosts) -> str:
    return _image_url_check(url, hosts)[0]


def _read_image_body(r, fname):
    """The response body, bounded by MAX_IMAGE_DOWNLOAD_BYTES: (bytes, error)."""
    declared = r.headers.get("Content-Length")
    if declared:
        try:
            if int(declared) > MAX_IMAGE_DOWNLOAD_BYTES:
                return None, (
                    "Download rejected: server reports an image larger than "
                    f"{MAX_IMAGE_DOWNLOAD_BYTES // (1024 * 1024)} MiB."
                )
        except ValueError:
            pass
    data = bytearray()
    for chunk in r.iter_content(chunk_size=IMAGE_DOWNLOAD_CHUNK_BYTES):
        if not chunk:
            continue
        if len(data) + len(chunk) > MAX_IMAGE_DOWNLOAD_BYTES:
            return None, (
                "Download rejected: image exceeded the "
                f"{MAX_IMAGE_DOWNLOAD_BYTES // (1024 * 1024)} MiB limit."
            )
        data.extend(chunk)
    return bytes(data), None


def _download_image(url: str, pid_hint: str = "", hosts=()):
    """Fetch the post image ``url`` from one of ``hosts`` (see
    :func:`_image_url_problem`; redirects are followed by hand and checked
    hop by hop) and check that PIL can decode it. Returns
    (bytes | None, filename | None, error | None); errors never quote the
    response."""
    from PIL import Image as _PILImage, UnidentifiedImageError

    fname = _safe_image_filename(url, pid_hint)
    headers = {"User-Agent": USER_AGENT}
    # Some boorus (notably gelbooru) deny hot-linking unless the request
    # looks like it came from a page on their own domain. Pointing Referer
    # at the site root is enough; for everything else it is harmless.
    host = urlparse(url).hostname if url else None
    if host:
        headers["Referer"] = f"https://{host}/"

    from remi.net import pin_dns

    current = url
    data = None
    try:
        for _hop in range(MAX_IMAGE_REDIRECTS + 1):
            problem, pinned = _image_url_check(current, hosts)
            if problem:
                return None, None, f"Download refused: {problem}"
            with pin_dns(pinned), requests.get(current, headers=headers, timeout=30, stream=True, allow_redirects=False) as r:
                if r.is_redirect:
                    current = urljoin(current, r.headers.get("Location", ""))
                    continue
                r.raise_for_status()
                data, error = _read_image_body(r, fname)
                if error:
                    return None, fname, error
            break
        else:
            return None, None, "Download failed: too many redirects"
    except Exception as e:
        return None, None, f"Download failed: {e}"

    if not data:
        return None, fname, "Download failed: empty response"

    # Text (HTML/JSON) instead of an image is an error or anti-hotlink page;
    # PIL would only say "cannot identify image file".
    if data[:16].lstrip()[:1] in (b"<", b"{"):
        return None, fname, "Server returned non-image content (likely a block or error page)."

    try:
        with _PILImage.open(io.BytesIO(data)) as img:
            img.load()  # full decode: can PIL read this format at all?
    except UnidentifiedImageError:
        return None, fname, (
            "PIL can't identify this image. Server may have sent an "
            "unsupported format -- if the URL ends in .jxl/.avif/.heif "
            "your Pillow build may lack support."
        )
    except Exception as e:
        return None, fname, f"Decode failed: {e}"

    return data, fname, None


def _parse_image_url_from_info(grabbed_info_text: str):
    """Pulls the image URL and a post-ID hint out of a grabbed_info
    blob. Returns (url, pid_hint) or (None, None) if no URL line is
    present. The pid_hint is used only for cosmetic filename choice."""
    if not grabbed_info_text:
        return None, None
    m = _IMAGE_URL_RE.search(grabbed_info_text)
    if not m:
        return None, None
    url = m.group(1).strip()
    pid_match = re.search(r"#(\d+)", grabbed_info_text)
    return url, (pid_match.group(1) if pid_match else "")


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------

PAGE_ID = "prompt-workshop"

# The fourteen category boxes, in Build Prompt order: the six Anima
# tag-order sections, then the eight manual extras appended after General.
CORE_FIELDS = ("quality", "subject", "character", "series", "artist", "general")
EXTRA_FIELDS = ("composition", "pose", "clothing", "setting", "lighting", "features", "style", "content")
GRAB_STATES = tuple(f"grab_{name}" for name in CORE_FIELDS)

_EXTRA_BOXES = (
    ("composition", "7. Composition / Framing", "Composition / Framing", "cowboy shot, from above, close-up, upper body, from behind, pov"),
    ("pose", "8. Pose / Action / Expression", "Pose / Action / Expression", "sitting, arms up, hand on hip, looking at viewer, smile, open mouth"),
    ("clothing", "9. Clothing / Attire", "Clothing / Attire", "school uniform, dress, thighhighs, gloves, hat, glasses, jewelry"),
    ("setting", "10. Setting / Background", "Setting / Background", "outdoors, classroom, night, city, simple background, white background"),
    ("lighting", "11. Lighting / Atmosphere / Effects", "Lighting / Atmosphere / Effects", "cinematic lighting, backlighting, rim light, bloom, depth of field, petals"),
    ("features", "12. Physical Features", "Physical Features", "blue eyes, long hair, twintails, animal ears, freckles"),
    ("style", "13. Style / Aesthetic", "Style / Aesthetic", "retro artstyle, sketch, watercolor, flat color, 1990s (style)"),
    ("content", "14. Content / NSFW", "Content / NSFW", "explicit content tags kept separate from the rest"),
)

_SEND_CATEGORY = (
    ("quality", "→ 1. Quality"),
    ("subject", "→ 2. Subject"),
    ("character", "→ 3. Character"),
    ("series", "→ 4. Series"),
    ("artist", "→ 5. Artist"),
    ("general", "→ 6. General"),
)

# Values "Clear All Fields" resets (credentials are persistent setup, and
# the preview image stays, as before).
_CLEARED = {
    "consolidated": "",
    **{name: "" for name in CORE_FIELDS + EXTRA_FIELDS},
    "search_tag": "",
    "blacklist_tags": "",
    "blacklist_cats": [],
    "grabbed": "",
    "grabbed_info": "",
    "post_url": "",
    "source": "Danbooru",
    "rating": "All ratings",
    "post_id": "",
    "count_filter_enabled": False,
    "count_filter_op": "≥",
    "count_filter_threshold": 50,
    "count_filter_threshold_high": 100,
    "count_filter_targets": [],
    "hunt_mode": False,
    **{name: "" for name in GRAB_STATES},
}

_PRETTY = {"gelbooru": "Gelbooru", "rule34": "Rule34"}


def _creds_status(source_key: str):
    api_key, user_id = _get_credentials(source_key)
    if api_key and user_id:
        return ui.message("✓ {{source}} credentials set.", source=_PRETTY[source_key])
    return ui.message("⚠ Not set — {{source}} grabs return 401.", source=_PRETTY[source_key])


def _creds_set(source_key: str) -> bool:
    return all(_get_credentials(source_key))


def _send(name: str, label: str, props: dict, **kwargs):
    return ui.Custom(name, "send-button", None, props={"label": label, **props}, label="", persist=False, submit=False, **kwargs)


def _task_button(action: str, label: str):
    """A button running ``action`` as a page task (progress, Cancel)."""
    return ui.Custom(action, "task-runner", None, props={"action": action, "label": label}, label="", persist=False, submit=False)


def _credentials_section(source_key: str, title: str, help_text: str):
    prefix = "gel" if source_key == "gelbooru" else "r34"
    return ui.Section(
        title,
        open=not _creds_set(source_key),
        children=[
            ui.Markdown(help_text),
            ui.Row(
                ui.Custom(f"{prefix}_api_key", "secret-text", "", props={"placeholder": "Saved keys are not shown; leave empty to keep"}, label="API key", persist=False, submit=False),
                ui.Text(f"{prefix}_user_id", lambda: _get_credentials(source_key)[1], label="User ID", persist=False, submit=False),
            ),
            ui.Row(
                # the page's one filled button is Build Prompt
                ui.Button("Save", f"save_{source_key}", "secondary"),
                ui.Button("Clear", f"clear_{source_key}", "danger"),
            ),
            ui.Output(f"{prefix}_status", kind="text"),
        ],
    )


class PromptWorkshopPage(pages.Page):
    def params(self):
        return ui.Column(
            ui.Markdown(
                "Build prompts in the Anima tag order: "
                "`[quality / meta / year / safety]  [1girl / 1boy / ...]  "
                "[character]  [series]  [artist]  [general]`. Fill the boxes "
                "below in any order then click **Build Prompt**, or use the "
                "**Booru Random Tag Grabber** at the bottom to pull tags from "
                "a Danbooru / Aibooru / Gelbooru / Rule34 post automatically."
            ),
            ui.Text(
                "consolidated",
                "",
                lines=4,
                prompt=True,
                label="Consolidated Prompt — copy this into txt2img",
                placeholder="Click 'Build Prompt' after filling in the category boxes below.",
            ),
            ui.Row(
                ui.Button("Build Prompt", "build", "primary"),
                _send("send_consolidated", "Send to txt2img Prompt", {"to": "prompt", "source": "consolidated", "mode": "append"}),
                _send("replace_consolidated", "Replace txt2img Prompt", {"to": "prompt", "source": "consolidated", "mode": "replace"}),
                ui.Button("Clear All Fields", "clear_all", "danger"),
            ),
            ui.Separator(),
            ui.Markdown("### Tag Categories (in Anima tag order)"),
            ui.Row(
                ui.Column(
                    ui.Text("quality", "", lines=2, prompt=True, label="1. Quality / Meta / Year / Safety", placeholder="masterpiece, best quality, score_7, highres, year 2024, newest, safe"),
                    ui.Text("subject", "", prompt=True, label="2. Subject Count   (1girl / 1boy / 1other / 2girls / solo / ...)", placeholder="1girl, solo"),
                    ui.Text("character", "", prompt=True, label="3. Character(s)", placeholder="oomuro sakurako"),
                ),
                ui.Column(
                    ui.Text("series", "", prompt=True, label="4. Series", placeholder="yuru yuri"),
                    ui.Text("artist", "", prompt=True, label="5. Artist   (@ will be auto-prepended)", placeholder="nnn yryr   →   will become   @nnn yryr"),
                    ui.Text("general", "", lines=4, prompt=True, label="6. General Tags", placeholder="smile, brown hair, hat, long hair, looking at viewer, ..."),
                ),
            ),
            # Per-category sends append one box to the txt2img prompt and stay
            # here (you might send several in a row).
            ui.Markdown("**Send a single category to txt2img:**"),
            ui.Row(*(_send(f"send_{name}", label, {"to": "prompt", "source": name, "mode": "append", "navigate": False}) for name, label in _SEND_CATEGORY)),
            ui.Separator(),
            ui.Markdown(
                "### Additional Categories (manual)\n"
                "Optional buckets for organising your own tags. They're appended "
                "**after General** when you click *Build Prompt*, and support tag "
                "autocomplete. They are not touched by the grabber, blacklist, or "
                "count filter. Collapsed by default — open only what you need."
            ),
            *(ui.Section(title, open=False, children=[ui.Text(name, "", lines=2, prompt=True, label=label, placeholder=placeholder)]) for name, title, label, placeholder in _EXTRA_BOXES),
            ui.Separator(),
            ui.Markdown(
                "### Booru Random Tag Grabber\n"
                "Pulls a random image from **Danbooru**, **Aibooru**, **Gelbooru**, "
                "or **Rule34** and rewrites its tags into Anima format. "
                "Gelbooru and Rule34 each require their own `api_key` + `user_id` "
                "(set them in the credentials sections below)."
            ),
            ui.Row(
                ui.Column(
                    _credentials_section(
                        "gelbooru",
                        "Gelbooru API credentials",
                        "Free — get them from "
                        "**[Account → Options](https://gelbooru.com/index.php?page=account&s=options)** "
                        "(*API Access Credentials* section). Stored locally; "
                        "sent only to Gelbooru. Does **not** authenticate Rule34.",
                    )
                ),
                ui.Column(
                    _credentials_section(
                        "rule34",
                        "Rule34 API credentials",
                        "Required since **August 2025**. Free — get them from "
                        "**[Account → Options](https://rule34.xxx/index.php?page=account&s=options)** "
                        "(*API Access Credentials*). Stored "
                        "locally under separate keys from Gelbooru.",
                    )
                ),
            ),
            ui.Row(
                ui.Choice("source", _SOURCE_CHOICES, "Danbooru", style="radio", label="Booru source"),
                ui.Choice("rating", _RATING_CHOICES, "All ratings", style="radio", label="Rating filter"),
            ),
            # Anima-format (spaces, lowercase) or booru format; several tags
            # are an AND filter (Danbooru/Aibooru anonymously: 2 incl. rating).
            ui.Text(
                "search_tag",
                "",
                label="Search tag(s) — find a random post with these tags (empty = any post)",
                placeholder="long hair · long hair, blue eyes · Danbooru/Aibooru anon: 2 tags total incl. rating",
            ),
            ui.Row(
                ui.Text("blacklist_tags", "", lines=2, label="Blacklist tags — won't appear in grabbed output", placeholder="e.g. lowres, jpeg artifacts, watermark, blurry", width=6),
                ui.MultiChoice("blacklist_cats", _CATEGORY_LABELS, (), style="checkboxes", label="Blacklist categories — whole sections dropped", width=6),
            ),
            ui.Row(
                ui.Toggle("count_filter_enabled", False, label="Filter tags by post count"),
                ui.Choice("count_filter_op", _COUNT_OP_CHOICES, "≥", label="Comparator"),
                ui.Number("count_filter_threshold", 50, minimum=0, step=1, precision=0, label="Min / value"),
                ui.Number("count_filter_threshold_high", 100, minimum=0, step=1, precision=0, label="Max (range only)"),
                ui.Toggle("hunt_mode", False, label="Hunt mode"),
            ),
            ui.MultiChoice("count_filter_targets", _CATEGORY_LABELS, (), style="checkboxes", label="Apply count filter only to these categories (empty = all)"),
            ui.Section(
                "ℹ How the count filter and hunt mode work",
                open=False,
                children=[
                    ui.Markdown(
                        "**Comparators.** `≥` / `≤` / `=` use only the Min/value box. "
                        "`between` keeps tags whose count is inside `[low, high]` "
                        "(inclusive). `not between` drops tags inside that range — "
                        "useful for *omit if greater than 50 but less than 100*-style "
                        "filters.\n\n"
                        "**Scope.** By default the filter applies to every tag in the "
                        "grabbed post. Tick boxes under *Apply count filter only to "
                        "these categories* to scope it (e.g. only Artist). Rating text "
                        "is always exempt; tags the booru doesn't recognise count as 0.\n\n"
                        "**Hunt mode** actively searches for a post that has at least "
                        "one tag in the target category meeting the count criteria, "
                        "instead of grabbing randomly and hoping. Requires the count "
                        "filter on and at least one target category. On Danbooru and "
                        "Aibooru it finds matching tags with the `/tags.json` endpoint, "
                        "which is fast and precise. Gelbooru and Rule34 can't search "
                        "tags by count, so it scans random pages of 50 posts "
                        "client-side (up to three, at most 24 API calls per hunt; "
                        "Gelbooru's tag lookups usually stop it after one or two "
                        "pages) and returns the first post that qualifies; if none "
                        "does, retry or widen the range."
                    )
                ],
            ),
            _task_button("grab", "Grab Random Tags"),
            ui.Row(
                _send("open_post", "🔗 Open Post in New Tab", {"to": "url", "source": "post_url", "variant": "outline"}),
                _send("send_image", "📷 Send Image to JoyCaption", {"to": "page", "page": "joycaption", "param": "image", "source": "preview_image", "action": "download", "variant": "outline"}),
                ui.Button("🖼 Download for Preview", "download"),
                # Shown, never edited (as before): the server keeps what a grab found
                ui.Text("post_url", "", label="Post URL", width="fill", enabled_if=False),
            ),
            ui.Output("handoff_status", kind="text"),
            ui.Image("preview_image", label="Preview (downloaded post image — also used as source for 'Send to JoyCaption')"),
            _send("send_preview", "📤 Send Previewed Image to JoyCaption", {"to": "page", "page": "joycaption", "param": "image", "source": "preview_image", "variant": "outline"}),
            ui.Text("grabbed_info", "", lines=2, label="Grabbed from", enabled_if=False),
            ui.Text("grabbed", "", lines=4, prompt=True, label="Grabbed Tags (Anima-formatted, copyable)"),
            ui.Button("↑ Send Grabbed Tags into Category Fields Above", "send_grabbed"),
            ui.Section(
                "Grab from specific post ID",
                open=False,
                children=[
                    ui.Markdown(
                        "Paste a post ID (the number in the URL of a post page on "
                        "Danbooru, Aibooru, Gelbooru, or Rule34) to pull tags from "
                        "that exact post. Uses whichever **Source** is selected above. "
                        "Blacklists and the count filter apply; rating filter, search "
                        "tag, and hunt mode don't (you've already picked the post)."
                    ),
                    ui.Row(
                        ui.Text("post_id", "", label="Post ID", placeholder="e.g. 1234567", width="fill"),
                        _task_button("grab_by_id", "Grab from ID"),
                    ),
                ],
            ),
            # The last grab's per-category breakdown, for "Send Grabbed Tags
            # into Category Fields Above", and the URL the preview shows.
            *(ui.State(name, "", label="") for name in GRAB_STATES),
            ui.State("preview_url", "", label=""),
        )

    # ---- Prompt building ----------------------------------------------------

    @ui.action("refresh")
    def refresh(self, ctx, values):
        """On load: the credential status lines (local config only, no network)."""
        return {"__outputs__": {"gel_status": _creds_status("gelbooru"), "r34_status": _creds_status("rule34")}}

    @ui.action("build")
    def build(self, ctx, values):
        resolved = self.values(ctx, values, uploads=False)
        return {"consolidated": {"value": build_prompt(*(resolved[name] for name in CORE_FIELDS + EXTRA_FIELDS))}}

    @ui.action("clear_all")
    def clear_all(self, ctx, values):
        _remember_grab(ctx.user, "", "")  # the grabbed info is cleared: nothing left to download
        return {name: {"value": value} for name, value in _CLEARED.items()}

    # ---- Credentials ----------------------------------------------------------

    def _save(self, source_key: str, prefix: str, values) -> dict:
        api_key = str(values.get(f"{prefix}_api_key") or "").strip()
        user_id = str(values.get(f"{prefix}_user_id") or "").strip()
        saved_key, _ = _get_credentials(source_key)
        save_credentials(source_key, api_key or saved_key, user_id)
        status = _creds_status(source_key)
        return {f"{prefix}_api_key": {"value": ""}, "__outputs__": {f"{prefix}_status": status}}

    def _clear(self, source_key: str, prefix: str) -> dict:
        save_credentials(source_key, "", "")
        return {f"{prefix}_api_key": {"value": ""}, f"{prefix}_user_id": {"value": ""}, "__outputs__": {f"{prefix}_status": _creds_status(source_key)}}

    @ui.action("save_gelbooru")
    def save_gelbooru(self, ctx, values):
        return self._save("gelbooru", "gel", values)

    @ui.action("save_rule34")
    def save_rule34(self, ctx, values):
        return self._save("rule34", "r34", values)

    @ui.action("clear_gelbooru")
    def clear_gelbooru(self, ctx, values):
        return self._clear("gelbooru", "gel")

    @ui.action("clear_rule34")
    def clear_rule34(self, ctx, values):
        return self._clear("rule34", "r34")

    # ---- Grabbing (outbound HTTP, on the user's click only) --------------------

    @staticmethod
    def _grab_patch(result) -> dict:
        grabbed, *categories, info, post_url = result
        patch = {"grabbed": {"value": grabbed}, "grabbed_info": {"value": info}, "post_url": {"value": post_url}}
        patch.update({name: {"value": value} for name, value in zip(GRAB_STATES, categories)})
        return patch

    def _filters(self, resolved) -> tuple:
        return (
            resolved["blacklist_tags"],
            resolved["blacklist_cats"],
            resolved["count_filter_enabled"],
            resolved["count_filter_op"],
            int(resolved["count_filter_threshold"]),
            int(resolved["count_filter_threshold_high"]),
            resolved["count_filter_targets"],
        )

    def _start_grab(self, ctx, name: str, source: str, grab, progress) -> dict:
        """Run ``grab()`` as a page task (no GPU): requests can take long
        (hunt mode makes many), so the page shows progress and can cancel."""
        user = ctx.user

        def work(task):
            progress(task)
            _grab_thread.task = task
            try:
                result = grab()
            except _GrabCancelled:
                raise pages.TaskCancelled() from None
            finally:
                _grab_thread.task = None
            _remember_grab(user, source, result[-2])
            return self._grab_patch(result)

        return self.start_task(ctx, name, work)

    @ui.action("grab")
    def grab(self, ctx, values):
        resolved = self.values(ctx, values, uploads=False)
        blacklist_tags, blacklist_cats, *count = self._filters(resolved)
        source, hunt = resolved["source"], resolved["hunt_mode"]

        def progress(task):
            if hunt:
                task.progress(None, "Hunting for a post that passes the count filter…")
            else:
                task.progress(None, "Grabbing a random post…")

        return self._start_grab(
            ctx, "grab", source,
            lambda: grab_random(source, resolved["rating"], resolved["search_tag"], blacklist_tags, blacklist_cats, *count, hunt),
            progress,
        )

    @ui.action("grab_by_id")
    def grab_by_id(self, ctx, values):
        resolved = self.values(ctx, values, uploads=False)
        source, post_id = resolved["source"], resolved["post_id"]
        return self._start_grab(
            ctx, "grab_by_id", source,
            lambda: grab_by_id(source, post_id, *self._filters(resolved)),
            lambda task: task.progress(None, "Fetching post #{{id}}…", id=post_id.strip()),
        )

    @ui.action("send_grabbed")
    def send_grabbed(self, ctx, values):
        return {name: {"value": str(values.get(state) or "")} for name, state in zip(CORE_FIELDS, GRAB_STATES)}

    @ui.action("download")
    def download(self, ctx, values):
        """Download the image of this user's last grab (remembered by the
        server, never read from the page) into the preview (an upload); a
        preview of the same URL is reused, not fetched again. A failure
        clears the preview, so nothing stale is sent to JoyCaption."""
        grabbed = _last_grab(ctx.user)
        if grabbed is None:
            status = ui.message("❗ No image URL on the most recent grab — click 'Grab Random Tags' first.")
            return {"__outputs__": {"handoff_status": status}, **ui.toast(status, "warning")}
        source, url, pid_hint = grabbed
        if url == values.get("preview_url") and values.get("preview_image"):
            return {"__outputs__": {"handoff_status": ui.message("✅ Reusing already-downloaded preview (no re-fetch).")}}
        data, fname, err = _download_image(url, pid_hint, _BOORU_SOURCES[source]["image_hosts"])
        store = ctx.files
        if err or data is None or store is None:
            status = ui.message("❌ {{error}}", error=err or "the server's file store is unavailable")
            return {
                "preview_image": {"value": None},
                "preview_url": {"value": ""},
                "__outputs__": {"handoff_status": status},
                **ui.toast(status, "error"),
            }
        return {
            "preview_image": {"value": store.store_bytes(data, fname)},
            "preview_url": {"value": url},
            "__outputs__": {"handoff_status": ui.message("✅ Image downloaded ({{name}}).", name=fname)},
        }


pages.register(PromptWorkshopPage(PAGE_ID, "Prompt Workshop", "wand", on_load="refresh"))
