"""Gelbooru/Rule34 DAPI tag grabber, tag info lookup, and client-side hunter."""

import json
from typing import Dict, List, Tuple

import requests

from lib_prompt_workshop.booru import (
    _finish_grab_post,
    _get_credentials,
    _grab_error,
    _http_get,
    _hunt_validation_error,
    _resolve_blacklists,
    _resolve_count_targets,
    _tag_hunt_hit,
)
from lib_prompt_workshop.tags import (
    EXT_TAG,
    USER_AGENT,
    _BOORU_SOURCES,
    _COUNT_OPS,
    _GELBOORU_RATING_MAP,
    _GELBOORU_RATING_TAG,
    _GELBOORU_TAG_TYPE,
    _RULE34_HTML_TAG_TYPE,
    _RULE34_RATING_MAP,
    _RULE34_RATING_TAG,
    _RULE34_TAG_TYPE_RE,
    _SUBJECT_TAG_RE,
    _normalize_count_op_args,
    _normalize_tag,
    _parse_search_tags,
)

def _dapi_base_params(source: str, api_key: str, user_id: str, **extra: str) -> Dict[str, str]:
    params = {"page": "dapi", "s": "post", "q": "index", "json": "1", "api_key": api_key, "user_id": user_id, **extra}
    if _BOORU_SOURCES[source].get("inline_tag_info"):
        params["fields"] = "tag_info"
    return params


def _dapi_posts(data: dict) -> list:
    posts = data.get("post", [])
    return [posts] if isinstance(posts, dict) else list(posts)



# ----------------------------------------------------------------------------
# Gelbooru random fetch
# ----------------------------------------------------------------------------

def _gelbooru_lookup_tag_info(tag_names: List[str],
                              source: str = "Gelbooru",
                              errors: List[Exception] = None
                              ) -> Dict[str, Tuple[str, int]]:
    """
    Batch-lookup (category, post_count) for each tag via the booru's
    s=tag&q=index endpoint. Returns {tag_name: (category_string, count)}.

    Gelbooru-family per-post JSON only gives a flat space-separated tag
    list, so to sort tags into the Anima tag-order buckets we have to ask
    the booru what each one is. The s=tag endpoint accepts multiple names
    in a single call and also returns post-count for each, which the
    count filter uses (no extra API call needed when the filter's on).

    `source` is a key into _BOORU_SOURCES; both URL and credentials are
    looked up from there. Failed chunks are logged and skipped; when
    `errors` is a list, their exceptions are also appended to it.

    **Rule34 caveat:** Rule34 doesn't expose a working batch tag-info
    endpoint -- calls to `s=tag&q=index` return an empty body, breaking
    JSON decode. We short-circuit Rule34 here and return empty; callers
    fall back to HTML scraping for tag categories (see
    `_rule34_scrape_tag_categories`). Counts aren't recoverable from HTML
    so the count filter degrades to "everything is 0" on Rule34.
    """
    out: Dict[str, Tuple[str, int]] = {}
    if not tag_names:
        return out
    if source == "Rule34":
        # See docstring; Rule34's `s=tag` endpoint is non-functional.
        return out

    cfg = _BOORU_SOURCES[source]
    api_key, user_id = _get_credentials(cfg["creds_key"]) if cfg["creds_key"] else ("", "")
    url = cfg["api_base"]

    # Reasonable chunk size to keep URLs short. Gelbooru handles much larger
    # but there's no point pushing it.
    chunk_size = 40
    for i in range(0, len(tag_names), chunk_size):
        chunk = tag_names[i:i + chunk_size]
        params = {
            "page":    "dapi",
            "s":       "tag",
            "q":       "index",
            "json":    "1",
            "names":   " ".join(chunk),
            "api_key": api_key,
            "user_id": user_id,
        }
        try:
            data = _gelbooru_request(url, params, source=source)
        except Exception as e:
            print(f"{EXT_TAG} {source} tag-info lookup failed: {e}")
            if errors is not None:
                errors.append(e)
            continue

        # Response is either {"tag": [{...}, ...]} or sometimes {"tag": {...}}
        # for a single result, depending on how the API feels that minute.
        tag_list = data.get("tag", [])
        if isinstance(tag_list, dict):
            tag_list = [tag_list]
        for t in tag_list:
            name = t.get("name", "")
            ttype = t.get("type", 0)
            if not name:
                continue
            try:
                count = int(t.get("count", 0))
            except (TypeError, ValueError):
                count = 0
            try:
                cat = _GELBOORU_TAG_TYPE.get(int(ttype), "general")
            except (TypeError, ValueError):
                cat = "general"
            out[name] = (cat, count)
    return out


def _rule34_scrape_tag_categories(post_id: str
                                  ) -> Dict[str, Tuple[str, int]]:
    """
    Recover tag categories on Rule34 by scraping the post's HTML page.

    Rule34 has no working batch tag-info JSON endpoint (calls to
    `s=tag&q=index` come back with an empty body), so without this
    fallback every tag would default to 'general' -- meaning artist
    tags wouldn't get the `@` prefix Anima needs, and character /
    series / meta sections would be empty. gallery-dl uses the same
    HTML-scraping approach on this site for the same reason.

    Returns `{wire_tag_name: (category, 0)}`. Post counts aren't
    available from HTML, so they're always 0 -- the per-tag count
    filter degrades to a no-op for Rule34 (every tag reads as count 0).
    """
    url = f"https://rule34.xxx/index.php?page=post&s=view&id={post_id}"
    try:
        r = _http_get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        r.raise_for_status()
    except Exception as e:
        # Quiet failure: caller will fall through to "all general" defaults.
        # Logged once per failed grab, not per tag, so it shouldn't spam.
        print(f"{EXT_TAG} Rule34 HTML category scrape failed for #{post_id}: {e}")
        return {}

    out: Dict[str, Tuple[str, int]] = {}
    # urllib.parse is in the stdlib but we haven't imported it yet -- do it
    # here so the import sits next to its only use site.
    from urllib.parse import unquote
    for tag_type, raw_tag in _RULE34_TAG_TYPE_RE.findall(r.text):
        cat = _RULE34_HTML_TAG_TYPE.get(tag_type.lower(), "general")
        # URL-decode the tag (e.g. mutsuki_%28blue_archive%29 -> the wire
        # form mutsuki_(blue_archive)). Skip empty matches defensively.
        name = unquote(raw_tag).strip()
        if name:
            out[name] = (cat, 0)
    return out




_CREDENTIALS_PAGES = {
    "Gelbooru": "https://gelbooru.com/index.php?page=account&s=options",
    "Rule34":   "https://rule34.xxx/index.php?page=account&s=options",
}


def _dapi_credentials_error(source: str, reason: str) -> str:
    creds_url = _CREDENTIALS_PAGES.get(source, "the site's account/options page")
    return (f"{reason} — {source} requires API credentials for ALL "
            f"API access. Open the '{source} API credentials' section above "
            f"and enter your api_key and user_id from {creds_url}")


def _dapi_error_message(source: str, message: str) -> str:
    """User-facing text for an error the API answered in its body."""
    message = " ".join((message or "").split())[:200]
    lowered = message.lower()
    if "authentication" in lowered or "api key" in lowered or "api_key" in lowered:
        return _dapi_credentials_error(source, f"{source} refused the request ({message})")
    return f"{source} API error: {message or 'request failed'}"


def _dapi_xml_record(el) -> dict:
    """One ``<post>`` / ``<tag>`` element as a dict: Rule34 puts the fields in
    attributes (``<post id="1" tags=" a b "/>``), Gelbooru in child elements
    (``<post><id>1</id><tags>a b</tags></post>``)."""
    rec = dict(el.attrib)
    for child in el:
        if len(child) == 0 and child.tag not in rec:
            rec[child.tag] = (child.text or "").strip()
    return rec


def _parse_dapi_xml(text: bytes, source: str, kind: str) -> dict:
    """Parse a dapi XML answer (raw bytes; the XML declaration names the
    encoding) into the JSON shape the grabbers use:
    ``{"@attributes": {"count", "offset", ...}, kind: [records]}``. Error
    documents (``<error>`` or ``<response success="false">``) raise."""
    import xml.etree.ElementTree as ET

    if b"<!DOCTYPE" in text or b"<!ENTITY" in text:
        raise RuntimeError(f"{source} returned XML with a DOCTYPE; refusing to parse it")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise RuntimeError(f"{source} returned malformed XML: {e}") from e
    if root.tag == "error":
        raise RuntimeError(_dapi_error_message(source, root.text or ""))
    if root.tag == "response" and str(root.get("success", "")).lower() == "false":
        raise RuntimeError(_dapi_error_message(
            source, root.get("reason") or root.get("message") or root.text or ""))
    attrs = {k: root.get(k) for k in ("count", "offset", "limit") if root.get(k) is not None}
    return {"@attributes": attrs,
            kind: [_dapi_xml_record(el) for el in root if el.tag == kind]}


# Rule34's inline `fields=tag_info` type names -> the category strings the
# Gelbooru s=tag lookup produces (see _GELBOORU_TAG_TYPE).
_INLINE_TAG_INFO_TYPE = {
    "tag":       "general",
    "general":   "general",
    "artist":    "artist",
    "character": "character",
    "copyright": "copyright",
    "metadata":  "metadata",
}


def _inline_tag_info(post: dict):
    """Tag info a post carries inline (Rule34 with ``fields=tag_info``:
    ``"tag_info": [{"tag": ..., "count": ..., "type": ...}]``).

    Returns ``(info, counted)`` -- ``info`` maps the wire tag name to
    ``(category, count)`` like :func:`_gelbooru_lookup_tag_info` (count 0
    when the entry has none), and ``counted`` is the set of names whose
    entry did report a count -- or ``(None, set())`` when the post has no
    inline tag info."""
    entries = post.get("tag_info")
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, list):
        return None, set()
    info: Dict[str, Tuple[str, int]] = {}
    counted = set()
    for e in entries:
        if not isinstance(e, dict):
            continue
        name = str(e.get("tag") or e.get("name") or "").strip()
        if not name:
            continue
        cat = _INLINE_TAG_INFO_TYPE.get(str(e.get("type", "")).lower(), "general")
        count = 0
        if e.get("count") not in (None, ""):
            try:
                count = int(e["count"])
                counted.add(name)
            except (TypeError, ValueError):
                pass
        info[name] = (cat, count)
    return info, counted


def _gelbooru_request(url: str, params: Dict[str, str], timeout: int = 20,
                      source: str = "Gelbooru"):
    """
    Wrapper around requests.get that detects 401 (missing/bad credentials)
    and raises a friendlier error message, since that's by far the most
    likely failure mode on the credentialled Gelbooru-family sources.

    `source` tailors the error message to the right site (Gelbooru since
    2022, Rule34 since Aug 2025 both require api_key + user_id).

    Also normalises the response shape: Gelbooru wraps its results as
    ``{"@attributes": {...}, "post": [...]}`` (or "tag": [...]), but Rule34
    returns the bare list directly (``[{...}, {...}]``). We re-wrap the list
    under the right key based on `params["s"]` so downstream call sites can
    use a single shape regardless of source. Bare empty lists become
    ``{"post": [], "@attributes": {"count": 0}}`` (or ``{"tag": []}``) so
    the "no results" check fires correctly.

    The other shapes these APIs answer with are folded into the same dict:
    an empty body (Rule34's "no results" with json=1) is an empty list, an
    XML body (a request without json=1, which is how Rule34 reports the
    total match count) goes through :func:`_parse_dapi_xml`, and the error
    bodies Rule34 sends with HTTP 200 -- a bare JSON string ("Missing
    authentication. ...") or ``<error>...</error>`` -- raise the same
    RuntimeError a 401 does.
    """
    try:
        r = _http_get(url, params=params,
                      headers={"User-Agent": USER_AGENT}, timeout=timeout)
    except requests.RequestException as e:
        raise RuntimeError(f"network error: {e}") from e

    if r.status_code == 401:
        raise RuntimeError(_dapi_credentials_error(source, "401 Unauthorized"))
    r.raise_for_status()
    # Decode from the bytes, as r.json() did: JSON and XML carry their own
    # encoding, so requests' charset guess (for a header without one) can't
    # garble non-ASCII tags.
    body = (r.content or b"").lstrip(b"\xef\xbb\xbf").strip()
    text = body[:120].decode("utf-8", "replace")
    if not body:
        data = []
    elif body.startswith(b"<"):
        data = _parse_dapi_xml(body, source, params.get("s", "post"))
    else:
        try:
            data = json.loads(body)
        except ValueError as e:
            raise RuntimeError(f"{source} returned neither JSON nor XML: "
                               f"{text!r}") from e
    if isinstance(data, str):
        raise RuntimeError(_dapi_error_message(source, data))
    if isinstance(data, dict) and str(data.get("success", "")).lower() == "false":
        raise RuntimeError(_dapi_error_message(
            source, str(data.get("message") or data.get("reason") or "request failed")))
    if not isinstance(data, (dict, list)):
        raise RuntimeError(f"{source} returned an unexpected response: {text[:120]!r}")

    # Re-wrap Rule34's bare-list response into Gelbooru's dict shape so
    # the rest of the code only has to handle one format. The Gelbooru API
    # uses `s` to identify the endpoint ('post' for image searches, 'tag'
    # for tag-info lookups); the same param drives the wrap key.
    if isinstance(data, list):
        key = params.get("s", "post")
        wrapped = {key: data}
        # Synthesize @attributes.count from the list length so downstream
        # "no results" checks work. Note: this is the length of THIS PAGE,
        # not the total match count -- the random-pid picker handles the
        # missing-total case separately by falling back to a blind pid.
        wrapped["@attributes"] = {"count": len(data), "synthetic": True}
        data = wrapped
    return data


def _parse_gelbooru_family_post(source: str,
                                post: dict,
                                blacklist_tags: set,
                                blacklist_categories: List[str],
                                count_filter_enabled: bool = False,
                                count_op: str = "≥",
                                count_threshold_low: int = 0,
                                count_threshold_high: int = 0,
                                count_target_categories: List[str] = None,
                                tag_info_override: Dict[str, Tuple[str, int]] = None):
    """
    Shared parser for both random and by-id grabs on Gelbooru-family sources
    (Gelbooru, Rule34).

    `tag_info_override` lets the hunt-mode batch lookup reuse the tag info
    it already fetched instead of paying for it twice (the hunt code looks
    up info on many candidate posts at once).

    Gelbooru-family per-post JSON returns count and category in the same
    tag-info response, so the count filter doesn't cost an extra API call.
    """
    cfg = _BOORU_SOURCES[source]

    raw_tags = [t for t in post.get("tags", "").split() if t]
    rating = post.get("rating", "")
    rating_map = _RULE34_RATING_MAP if source == "Rule34" else _GELBOORU_RATING_MAP
    rating_text = rating_map.get(rating, "")

    post_id  = post.get("id", "?")
    post_url = cfg["post_url"](post_id)
    image_url = post.get("file_url", "")
    info_line = f"{source} post #{post_id} → {post_url}"
    if image_url:
        info_line += f"\nImage: {image_url}"

    inline_info, _ = _inline_tag_info(post)
    if tag_info_override is not None:
        tag_info = tag_info_override
    elif inline_info is not None:
        # Rule34 with fields=tag_info: categories and counts came with the
        # post, no extra request.
        tag_info = inline_info
    elif source == "Rule34":
        # Rule34's `s=tag` endpoint ignores `names`; without inline tag
        # info, recover categories from the post's HTML page instead.
        # Counts come back as 0 across the board in that case.
        tag_info = _rule34_scrape_tag_categories(str(post_id))
    else:
        tag_info = _gelbooru_lookup_tag_info(raw_tags, source=source)

    general_tags, character_tags, series_tags = [], [], []
    artist_tags, meta_tags = [], []
    for raw in raw_tags:
        cat, _ = tag_info.get(raw, ("general", 0))
        norm = _normalize_tag(raw)
        if   cat == "artist":    artist_tags.append(norm)
        elif cat == "character": character_tags.append(norm)
        elif cat == "copyright": series_tags.append(norm)
        elif cat == "metadata":  meta_tags.append(norm)
        else:                    general_tags.append(norm)

    counts = {n: info[1] for n, info in tag_info.items()} if count_filter_enabled else None
    return _finish_grab_post(
        rating_text, meta_tags, general_tags,
        character_tags, series_tags, artist_tags,
        blacklist_tags, blacklist_categories,
        info_line, post_url,
        counts=counts,
        count_op=count_op,
        count_threshold_low=count_threshold_low,
        count_threshold_high=count_threshold_high,
        count_target_categories=count_target_categories,
    )


def _gelbooru_family_creds_check(source: str
                                 ) -> Tuple[bool, str, str, str]:
    """
    Returns (ok, api_key, user_id, error_msg). ok==False means error_msg is
    a user-facing string explaining what to do; api_key/user_id are empty
    in that case.

    Some Gelbooru-family sources don't need credentials (none currently in
    the registry, but kept for future-proofing). When creds_key is None,
    this always returns (True, "", "", "").
    """
    cfg = _BOORU_SOURCES[source]
    if not cfg["creds_key"]:
        return True, "", "", ""
    api_key, user_id = _get_credentials(cfg["creds_key"])
    if not api_key or not user_id:
        creds_link = {
            "gelbooru": "https://gelbooru.com/index.php?page=account&s=options",
            "rule34":   "https://rule34.xxx/index.php?page=account&s=options",
        }.get(cfg["creds_key"], "the site's account/options page")
        msg = (f"[{source} API credentials not set — open the "
               f"'{source} API credentials' section above, enter your "
               f"api_key and user_id (free from {creds_link}), "
               "and click Save.]")
        return False, "", "", msg
    return True, api_key, user_id, ""


def grab_gelbooru_family(source: str,
                         rating_choice: str,
                         search_tag: str,
                         blacklist_tag_str: str,
                         blacklist_cat_labels: List[str],
                         count_filter_enabled: bool = False,
                         count_op: str = "≥",
                         count_threshold_low: int = 0,
                         count_threshold_high: int = 0,
                         count_target_labels: List[str] = None,
                         hunt_mode: bool = False):
    """
    Fetch one random post from a Gelbooru-family source (Gelbooru, Rule34).
    Two-step random workaround (count, then random pid) same as before.

    If `hunt_mode`, instead scan pages of candidate posts and return the
    first one with a target-category tag that satisfies the comparator.
    Gelbooru-family APIs don't support direct tag-by-count search, so we
    can't do the Danbooru-style "find tag first, then post"; see
    _hunt_gelbooru_family for the scan and its request budget.
    """
    import random as _random  # local import keeps top-of-file imports lean

    count_targets = _resolve_count_targets(count_target_labels or [])
    rating_tag_map = _RULE34_RATING_TAG if source == "Rule34" else _GELBOORU_RATING_TAG
    rating_tag = rating_tag_map.get(rating_choice, "")
    search_tags = _parse_search_tags(search_tag)

    if hunt_mode:
        if err := _hunt_validation_error(count_filter_enabled, count_targets):
            return err
        return _hunt_gelbooru_family(
            source, rating_tag, search_tags,
            blacklist_tag_str, blacklist_cat_labels,
            count_op, count_threshold_low, count_threshold_high,
            count_target_labels,
        )

    ok, api_key, user_id, err = _gelbooru_family_creds_check(source)
    if not ok:
        return _grab_error(err)

    cfg = _BOORU_SOURCES[source]
    url = cfg["api_base"]

    query_tags = list(search_tags)
    if rating_tag:
        query_tags.append(rating_tag)
    base_params = _dapi_base_params(source, api_key, user_id, tags=" ".join(query_tags))

    # ---- Step 1: head probe to confirm the search has any matches at all,
    # and read @attributes.count on Gelbooru (Rule34 doesn't return a real
    # total -- _gelbooru_request synthesises count=len(page), which is only
    # the size of this page, not the total).
    try:
        head = _gelbooru_request(url, {**base_params, "limit": "1"},
                                 source=source)
    except Exception as e:
        msg = f"[error fetching from {source} (count): {e}]"
        print(f"{EXT_TAG} {msg}")
        return _grab_error(msg)

    if not _dapi_posts(head):
        msg = (f"[no {source} posts matched that search — try different tags "
               "or a less restrictive rating filter]")
        return _grab_error(msg)

    # ---- Step 2: pick a random pid and fetch one post there ------------
    # Two strategies depending on whether the source exposes a true match
    # count:
    #   * Gelbooru: @attributes.count is the total -- pick a uniformly
    #     random pid in [0, count), within the source's paging wall
    #     (max_offset: Gelbooru serves offsets up to 1000 only).
    #   * Rule34: no real total, so blindly pick a pid in [0, BLIND_CAP].
    #     If that page comes back empty (too far into the tail), fall back
    #     to pid=0 to guarantee we return something rather than a confusing
    #     "try again" error.
    RULE34_BLIND_CAP = 200    # bounded random walk for Rule34 (≈first 200 posts)

    if source == "Rule34":
        pid = _random.randint(0, RULE34_BLIND_CAP)
        try:
            data = _gelbooru_request(
                url, {**base_params, "limit": "1", "pid": str(pid)},
                source=source)
        except Exception as e:
            msg = f"[error fetching from {source} (pid={pid}): {e}]"
            print(f"{EXT_TAG} {msg}")
            return _grab_error(msg)
        # If the random pid landed past the end of the result set, fall
        # back to pid=0 (the head probe already confirmed at least 1 post).
        if not _dapi_posts(data):
            data = head
    else:
        count = 0
        attrs = head.get("@attributes", {})
        if isinstance(attrs, dict):
            try:
                count = int(attrs.get("count", 0))
            except (TypeError, ValueError):
                count = 0
        if count <= 1:
            data = head
        else:
            max_pid = min(count - 1, _BOORU_SOURCES[source].get("max_offset", _DAPI_OFFSET_CAP))
            pid = _random.randint(0, max(max_pid, 0))
            try:
                data = _gelbooru_request(
                    url, {**base_params, "limit": "1", "pid": str(pid)},
                    source=source)
            except Exception as e:
                msg = f"[error fetching from {source} (pid={pid}): {e}]"
                print(f"{EXT_TAG} {msg}")
                return _grab_error(msg)

    posts = _dapi_posts(data)
    if not posts:
        return _grab_error(f"[no posts returned from {source} — try again]")
    post = posts[0]

    blacklist_tags, blacklist_cats = _resolve_blacklists(
        blacklist_tag_str, blacklist_cat_labels)
    return _parse_gelbooru_family_post(
        source, post, blacklist_tags, blacklist_cats,
        count_filter_enabled, count_op,
        count_threshold_low, count_threshold_high,
        count_targets,
    )


def grab_gelbooru_family_by_id(source: str,
                               post_id: str,
                               blacklist_tag_str: str,
                               blacklist_cat_labels: List[str],
                               count_filter_enabled: bool = False,
                               count_op: str = "≥",
                               count_threshold_low: int = 0,
                               count_threshold_high: int = 0,
                               count_target_labels: List[str] = None):
    """Fetch a specific Gelbooru-family post by ID. Hunt mode N/A here."""
    pid = (post_id or "").strip()
    if not pid.isdigit():
        return _grab_error(f"[invalid {source} post ID: {post_id!r}]")

    ok, api_key, user_id, err = _gelbooru_family_creds_check(source)
    if not ok:
        return _grab_error(err)

    url = _BOORU_SOURCES[source]["api_base"]
    params = _dapi_base_params(source, api_key, user_id, id=pid)
    try:
        data = _gelbooru_request(url, params, source=source)
    except Exception as e:
        msg = f"[error fetching {source} post #{pid}: {e}]"
        print(f"{EXT_TAG} {msg}")
        return _grab_error(msg)

    posts = _dapi_posts(data)
    if not posts:
        return _grab_error(f"[{source} post #{pid} not found]")

    blacklist_tags, blacklist_cats = _resolve_blacklists(
        blacklist_tag_str, blacklist_cat_labels)
    count_targets = _resolve_count_targets(count_target_labels or [])
    return _parse_gelbooru_family_post(
        source, posts[0], blacklist_tags, blacklist_cats,
        count_filter_enabled, count_op,
        count_threshold_low, count_threshold_high,
        count_targets,
    )


# Hunt-scan limits for Gelbooru-family sources. `pid` is a PAGE index on both
# APIs (offset = pid * limit); each source refuses to page past its
# max_offset (Gelbooru 1000, Rule34 20000), _DAPI_OFFSET_CAP otherwise.
_HUNT_PAGE_SIZE = 50
_HUNT_MAX_PAGES = 3          # random pages scanned before giving up
_HUNT_MAX_REQUESTS = 24      # every API call of one hunt, probe included
_DAPI_OFFSET_CAP = 20000
_RULE34_BLIND_PAGES = 4      # pages tried when Rule34 won't report a total

# Gelbooru-family tag category -> the bucket _format_categorised files it in.
_GELBOORU_CAT_TO_BUCKET = {
    "artist":    "artist",
    "character": "character",
    "copyright": "series",
    "metadata":  "quality",
    "general":   "general",
}


def _gelbooru_family_total(source: str, url: str, base_params: Dict[str, str]):
    """Total number of posts matching the search, or None if the API won't say.

    Gelbooru's JSON carries it in ``@attributes.count``. Rule34's JSON is a
    bare list, so its total comes from the XML variant of the same query
    (``<posts count="N" offset="0">``) -- the request without json=1."""
    params = {**base_params, "limit": "1"}
    params.pop("fields", None)
    if source == "Rule34":
        params.pop("json", None)
    data = _gelbooru_request(url, params, source=source)
    attrs = data.get("@attributes")
    if not isinstance(attrs, dict) or "count" not in attrs:
        return None
    if attrs.get("synthetic"):
        return None     # a bare JSON list: the page length, not a total
    try:
        return int(attrs["count"])
    except (TypeError, ValueError):
        return None


def _plan_gelbooru_hunt_pages(cfg: dict, total, rng) -> List[int]:
    if total is None:
        # Unknown total: random pages near the front, page 0 always included
        # so a small result set still gets scanned.
        n_pages = _RULE34_BLIND_PAGES
        return [0] + rng.sample(range(1, n_pages), min(_HUNT_MAX_PAGES, n_pages) - 1)
    deepest = cfg.get("max_offset", _DAPI_OFFSET_CAP) // _HUNT_PAGE_SIZE  # last pid the API serves
    n_pages = max(1, min(-(-total // _HUNT_PAGE_SIZE), deepest + 1))
    return rng.sample(range(n_pages), min(_HUNT_MAX_PAGES, n_pages))


def _gelbooru_tag_bucket(raw: str, cat: str) -> str:
    bucket = _GELBOORU_CAT_TO_BUCKET.get(cat, "general")
    if bucket == "general" and _SUBJECT_TAG_RE.match(_normalize_tag(raw)):
        return "subject"
    return bucket


def _find_gelbooru_post_hits(
    post: dict,
    tag_info: Dict[str, Tuple[str, int]],
    counted: set,
    count_targets: set,
    blacklist_cats: List[str],
    blacklist_tags: set,
    op_fn,
    lo: int,
    hi: int,
) -> List[str]:
    hits = []
    for raw in (post.get("tags", "") or "").split():
        if raw not in counted:
            continue
        cat, count = tag_info[raw]
        bucket = _gelbooru_tag_bucket(raw, cat)
        if (bucket in count_targets and bucket not in blacklist_cats
                and _normalize_tag(raw) not in blacklist_tags
                and op_fn(count, lo, hi)):
            hits.append(raw)
    return hits


def _format_gelbooru_hunt_miss(
    source: str,
    inline: bool,
    scanned: int,
    counted: set,
    tag_info: Dict[str, Tuple[str, int]],
    lookup_errors: List[Exception],
    pages_scanned: List[int],
    count_target_labels: List[str],
    range_text: str,
    stop_reason: str,
):
    if scanned == 0 and not stop_reason:
        return _grab_error(f"[hunt: {source} returned no posts for the rating/search filter]")
    if inline and scanned and not counted:
        return _grab_error(
            f"[hunt: {source} returned posts without tag post counts "
            "(fields=tag_info gave none), so the count filter can't be "
            "checked — use a plain grab instead]"
        )
    if not inline and scanned and not tag_info and lookup_errors:
        return _grab_error(
            f"[hunt: {source} tag lookups failed ({lookup_errors[-1]}), so "
            "no post could be checked]"
        )
    where = f"page(s) {', '.join(str(p) for p in pages_scanned) or '-'}"
    budget = f" Stopped early: {stop_reason}." if stop_reason else ""
    return _grab_error(
        f"[hunt: scanned {scanned} {source} posts ({where}), none had a tag "
        f"in {count_target_labels} matching {range_text}.{budget} Try "
        "widening the comparator range, removing the search tag, or "
        "retrying for different pages.]"
    )


def _pull_ready_hunt_posts(
    source: str,
    inline: bool,
    posts: List[dict],
    idx: int,
    pending: List[dict],
    tag_info: Dict[str, Tuple[str, int]],
    counted: set,
    asked: set,
    missing: Dict[str, None],
    lookup_errors: List[Exception],
    requests_used: int,
):
    if inline:
        ready = [posts[idx]]
        info, post_counted = _inline_tag_info(ready[0])
        tag_info.update(info or {})
        counted |= post_counted
        return ready, idx + 1, pending, requests_used, ""

    while idx < len(posts) and len(missing) < 40:
        pending.append(posts[idx])
        for t in (posts[idx].get("tags", "") or "").split():
            if t not in asked:
                missing[t] = None
        idx += 1
    chunk = list(missing)[:40]
    if chunk:
        if requests_used >= _HUNT_MAX_REQUESTS:
            return [], idx, pending, requests_used, "request budget used up"
        requests_used += 1
        found = _gelbooru_lookup_tag_info(chunk, source=source, errors=lookup_errors)
        asked.update(chunk)
        for t in chunk:
            del missing[t]
        tag_info.update(found)
        counted.update(found)
    ready = [p for p in pending if all(t in asked for t in (p.get("tags", "") or "").split())]
    ready_ids = {id(p) for p in ready}
    remaining = [p for p in pending if id(p) not in ready_ids]
    return ready, idx, remaining, requests_used, ""


def _hunt_gelbooru_family(source: str,
                          rating_tag: str,
                          search_tags: List[str],
                          blacklist_tag_str: str,
                          blacklist_cat_labels: List[str],
                          count_op: str,
                          count_threshold_low: int,
                          count_threshold_high: int,
                          count_target_labels: List[str]):
    """
    Hunt mode for Gelbooru-family sources: scan random pages of posts client-side,
    resolving tag category + post count (inline on Rule34, batched s=tag on Gelbooru),
    and stop at the first post with a matching non-blacklisted target-category tag.
    """
    import random as _random

    ok, api_key, user_id, err = _gelbooru_family_creds_check(source)
    if not ok:
        return _grab_error(err)

    count_targets = set(_resolve_count_targets(count_target_labels))
    op_fn = _COUNT_OPS.get(count_op)
    if op_fn is None:
        return _grab_error(f"[invalid comparator for hunt: {count_op!r}]")
    lo, hi = _normalize_count_op_args(count_op, count_threshold_low, count_threshold_high)
    range_text = f"{count_op} {lo}{('..' + str(hi)) if count_op in ('between', 'not between') else ''}"
    blacklist_tags, blacklist_cats = _resolve_blacklists(blacklist_tag_str, blacklist_cat_labels)

    cfg = _BOORU_SOURCES[source]
    url = cfg["api_base"]
    inline = bool(cfg.get("inline_tag_info"))

    query_tags = [*search_tags, *([rating_tag] if rating_tag else [])]
    base_params = _dapi_base_params(source, api_key, user_id, tags=" ".join(query_tags))

    requests_used = 1
    try:
        total = _gelbooru_family_total(source, url, base_params)
    except Exception as e:
        return _grab_error(f"[hunt: {source} count query failed: {e}]")
    if total == 0:
        return _grab_error(f"[hunt: no {source} posts matched the rating/search filter]")

    pages = _plan_gelbooru_hunt_pages(cfg, total, _random)
    tag_info: Dict[str, Tuple[str, int]] = {}
    counted, asked = set(), set()
    missing: Dict[str, None] = {}
    lookup_errors: List[Exception] = []
    scanned = 0
    pages_scanned: List[int] = []
    stop_reason = ""

    for page_no in pages:
        if requests_used >= _HUNT_MAX_REQUESTS:
            stop_reason = "request budget used up"
            break
        requests_used += 1
        try:
            data = _gelbooru_request(url, {**base_params, "limit": str(_HUNT_PAGE_SIZE), "pid": str(page_no)}, source=source)
        except Exception as e:
            return _grab_error(f"[hunt: {source} batch fetch failed (pid={page_no}): {e}]")
        posts = [p for p in _dapi_posts(data) if isinstance(p, dict)]
        if not posts:
            if page_no == 0:
                break
            continue
        pages_scanned.append(page_no)
        _random.shuffle(posts)

        idx = 0
        pending: List[dict] = []
        while (idx < len(posts) or pending) and not stop_reason:
            ready, idx, pending, requests_used, stop_reason = _pull_ready_hunt_posts(
                source, inline, posts, idx, pending, tag_info, counted, asked, missing, lookup_errors, requests_used,
            )
            for post in ready:
                scanned += 1
                hits = _find_gelbooru_post_hits(post, tag_info, counted, count_targets, blacklist_cats, blacklist_tags, op_fn, lo, hi)
                if hits:
                    return _hunt_gelbooru_hit(
                        source, post, _random.choice(hits), tag_info,
                        blacklist_tags, blacklist_cats, count_op,
                        count_threshold_low, count_threshold_high, sorted(count_targets),
                    )
        if stop_reason:
            break

    return _format_gelbooru_hunt_miss(
        source, inline, scanned, counted, tag_info, lookup_errors, pages_scanned, count_target_labels, range_text, stop_reason,
    )


def _hunt_gelbooru_hit(source, post, matched_tag, tag_info,
                       blacklist_tags, blacklist_cats, count_op,
                       count_threshold_low, count_threshold_high,
                       count_targets):
    """Parse a Gelbooru-family hunt hit like any grab (count filter on,
    already-fetched tag info reused) and say which tag hit, exactly as the
    Danbooru hunt does."""
    result = _parse_gelbooru_family_post(
        source, post, blacklist_tags, blacklist_cats,
        count_filter_enabled=True,
        count_op=count_op,
        count_threshold_low=count_threshold_low,
        count_threshold_high=count_threshold_high,
        count_target_categories=count_targets,
        tag_info_override=tag_info,
    )
    return _tag_hunt_hit(result, matched_tag)

