"""Shared booru HTTP helpers and Danbooru-family tag grabber/hunter."""

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import requests

from lib_prompt_workshop.tags import (
    EXT_TAG,
    USER_AGENT,
    _BOORU_SOURCES,
    _CATEGORY_LABEL_TO_KEY,
    _format_categorised,
    _normalize_count_op_args,
    _normalize_tag,
    _parse_blacklist_tags,
    _parse_search_tags,
)

class _GrabCancelled(BaseException):
    """Raised by :func:`_http_get` once the grab task was cancelled. Not an
    ``Exception``: the grabbers' ``except Exception`` handlers let it through."""


# The grab task and HTTP session running on this thread
_grab_thread = threading.local()
_REAL_REQUESTS_GET = requests.get
_UNSET = object()


@contextmanager
def grab_session(task=_UNSET):
    """Bind a scoped ``requests.Session`` (and optional cancellable task) to the
    current thread, closing the session when the grab finishes, fails, or cancels."""
    has_task = task is not _UNSET
    prev_task = getattr(_grab_thread, "task", None)
    existing = getattr(_grab_thread, "session", None)
    session = existing if existing is not None else requests.Session()
    if has_task:
        _grab_thread.task = task
    _grab_thread.session = session
    try:
        yield session
    finally:
        if has_task:
            _grab_thread.task = prev_task
        if existing is None:
            _grab_thread.session = None
            session.close()


def _http_get(*args, **kwargs):
    """``requests.get`` for the grabbers: stops before each request once the
    user cancelled the grab (hunt mode makes many), reusing the scoped
    ``grab_session`` when unpatched."""
    task = getattr(_grab_thread, "task", None)
    if task is not None and task.cancelled:
        raise _GrabCancelled()
    if requests.get is not _REAL_REQUESTS_GET:
        return requests.get(*args, **kwargs)
    session = getattr(_grab_thread, "session", None)
    return session.get(*args, **kwargs) if session is not None else requests.get(*args, **kwargs)


@dataclass(frozen=True)
class GrabFilter:
    """Bundled blacklist + post-count filter parameters shared by Danbooru and Gelbooru grabbers."""

    blacklist_tags: set
    blacklist_cats: List[str]
    count_filter_enabled: bool = False
    count_op: str = "≥"
    count_threshold_low: int = 0
    count_threshold_high: int = 0
    count_target_labels: List[str] = ()
    count_targets: List[str] = ()

    @classmethod
    def from_args(
        cls,
        blacklist_tag_str: str,
        blacklist_cat_labels: List[str],
        count_filter_enabled: bool = False,
        count_op: str = "≥",
        count_threshold_low: int = 0,
        count_threshold_high: int = 0,
        count_target_labels: List[str] = None,
    ) -> "GrabFilter":
        labels = list(count_target_labels or [])
        blacklist_tags, blacklist_cats = _resolve_blacklists(blacklist_tag_str, blacklist_cat_labels)
        return cls(
            blacklist_tags=blacklist_tags,
            blacklist_cats=blacklist_cats,
            count_filter_enabled=count_filter_enabled,
            count_op=count_op,
            count_threshold_low=count_threshold_low,
            count_threshold_high=count_threshold_high,
            count_target_labels=labels,
            count_targets=_resolve_count_targets(labels),
        )

    def finish_post(
        self,
        rating_text: str,
        meta_tags: List[str],
        general_tags: List[str],
        character_tags: List[str],
        series_tags: List[str],
        artist_tags: List[str],
        info_line: str,
        post_url: str,
        *,
        counts: dict[str, int] | None = None,
        targets: list[str] | None = None,
    ):
        count_filter_args = (
            {
                "counts": counts,
                "op": self.count_op,
                "low": self.count_threshold_low,
                "high": self.count_threshold_high,
                "targets": list(self.count_targets if targets is None else targets),
            }
            if counts is not None
            else None
        )
        formatted = _format_categorised(
            rating_text, meta_tags, general_tags, character_tags, series_tags, artist_tags,
            self.blacklist_tags, self.blacklist_cats, count_filter_args,
        )
        return (*formatted, info_line, post_url)



_credentials_provider: Callable[[str], Tuple[str, str]] = lambda _source_key: ("", "")


def set_credentials_provider(fn: Callable[[str], Tuple[str, str]]) -> None:
    global _credentials_provider
    _credentials_provider = fn


def _get_credentials(source_key: str) -> Tuple[str, str]:
    return _credentials_provider(source_key)


def _grab_error(msg: str):
    return (msg, "", "", "", "", "", "", "", "")


def _hunt_validation_error(count_filter_enabled: bool, count_targets: List[str]):
    if not count_filter_enabled:
        return _grab_error(
            "[Hunt mode requires the post-count filter to be enabled "
            "— it uses the filter to decide which posts qualify.]"
        )
    if not count_targets:
        return _grab_error(
            "[Hunt mode needs at least one target category — tick a "
            "box under 'Apply count filter to' so it knows what to "
            "hunt for.]"
        )
    return None


def _tag_hunt_hit(result, matched_tag: str):
    consolidated, q, s, c, ser, a, g, info_line, post_url = result
    return (consolidated, q, s, c, ser, a, g, f"🎯 Hunt hit on tag '{matched_tag}' → " + info_line, post_url)


def _build_post_meta(source: str, post: dict, image_url: str) -> tuple[str, str]:
    post_id = post.get("id", "?")
    post_url = _BOORU_SOURCES[source]["post_url"](post_id)
    info_line = f"{source} post #{post_id} → {post_url}"
    if image_url:
        info_line += f"\nImage: {image_url}"
    return info_line, post_url


def _validated_post_id(source: str, post_id: str):
    pid = (post_id or "").strip()
    return (pid, None) if pid.isdigit() else (None, _grab_error(f"[invalid {source} post ID: {post_id!r}]"))


def _range_text(count_op: str, lo: int, hi: int) -> str:
    return f"{count_op} {lo}{('..' + str(hi)) if count_op in ('between', 'not between') else ''}"


def _query_tags(search_tags: List[str], rating_tag: str, *extra: str) -> List[str]:
    return [*search_tags, *extra, *([rating_tag] if rating_tag else [])]


def _danbooru_get_json(url: str, params: dict | None = None):
    r = _http_get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
    r.raise_for_status()
    return r.json()


def _parse_danbooru_family_post(source: str, post: dict, filt: GrabFilter, *, force_count: bool = False):
    """Convert a Danbooru-family post JSON into the 9-tuple shared by random-grab and grab-by-id."""
    api_base = _BOORU_SOURCES[source]["api_base"]
    fields = ("tag_string_general", "tag_string_character", "tag_string_copyright", "tag_string_artist", "tag_string_meta")
    raw_by_field = [[t for t in post.get(f, "").split() if t] for f in fields]
    general_tags, character_tags, series_tags, artist_tags, meta_tags = (
        [_normalize_tag(t) for t in raw] for raw in raw_by_field
    )
    rating_text = _BOORU_SOURCES[source]["rating_map"].get(post.get("rating", ""), "")
    image_url = post.get("file_url") or post.get("large_file_url") or post.get("preview_file_url") or ""
    info_line, post_url = _build_post_meta(source, post, image_url)
    counts = (
        _danbooru_lookup_tag_counts([t for raw in raw_by_field for t in raw], api_base)
        if (force_count or filt.count_filter_enabled)
        else None
    )
    return filt.finish_post(
        rating_text, meta_tags, general_tags, character_tags, series_tags, artist_tags,
        info_line, post_url, counts=counts,
    )


def _resolve_count_targets(target_labels: List[str]) -> List[str]:
    """Translate UI category labels into internal bucket keys."""
    return [_CATEGORY_LABEL_TO_KEY[lbl] for lbl in (target_labels or []) if lbl in _CATEGORY_LABEL_TO_KEY]


def _resolve_blacklists(blacklist_tag_str: str, blacklist_cat_labels: List[str]) -> Tuple[set, List[str]]:
    """Translate UI blacklist inputs into internal tag set and bucket keys."""
    return _parse_blacklist_tags(blacklist_tag_str), _resolve_count_targets(blacklist_cat_labels)


def grab_danbooru_family(
    source: str, rating_choice: str, search_tag: str,
    blacklist_tag_str: str, blacklist_cat_labels: List[str],
    count_filter_enabled: bool = False, count_op: str = "≥",
    count_threshold_low: int = 0, count_threshold_high: int = 0,
    count_target_labels: List[str] = None, hunt_mode: bool = False,
):
    """Fetch one random post from a Danbooru-family source (Danbooru, Aibooru)."""
    cfg = _BOORU_SOURCES[source]
    api_base, anon_limit = cfg["api_base"], cfg.get("anon_tag_limit")
    rating_tag = cfg["rating_tag"].get(rating_choice, "")
    search_tags = _parse_search_tags(search_tag)
    filt = GrabFilter.from_args(
        blacklist_tag_str, blacklist_cat_labels, count_filter_enabled,
        count_op, count_threshold_low, count_threshold_high, count_target_labels,
    )

    if hunt_mode:
        if err := _hunt_validation_error(filt.count_filter_enabled, filt.count_targets):
            return err
        return _hunt_danbooru_family(source, rating_tag, search_tags, filt)

    if anon_limit is not None:
        tag_count = len(search_tags) + (1 if rating_tag else 0)
        if tag_count > anon_limit:
            return _grab_error(
                f"[{source}'s anonymous search is limited to {anon_limit} "
                f"tags total, but you have {len(search_tags)} search tag(s) "
                f"+ {1 if rating_tag else 0} rating tag = {tag_count}. "
                f"Try fewer search tags or set rating filter to 'All ratings'.]"
            )

    url = f"{api_base.rstrip('/')}/posts/random.json"
    query_tags = _query_tags(search_tags, rating_tag)
    params = {"tags": " ".join(query_tags)} if query_tags else {}
    try:
        post = _danbooru_get_json(url, params=params)
    except Exception as e:
        msg = f"[error fetching from {source}: {e}]"
        print(f"{EXT_TAG} {msg}")
        return _grab_error(msg)

    if not post or not post.get("id"):
        return _grab_error(f"[no {source} posts matched that search — try different tags or a less restrictive rating filter]")
    return _parse_danbooru_family_post(source, post, filt)


def grab_danbooru_family_by_id(
    source: str, post_id: str, blacklist_tag_str: str, blacklist_cat_labels: List[str],
    count_filter_enabled: bool = False, count_op: str = "≥",
    count_threshold_low: int = 0, count_threshold_high: int = 0,
    count_target_labels: List[str] = None,
):
    """Fetch a specific Danbooru-family post by ID. No rating filter, no search, no hunt."""
    pid, err = _validated_post_id(source, post_id)
    if err:
        return err

    url = f"{_BOORU_SOURCES[source]['api_base'].rstrip('/')}/posts/{pid}.json"
    try:
        r = _http_get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        if r.status_code == 404:
            return _grab_error(f"[{source} post #{pid} not found]")
        r.raise_for_status()
        post = r.json()
    except Exception as e:
        msg = f"[error fetching {source} post #{pid}: {e}]"
        print(f"{EXT_TAG} {msg}")
        return _grab_error(msg)

    filt = GrabFilter.from_args(
        blacklist_tag_str, blacklist_cat_labels, count_filter_enabled,
        count_op, count_threshold_low, count_threshold_high, count_target_labels,
    )
    return _parse_danbooru_family_post(source, post, filt)


# Danbooru tag-category integers used by /tags.json search[category]. Same on
# Aibooru since it's a Danbooru fork.
#   0 = general, 1 = artist, 3 = copyright (series), 4 = character, 5 = meta
_DANBOORU_TAG_CATEGORY_INT = {
    "general":   0,
    "artist":    1,
    "series":    3,
    "character": 4,
    "quality":   5,   # meta = quality bucket for our purposes
}


def _count_filter_to_danbooru_query(op: str, lo: int, hi: int) -> List[str]:
    """
    Translate a comparator + thresholds into one or more Danbooru-style
    `search[post_count]` query strings. Most ops produce a single query;
    'not between' returns two (low half and high half) because the API has
    no direct exclusion syntax.

    Danbooru's range metatag syntax: `5..10` (inclusive), `>5`, `<=10`,
    `5` (exact). Source:
    https://github.com/danbooru/danbooru/blob/master/doc/api.txt
    """
    if op == "≥":           return [f">={lo}"]
    if op == "≤":           return [f"<={lo}"]
    if op == "=":           return [f"{lo}"]
    if op == "between":     return [f"{lo}..{hi}"]
    if op == "not between":
        # Keep things strictly outside [lo, hi]: count < lo OR count > hi.
        # Edge case: lo == 0 means the low half is empty -- skip it.
        queries = []
        if lo > 0:
            queries.append(f"<{lo}")
        queries.append(f">{hi}")
        return queries
    return []


def _collect_danbooru_hunt_candidates(
    source: str,
    api_base: str,
    count_targets: List[str],
    count_queries: List[str],
) -> List[str]:
    candidates: List[str] = []
    tag_url = f"{api_base.rstrip('/')}/tags.json"
    for cat_key in count_targets:
        cat_int = _DANBOORU_TAG_CATEGORY_INT.get(cat_key)
        if cat_int is None:
            # 'subject' has no Danbooru category integer -- subject-count
            # tags live inside the 'general' category. Warn rather than silently skip.
            print(f"{EXT_TAG} hunt: skipping unsupported target category "
                  f"{cat_key!r} (no Danbooru category integer)")
            continue
        for cq in count_queries:
            params = {
                "search[category]":   str(cat_int),
                "search[post_count]": cq,
                "search[hide_empty]": "yes",
                "limit": "1000",
            }
            try:
                data = _danbooru_get_json(tag_url, params=params)
            except Exception as e:
                print(f"{EXT_TAG} hunt: {source} tag query failed: {e}")
                continue
            if isinstance(data, list):
                candidates.extend(name for t in data if (name := t.get("name", "")))
    return candidates


def _hunt_danbooru_family(source: str, rating_tag: str, search_tags: List[str], filt: GrabFilter):
    """Hunt mode for Danbooru-family sources via /tags.json + /posts/random.json."""
    import random as _random

    cfg = _BOORU_SOURCES[source]
    api_base, anon_limit = cfg["api_base"], cfg.get("anon_tag_limit")
    lo, hi = _normalize_count_op_args(filt.count_op, filt.count_threshold_low, filt.count_threshold_high)
    count_queries = _count_filter_to_danbooru_query(filt.count_op, lo, hi)
    if not count_queries:
        return _grab_error(f"[invalid comparator for hunt: {filt.count_op!r}]")

    effective_targets = [c for c in filt.count_targets if c not in filt.blacklist_cats]
    with grab_session():
        candidate_tag_names = [
            name for name in _collect_danbooru_hunt_candidates(source, api_base, effective_targets, count_queries)
            if _normalize_tag(name) not in filt.blacklist_tags
        ]
        if not candidate_tag_names:
            return _grab_error(
                f"[hunt: no {source} tags in {filt.count_target_labels} "
                f"satisfy {_range_text(filt.count_op, lo, hi)} — "
                "try a wider range or different category]"
            )

        _random.shuffle(candidate_tag_names)
        url = f"{api_base.rstrip('/')}/posts/random.json"
        for candidate in candidate_tag_names[:8]:
            query_tags = _query_tags(search_tags, rating_tag, candidate)
            if anon_limit is not None and len(query_tags) > anon_limit:
                if rating_tag and len(query_tags) - 1 <= anon_limit:
                    query_tags = [*search_tags, candidate]
                else:
                    return _grab_error(
                        f"[hunt: too many tags for {source}'s anonymous "
                        f"limit of {anon_limit}. Hunt needs one tag slot "
                        "for the candidate; reduce search tags.]"
                    )
            try:
                post = _danbooru_get_json(url, params={"tags": " ".join(query_tags)})
            except Exception as e:
                print(f"{EXT_TAG} hunt: {source} post fetch failed for {candidate}: {e}")
                continue
            if not post or not post.get("id"):
                continue

            return _tag_hunt_hit(_parse_danbooru_family_post(source, post, filt, force_count=True), candidate)

        return _grab_error(
            f"[hunt: found {len(candidate_tag_names)} matching tag(s) on "
            f"{source} but none had a post matching the other filters. "
            "Try widening rating filter or removing search tag(s).]"
        )


def _danbooru_lookup_tag_counts(tag_names: List[str], api_base: str = "https://danbooru.donmai.us") -> Dict[str, int]:
    """Batch-lookup post_count for each tag via /tags.json; missing keys default to 0."""
    out: Dict[str, int] = {}
    if not tag_names:
        return out

    url = f"{api_base.rstrip('/')}/tags.json"
    for i in range(0, len(tag_names), 100):
        chunk = tag_names[i:i + 100]
        try:
            data = _danbooru_get_json(url, params={"search[name_comma]": ",".join(chunk), "limit": str(len(chunk))})
        except Exception as e:
            print(f"{EXT_TAG} {api_base} tag-count lookup failed: {e}")
            continue
        if not isinstance(data, list):
            continue
        for t in data:
            if name := t.get("name", ""):
                try:
                    out[name] = int(t.get("post_count", 0))
                except (TypeError, ValueError):
                    out[name] = 0
    return out

