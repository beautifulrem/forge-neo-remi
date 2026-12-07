"""Shared booru HTTP helpers and Danbooru-family tag grabber/hunter."""

import threading
from typing import Callable, Dict, List, Tuple

import requests

from lib_prompt_workshop.tags import (
    EXT_TAG,
    USER_AGENT,
    _BOORU_SOURCES,
    _CATEGORY_LABEL_TO_KEY,
    _DANBOORU_RATING_MAP,
    _DANBOORU_RATING_TAG,
    _format_categorised,
    _normalize_count_op_args,
    _normalize_tag,
    _parse_blacklist_tags,
    _parse_search_tags,
)

class _GrabCancelled(BaseException):
    """Raised by :func:`_http_get` once the grab task was cancelled. Not an
    ``Exception``: the grabbers' ``except Exception`` handlers let it through."""


# The grab task running on this thread (see PromptWorkshopPage._start_grab)
_grab_thread = threading.local()


def _http_get(*args, **kwargs):
    """``requests.get`` for the grabbers: stops before each request once the
    user cancelled the grab (hunt mode makes many)."""
    task = getattr(_grab_thread, "task", None)
    if task is not None and task.cancelled:
        raise _GrabCancelled()
    return requests.get(*args, **kwargs)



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


def _finish_grab_post(
    rating_text: str, meta_tags: List[str], general_tags: List[str],
    character_tags: List[str], series_tags: List[str], artist_tags: List[str],
    blacklist_tags: set, blacklist_categories: List[str],
    info_line: str, post_url: str, *,
    counts: dict[str, int] | None = None, count_op: str = "≥",
    count_threshold_low: int = 0, count_threshold_high: int = 0,
    count_target_categories: list[str] | None = None,
):
    count_filter_args = (
        {"counts": counts, "op": count_op, "low": count_threshold_low, "high": count_threshold_high, "targets": count_target_categories or []}
        if counts is not None else None
    )
    formatted = _format_categorised(
        rating_text, meta_tags, general_tags, character_tags, series_tags, artist_tags,
        blacklist_tags, blacklist_categories, count_filter_args,
    )
    return (*formatted, info_line, post_url)



def _parse_danbooru_family_post(source: str,
                                post: dict,
                                blacklist_tags: set,
                                blacklist_categories: List[str],
                                count_filter_enabled: bool = False,
                                count_op: str = "≥",
                                count_threshold_low: int = 0,
                                count_threshold_high: int = 0,
                                count_target_categories: List[str] = None):
    """
    Convert a Danbooru-family (Danbooru, Aibooru) post JSON into the
    (consolidated, q, s, c, ser, a, g, info_line, post_url) tuple. Shared
    between random-grab and grab-by-id so they produce identical output.

    `source` is a key into _BOORU_SOURCES; used for the post URL and the
    /tags.json lookup base.

    If `count_filter_enabled`, also drops any tag whose post_count fails
    the comparator. Looks counts up via a single batch /tags.json call to
    the appropriate API base. The filter can be limited to specific
    `count_target_categories` (internal keys like 'artist'); empty list
    means apply to all.
    """
    cfg = _BOORU_SOURCES[source]
    api_base = cfg["api_base"]

    general_tags   = [_normalize_tag(t) for t in post.get("tag_string_general",   "").split() if t]
    character_tags = [_normalize_tag(t) for t in post.get("tag_string_character", "").split() if t]
    series_tags    = [_normalize_tag(t) for t in post.get("tag_string_copyright", "").split() if t]
    artist_tags    = [_normalize_tag(t) for t in post.get("tag_string_artist",    "").split() if t]
    meta_tags      = [_normalize_tag(t) for t in post.get("tag_string_meta",      "").split() if t]

    rating = post.get("rating", "")
    rating_text = _DANBOORU_RATING_MAP.get(rating, "")

    post_id  = post.get("id", "?")
    post_url = cfg["post_url"](post_id)
    image_url = (post.get("file_url") or post.get("large_file_url")
                 or post.get("preview_file_url") or "")
    info_line = f"{source} post #{post_id} → {post_url}"
    if image_url:
        info_line += f"\nImage: {image_url}"

    counts = None
    if count_filter_enabled:
        # Look up counts for every booru tag this post has, in one batch.
        wire_tags = []
        for field in ("tag_string_general", "tag_string_character",
                      "tag_string_copyright", "tag_string_artist",
                      "tag_string_meta"):
            wire_tags.extend(t for t in post.get(field, "").split() if t)
        counts = _danbooru_lookup_tag_counts(wire_tags, api_base)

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


def _resolve_blacklists(blacklist_tag_str: str,
                        blacklist_cat_labels: List[str]
                        ) -> Tuple[set, List[str]]:
    """Translate the UI blacklist inputs into the internal forms used by
    the bucket logic. Shared by all grabbers."""
    blacklist_tags = _parse_blacklist_tags(blacklist_tag_str)
    blacklist_cats = [_CATEGORY_LABEL_TO_KEY[lbl]
                      for lbl in (blacklist_cat_labels or [])
                      if lbl in _CATEGORY_LABEL_TO_KEY]
    return blacklist_tags, blacklist_cats


def _resolve_count_targets(target_labels: List[str]) -> List[str]:
    """Translate UI target-category labels into internal bucket keys."""
    return [_CATEGORY_LABEL_TO_KEY[lbl]
            for lbl in (target_labels or [])
            if lbl in _CATEGORY_LABEL_TO_KEY]


def grab_danbooru_family(source: str,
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
    Fetch one random post from a Danbooru-family source (Danbooru, Aibooru)
    optionally filtered by `search_tag`, apply blacklists, return the 9-tuple.

    If `hunt_mode` is on, instead of a plain random post, first search the
    booru's /tags.json for tags in the target categories whose post_count
    matches the comparator -- then pick one and search posts containing it.
    This guarantees the returned post will actually exercise the count
    filter on the target category (vs. rolling the dice on a random post
    which usually won't have any matching artist/character tag).
    """
    cfg = _BOORU_SOURCES[source]
    api_base = cfg["api_base"]
    anon_limit = cfg.get("anon_tag_limit")

    rating_tag = _DANBOORU_RATING_TAG.get(rating_choice, "")
    search_tags = _parse_search_tags(search_tag)
    count_targets = _resolve_count_targets(count_target_labels or [])

    # ---- Hunt-mode dispatch ------------------------------------------------
    if hunt_mode:
        if err := _hunt_validation_error(count_filter_enabled, count_targets):
            return err
        return _hunt_danbooru_family(
            source, rating_tag, search_tags,
            blacklist_tag_str, blacklist_cat_labels,
            count_op, count_threshold_low, count_threshold_high,
            count_target_labels,
        )

    # ---- Plain random grab -------------------------------------------------
    # Honour the anonymous tag-count cap (Danbooru/Aibooru: 2 tags total).
    if anon_limit is not None:
        tag_count = len(search_tags) + (1 if rating_tag else 0)
        if tag_count > anon_limit:
            msg = (f"[{source}'s anonymous search is limited to {anon_limit} "
                   f"tags total, but you have {len(search_tags)} search tag(s) "
                   f"+ {1 if rating_tag else 0} rating tag = {tag_count}. "
                   f"Try fewer search tags or set rating filter to "
                   f"'All ratings'.]")
            return _grab_error(msg)

    url = f"{api_base.rstrip('/')}/posts/random.json"
    params = {}
    query_tags = list(search_tags)
    if rating_tag:
        query_tags.append(rating_tag)
    if query_tags:
        params["tags"] = " ".join(query_tags)

    try:
        r = _http_get(url, params=params,
                      headers={"User-Agent": USER_AGENT}, timeout=20)
        r.raise_for_status()
        post = r.json()
    except Exception as e:
        msg = f"[error fetching from {source}: {e}]"
        print(f"{EXT_TAG} {msg}")
        return _grab_error(msg)

    # Empty dict or no id field = no matching posts.
    if not post or not post.get("id"):
        msg = (f"[no {source} posts matched that search — try different tags "
               "or a less restrictive rating filter]")
        return _grab_error(msg)

    blacklist_tags, blacklist_cats = _resolve_blacklists(
        blacklist_tag_str, blacklist_cat_labels)

    return _parse_danbooru_family_post(
        source, post, blacklist_tags, blacklist_cats,
        count_filter_enabled, count_op,
        count_threshold_low, count_threshold_high,
        count_targets,
    )


def grab_danbooru_family_by_id(source: str,
                               post_id: str,
                               blacklist_tag_str: str,
                               blacklist_cat_labels: List[str],
                               count_filter_enabled: bool = False,
                               count_op: str = "≥",
                               count_threshold_low: int = 0,
                               count_threshold_high: int = 0,
                               count_target_labels: List[str] = None):
    """Fetch a specific Danbooru-family post by ID. No rating filter, no
    search (you've already chosen the post). Hunt mode doesn't apply here."""
    pid = (post_id or "").strip()
    if not pid.isdigit():
        return _grab_error(f"[invalid {source} post ID: {post_id!r}]")

    cfg = _BOORU_SOURCES[source]
    url = f"{cfg['api_base'].rstrip('/')}/posts/{pid}.json"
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

    blacklist_tags, blacklist_cats = _resolve_blacklists(
        blacklist_tag_str, blacklist_cat_labels)
    count_targets = _resolve_count_targets(count_target_labels or [])
    return _parse_danbooru_family_post(
        source, post, blacklist_tags, blacklist_cats,
        count_filter_enabled, count_op,
        count_threshold_low, count_threshold_high,
        count_targets,
    )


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
                r = _http_get(tag_url, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
                r.raise_for_status()
                data = r.json()
            except Exception as e:
                print(f"{EXT_TAG} hunt: {source} tag query failed: {e}")
                continue
            if isinstance(data, list):
                candidates.extend(name for t in data if (name := t.get("name", "")))
    return candidates


def _hunt_danbooru_family(source: str,
                          rating_tag: str,
                          search_tags: List[str],
                          blacklist_tag_str: str,
                          blacklist_cat_labels: List[str],
                          count_op: str,
                          count_threshold_low: int,
                          count_threshold_high: int,
                          count_target_labels: List[str]):
    """
    Hunt mode for Danbooru-family sources: query /tags.json for target-category
    tags whose post_count satisfies the comparator, pick one randomly, and
    search /posts/random.json for posts containing it.
    """
    import random as _random

    cfg = _BOORU_SOURCES[source]
    api_base = cfg["api_base"]
    anon_limit = cfg.get("anon_tag_limit")
    count_targets = _resolve_count_targets(count_target_labels)

    lo, hi = _normalize_count_op_args(count_op, count_threshold_low, count_threshold_high)
    count_queries = _count_filter_to_danbooru_query(count_op, lo, hi)
    if not count_queries:
        return _grab_error(f"[invalid comparator for hunt: {count_op!r}]")

    blacklist_tags, blacklist_cats = _resolve_blacklists(blacklist_tag_str, blacklist_cat_labels)
    effective_targets = [c for c in count_targets if c not in blacklist_cats]
    candidate_tag_names = [
        name for name in _collect_danbooru_hunt_candidates(source, api_base, effective_targets, count_queries)
        if _normalize_tag(name) not in blacklist_tags
    ]
    if not candidate_tag_names:
        return _grab_error(
            f"[hunt: no {source} tags in {count_target_labels} "
            f"satisfy {count_op} {lo}{'..' + str(hi) if count_op in ('between', 'not between') else ''} — "
            "try a wider range or different category]"
        )

    _random.shuffle(candidate_tag_names)
    url = f"{api_base.rstrip('/')}/posts/random.json"
    for candidate in candidate_tag_names[:8]:
        query_tags = list(search_tags) + [candidate]
        if rating_tag:
            query_tags.append(rating_tag)
        if anon_limit is not None and len(query_tags) > anon_limit:
            if rating_tag and len(query_tags) - 1 <= anon_limit:
                query_tags = list(search_tags) + [candidate]
            else:
                return _grab_error(
                    f"[hunt: too many tags for {source}'s anonymous "
                    f"limit of {anon_limit}. Hunt needs one tag slot "
                    "for the candidate; reduce search tags.]"
                )
        try:
            r = _http_get(url, params={"tags": " ".join(query_tags)}, headers={"User-Agent": USER_AGENT}, timeout=20)
            r.raise_for_status()
            post = r.json()
        except Exception as e:
            print(f"{EXT_TAG} hunt: {source} post fetch failed for {candidate}: {e}")
            continue
        if not post or not post.get("id"):
            continue

        result = _parse_danbooru_family_post(
            source, post, blacklist_tags, blacklist_cats,
            count_filter_enabled=True,
            count_op=count_op,
            count_threshold_low=count_threshold_low,
            count_threshold_high=count_threshold_high,
            count_target_categories=count_targets,
        )
        return _tag_hunt_hit(result, candidate)

    return _grab_error(
        f"[hunt: found {len(candidate_tag_names)} matching tag(s) on "
        f"{source} but none had a post matching the other filters. "
        "Try widening rating filter or removing search tag(s).]"
    )



def _danbooru_lookup_tag_counts(tag_names: List[str],
                                api_base: str = "https://danbooru.donmai.us"
                                ) -> Dict[str, int]:
    """
    Batch-lookup post_count for each tag via the booru's /tags.json endpoint.
    Returns {tag_name: count}. Tags not returned by the API (deprecated,
    aliased, or otherwise missing) are simply absent -- callers should treat
    a missing key as count=0.

    `api_base` lets this work for both Danbooru and its forks (Aibooru,
    etc) without duplicating the lookup logic.

    Danbooru-family /tags.json supports search[name_comma]=a,b,c for batch
    lookup and is available anonymously, so no credentials are needed.
    """
    out: Dict[str, int] = {}
    if not tag_names:
        return out

    url = f"{api_base.rstrip('/')}/tags.json"

    # Danbooru caps /tags.json results at 1000 per page (limit param), which
    # is plenty for one post's tag list. Chunk anyway to keep URLs reasonable.
    chunk_size = 100
    for i in range(0, len(tag_names), chunk_size):
        chunk = tag_names[i:i + chunk_size]
        params = {
            "search[name_comma]": ",".join(chunk),
            "limit": str(len(chunk)),
        }
        try:
            r = _http_get(url, params=params,
                          headers={"User-Agent": USER_AGENT}, timeout=20)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"{EXT_TAG} {api_base} tag-count lookup failed: {e}")
            continue

        if not isinstance(data, list):
            continue
        for t in data:
            name = t.get("name", "")
            if not name:
                continue
            try:
                count = int(t.get("post_count", 0))
            except (TypeError, ValueError):
                count = 0
            out[name] = count
    return out

