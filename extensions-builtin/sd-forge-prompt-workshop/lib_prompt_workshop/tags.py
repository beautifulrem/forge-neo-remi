"""Tag normalization, blacklist filtering, and Anima prompt assembly."""

import re
from typing import Dict, List, Tuple

EXT_TAG = "[prompt-workshop]"
USER_AGENT = "sd-forge-prompt-workshop/1.0 (https://github.com/)"

# ----------------------------------------------------------------------------
# Tag normalisation
# ----------------------------------------------------------------------------

# Score tags are the one documented exception to "underscores -> spaces":
# the Anima model card explicitly says "Score tags are the only tags that use
# underscores." So score_1 .. score_9 must keep their underscore.
_SCORE_TAG_RE = re.compile(r"^score_\d+$", re.IGNORECASE)

# Subject-count tags that belong in the second tag-order section. This is the
# common booru vocabulary; the regex catches numeric forms (1girl, 2boys, ...)
# as well as the textual variants. "solo" and "no humans" are borderline but
# they're conventionally grouped with the character-count tags in prompts.
_SUBJECT_TAG_RE = re.compile(
    r"^("
    r"\d+(?:girl|boy|other)s?"
    r"|multiple (?:girls|boys|others)"
    r"|no humans"
    r"|solo"
    r"|solo focus"
    r")$"
)


# Maps the UI checkbox labels for "block these categories from grabs" onto
# the internal bucket keys used inside the grab functions. Single source of
# truth for both the UI and the filter logic so they can't drift.
_CATEGORY_LABEL_TO_KEY = {
    "Quality/Meta/Safety": "quality",
    "Subject":             "subject",
    "Character":           "character",
    "Series":              "series",
    "Artist":              "artist",
    "General":             "general",
}
_CATEGORY_LABELS = list(_CATEGORY_LABEL_TO_KEY.keys())

# Comparators for the "post-count filter" on the random grabber. The user
# picks one of these and a low/high threshold; tags whose booru post_count
# fails the comparison are dropped before being assembled into the prompt.
#
# Each op is (low, high) -> bool. The single-bound ops (≥, ≤, =) ignore
# `high`; the range ops use both. Keeping a uniform 2-arg signature means
# every call site can pass `(low, high)` without branching.
#
# "not between" is the form the user typically wants for omission: e.g.
# "omit tags with count strictly between 50 and 100" -> not between 50 100,
# which keeps everything <=50 or >=100.
_COUNT_OP_CHOICES = ["≥", "≤", "=", "between", "not between"]
_COUNT_OPS = {
    "≥":           lambda c, lo, hi: c >= lo,
    "≤":           lambda c, lo, hi: c <= lo,
    "=":           lambda c, lo, hi: c == lo,
    "between":     lambda c, lo, hi: lo <= c <= hi,
    "not between": lambda c, lo, hi: not (lo <= c <= hi),
}


def _normalize_count_op_args(op_symbol: str,
                             threshold_low: int,
                             threshold_high: int) -> Tuple[int, int]:
    """
    Sort the two thresholds for range ops so the user can type them in either
    order and still get the expected result. No-op for single-bound ops.
    """
    if op_symbol in ("between", "not between"):
        lo, hi = sorted((int(threshold_low or 0), int(threshold_high or 0)))
        return lo, hi
    return int(threshold_low or 0), int(threshold_high or 0)


def _filter_tags_in_buckets(buckets: Dict[str, List[str]],
                            counts: Dict[str, int],
                            op_symbol: str,
                            threshold_low: int,
                            threshold_high: int,
                            target_categories: List[str]) -> Dict[str, List[str]]:
    """
    Apply the post-count filter to a category-keyed bucket dict.

    `target_categories` is a list of internal bucket keys ('artist',
    'general', ...). When non-empty, the filter applies ONLY to those
    buckets; everything else passes through untouched. When empty, the
    filter applies to ALL buckets (legacy behaviour, matches the previous
    single-list signature).

    `counts` is keyed by booru-wire-format tag name (the raw form, with
    underscores) since that's how the booru APIs return tag info. Tags that
    weren't returned by the lookup are treated as count=0 -- this handles
    deprecated/aliased tags gracefully and is the conservative choice (e.g.
    a >=50 filter drops unknown tags, which is what the user wants).

    The Anima-format strings have spaces and backslash-escaped parens; we
    strip the escapes and convert spaces back to underscores for the lookup.
    score_N tags keep their underscore in both forms.
    """
    op = _COUNT_OPS.get(op_symbol)
    if op is None:
        return buckets

    lo, hi = _normalize_count_op_args(op_symbol, threshold_low, threshold_high)
    targets = set(target_categories) if target_categories else None

    def keep(tag: str) -> bool:
        # Convert Anima-form 'mutsuki \(blue archive\)' back to wire-form
        # 'mutsuki_(blue_archive)' for the count dict. Strip paren-escape
        # backslashes first, then swap spaces for underscores. Score tags
        # already have underscores so this is a no-op for them.
        wire = tag.replace("\\(", "(").replace("\\)", ")").replace(" ", "_")
        count = counts.get(wire, 0)
        return op(count, lo, hi)

    out: Dict[str, List[str]] = {}
    for key, tags in buckets.items():
        if targets is None or key in targets:
            out[key] = [t for t in tags if keep(t)]
        else:
            out[key] = list(tags)
    return out


# ----------------------------------------------------------------------------
# Booru source registry
# ----------------------------------------------------------------------------
#
# Each source belongs to one of two families:
#
#   danbooru: Danbooru-style JSON API. Posts have separate tag_string_*
#             fields per category, /posts/random.json gives a random post,
#             /tags.json supports rich search filters. Anonymous use is
#             capped at a small number of tags per query (Danbooru: 2;
#             Aibooru: same, since it's a Danbooru fork).
#
#   gelbooru: Gelbooru-style JSON API. Posts have a single flat space-
#             separated `tags` field, so categorising requires a separate
#             s=tag lookup. Random posts are obtained via a two-step
#             count-then-pid dance. Most newer Gelbooru-family sites now
#             require api_key + user_id (Gelbooru since 2022, Rule34 since
#             August 2025).
#
# Adding another booru in the future is mostly a matter of dropping an entry
# in here -- the grab functions take a source name and look everything up.
_DANBOORU_RATING_MAP = {"g": "safe", "s": "sensitive", "q": "nsfw", "e": "explicit"}
_GELBOORU_RATING_MAP = {"general": "safe", "safe": "safe", "sensitive": "sensitive", "questionable": "nsfw", "explicit": "explicit"}
_RULE34_RATING_MAP = {"s": "safe", "q": "nsfw", "e": "explicit", "safe": "safe", "general": "safe", "questionable": "nsfw", "explicit": "explicit"}

_RATING_CHOICES = ["All ratings", "Safe / General", "Sensitive", "Questionable", "Explicit"]
_DANBOORU_RATING_TAG = dict(zip(_RATING_CHOICES, ("", "rating:g", "rating:s", "rating:q", "rating:e")))
_GELBOORU_RATING_TAG = dict(zip(_RATING_CHOICES, ("", "rating:general", "rating:sensitive", "rating:questionable", "rating:explicit")))
_RULE34_RATING_TAG = dict(zip(_RATING_CHOICES, ("", "rating:safe", "rating:questionable", "rating:questionable", "rating:explicit")))

_BOORU_SOURCES = {
    "Danbooru": {
        "family": "danbooru",
        "api_base": "https://danbooru.donmai.us",
        "post_url": lambda pid: f"https://danbooru.donmai.us/posts/{pid}",
        "image_hosts": ("donmai.us",),
        "creds_key": None,
        "anon_tag_limit": 2,
        "rating_map": _DANBOORU_RATING_MAP,
        "rating_tag": _DANBOORU_RATING_TAG,
    },
    "Aibooru": {
        "family": "danbooru",
        "api_base": "https://aibooru.online",
        "post_url": lambda pid: f"https://aibooru.online/posts/{pid}",
        "image_hosts": ("aibooru.online", "aibooru.download"),
        "creds_key": None,
        "anon_tag_limit": 2,
        "rating_map": _DANBOORU_RATING_MAP,
        "rating_tag": _DANBOORU_RATING_TAG,
    },
    "Gelbooru": {
        "family": "gelbooru",
        "api_base": "https://gelbooru.com/index.php",
        "post_url": lambda pid: f"https://gelbooru.com/index.php?page=post&s=view&id={pid}",
        "image_hosts": ("gelbooru.com",),
        "creds_key": "gelbooru",
        "creds_url": "https://gelbooru.com/index.php?page=account&s=options",
        "anon_tag_limit": None,
        "inline_tag_info": False,
        "max_offset": 1000,
        "rating_map": _GELBOORU_RATING_MAP,
        "rating_tag": _GELBOORU_RATING_TAG,
    },
    "Rule34": {
        "family": "gelbooru",
        "api_base": "https://api.rule34.xxx/index.php",
        "post_url": lambda pid: f"https://rule34.xxx/index.php?page=post&s=view&id={pid}",
        "image_hosts": ("rule34.xxx",),
        "creds_key": "rule34",
        "creds_url": "https://rule34.xxx/index.php?page=account&s=options",
        "anon_tag_limit": None,
        "inline_tag_info": True,
        "max_offset": 20000,
        "rating_map": _RULE34_RATING_MAP,
        "rating_tag": _RULE34_RATING_TAG,
    },
}
_SOURCE_CHOICES = list(_BOORU_SOURCES.keys())

# Rule34's HTML post page wraps each tag in a <li class="tag-type-X"> where
# X is the category. These map directly onto our internal category keys
# (with a fallback to 'general' for anything unrecognised). Used by the
# HTML-scraping path that recovers tag categories on Rule34, which lacks a
# working batch tag-info JSON endpoint.
_RULE34_HTML_TAG_TYPE = {
    "artist":    "artist",
    "character": "character",
    "copyright": "copyright",   # rule34 names this 'copyright', maps to series
    "metadata":  "metadata",
    "general":   "general",
}

# Pattern: matches `tag-type-{category}` followed (possibly across attribute
# boundaries) by a `tags={name}` URL parameter. DOTALL because the link
# attributes can straddle the class attribute on multi-line markup. Same
# strategy gallery-dl uses for the same problem on the same site.
_RULE34_TAG_TYPE_RE = re.compile(
    r'tag-type-([a-zA-Z]+)[^>]*>.*?[?;&]tags=([^"\'&;<>]+)',
    re.DOTALL,
)

# Gelbooru tag category codes from the s=tag API: 0=general, 1=artist,
# 3=copyright(series), 4=character, 5=meta. (2 is unused/deprecated.)
_GELBOORU_TAG_TYPE = {
    0: "general",
    1: "artist",
    3: "copyright",
    4: "character",
    5: "metadata",
}


def _normalize_tag(tag: str) -> str:
    """Lowercase, strip, replace underscores with spaces. score_N stays as-is.

    Also escapes literal parentheses with backslashes so they aren't parsed
    as prompt-weighting syntax by Forge / A1111. Booru disambiguators like
    'mutsuki (blue archive)' or 'asura (asurauser)' become
    'mutsuki \\(blue archive\\)' / 'asura \\(asurauser\\)' -- otherwise the
    prompt parser reads the parens as a weight group and silently boosts
    that section, which is never what you want for a name.

    Already-escaped parens (preceded by a backslash) are left alone, so this
    is idempotent if called on a tag that's already been through it.
    """
    tag = tag.strip()
    if not tag:
        return ""
    if _SCORE_TAG_RE.match(tag):
        return tag.lower()
    out = tag.lower().replace("_", " ")
    # Escape any ( or ) that isn't already escaped. Negative-lookbehind keeps
    # this idempotent and safe when the user pastes pre-escaped input.
    out = re.sub(r"(?<!\\)([()])", r"\\\1", out)
    return out


def _split_csv(s: str) -> List[str]:
    return [p.strip() for p in (s or "").split(",") if p.strip()]


def _clean_comma_list(s: str) -> str:
    """Parse a user-typed comma list, normalise each tag, rejoin with ', '."""
    return ", ".join(t for p in _split_csv(s) if (t := _normalize_tag(p)))


def _format_artists(artist_str: str) -> str:
    """Prefix each comma-separated artist tag with a single ``@`` for Anima."""
    return ", ".join("@" + t.lstrip("@").strip() for p in _split_csv(artist_str) if (t := _normalize_tag(p)))


def _split_subject_from_general(general_tags: List[str]) -> Tuple[List[str], List[str]]:
    """Pull subject-count tags (1girl, solo, ...) out of the general bucket."""
    subject, remaining = [], []
    for t in general_tags:
        (subject if _SUBJECT_TAG_RE.match(t) else remaining).append(t)
    return subject, remaining


def _booru_format_tag(tag: str) -> str:
    """Convert an Anima tag to booru wire format (lowercase underscores, no leading ``@``)."""
    return tag.strip().lower().lstrip("@").replace(" ", "_")


def _parse_search_tags(s: str) -> List[str]:
    """Split comma-separated search tags into booru-wire-format tags."""
    return [_booru_format_tag(p) for p in _split_csv(s)]


def _parse_blacklist_tags(s: str) -> set:
    """Parse comma-separated blacklist entries into normalised Anima-format tags."""
    return {_normalize_tag(p) for p in _split_csv(s)}


def _dedupe_preserving_order(tags_str: str) -> str:
    """Keep the first occurrence of each comma-separated tag (case-insensitive)."""
    seen: set[str] = set()
    out: List[str] = []
    for t in _split_csv(tags_str):
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return ", ".join(out)


def _apply_blacklists(
    buckets: Dict[str, List[str]],
    blacklist_tags: set,
    blacklist_categories: List[str],
) -> Dict[str, List[str]]:
    """Drop blacklisted tags and empty blacklisted category buckets."""
    blocked = set(blacklist_categories)
    return {key: [] if key in blocked else [t for t in tags if t not in blacklist_tags] for key, tags in buckets.items()}


def build_prompt(quality, subject, character, series, artist, general,
                 composition="", pose="", clothing="", setting="",
                 lighting="", features="", style="", content=""):
    """Consolidate every category box into a single Anima-formatted prompt."""
    ordered = (
        _clean_comma_list(quality), _clean_comma_list(subject), _clean_comma_list(character),
        _clean_comma_list(series), _format_artists(artist),
        *(_clean_comma_list(v) for v in (general, composition, pose, clothing, setting, lighting, features, style, content)),
    )
    return _dedupe_preserving_order(", ".join(s for s in ordered if s))


# ----------------------------------------------------------------------------
# Danbooru random fetch
# ----------------------------------------------------------------------------

def _format_categorised(
    rating_text: str,
    meta_tags: List[str],
    general_tags: List[str],
    character_tags: List[str],
    series_tags: List[str],
    artist_tags: List[str],
    blacklist_tags: set,
    blacklist_categories: List[str],
    count_filter_args: Dict = None,
) -> Tuple[str, str, str, str, str, str, str]:
    """
    Given pre-categorised tag lists (already normalised), optionally apply
    the post-count filter, then the blacklists, then produce the seven
    return strings used by both grabbers: consolidated + six fields.

    The Quality bucket combines the rating tag + meta tags (highres,
    absurdres, ...), since Anima's tag order treats them as one section.

    `count_filter_args`, when not None, is a dict containing:
        counts:   Dict[str, int]   (wire-format tag name -> post_count)
        op:       str              (comparator symbol from _COUNT_OPS)
        low:      int              (low/single threshold)
        high:     int              (high threshold, only used for ranges)
        targets:  List[str]        (internal bucket keys, e.g. ['artist'];
                                    empty = apply to all)

    Rating text is exempt from the count filter (it isn't a real booru tag
    so its count would be 0 and the user would lose it spuriously). It IS
    affected by category blacklists -- blacklisting 'Quality/Meta/Safety'
    wipes both the rating string and the meta tags.
    """
    # Split the subject-count tags out of general before applying anything.
    subject_tags, remaining_general = _split_subject_from_general(general_tags)

    # Build the bucket dict for filter+blacklist. Rating text is held aside
    # so the count filter doesn't see it (otherwise a "Quality" target with
    # >=50 would drop the rating string for free, which is never wanted).
    buckets: Dict[str, List[str]] = {
        "quality":   list(meta_tags),
        "subject":   subject_tags,
        "character": character_tags,
        "series":    series_tags,
        "artist":    artist_tags,
        "general":   remaining_general,
    }

    # Apply per-category count filter (if enabled). When the targets list is
    # empty the filter is applied to every bucket, matching legacy behaviour.
    if count_filter_args:
        buckets = _filter_tags_in_buckets(
            buckets,
            count_filter_args.get("counts", {}),
            count_filter_args.get("op", ""),
            count_filter_args.get("low", 0),
            count_filter_args.get("high", 0),
            count_filter_args.get("targets", []),
        )

    # Now prepend rating text to the quality bucket. After filter, before
    # blacklist -- a Quality category blacklist will still wipe it.
    if rating_text:
        buckets["quality"] = [rating_text] + buckets["quality"]

    buckets = _apply_blacklists(buckets, blacklist_tags, blacklist_categories)

    # A tag is one prompt item: Rule34 has tags that end in a comma
    # ("cute_face,", "human,"), which would print as ",," and repeat a tag
    # already there ("pillows" and "pillows,"). Trim the commas and keep
    # each tag once, in its first bucket.
    seen: set = set()
    for key in ("quality", "subject", "character", "series", "artist", "general"):
        kept = []
        for tag in buckets[key]:
            tag = tag.strip(" ,")
            if tag and tag not in seen:
                seen.add(tag)
                kept.append(tag)
        buckets[key] = kept

    buckets["artist"] = ["@" + t.lstrip("@") for t in buckets["artist"]]
    parts = tuple(", ".join(buckets[k]) for k in ("quality", "subject", "character", "series", "artist", "general"))
    return (", ".join(s for s in parts if s), *parts)

