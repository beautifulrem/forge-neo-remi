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
_BOORU_SOURCES = {
    "Danbooru": {
        "family":    "danbooru",
        "api_base":  "https://danbooru.donmai.us",
        "post_url":  lambda pid: f"https://danbooru.donmai.us/posts/{pid}",
        "image_hosts": ("donmai.us",),  # cdn.donmai.us
        "creds_key": None,            # no credentials needed
        "anon_tag_limit": 2,          # 2 tags including rating filter
    },
    "Aibooru": {
        "family":    "danbooru",
        "api_base":  "https://aibooru.online",
        "post_url":  lambda pid: f"https://aibooru.online/posts/{pid}",
        "image_hosts": ("aibooru.online", "aibooru.download"),  # cdn.aibooru.download
        "creds_key": None,
        "anon_tag_limit": 2,          # Aibooru is a Danbooru fork
    },
    "Gelbooru": {
        "family":    "gelbooru",
        "api_base":  "https://gelbooru.com/index.php",
        "post_url":  lambda pid: f"https://gelbooru.com/index.php?page=post&s=view&id={pid}",
        "image_hosts": ("gelbooru.com",),  # img*.gelbooru.com
        "creds_key": "gelbooru",
        "anon_tag_limit": None,       # no documented limit when authed
        "inline_tag_info": False,     # ignores fields=tag_info; s=tag lookup works
        # deepest offset (pid * limit) the API serves; past it the body is
        # "Too deep! Pull it back some." (1000 since 2026, measured)
        "max_offset": 1000,
    },
    "Rule34": {
        # API host (api.rule34.xxx) differs from the display host (rule34.xxx).
        # API requires api_key + user_id since Aug 2025.
        "family":    "gelbooru",
        "api_base":  "https://api.rule34.xxx/index.php",
        "post_url":  lambda pid: f"https://rule34.xxx/index.php?page=post&s=view&id={pid}",
        "image_hosts": ("rule34.xxx",),  # api-cdn.rule34.xxx, wimg.rule34.xxx
        "creds_key": "rule34",
        "anon_tag_limit": None,
        # Posts carry each tag's type and site-wide count when asked with
        # fields=tag_info -- Rule34's s=tag lookup ignores `names`.
        "inline_tag_info": True,
        "max_offset": 20000,
    },
}
_SOURCE_CHOICES = list(_BOORU_SOURCES.keys())


# Danbooru rating field: g = general/safe, s = sensitive, q = questionable, e = explicit
# (modern Danbooru; "s" used to mean "safe" but was repurposed).
_DANBOORU_RATING_MAP = {
    "g": "safe",
    "s": "sensitive",
    "q": "nsfw",
    "e": "explicit",
}

# Gelbooru ratings have both legacy and modern strings flying around.
_GELBOORU_RATING_MAP = {
    "general": "safe",
    "safe": "safe",
    "sensitive": "sensitive",
    "questionable": "nsfw",
    "explicit": "explicit",
}

# Maps the user-facing rating filter dropdown to the actual tag query each
# booru wants. None / "All" means no filter. Both sites have the same 4
# ratings (just different naming conventions), so there are no gaps.
_RATING_CHOICES = ["All ratings", "Safe / General", "Sensitive",
                   "Questionable", "Explicit"]
_DANBOORU_RATING_TAG = {
    "All ratings":     "",
    "Safe / General":  "rating:g",
    "Sensitive":       "rating:s",
    "Questionable":    "rating:q",
    "Explicit":        "rating:e",
}
_GELBOORU_RATING_TAG = {
    "All ratings":     "",
    "Safe / General":  "rating:general",
    "Sensitive":       "rating:sensitive",
    "Questionable":    "rating:questionable",
    "Explicit":        "rating:explicit",
}
# Rule34 uses the older 3-rating system; "Sensitive" and "General" both map
# to the closest Rule34 equivalent. Rule34 is mostly NSFW so the safe/sensitive
# buckets are rarely populated regardless.
_RULE34_RATING_TAG = {
    "All ratings":     "",
    "Safe / General":  "rating:safe",
    "Sensitive":       "rating:questionable",
    "Questionable":    "rating:questionable",
    "Explicit":        "rating:explicit",
}
_RULE34_RATING_MAP = {
    "s":             "safe",       # the XML API's one-letter ratings
    "q":             "nsfw",
    "e":             "explicit",
    "safe":          "safe",
    "general":       "safe",
    "questionable":  "nsfw",
    "explicit":      "explicit",
}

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


def _clean_comma_list(s: str) -> str:
    """Parse a user-typed comma list, normalise each tag, rejoin with ', '."""
    if not s:
        return ""
    tags = [_normalize_tag(t) for t in s.split(",")]
    return ", ".join(t for t in tags if t)


def _format_artists(artist_str: str) -> str:
    """
    Anima requires artist tags to be prefixed with '@'. Ensure each comma-
    separated artist has exactly one '@' prefix, even if the user typed it
    without one (or typed two by accident).
    """
    if not artist_str.strip():
        return ""
    out = []
    for raw in artist_str.split(","):
        t = _normalize_tag(raw)
        if not t:
            continue
        t = "@" + t.lstrip("@").strip()
        out.append(t)
    return ", ".join(out)


def _split_subject_from_general(general_tags: List[str]) -> Tuple[List[str], List[str]]:
    """Pull subject-count tags (1girl, solo, ...) out of the general bucket."""
    subject, remaining = [], []
    for t in general_tags:
        (subject if _SUBJECT_TAG_RE.match(t) else remaining).append(t)
    return subject, remaining


def _booru_format_tag(tag: str) -> str:
    """
    Convert a tag from Anima format (spaces, lowercase) to the booru wire
    format (underscores, lowercase). Used when sending search tags into the
    API. score_N stays score_N (no spaces to convert anyway). A leading '@'
    is stripped since boorus don't use it.
    """
    t = tag.strip().lower().lstrip("@")
    return t.replace(" ", "_")


def _parse_search_tags(s: str) -> List[str]:
    """
    Split the user's search-tag input into a list of booru-wire-format tags.
    Always splits on commas (never whitespace), so multi-word tags like
    'long hair' stay as a single tag. Empty input -> empty list.
    """
    if not s or not s.strip():
        return []
    return [_booru_format_tag(p) for p in s.split(",") if p.strip()]


def _parse_blacklist_tags(s: str) -> set:
    """
    Parse the blacklist textbox into a set of normalised (Anima-format)
    tags. Always splits on commas so multi-word tags like 'long hair' or
    'looking at viewer' stay intact. Matching against grabbed tags is done
    after normalisation, so blacklisting 'long hair' catches both
    'long_hair' (booru-form) and 'long hair' (Anima-form).
    """
    if not s or not s.strip():
        return set()
    return {_normalize_tag(p) for p in s.split(",") if p.strip()}


def _dedupe_preserving_order(tags_str: str) -> str:
    """
    Given a 'tag1, tag2, tag2, tag3' string, keep only the first occurrence
    of each tag (case-insensitive). Used by build_prompt so duplicates across
    category boxes silently collapse — Anima uses tag dropout so duplicates
    don't strengthen anything, they just waste tokens.
    """
    seen = set()
    out: List[str] = []
    for raw in tags_str.split(","):
        t = raw.strip()
        if not t:
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return ", ".join(out)


def _apply_blacklists(
    buckets: Dict[str, List[str]],
    blacklist_tags: set,
    blacklist_categories: List[str],
) -> Dict[str, List[str]]:
    """
    Apply both tag-level and category-level blacklists to a dict of category
    buckets (already normalised). Returns a new dict with the same keys.

    - Tag-level: drops any tag in any bucket whose normalised form is in the
      `blacklist_tags` set.
    - Category-level: empties any bucket whose internal key is in
      `blacklist_categories` (list of values like 'quality', 'artist', etc).
    """
    blocked_keys = set(blacklist_categories)
    out: Dict[str, List[str]] = {}
    for key, tags in buckets.items():
        if key in blocked_keys:
            out[key] = []
            continue
        out[key] = [t for t in tags if t not in blacklist_tags]
    return out


# ----------------------------------------------------------------------------
# Build-prompt action
# ----------------------------------------------------------------------------

def build_prompt(quality, subject, character, series, artist, general,
                 composition="", pose="", clothing="", setting="",
                 lighting="", features="", style="", content=""):
    """Consolidate every category box into a single Anima-formatted prompt.

    The first six arguments are the *core* Anima-tag-order sections and must
    stay in this exact order. The eight that follow are the *manual extra*
    categories: they are appended verbatim AFTER the General section so the
    Anima priority ordering of the core sections is never disturbed. They are
    intentionally NOT wired into the grabber, blacklist, or count filter --
    they're plain comma-list buckets that exist only for manual organisation
    and Build Prompt. Each is run through the same cleaner as General (no @
    prefixing -- only the Artist box gets that). Order here matches the order
    of the accordions in the UI.
    """
    sections = [
        _clean_comma_list(quality),
        _clean_comma_list(subject),
        _clean_comma_list(character),
        _clean_comma_list(series),
        _format_artists(artist),
        _clean_comma_list(general),
        # ---- manual extra categories, appended after General ----
        _clean_comma_list(composition),
        _clean_comma_list(pose),
        _clean_comma_list(clothing),
        _clean_comma_list(setting),
        _clean_comma_list(lighting),
        _clean_comma_list(features),
        _clean_comma_list(style),
        _clean_comma_list(content),
    ]
    combined = ", ".join(s for s in sections if s)
    # Auto-dedupe: if the same tag shows up in two category boxes (or twice
    # in one), keep only the first occurrence. Anima uses random tag dropout
    # during training, so duplicates don't strengthen anything in the model.
    return _dedupe_preserving_order(combined)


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

    # Artist tags get the @ prefix here (after blacklist filtering). This
    # also means that to blacklist an artist tag, the user types the bare
    # name 'foobar', not '@foobar' -- which matches how the artist box
    # accepts input anywhere else in the UI.
    artist_with_at = ["@" + t.lstrip("@") for t in buckets["artist"]]

    quality_str   = ", ".join(buckets["quality"])
    subject_str   = ", ".join(buckets["subject"])
    character_str = ", ".join(buckets["character"])
    series_str    = ", ".join(buckets["series"])
    artist_str    = ", ".join(artist_with_at)
    general_str   = ", ".join(buckets["general"])

    consolidated = ", ".join(
        s for s in (quality_str, subject_str, character_str,
                    series_str, artist_str, general_str) if s
    )
    return (consolidated, quality_str, subject_str, character_str,
            series_str, artist_str, general_str)

