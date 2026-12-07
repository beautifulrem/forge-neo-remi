"""Constants, localized option aliases, UI copy, and row/option lookup helpers
for Anima Artist Scheduled Mixer."""

from __future__ import annotations

from collections import OrderedDict

from lib_artist_mixer.runtime import (
    COMBINE_CONCAT,
    COMBINE_OUTPUT_AVG,
    FUSION_CONCAT_WITH_BASE,
    FUSION_INTERPOLATE,
    FUSION_QUALITY_DELTA,
)
from lib_artist_mixer.schedule import (
    CURVE_BACK,
    CURVE_FRONT,
    CURVE_HOLD,
    CURVE_SMOOTH,
    CURVE_TRIANGLE,
)
from modules.anima_lora_support import stage_window_of
from modules.anima_support import clamp as _clamp, to_bool as _to_bool, to_float as _to_float
from remi import ui

REFERENCE_URL = "https://github.com/An1X3R/Anima-Artist-Mixer"

PRESET_CUSTOM = "Custom"
PRESET_COMPOSITION = "Composition"
PRESET_CHARACTER = "Character"
PRESET_STYLE = "Style"

OPT_PERFORMANCE = "Performance"
OPT_BALANCE = "Balance"
OPT_QUALITY = "Quality"

APPLY_BASE = "Base"
APPLY_HIRES = "Hires"
APPLY_BOTH = "Both"

MAX_ARTIST_ROWS = 32
DEFAULT_ARTIST_ROWS = 4

TABLE_HEADERS = [
    "Enabled",
    "Artist",
    "Weight",
    "Blocks",
    "Start",
    "End",
    "Peak",
    "Curve",
    "Stage",
    "Auto Shift",
]
# Values per artist row; a chain (base or hires) has at most MAX_ARTIST_ROWS rows
ROW_WIDTH = len(TABLE_HEADERS)
# The keys of a row of the artist-mix-table widget's value, in TABLE_HEADERS order
ROW_KEYS = tuple(header.lower().replace(" ", "_") for header in TABLE_HEADERS)
# The row chains, in argument order
ROW_CHAINS = ("base", "hires")
# The Gradio panel's argument per row value: "base_artist_0", ...
ROW_ARGS = tuple(f"{chain}_{key}_{index}" for chain in ROW_CHAINS for index in range(MAX_ARTIST_ROWS) for key in ROW_KEYS)
SCRIPT_ARGS_OWNER = "Anima Artist Scheduled Mixer"

# Artists an optimization preset encodes and mixes at most
_MAX_ARTISTS = {OPT_PERFORMANCE: 6, OPT_BALANCE: 10, OPT_QUALITY: 16}

OPTION_LABELS = {
    "optimization": OrderedDict(
        [
            (OPT_PERFORMANCE, {"en": "Performance", "zh": "性能", "aliases": ("Perf", "Speed", "速度")}),
            (OPT_BALANCE, {"en": "Balance", "zh": "平衡", "aliases": ("Balanced", "均衡")}),
            (OPT_QUALITY, {"en": "Quality", "zh": "质量", "aliases": ("High quality", "高质量")}),
        ]
    ),
    "combine": OrderedDict(
        [
            (COMBINE_OUTPUT_AVG, {"en": "Output average", "zh": "输出平均", "aliases": ("output average", "输出平均值")}),
            (COMBINE_CONCAT, {"en": "Token concatenation", "zh": "token拼接", "aliases": ("Token concat", "concat", "拼接", "令牌拼接")}),
        ]
    ),
    "fusion": OrderedDict(
        [
            (FUSION_INTERPOLATE, {"en": "Interpolate", "zh": "插值融合", "aliases": ("interp", "插值")}),
            (
                FUSION_CONCAT_WITH_BASE,
                {"en": "Concat with base", "zh": "拼接底图条件", "aliases": ("concat base", "拼接原始条件")},
            ),
            (
                FUSION_QUALITY_DELTA,
                {
                    "en": "Quality-safe delta",
                    "zh": "保真增量",
                    "aliases": ("delta", "safe delta", "quality delta", "保真差值", "质量安全增量"),
                },
            ),
        ]
    ),
    "curve": OrderedDict(
        [
            (CURVE_SMOOTH, {"en": "Smooth", "zh": "平滑", "aliases": ("平滑曲线",)}),
            (CURVE_HOLD, {"en": "Hold", "zh": "保持", "aliases": ("恒定", "全程保持")}),
            (CURVE_TRIANGLE, {"en": "Triangle", "zh": "三角峰", "aliases": ("Triangle peak", "三角")}),
            (CURVE_FRONT, {"en": "Front loaded", "zh": "前段强化", "aliases": ("Early", "前段")}),
            (CURVE_BACK, {"en": "Back loaded", "zh": "后段强化", "aliases": ("Late", "后段")}),
        ]
    ),
    "stage": OrderedDict(
        [
            (PRESET_CUSTOM, {"en": "Custom", "zh": "自定义", "aliases": ("手动",)}),
            (PRESET_COMPOSITION, {"en": "Composition", "zh": "构图", "aliases": ("Compose", "布局")}),
            (PRESET_CHARACTER, {"en": "Character", "zh": "人物", "aliases": ("Subject", "角色")}),
            (PRESET_STYLE, {"en": "Style", "zh": "画风", "aliases": ("Artist style", "风格")}),
        ]
    ),
    "apply_target": OrderedDict(
        [
            (APPLY_BASE, {"en": "Base", "zh": "底图", "aliases": ("Base image", "底图设置")}),
            (APPLY_HIRES, {"en": "Hires. fix", "zh": "高分修复", "aliases": ("Hires", "Highres", "高分")}),
            (APPLY_BOTH, {"en": "Both", "zh": "两者", "aliases": ("All", "全部")}),
        ]
    ),
}

TABLE_HEADER_LABELS = OrderedDict(
    [
        ("Enabled", {"en": "Enabled", "zh": "启用"}),
        ("Artist", {"en": "Artist", "zh": "画师"}),
        ("Weight", {"en": "Weight", "zh": "权重"}),
        ("Blocks", {"en": "Blocks", "zh": "层数"}),
        ("Start", {"en": "Start", "zh": "开始"}),
        ("End", {"en": "End", "zh": "结束"}),
        ("Peak", {"en": "Peak", "zh": "峰值"}),
        ("Curve", {"en": "Curve", "zh": "曲线"}),
        ("Stage", {"en": "Stage", "zh": "阶段"}),
        ("Auto Shift", {"en": "Auto Shift", "zh": "自动偏移"}),
    ]
)

# The panel's messages (English catalog keys with {{name}} placeholders: the
# SPA translates them, and the labels, through localizations/zh_CN.json)
TEXT = {
    "title": "Anima Artist Scheduled Mixer",
    "empty_template_name": "Template name is empty.",
    "saved_base_template": "Saved base artist-chain template: {{name}}",
    "saved_hires_template": "Saved Hires. fix template: {{name}}",
    "hires_template_disabled": "Enable independent Hires. fix artist chain before saving a Hires. fix template.",
    "no_template_selected": "No template selected.",
    "new_template_name_empty": "New template name is empty.",
    "renamed_template": "Renamed template to: {{name}}",
    "deleted_template": "Deleted template: {{name}}",
    "no_template_deleted": "No template deleted.",
    "template_exists": "A template with that name already exists: {{name}}",
    "template_file_unreadable": "The template file cannot be read; nothing was changed: {{error}}",
    "applied_template_Base": "Applied template `{{name}}` to Base.",
    "applied_template_Hires": "Applied template `{{name}}` to Hires. fix.",
    "applied_template_Both": "Applied template `{{name}}` to Base and Hires. fix.",
    "defaults_restored": "Restored all settings to defaults.",
}

INTRO_EN = f"""
Independent artist encoding and scheduled cross-attention mixing for Anima.
Each artist row is encoded separately as `artist + base prompt`, then mixed inside Anima cross-attention. The default `Output average + Interpolate` path follows the stronger reference behavior from [{REFERENCE_URL}]({REFERENCE_URL}); `Quality-safe delta` is still available when you want a more conservative Forge-friendly blend.

Templates keep stable internal values, so templates saved with English, Chinese, or raw option values all load.

Thanks to **An1X3R/Anima-Artist-Mixer** and **汐浮尘/utowo** for the original split-and-encode/cross-attention design.
""".strip()

COMPATIBILITY_NOTE = "Compatibility: Artist Mixer, FreeFuse, and Regional Conditioning are one-of-three; the active choice locks the others."

SHIFT_HINT = "Stage/Auto Shift reads the current Shift from the generation panel; sampling reads the actual Base/Hires Shift again."

HELP_EN = """
**Columns**

`Artist`: one artist prompt per row. It may include an inline row multiplier such as `(wlop:1.2)`, `[wlop:0.8]`, or `wlop:1.2`; the final row strength is `Weight x inline multiplier`. Keep comma-separated chains for quick migration if needed, but one artist per row gives the cleanest control.

`Weight` controls this artist's relative and absolute contribution. `Blocks` accepts `0-51`, `0,3,5-12`, or negative indices such as `-1`, always in the 28-block (2B) layout: on 2.9B/3.8B models each block also covers its inserted copies, and indices past 27 are ignored, so `0-51` is every block. `Start` and `End` are sampling progress from 0 to 1: a fraction of the sampling steps (Hires. fix and img2img start part-way), not of sigma. `Peak` is the point inside that window where the row reaches full strength; it matters most for Smooth and Triangle curves.

`Curve` shapes the row strength inside the Start/End window. Hold stays at full strength for the whole window. Smooth fades in and out around the peak. Triangle rises and falls linearly. Front loaded starts strong and fades later; Back loaded does the opposite.

`Stage` is a timing preset. Custom keeps your manual values. Composition starts early, Character focuses on the middle, and Style runs late. Choosing a non-Custom stage refreshes Start/End/Peak immediately and enables Auto Shift for that row. Auto Shift keeps the row aligned with the current Forge Shift value; turn it off afterward if you want to fine-tune the numbers by hand.

**Strength**

Global artist strength controls how much of the artist branch is injected into the normal prompt cross-attention output. Row weights choose each artist's share; small row weights also reduce total influence when the active weights sum below 1. A row value like `Artist=(wlop:1.2), Weight=0.5` acts like a final artist row weight of `0.6`.

**Optimization Preset**

Performance limits the default block range and caps the active artist count lower, so it is cheaper. Balance keeps the reference-friendly default while allowing more artists. Quality keeps the broad block range and raises the artist cap for heavier mixes.

**Combine Mode**

Output average runs each artist branch separately, then averages the artist outputs by weight. This is the most predictable mode and matches the recommended reference path. Token concatenation joins the artist contexts first and sends them through attention together; it is useful for compact mixes, but the artists can interact more strongly.

**Fusion Mode**

Interpolate blends between the base prompt output and the artist branch output. It is the strongest and most reference-compatible default. Concat with base lets attention see base tokens and artist tokens together before blending. Quality-safe delta keeps the base output and adds a norm-limited artist difference, which is steadier but can look much weaker.

Templates are saved with stable internal values, so English/Chinese/raw values can be applied.
""".strip()


def _t(key):
    return TEXT.get(key, key)


def _msg(key, **params):
    """A message of TEXT for a toast: translated by the SPA, then ``params`` filled."""
    return ui.message(_t(key), **params) if params else _t(key)


def _bool_label(value, language="en"):
    if language == "zh":
        return "是" if _to_bool(value, True) else "否"
    return "Yes" if _to_bool(value, True) else "No"


def _option_key(group, value, fallback=None):
    mapping = OPTION_LABELS.get(group, {})
    if fallback is None and mapping:
        fallback = next(iter(mapping))
    if value is None:
        return fallback
    text = str(value).strip()
    if text in mapping:
        return text
    folded = text.casefold()
    for key, labels in mapping.items():
        candidates = [key, labels.get("en", ""), labels.get("zh", "")]
        candidates.extend(labels.get("aliases", ()))
        if folded in {str(item).strip().casefold() for item in candidates if item is not None}:
            return key
    return fallback


def _option_label(group, value, language="en"):
    key = _option_key(group, value)
    labels = OPTION_LABELS.get(group, {}).get(key, {})
    return labels.get(language) or labels.get("en") or str(value or "")


def _option_choices(group):
    """``(English label, internal value)`` pairs of an option group."""
    return [(labels["en"], key) for key, labels in OPTION_LABELS.get(group, {}).items()]


def _header_key(value):
    text = str(value or "").strip()
    if text in TABLE_HEADERS:
        return text
    folded = text.casefold()
    for key, labels in TABLE_HEADER_LABELS.items():
        candidates = [key, labels.get("en", ""), labels.get("zh", ""), key.lower().replace(" ", "_")]
        if folded in {str(item).strip().casefold() for item in candidates if item is not None}:
            return key
    return text


def _default_blocks_for_optimization(optimization):
    optimization = _option_key("optimization", optimization, OPT_BALANCE)
    if optimization == OPT_PERFORMANCE:
        return "10-18"
    return "0-51"


def _row_count(value, fallback=1):
    """A row count, clamped to 1..MAX_ARTIST_ROWS."""
    return max(1, min(MAX_ARTIST_ROWS, int(_to_float(value, fallback))))


def _rows_from_components(*values):
    rows = []
    for index in range(0, len(values), ROW_WIDTH):
        chunk = list(values[index : index + ROW_WIDTH])
        if len(chunk) < ROW_WIDTH:
            break
        rows.append(chunk)
    return rows


def _active_rows_from_components(count, shift, optimization, *values, display=False):
    rows = _rows_from_components(*values)
    count = _row_count(count, len(rows) or 1)
    return _normalize_rows(rows, count, shift, optimization, display=display)


def _runtime_shift_from_processing(p, fallback=3.0, hires=None):
    if getattr(p, "is_hr_pass", False) if hires is None else hires:
        return _clamp(_to_float(getattr(p, "hr_distilled_cfg", None), fallback), 1.0, 24.0)
    return _clamp(_to_float(getattr(p, "distilled_cfg_scale", None), fallback), 1.0, 24.0)


def _split_artist_chain(chain):
    source = str(chain or "").replace("，", ",").replace("\r", "\n").replace("\n", ",")
    return [part.strip() for part in source.split(",") if part.strip()]


def _auto_stage_values(stage, shift_value):
    return stage_window_of(_option_key("stage", stage, PRESET_CUSTOM), shift_value, composition=PRESET_COMPOSITION, style=PRESET_STYLE)


def _default_rows(count=DEFAULT_ARTIST_ROWS, shift=3.0, optimization=OPT_BALANCE):
    optimization = _option_key("optimization", optimization, OPT_BALANCE)
    rows = []
    for _ in range(max(0, int(count))):
        blocks = _default_blocks_for_optimization(optimization)
        rows.append([True, "", 1.0, blocks, 0.0, 1.0, 0.5, CURVE_HOLD, PRESET_CUSTOM, False])
    return rows


def _coerce_table(value):
    if value is None:
        return []
    if isinstance(value, dict) and "data" in value:
        value = value.get("data")
    rows = []
    for row in value if isinstance(value, (list, tuple)) else []:
        if isinstance(row, dict):
            keyed = {_header_key(k): v for k, v in row.items()}
            rows.append([keyed.get(h) for h in TABLE_HEADERS])
        elif isinstance(row, (list, tuple)):
            padded = list(row)
            if len(padded) == ROW_WIDTH + 1:
                # Older templates had a per-row Shift column before Auto Shift.
                padded.pop(9)
            padded = padded[:ROW_WIDTH]
            padded += [None] * (ROW_WIDTH - len(padded))
            rows.append(padded)
    return rows


def _normalize_rows(value, row_count=None, shift=3.0, optimization=OPT_BALANCE, display=True):
    optimization = _option_key("optimization", optimization, OPT_BALANCE)
    rows = _coerce_table(value)
    if row_count is None:
        row_count = len(rows) or 1
    count = max(0, min(MAX_ARTIST_ROWS, int(_to_float(row_count, len(rows) or 1))))
    defaults = _default_rows(count, shift, optimization)
    normalized = []
    for index in range(count):
        raw = rows[index] if index < len(rows) else defaults[index]
        raw += [None] * (ROW_WIDTH - len(raw))
        enabled = _to_bool(raw[0], True)
        artist = str(raw[1] or "").strip()
        weight = _clamp(_to_float(raw[2], 1.0), -4.0, 4.0)
        blocks = str(raw[3] or defaults[index][3]).strip() or defaults[index][3]
        start = _clamp(_to_float(raw[4], defaults[index][4]), 0.0, 1.0)
        end = _clamp(_to_float(raw[5], defaults[index][5]), 0.0, 1.0)
        peak = _clamp(_to_float(raw[6], defaults[index][6]), 0.0, 1.0)
        # A row without a curve holds, as a new panel row does: Smooth starts from 0 and left a
        # Style row 0.09 of wlop's look on Anima 2B, where Hold kept all of it (real weights)
        curve = _option_key("curve", raw[7], defaults[index][7])
        stage = _option_key("stage", raw[8], PRESET_CUSTOM)
        auto = _to_bool(raw[9], True)
        if auto and stage != PRESET_CUSTOM:
            start, end, peak = _auto_stage_values(stage, shift)
        enabled_value = _bool_label(enabled) if display else enabled
        curve_value = _option_label("curve", curve) if display else curve
        stage_value = _option_label("stage", stage) if display else stage
        auto_value = _bool_label(auto) if display else auto
        normalized.append(
            [
                enabled_value,
                artist,
                weight,
                blocks,
                round(start, 4),
                round(end, 4),
                round(peak, 4),
                curve_value,
                stage_value,
                auto_value,
            ]
        )
    return normalized


def _table(rows):
    """Rows (lists in TABLE_HEADERS order) as the widget's value: one object
    per row keyed by ROW_KEYS."""
    return [dict(zip(ROW_KEYS, row)) for row in rows]


def _rows_of_table(value):
    """A table value's rows as lists in TABLE_HEADERS order, at most
    MAX_ARTIST_ROWS (objects keyed by ROW_KEYS or the headers, or lists)."""
    return _coerce_table(value)[:MAX_ARTIST_ROWS]


def _table_value(value):
    """Validate a table param: a list of at most MAX_ARTIST_ROWS rows, each
    an object or a list; the rows come back as objects keyed by ROW_KEYS
    (values as given: a run normalizes them)."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"an artist table is a list of rows, got {type(value).__name__}")
    if len(value) > MAX_ARTIST_ROWS:
        raise ValueError(f"an artist table has at most {MAX_ARTIST_ROWS} rows, got {len(value)}")
    if not all(isinstance(row, (dict, list)) for row in value):
        raise ValueError("each artist row is an object or a list")
    return _table(_coerce_table(value))


def _normalized_table(rows, count=None, shift=3.0, optimization=OPT_BALANCE):
    """``rows`` normalized (internal values, auto rows timed at ``shift``) as a table value."""
    return _table(_normalize_rows(rows, count, shift, optimization, display=False))


def _retimed_blocks_table(table, shift, optimization):
    """What choosing the optimization preset does to a chain: every row on
    its default Blocks, the auto-shifted stage rows re-timed."""
    blocks = _default_blocks_for_optimization(optimization)
    rows = []
    for row in _rows_of_table(table):
        row = list(row)
        row[3] = blocks
        if _to_bool(row[9], True) and _option_key("stage", row[8], PRESET_CUSTOM) != PRESET_CUSTOM:
            row[4], row[5], row[6] = (round(value, 4) for value in _auto_stage_values(row[8], shift))
        rows.append(row)
    return _table(rows)
