"""
Post Processing Suite - pipeline definition.

A declarative spec drives BOTH the params() layout and the runtime. Each stage owns:
  - a stable key, a label, a default pipeline order
  - a list of parameter specs (id, widget type, default, widget kwargs)
  - an `effect` id used by the dispatcher

Per stage the script args are [enabled, order, *params]. The pipeline collects enabled
stages, sorts them by their (user-editable) order, and applies each in turn.
"""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict

import numpy as np

from . import effects as E


def hex2rgb(h):
    if isinstance(h, (list, tuple)) and len(h) == 3:
        return tuple(float(x) for x in h)
    if not isinstance(h, str):
        return (0.0, 0.0, 0.0)
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


# ---- parameter shorthand -------------------------------------------------
def sld(pid, default, mn, mx, step, label):
    return {"id": pid, "type": "slider", "default": default, "kw": {"minimum": mn, "maximum": mx, "step": step, "label": label}}


def num(pid, default, label, step=1):
    return {"id": pid, "type": "number", "default": default, "kw": {"label": label, "precision": 0, "step": step}}


def chk(pid, default, label):
    return {"id": pid, "type": "checkbox", "default": default, "kw": {"label": label}}


def col(pid, default, label):
    return {"id": pid, "type": "color", "default": default, "kw": {"label": label}}


def dd(pid, default, choices, label):
    return {"id": pid, "type": "dropdown", "default": default, "kw": {"choices": choices, "label": label}}


def fil(pid, label):
    return {"id": pid, "type": "file", "default": None, "kw": {"label": label, "file_types": [".cube"]}}


def _st(key, label, order, category, *params):
    return {"key": key, "label": label, "order": order, "effect": key, "params": list(params)}, category


# ---- the stage spec ------------------------------------------------------
# Order values are spaced so users can slot stages between them.
_STAGE_ENTRIES = [
    _st("descreen", "Descreen / De-halftone (FFT)", 5, "Cleanup & Optics",
        dd("mode", "luma", ["luma", "rgb"], "Mode (luma = color-safe)"),
        sld("strength", 0.9, 0.0, 1.0, 0.01, "Strength"),
        sld("protect", 0.04, 0.0, 0.3, 0.005, "Protect low-freq radius"),
        sld("threshold", 2.5, 1.0, 8.0, 0.1, "Peak threshold (std devs)"),
        num("notch_radius", 3, "Notch radius (px)")),
    _st("lens_distortion", "Lens Distortion", 10, "Cleanup & Optics",
        sld("k", 0.0, -0.6, 0.6, 0.01, "Distortion (− pincushion / + barrel)")),
    _st("tone", "Tone (exposure / contrast / levels)", 20, "Color & Tone",
        sld("exposure", 0.0, -3.0, 3.0, 0.05, "Exposure (EV)"),
        sld("brightness", 0.0, -0.5, 0.5, 0.01, "Brightness"),
        sld("contrast", 1.0, 0.0, 2.5, 0.01, "Contrast"),
        sld("gamma", 1.0, 0.2, 3.0, 0.01, "Gamma"),
        sld("black", 0.0, 0.0, 0.5, 0.005, "Black point"),
        sld("white", 1.0, 0.5, 1.0, 0.005, "White point"),
        sld("highlights", 0.0, -0.5, 0.5, 0.01, "Highlights"),
        sld("shadows", 0.0, -0.5, 0.5, 0.01, "Shadows")),
    _st("color", "Color (saturation / hue / temp)", 30, "Color & Tone",
        sld("saturation", 1.0, 0.0, 3.0, 0.01, "Saturation"),
        sld("vibrance", 0.0, -1.0, 1.0, 0.01, "Vibrance"),
        sld("hue", 0.0, -180.0, 180.0, 1.0, "Hue shift (deg)"),
        sld("temperature", 0.0, -0.3, 0.3, 0.005, "Temperature (cool/warm)"),
        sld("tint", 0.0, -0.3, 0.3, 0.005, "Tint (green/magenta)")),
    _st("color_balance", "Color Balance (3-way)", 35, "Color & Tone",
        *(sld(f"{band}_{ch}", 0.0, -0.3, 0.3, 0.005, f"{title} {ch.upper()}")
          for band, title in (("sh", "Shadows"), ("mid", "Midtones"), ("hi", "Highlights"))
          for ch in ("r", "g", "b"))),
    _st("split_tone", "Split Toning", 40, "Color & Tone",
        col("shadow_color", "#334d99", "Shadow color"),
        col("highlight_color", "#e6b34d", "Highlight color"),
        sld("balance", 0.0, -1.0, 1.0, 0.01, "Balance"),
        sld("strength", 0.0, 0.0, 1.0, 0.01, "Strength")),
    _st("lut", "Color LUT (.cube)", 45, "Color & Tone",
        fil("lut_file", "3D LUT (.cube)"),
        sld("strength", 1.0, 0.0, 1.0, 0.01, "Strength")),
    _st("blur", "Blur", 50, "Detail",
        dd("kind", "gaussian", ["gaussian", "box"], "Kind"),
        sld("radius", 0.0, 0.0, 25.0, 0.1, "Radius")),
    _st("sharpen", "Sharpen (unsharp mask)", 55, "Detail",
        sld("amount", 0.0, 0.0, 5.0, 0.05, "Amount"),
        sld("radius", 2.0, 0.1, 10.0, 0.1, "Radius"),
        sld("threshold", 0.0, 0.0, 0.5, 0.005, "Threshold")),
    _st("bloom", "Bloom / Glow", 60, "Cleanup & Optics",
        sld("threshold", 0.7, 0.0, 1.0, 0.01, "Threshold"),
        sld("radius", 8.0, 0.5, 40.0, 0.5, "Radius"),
        sld("intensity", 0.0, 0.0, 2.0, 0.01, "Intensity")),
    _st("halation", "Halation (film glow)", 62, "Cleanup & Optics",
        sld("threshold", 0.6, 0.0, 1.0, 0.01, "Threshold"),
        sld("radius", 6.0, 0.5, 40.0, 0.5, "Radius"),
        sld("intensity", 0.0, 0.0, 2.0, 0.01, "Intensity"),
        col("tint", "#ff331a", "Halation tint")),
    _st("chromatic", "Chromatic Aberration", 65, "Cleanup & Optics",
        sld("amount", 0.0, 0.0, 20.0, 0.1, "Amount (px)"),
        chk("radial", True, "Radial (off = horizontal split)")),
    _st("vignette", "Vignette", 70, "Cleanup & Optics",
        sld("amount", 0.0, 0.0, 1.0, 0.01, "Amount"),
        sld("radius", 0.8, 0.0, 1.5, 0.01, "Radius"),
        sld("feather", 0.5, 0.0, 1.5, 0.01, "Feather"),
        sld("roundness", 1.0, 0.0, 1.0, 0.01, "Roundness")),
    _st("film_grain", "Film Grain", 80, "Film & Texture",
        sld("intensity", 0.0, 0.0, 0.4, 0.005, "Intensity"),
        sld("size", 1.0, 1.0, 6.0, 0.1, "Grain size"),
        chk("colored", False, "Colored grain"),
        sld("shadow_weight", 0.5, 0.0, 1.0, 0.01, "Shadow weighting"),
        num("seed", 0, "Seed (0 = random)")),
    _st("noise", "Noise", 82, "Film & Texture",
        sld("intensity", 0.0, 0.0, 0.3, 0.005, "Intensity"),
        dd("kind", "gaussian", ["gaussian", "uniform"], "Kind"),
        num("seed", 0, "Seed (0 = random)")),
    _st("scanlines", "Scanlines (CRT)", 84, "Film & Texture",
        sld("intensity", 0.0, 0.0, 1.0, 0.01, "Intensity"),
        num("thickness", 1, "Line thickness"),
        num("gap", 1, "Gap")),
    _st("sepia", "Sepia", 90, "Stylize", sld("strength", 0.0, 0.0, 1.0, 0.01, "Strength")),
    _st("duotone", "Duotone", 91, "Stylize",
        col("dark", "#0d0d33", "Dark tone"),
        col("light", "#f2d999", "Light tone"),
        sld("strength", 0.0, 0.0, 1.0, 0.01, "Strength")),
    _st("posterize", "Posterize", 92, "Stylize", num("levels", 6, "Levels")),
    _st("pixelate", "Pixelate", 93, "Stylize", num("block", 8, "Block size (px)")),
    _st("edge", "Edge Detect", 94, "Stylize",
        sld("strength", 1.0, 0.1, 5.0, 0.1, "Strength"),
        chk("invert", True, "Invert (sketch lines)")),
    _st("sketch", "Pencil Sketch", 95, "Stylize",
        sld("strength", 0.0, 0.0, 1.0, 0.01, "Strength"),
        sld("radius", 6.0, 1.0, 30.0, 0.5, "Radius")),
    _st("comic", "Comic / Cel", 96, "Stylize",
        num("levels", 5, "Color levels"),
        sld("edge_strength", 1.0, 0.0, 1.0, 0.01, "Edge strength"),
        sld("edge_threshold", 0.25, 0.01, 1.0, 0.01, "Edge threshold")),
    _st("light_leak", "Light Leak", 97, "Overlays",
        col("color", "#ff6619", "Leak color"),
        sld("angle", 45.0, 0.0, 360.0, 1.0, "Angle"),
        sld("position", 0.8, 0.0, 1.0, 0.01, "Position"),
        sld("width", 0.5, 0.05, 1.5, 0.01, "Width"),
        sld("intensity", 0.0, 0.0, 1.0, 0.01, "Intensity"),
        dd("blend", "screen", ["screen", "add"], "Blend")),
    _st("lens_flare", "Lens Flare", 98, "Overlays",
        sld("x", 0.7, 0.0, 1.0, 0.01, "X position"),
        sld("y", 0.3, 0.0, 1.0, 0.01, "Y position"),
        sld("intensity", 0.0, 0.0, 1.0, 0.01, "Intensity"),
        col("color", "#ffe6b3", "Flare color"),
        num("ghosts", 4, "Ghost count")),
    _st("jpeg_crush", "JPEG Crush", 99, "Output", sld("quality", 60, 1, 100, 1, "Quality")),
]

STAGES = [stage for stage, _ in _STAGE_ENTRIES]
CATEGORY_ORDER = ["Cleanup & Optics", "Color & Tone", "Detail", "Film & Texture", "Stylize", "Overlays", "Output"]
STAGE_CATEGORY = {stage["key"]: cat for stage, cat in _STAGE_ENTRIES}
_STAGES_BY_EFFECT = {st["effect"]: st for st in STAGES}
PIPELINE_ARG_COUNT = 1 + sum(2 + len(st["params"]) for st in STAGES)


def ordered_stages():
    """STAGES grouped by category (stable within category). Single source of truth for arg ordering."""
    return [st for _, members in grouped_stages() for st in members]


def grouped_stages():
    """[(category, [stage, ...]), ...] in CATEGORY_ORDER."""
    groups = [(cat, members) for cat in CATEGORY_ORDER if (members := [st for st in STAGES if STAGE_CATEGORY.get(st["key"]) == cat])]
    extras = [st for st in STAGES if st["key"] not in STAGE_CATEGORY]
    if extras:
        groups.append(("Other", extras))
    return groups


# Parsed LUTs, most recently used last. Keyed by file identity so uploads don't grow unbounded.
_LUT_CACHE: OrderedDict = OrderedDict()
_LUT_CACHE_SIZE = 8
_LUT_LOCK = threading.Lock()
_LUT_MAX_BYTES = 64 * 1024 * 1024  # a 65^3 .cube is ~7 MB


def _load_lut(path):
    if not str(path).lower().endswith(".cube") or str(path).replace("\\", "/").startswith("//"):
        print(f"[PostProcess Suite] LUT refused (not a local .cube file): {path}")
        return None
    try:
        stat = os.stat(path)
    except OSError as e:
        print(f"[PostProcess Suite] LUT load failed: {e}")
        return None
    if not os.path.isfile(path) or stat.st_size > _LUT_MAX_BYTES:
        print(f"[PostProcess Suite] LUT refused (not a regular file under 64 MB): {path}")
        return None
    key = (os.path.realpath(path), stat.st_mtime_ns, stat.st_size)
    with _LUT_LOCK:
        if key in _LUT_CACHE:
            _LUT_CACHE.move_to_end(key)
            return _LUT_CACHE[key]
    try:
        parsed = E.parse_cube(path)
    except Exception as e:
        print(f"[PostProcess Suite] LUT load failed: {e}")
        parsed = None  # cached too: a bad file is not re-parsed per image
    with _LUT_LOCK:
        _LUT_CACHE[key] = parsed
        while len(_LUT_CACHE) > _LUT_CACHE_SIZE:
            _LUT_CACHE.popitem(last=False)
    return parsed


def _resolve_file(v):
    if v is None:
        return None
    if isinstance(v, dict):
        return v.get("name") or v.get("path")
    return v if isinstance(v, str) else getattr(v, "name", None)


def _apply_lut_stage(arr: np.ndarray, v: dict) -> np.ndarray:
    path = _resolve_file(v["lut_file"])
    cached = _load_lut(path) if path else None
    if cached is None:
        return arr
    lut, dmin, dmax = cached
    return E.apply_lut(arr, lut, dmin, dmax, strength=v["strength"])


_EFFECT_FN_NAME = {"chromatic": "chromatic_aberration", "noise": "add_noise", "edge": "edge_detect"}
_ARG_RENAME = {("light_leak", "color"): "color_rgb", ("lens_flare", "color"): "color_rgb"}
_INT_SLIDERS = {("jpeg_crush", "quality")}


def apply_stage(effect: str, arr: np.ndarray, v: dict) -> np.ndarray:
    if effect == "lut":
        return _apply_lut_stage(arr, v)
    if effect == "color_balance":
        return E.color_balance(
            arr,
            sh=(v["sh_r"], v["sh_g"], v["sh_b"]),
            mid=(v["mid_r"], v["mid_g"], v["mid_b"]),
            hi=(v["hi_r"], v["hi_g"], v["hi_b"]),
        )
    stage = _STAGES_BY_EFFECT.get(effect)
    fn = getattr(E, _EFFECT_FN_NAME.get(effect, effect), None) if stage is not None else None
    if fn is None:
        return arr
    kwargs = {}
    for spec in stage["params"]:
        pid, kind = spec["id"], spec["type"]
        val = v[pid]
        if kind == "number" or (effect, pid) in _INT_SLIDERS:
            val = int(val)
        elif kind == "color":
            val = hex2rgb(val)
        kwargs[_ARG_RENAME.get((effect, pid), pid)] = val
    return fn(arr, **kwargs)


def unflatten(args: list) -> tuple:
    """Map the flat script arg list back to ``(master_enabled, [stage_state, ...])``."""
    it = iter(args)
    master_enabled = bool(next(it))
    states = []
    for st in ordered_stages():
        enabled, order = bool(next(it)), next(it)
        vals = {p["id"]: next(it) for p in st["params"]}
        states.append({"key": st["key"], "effect": st["effect"], "enabled": enabled, "order": order, "vals": vals})
    return master_enabled, states


def run_pipeline(image, args: list):
    """image: PIL.Image -> PIL.Image (or unchanged if disabled / no active stages)."""
    master_enabled, states = unflatten(args)
    if not master_enabled:
        return image
    active = sorted(((float(s["order"]), i, s) for i, s in enumerate(states) if s["enabled"]), key=lambda t: (t[0], t[1]))
    if not active:
        return image

    arr, alpha = E.pil_to_arr(image)
    for _, _, s in active:
        try:
            arr = apply_stage(s["effect"], arr, s["vals"])
        except Exception as e:
            print(f"[PostProcess Suite] stage '{s['key']}' failed: {e}")
    return E.arr_to_pil(np.clip(arr, 0.0, 1.0), alpha)


def summarize(args: list) -> str:
    """Compact JSON of active stages for PNG infotext."""
    master_enabled, states = unflatten(args)
    if not master_enabled:
        return ""
    out = {
        s["key"]: {"order": s["order"], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s["vals"].items() if not isinstance(v, dict)}}
        for s in states
        if s["enabled"]
    }
    return json.dumps(out, separators=(",", ":")) if out else ""


# ----------------------------------------------------------------------------
# Presets: structured (de)serialization, robust to spec changes.
# ----------------------------------------------------------------------------
def serialize_preset(args: list) -> dict:
    """Flat script args -> structured, JSON-safe preset dict."""
    master_enabled, states = unflatten(args)
    return {
        "v": 1,
        "master": bool(master_enabled),
        "stages": {
            s["key"]: {
                "enabled": bool(s["enabled"]),
                "order": s["order"],
                "params": {k: (_resolve_file(val) if isinstance(val, dict) else val) for k, val in s["vals"].items()},
            }
            for s in states
        },
    }


def deserialize_to_values(preset: dict) -> list:
    """Structured preset -> flat value list in canonical (ordered_stages) order."""
    vals = [bool(preset.get("master", False))]
    stages = preset.get("stages", {})
    for st in ordered_stages():
        sd = stages.get(st["key"], {})
        vals.extend((bool(sd.get("enabled", False)), sd.get("order", st["order"])))
        pvals = sd.get("params", {})
        vals.extend(pvals.get(pspec["id"], pspec["default"]) for pspec in st["params"])
    return vals
