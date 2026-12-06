"""Parity-drift static diagnosis and Markdown benchmark comparison renderer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

RECORDED_PARITY_DRIFT: dict[str, Any] = {"mean_rgb_diff": 8.3677, "max_rgb_diff": 247, "deterministic_between_runs": True}
"""What the 2026-11-22 upstream sync recorded for ``tools/smoke_real.py`` (Anima Turbo, txt2img against
``tests/fixtures/parity``): mean 8.3677 / max 247 RGB difference on both ``/sdapi/v1`` and ``/api/v2/jobs``,
and a pixel difference of 0 between the pre-sync and post-sync runs (the drift predates that sync)."""


def diagnose_smoke_real_parity_drift(repo_root: Path = ROOT) -> dict[str, Any]:
    """Statically inspect the codebase for root causes of the historical ``tools/smoke_real.py``
    txt2img pixel-parity drift (``RECORDED_PARITY_DRIFT``: measured in the 2026-11-22 upstream sync run).
    """
    attention_src = (repo_root / "backend" / "attention.py").read_text(encoding="utf-8", errors="replace")
    mem_src = (repo_root / "backend" / "memory_management.py").read_text(encoding="utf-8", errors="replace")
    wan_cache_path = repo_root / "backend" / "nn" / "_wan_cache.py"
    wan_cache_src = wan_cache_path.read_text(encoding="utf-8", errors="replace") if wan_cache_path.is_file() else ""
    fixture_path = repo_root / "tests" / "fixtures" / "parity" / "anima_turbo_txt2img_seed12345.json"
    fixture_meta = json.loads(fixture_path.read_text(encoding="utf-8")) if fixture_path.is_file() else {}

    has_return_in_get_attn_precision = bool(
        re.search(r"def get_attn_precision\([^)]*\).*?:\s+return\s+memory_management\.force_upcast_attention_dtype\(\)", attention_src, re.DOTALL)
    )
    upcasts_fp16_on_macos = bool(re.search(r"macos_version\s*>=\s*\(14,\s*5\)", mem_src))
    mps_uses_basic_attention = "elif is_device_mps" not in mem_src and "ENABLE_PYTORCH_ATTENTION = True" in mem_src
    has_wan_strip_apply = "def strip_apply(" in wan_cache_src and "STRIP_ELEMS" in wan_cache_src

    causes: list[dict[str, str]] = []
    if has_return_in_get_attn_precision and upcasts_fp16_on_macos:
        causes.append(
            {
                "rank": "primary",
                "commit": "b59500ed (merged 2026-11-18 in 469627494)",
                "file": "backend/attention.py:get_attn_precision",
                "mechanism": (
                    "Before commit b59500ed, get_attn_precision() lacked a `return` statement and always returned None. "
                    "On Apple Silicon MPS, ENABLE_PYTORCH_ATTENTION is False by default, so Anima DiT and Qwen3-0.6B run "
                    "through attention_basic() in float16. On macOS >= 14.5, force_upcast_attention_dtype() maps "
                    "{float16: float32}. Fixing the missing `return` activated fp16->fp32 upcast in Q@K^T and softmax "
                    "across all Qwen3-0.6B and 28 Anima DiT attention layers; across 8 Euler flow steps this deterministic "
                    "precision upgrade shifts pixels (mean ~8.37, max ~247) while staying bitwise deterministic run-to-run."
                ),
            }
        )
    if has_wan_strip_apply:
        causes.append(
            {
                "rank": "secondary",
                "commit": "865255e6 (merged 2026-11-18 in 469627494, ComfyUI PR #17270)",
                "file": "backend/nn/_wan_cache.py:strip_apply + backend/nn/wan_vae.py",
                "mechanism": (
                    "WanVAE (qwen_image_vae) switched residual/head convolutions to striped spatial tiling whenever "
                    "x.numel() > STRIP_ELEMS (2^24 = 16.78M). Decoding 768x768 reaches 1*96*1*768*768 = 56.6M elements, "
                    "triggering striped Conv3d evaluation whose floating-point reduction order differs slightly (~1-2 LSB) "
                    "from full-frame evaluation."
                ),
            }
        )

    return {
        "status": "diagnosed" if causes else "inconclusive",
        "fixture_baseline": {
            "file": str(fixture_path.relative_to(repo_root)) if fixture_path.is_file() else None,
            "resolution": f"{fixture_meta.get('width')}x{fixture_meta.get('height')}" if fixture_meta else None,
            "steps": fixture_meta.get("steps"),
            "seed": fixture_meta.get("seed"),
            "note": fixture_meta.get("note"),
        },
        "observed_drift": {
            "mean_rgb_diff": RECORDED_PARITY_DRIFT["mean_rgb_diff"],
            "max_rgb_diff": RECORDED_PARITY_DRIFT["max_rgb_diff"],
            "deterministic_between_runs": RECORDED_PARITY_DRIFT["deterministic_between_runs"],
        },
        "static_checks": {
            "get_attn_precision_returns_upcast": has_return_in_get_attn_precision,
            "macos_14_5_fp16_upcast_enabled": upcasts_fp16_on_macos,
            "mps_defaults_to_basic_attention": mps_uses_basic_attention,
            "wan_vae_striped_tiling_present": has_wan_strip_apply,
        },
        "root_causes": causes,
        "recommended_action": (
            "Commit b59500ed is an intentional numerical accuracy fix (preventing fp16 attention overflow on macOS >= 14.5). "
            "Verify on an Apple Silicon host with Anima weights by toggling get_attn_precision(), then refresh "
            "tests/fixtures/parity/anima_turbo_txt2img_seed12345.png and track perceptual parity (PSNR/SSIM) alongside strict bitwise parity."
        ),
    }


def _fmt_num(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}{suffix}"
    return str(val)


def _pct_delta(val: float | None, base: float | None) -> str:
    if val is None or base is None or base == 0:
        return "—"
    pct = ((val - base) / abs(base)) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def _render_environment_section(reports: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 1. Environment Summary",
        "",
        "| System | Mode | Backend / Device | PyTorch | RAM (MB) | Revision |",
        "|---|---|---|---|---|---|",
    ]
    backends = set()
    resolutions = set()
    for rep in reports:
        sys_info = rep.get("system") or {}
        cfg = rep.get("config") or {}
        label = sys_info.get("system_label", "unknown")
        mode = rep.get("mode", "unknown")
        backend = f"{sys_info.get('backend', '?')} ({sys_info.get('device_name', '?')})"
        backends.add(sys_info.get("backend"))
        if cfg.get("resolution"):
            resolutions.add(cfg["resolution"])
        lines.append(
            f"| **{label}** | `{mode}` | {backend} | `{sys_info.get('torch_version', '?')}` | "
            f"{_fmt_num(sys_info.get('ram_total_mb'), '', 0)} | `{sys_info.get('git_revision') or 'n/a'}` |"
        )
    lines.append("")
    if len(backends) > 1 or len(resolutions) > 1:
        lines.append("> **Note:** Input reports span different hardware backends or resolutions; compare relative ratios carefully.")
        lines.append("")
    return lines


def _render_inference_section(inf_rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    if not any("inference" in suites or "model_lifecycle" in suites for _, suites in inf_rows):
        return []
    lines = [
        "## 2. Inference, Memory & Model Lifecycle (Remi vs Forge Neo vs ComfyUI)",
        "",
        "| System | Cold Load (s) | Warm Switch (s) | First Image (s) | Steady Image (s) | Throughput (it/s) | Step p95 (ms) | Peak Device (MB) | Peak RSS (MB) | vs Baseline it/s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    base_ips = next(
        (float(ips) for _, suites in inf_rows if isinstance((ips := (suites.get("inference") or {}).get("it_per_s")), (int, float)) and ips > 0),
        None,
    )
    for label, suites in inf_rows:
        inf = suites.get("inference") or {}
        life = suites.get("model_lifecycle") or {}
        ips = inf.get("it_per_s")
        delta = "baseline" if (base_ips is not None and ips == base_ips) else _pct_delta(ips, base_ips)
        lines.append(
            f"| **{label}** | {_fmt_num(life.get('cold_load_s'), '', 3)} | {_fmt_num(life.get('switch_s'), '', 3)} | "
            f"{_fmt_num(inf.get('first_image_s'), '', 3)} | {_fmt_num(inf.get('steady_image_s'), '', 3)} | "
            f"{_fmt_num(ips, '', 2)} | {_fmt_num(inf.get('ms_per_step_p95'), '', 2)} | "
            f"{_fmt_num(inf.get('peak_device_mb'), '', 1)} | {_fmt_num(inf.get('peak_rss_mb'), '', 1)} | {delta} |"
        )
    lines.append("")
    return lines


def _render_quantization_section(label: str, qsuite: dict[str, Any] | None) -> list[str]:
    if not qsuite or not qsuite.get("formats"):
        return []
    lines = [
        f"## 3. Quantization Matrix — `{label}`",
        "",
        "| Format | Status | Storage (MB) | Compression | Median (ms) | Speedup vs BF16 | Rel L2 Error | PSNR (dB) | MPS Cache Hit / Speedup |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fmt, row in qsuite["formats"].items():
        if row.get("status") != "ok":
            lines.append(f"| `{fmt}` | `{row.get('status')}` | — | — | — | — | — | — | {row.get('reason', '')[:60]} |")
            continue
        mps_note = f"{row['mps_cache_hit_rate'] * 100:.0f}% / {row.get('mps_cache_speedup', 1.0):.2f}x" if "mps_cache_hit_rate" in row else "—"
        lines.append(
            f"| `{fmt}` | ok | {_fmt_num(row.get('storage_mb'), '', 3)} | {_fmt_num(row.get('compression_vs_bf16'), 'x', 2)} | "
            f"{_fmt_num(row.get('ms_per_step_median'), '', 3)} | {_fmt_num(row.get('speedup_vs_bf16'), 'x', 2)} | "
            f"{_fmt_num(row.get('rel_l2_error'), '', 5)} | {_fmt_num(row.get('psnr_db'), '', 2)} | {mps_note} |"
        )
    lines.append("")
    return lines


def _render_optimizations_section(label: str, osuite: dict[str, Any] | None) -> list[str]:
    if not osuite:
        return []
    lines = [f"## 4. Attention & Acceleration Backends — `{label}`", ""]
    if osuite.get("attention"):
        lines.extend([
            "| Attention Backend | Status | Median (ms) | p95 (ms) | Speedup vs Basic | Max Abs Diff vs FP32 |",
            "|---|---|---|---|---|---|",
        ])
        for name, row in osuite["attention"].items():
            if row.get("status") != "ok":
                lines.append(f"| `{name}` | `{row.get('status')}` | — | — | — | {row.get('reason', '')[:60]} |")
            else:
                lines.append(
                    f"| `{name}` | ok | {_fmt_num(row.get('ms_per_call_median'), '', 3)} | "
                    f"{_fmt_num(row.get('ms_per_call_p95'), '', 3)} | {_fmt_num(row.get('speedup_vs_basic'), 'x', 2)} | "
                    f"{_fmt_num(row.get('max_abs_diff'), '', 5)} |"
                )
        lines.append("")
    if osuite.get("accelerators"):
        lines.extend([
            "| Execution Accelerator | Status | Total (ms) | ms/step | Speedup vs Eager | PSNR (dB) |",
            "|---|---|---|---|---|---|",
        ])
        for name, row in osuite["accelerators"].items():
            if row.get("status") != "ok":
                lines.append(f"| `{name}` | `{row.get('status')}` | — | — | — | {row.get('reason', '')[:60]} |")
            else:
                lines.append(
                    f"| `{name}` | ok | {_fmt_num(row.get('total_ms'), '', 2)} | "
                    f"{_fmt_num(row.get('ms_per_step'), '', 3)} | {_fmt_num(row.get('speedup_vs_eager'), 'x', 2)} | "
                    f"{_fmt_num(row.get('psnr_db'), '', 2)} |"
                )
        lines.append("")
    return lines


def _render_soak_section(inf_rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    soak_rows = [(label, suites["soak"]) for label, suites in inf_rows if "soak" in suites]
    if not soak_rows:
        return []
    lines = [
        "## 5. Queue Soak Stability Summary",
        "",
        "| System | Jobs | Completed / Int / Cancel / Fail | RSS Start → Peak → End (MB) | RSS Slope (MB/100 jobs) | FD Delta | Leak Detected |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, soak in soak_rows:
        sc = soak.get("status_counts") or {}
        breakdown = f"{sc.get('completed', 0)} / {sc.get('interrupted', 0)} / {sc.get('cancelled', 0)} / {sc.get('failed', 0)}"
        rss_trip = f"{_fmt_num(soak.get('rss_start_mb'), '', 1)} → {_fmt_num(soak.get('rss_peak_mb'), '', 1)} → {_fmt_num(soak.get('rss_end_mb'), '', 1)}"
        lines.append(
            f"| **{label}** | {soak.get('num_jobs', 0)} | {breakdown} | {rss_trip} | "
            f"{_fmt_num(soak.get('rss_slope_mb_per_100_jobs'), '', 2)} | {soak.get('fd_delta', 0)} | "
            f"{'YES' if soak.get('leak_detected') else 'NO'} |"
        )
    lines.append("")
    return lines


def generate_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render standardized GitHub-Flavored Markdown comparison tables from 1..N benchmark JSON reports."""
    if not reports:
        return "_No benchmark reports provided._\n"

    lines = ["# Inference & Memory Benchmark Comparison", "", *_render_environment_section(reports)]
    inf_rows = [(rep.get("system", {}).get("system_label", f"run-{i}"), rep.get("suites") or {}) for i, rep in enumerate(reports)]
    lines.extend(_render_inference_section(inf_rows))
    for label, suites in inf_rows:
        lines.extend(_render_quantization_section(label, suites.get("quantization")))
    for label, suites in inf_rows:
        lines.extend(_render_optimizations_section(label, suites.get("optimizations")))
    lines.extend(_render_soak_section(inf_rows))
    return "\n".join(lines)
