"""Real-checkpoint HTTP benchmark harness for Remi, Forge Neo, and ComfyUI servers."""

from __future__ import annotations

import base64
import io
import json
import statistics
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Loopback / direct HTTP without picking up desktop SOCKS/HTTP proxies.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

HttpJsonFn = Callable[..., Any]


def _http_json(method: str, url: str, body: Any = None, timeout: float = 600.0) -> Any:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read()
            ctype = resp.headers.get("content-type", "")
    except urllib.error.HTTPError as err:
        detail = err.read()[:1500].decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url}: HTTP {err.code}: {detail}") from None
    return json.loads(raw) if "json" in ctype else raw


def _decode_pil_image(payload: str | bytes):
    from PIL import Image

    raw = base64.b64decode(payload.split(",", 1)[-1]) if isinstance(payload, str) else payload
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


@dataclass
class RealBenchConfig:
    target: str
    base_url: str
    checkpoint: str
    second_checkpoint: str | None = None
    prompt: str = "masterpiece, best quality, 1girl, silver hair, blue eyes, cherry blossoms"
    negative_prompt: str = "worst quality, low quality"
    width: int = 768
    height: int = 768
    steps: int = 8
    cfg_scale: float = 1.0
    distilled_cfg_scale: float = 3.5
    sampler: str = "Euler"
    scheduler: str = "Simple"
    seed: int = 12345
    warmup_runs: int = 1
    runs: int = 3
    comfy_workflow: Path | None = None
    reference_image: Path | None = None
    timeout: float = 900.0


def _wait_remi_job(base_url: str, job_id: str, timeout: float, http_json: HttpJsonFn = _http_json) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = http_json("GET", f"{base_url}/api/v2/jobs/{job_id}", timeout=30.0)
        if job.get("status") not in ("queued", "running"):
            return job
        time.sleep(0.25)
    raise TimeoutError(f"Remi job {job_id} timed out after {timeout}s")


def _run_remi_once(cfg: RealBenchConfig, http_json: HttpJsonFn = _http_json) -> tuple[float, Any]:
    base = cfg.base_url.rstrip("/")
    body = {
        "tab": "txt2img",
        "core": {
            "prompt": cfg.prompt,
            "negative_prompt": cfg.negative_prompt,
            "width": cfg.width,
            "height": cfg.height,
            "cfg_scale": cfg.cfg_scale,
            "distilled_cfg_scale": cfg.distilled_cfg_scale,
            "batch_size": 1,
            "batch_count": 1,
        },
        "scripts": {
            "sampler": {"sampler_name": cfg.sampler, "scheduler": cfg.scheduler, "steps": cfg.steps},
            "seed": {"seed": cfg.seed},
        },
    }
    t0 = time.perf_counter()
    queued = http_json("POST", f"{base}/api/v2/jobs", body, timeout=60.0)
    job = _wait_remi_job(base, queued["job_id"], cfg.timeout, http_json=http_json)
    elapsed = time.perf_counter() - t0
    if job.get("status") != "completed" or not job.get("outputs"):
        raise RuntimeError(f"Remi job failed: {job.get('error') or job.get('status')}")
    raw = http_json("GET", f"{base}/api/v2/files/{job['outputs'][0]['id']}", timeout=60.0)
    return elapsed, _decode_pil_image(raw)


def _run_forge_neo_once(cfg: RealBenchConfig, http_json: HttpJsonFn = _http_json) -> tuple[float, Any]:
    base = cfg.base_url.rstrip("/")
    body = {
        "prompt": cfg.prompt,
        "negative_prompt": cfg.negative_prompt,
        "width": cfg.width,
        "height": cfg.height,
        "steps": cfg.steps,
        "cfg_scale": cfg.cfg_scale,
        "distilled_cfg_scale": cfg.distilled_cfg_scale,
        "sampler_name": cfg.sampler,
        "scheduler": cfg.scheduler,
        "seed": cfg.seed,
        "batch_size": 1,
        "n_iter": 1,
    }
    t0 = time.perf_counter()
    ans = http_json("POST", f"{base}/sdapi/v1/txt2img", body, timeout=cfg.timeout)
    elapsed = time.perf_counter() - t0
    return elapsed, _decode_pil_image(ans["images"][0])


def _run_comfyui_once(cfg: RealBenchConfig, http_json: HttpJsonFn = _http_json) -> tuple[float, Any]:
    if cfg.comfy_workflow is None or not cfg.comfy_workflow.is_file():
        raise ValueError("--comfy-workflow must point to a valid ComfyUI API prompt JSON file for target='comfyui'")
    base = cfg.base_url.rstrip("/")
    prompt_graph = json.loads(cfg.comfy_workflow.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    queued = http_json("POST", f"{base}/prompt", {"prompt": prompt_graph}, timeout=60.0)
    prompt_id = queued["prompt_id"]
    deadline = time.monotonic() + cfg.timeout
    history: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        res = http_json("GET", f"{base}/history/{prompt_id}", timeout=30.0)
        if prompt_id in res:
            history = res[prompt_id]
            break
        time.sleep(0.25)
    elapsed = time.perf_counter() - t0
    if history is None:
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {cfg.timeout}s")
    image = None
    for node_out in (history.get("outputs") or {}).values():
        images = node_out.get("images") or []
        if images:
            meta = images[0]
            qs = f"filename={meta['filename']}&subfolder={meta.get('subfolder', '')}&type={meta.get('type', 'output')}"
            raw = http_json("GET", f"{base}/view?{qs}", timeout=60.0)
            image = _decode_pil_image(raw)
            break
    return elapsed, image


def _benchmark_model_lifecycle(cfg: RealBenchConfig, base: str, target: str, http_json: HttpJsonFn) -> dict[str, Any] | None:
    if not (cfg.checkpoint and target in ("remi", "forge-neo")):
        return None
    opt_method, opt_path = ("PATCH", "/api/v2/options") if target == "remi" else ("POST", "/sdapi/v1/options")
    t0 = time.perf_counter()
    http_json(opt_method, f"{base}{opt_path}", {"sd_model_checkpoint": cfg.checkpoint}, timeout=cfg.timeout)
    cold_load_s = time.perf_counter() - t0
    switch_s: float | None = None
    if cfg.second_checkpoint:
        t0 = time.perf_counter()
        http_json(opt_method, f"{base}{opt_path}", {"sd_model_checkpoint": cfg.second_checkpoint}, timeout=cfg.timeout)
        sw1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        http_json(opt_method, f"{base}{opt_path}", {"sd_model_checkpoint": cfg.checkpoint}, timeout=cfg.timeout)
        sw2 = time.perf_counter() - t0
        switch_s = (sw1 + sw2) / 2.0
    return {
        "status": "ok",
        "checkpoint": cfg.checkpoint,
        "second_checkpoint": cfg.second_checkpoint,
        "cold_load_s": round(cold_load_s, 3),
        "switch_s": round(switch_s, 3) if switch_s is not None else None,
    }


def _query_remote_memory(base: str, target: str, http_json: HttpJsonFn) -> dict[str, float]:
    out: dict[str, float] = {}
    if target == "comfyui":
        try:
            stats = http_json("GET", f"{base}/system_stats", timeout=15.0)
            devs = stats.get("devices") or []
            if devs:
                vram_total = devs[0].get("vram_total", 0)
                vram_free = devs[0].get("vram_free", 0)
                out["peak_device_mb"] = round(max(0, vram_total - vram_free) / (1024 * 1024), 1)
        except Exception:
            pass
    elif target in ("remi", "forge-neo"):
        try:
            mem_info = http_json("GET", f"{base}/sdapi/v1/memory", timeout=15.0)
            ram = mem_info.get("ram") or {}
            if "used" in ram:
                out["peak_rss_mb"] = round(ram["used"] / (1024 * 1024), 1)
            cuda_m = mem_info.get("cuda") or {}
            alloc = (cuda_m.get("allocated") or {}).get("peak")
            if alloc:
                out["peak_device_mb"] = round(alloc / (1024 * 1024), 1)
        except Exception:
            pass
    return out


def run_real_checkpoint_benchmark(
    cfg: RealBenchConfig,
    *,
    http_json: HttpJsonFn = _http_json,
    percentile_fn: Callable[[list[float], float], float],
    fidelity_fn: Callable[[Any, Any], dict[str, float | None]],
) -> dict[str, Any]:
    """Execute standardized real-checkpoint load, switch, and steady-state runs against a live server."""
    base = cfg.base_url.rstrip("/")
    target = cfg.target.lower()
    suites: dict[str, Any] = {}

    lifecycle = _benchmark_model_lifecycle(cfg, base, target, http_json)
    if lifecycle is not None:
        suites["model_lifecycle"] = lifecycle

    runner = {"remi": _run_remi_once, "forge-neo": _run_forge_neo_once, "comfyui": _run_comfyui_once}[target]
    for _ in range(max(0, cfg.warmup_runs)):
        runner(cfg, http_json=http_json)

    durations_s: list[float] = []
    last_img = None
    for _ in range(max(1, cfg.runs)):
        dur, img = runner(cfg, http_json=http_json)
        durations_s.append(dur)
        last_img = img

    med_s = statistics.median(durations_s)
    steady_s = statistics.median(durations_s[1:]) if len(durations_s) > 1 else durations_s[0]
    it_per_s = cfg.steps / med_s if med_s > 0 else 0.0
    inf_entry: dict[str, Any] = {
        "status": "ok",
        "target": target,
        "checkpoint": cfg.checkpoint,
        "resolution": f"{cfg.width}x{cfg.height}",
        "steps": cfg.steps,
        "runs": len(durations_s),
        "first_image_s": round(durations_s[0], 3),
        "steady_image_s": round(steady_s, 3),
        "ms_per_step_median": round((med_s / max(1, cfg.steps)) * 1000.0, 2),
        "ms_per_step_p95": round((percentile_fn(durations_s, 95.0) / max(1, cfg.steps)) * 1000.0, 2),
        "it_per_s": round(it_per_s, 3),
    }

    if cfg.reference_image is not None and cfg.reference_image.is_file() and last_img is not None:
        from PIL import Image

        with Image.open(cfg.reference_image) as ref_img:
            ref_img.load()
            inf_entry["fidelity"] = fidelity_fn(last_img, ref_img)

    inf_entry.update(_query_remote_memory(base, target, http_json))
    suites["inference"] = inf_entry
    return suites
