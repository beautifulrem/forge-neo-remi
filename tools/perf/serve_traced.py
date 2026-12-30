"""Run ``launch.py`` with timing probes for the UI performance measurements.

    REMI_PERF_TRACE=/tmp/trace.jsonl python tools/perf/serve_traced.py --api --port 7861 ...

Arguments are passed to ``launch.py`` unchanged. The probes are installed by wrapping
functions when their modules are imported (no change to the server code) and append one
JSON object per line to ``$REMI_PERF_TRACE``; times are ``time.time()`` (the wall clock the
browser's ``Date.now()`` also reads on the same host):

- ``{"e": "step", "t", "step"}``: the sampler's step callback (``it/s``);
- ``{"e": "image", "t", "id"}``: a live preview image was assigned (``State.assign_current_image``);
- ``{"e": "frame", "t0", "t", "seq", "step", "id", "image_t", "bytes"}``: the preview encoder
  published a frame (``t0`` tick start, ``t`` when it was handed to the hubs, after encoding;
  ``image_t`` when its image was assigned);
- ``{"e": "job", "t", "phase"}``: ``State.begin`` / ``State.end``;
- ``{"e": "fan", "t", "clients"}``: the WebSocket hub sent a preview to ``clients`` clients
  (``browser.mjs`` warns when its page was not the only one);
- ``{"e": "ws", "t", "agent", "origin", "refused"}``: a WebSocket connection (User-Agent, Origin).

``REMI_PERF_WS_ONLY=HeadlessChrome`` refuses WebSocket connections whose User-Agent lacks that
text: another browser's open tab of the WebUI (it reconnects to the port it knew) would also
receive the previews and add its cost to the measured page's.

While the file ``$REMI_PERF_MUTE`` (default ``/tmp/remi-perf-mute``) exists, the WebSocket hub
acts as if no client were connected (no preview encoded, nothing sent).

``REMI_PERF_FAKE_SAMPLER=<blocks>`` replaces ``processing.process_images`` with a synthetic
sampler that loads no model: every step runs ``<blocks>`` DiT-like transformer blocks (1,024
tokens, width 2,048, fp16) on the GPU (MPS / CUDA, else CPU), then makes a live preview from the
"latent" as the real callback does (``.cpu()``, RGB, ``assign_current_image``). 28 blocks take
about 3 s per step on an M4 (Anima Turbo at 512×512: 3.1 s). It measures the UI's overhead on a
GPU-bound sampling loop without the model (``browser.mjs --only interleaved``); ``REMI_PERF_DIST``
serves another SPA build (to compare two frontends against the same server).

``REMI_PERF_STAGES=1`` also splits every ``process_images`` call into its stages (``STAGES``) and
emits ``{"e": "stages", "t", "total", "stages", "dit_steps", "peak_mb", "peak_reserved_mb",
"rss_peak_mb", "stage_peak_mb", "fp8_mode", "int8_backend", "rowwise_fallback_count"}``,
in seconds and MiB, and emits ``{"e": "reload", "t", "total", "stages", "peak_mb",
"peak_reserved_mb", "rss_peak_mb", "stage_peak_mb"}`` when ``forge_model_reload`` runs outside
``process_images`` (e.g. ``POST /api/v2/models/reload``). ``fp8_mode`` records the load-time
selected DiT FP8 execution mode / operation class (e.g. ``native_fp8`` or ``dequant_bf16``;
plain-FP8 layers with LoRA ``weight_function`` / ``bias_function`` patches still execute
dequantized without incrementing ``rowwise_fallback_count``, which counts ``_rowwise_fp8_linear``
``scaled_mm`` fallbacks). A stage's time leaves out the stages inside it (the VAE's decode without
the load it waited for), and ``other`` is what no stage covers. The GPU is synchronized around
every stage, so the queued work of one is not billed to the next. ``bench_models.py`` reads these
records.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_lock = threading.Lock()
_out = open(os.environ.get("REMI_PERF_TRACE", "/tmp/remi-perf-trace.jsonl"), "a", buffering=1)  # noqa: SIM115 - process lifetime
_images: dict[int, tuple[float, int]] = {}
"""assignment time and id of the live previews, by ``id_live_preview``"""


def emit(**record) -> None:
    line = json.dumps(record)
    with _lock:
        _out.write(line + "\n")


def _patch_shared_state(module) -> None:
    state_cls = module.State
    assign, begin, end = state_cls.assign_current_image, state_cls.begin, state_cls.end

    @functools.wraps(assign)
    def assign_current_image(self, image):
        # timed and keyed before the call: the encoder may publish the preview inside it (its
        # listener encodes small previews on this thread); assign increments id_live_preview
        now = time.time()
        _images.pop(self.id_live_preview + 1, None)  # the id restarts with every job: newest last
        _images[self.id_live_preview + 1] = (now, self.id_live_preview + 1)
        if len(_images) > 256:
            _images.pop(next(iter(_images)))
        assign(self, image)
        emit(e="image", t=now, id=self.id_live_preview)

    @functools.wraps(begin)
    def begin_(self, *args, **kwargs):
        emit(e="job", t=time.time(), phase="begin")
        return begin(self, *args, **kwargs)

    @functools.wraps(end)
    def end_(self, *args, **kwargs):
        emit(e="job", t=time.time(), phase="end")
        return end(self, *args, **kwargs)

    state_cls.assign_current_image, state_cls.begin, state_cls.end = assign_current_image, begin_, end_


def _patch_samplers(module) -> None:
    callback = module.Sampler.callback_state

    @functools.wraps(callback)
    def callback_state(self, d):
        emit(e="step", t=time.time(), step=int(d["i"]))
        return callback(self, d)

    module.Sampler.callback_state = callback_state


def _patch_realtime(module) -> None:
    tick, publish = module.PreviewEncoder.tick, module.EventBus.publish_frame
    local = threading.local()

    @functools.wraps(publish)
    def publish_frame(self, frame):
        local.frame, local.published = frame, time.time()
        return publish(self, frame)

    @functools.wraps(tick)
    def tick_(self, last):
        local.frame = None
        t0 = time.time()
        preview = getattr(self.state(), "id_live_preview", None)
        result = tick(self, last)
        frame = local.frame
        if frame is not None:
            image_t, image_id = _images.get(preview, (None, None))
            emit(e="frame", t0=t0, t=local.published, seq=frame.job_seq, step=frame.step, id=image_id, image_t=image_t, bytes=len(frame.data))
        return result

    module.PreviewEncoder.tick, module.EventBus.publish_frame = tick_, publish_frame


MUTE_FILE = os.path.abspath(os.environ.get("REMI_PERF_MUTE", "/tmp/remi-perf-mute"))  # before main() changes to the repo root


def _patch_ws(module) -> None:
    """While ``$REMI_PERF_MUTE`` exists the hub behaves as if no client were connected: no
    preview is encoded and nothing is sent (the overhead measurement toggles it mid-job)."""

    hub = module.Hub
    wants, fan_event, fan_frame = hub.wants_frames, hub._fan_event, hub._fan_frame

    def muted() -> bool:
        return os.path.exists(MUTE_FILE)

    hub.wants_frames = lambda self: False if muted() else wants(self)
    hub._fan_event = lambda self, event: None if muted() else fan_event(self, event)

    def fan_frame_(self, frame):
        if muted():
            return None
        # how many WebSocket clients get this preview: browser.mjs warns when the measuring
        # page is not the only one (another tab of the WebUI would add its cost to the page's)
        emit(e="fan", t=time.time(), clients=len(self.clients))
        return fan_frame(self, frame)

    hub._fan_frame = fan_frame_

    serve = hub.serve
    only = os.environ.get("REMI_PERF_WS_ONLY", "")

    @functools.wraps(serve)
    async def serve_(self, websocket):
        # every connection is recorded; with $REMI_PERF_WS_ONLY set, one whose User-Agent lacks it
        # (another browser's tab of the WebUI) is refused, so only the measuring page gets previews
        agent = websocket.headers.get("user-agent", "")
        refused = bool(only) and only not in agent
        emit(e="ws", t=time.time(), agent=agent[:200], origin=websocket.headers.get("origin", ""), refused=refused)
        if refused:
            await websocket.close(code=1008)
            return None
        return await serve(self, websocket)

    hub.serve = serve_


class _FakeSampler:
    """The synthetic sampling loop of ``REMI_PERF_FAKE_SAMPLER`` (weights shared by the blocks)."""

    TOKENS, WIDTH, MLP, HEADS = 1024, 2048, 8192, 16

    def __init__(self, blocks: int) -> None:
        import torch

        self.torch, self.blocks = torch, blocks
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type != "cpu" else torch.float32
        generator = torch.Generator(device="cpu").manual_seed(0)
        shapes = {"q": (self.WIDTH, self.WIDTH), "k": (self.WIDTH, self.WIDTH), "v": (self.WIDTH, self.WIDTH), "o": (self.WIDTH, self.WIDTH), "up": (self.WIDTH, self.MLP), "down": (self.MLP, self.WIDTH)}
        self.weights = {key: (torch.randn(*shape, generator=generator) * 0.02).to(self.device, dtype) for key, shape in shapes.items()}
        self.dtype = dtype

    def block(self, x):
        functional, w = self.torch.nn.functional, self.weights
        tokens, width, heads = self.TOKENS, self.WIDTH, self.HEADS
        h = functional.layer_norm(x, (width,))
        q, k, v = (h @ w[key] for key in ("q", "k", "v"))
        attention = functional.scaled_dot_product_attention(*(t.view(1, tokens, heads, width // heads).transpose(1, 2) for t in (q, k, v)))
        x = x + attention.transpose(1, 2).reshape(1, tokens, width) @ w["o"]
        h = functional.layer_norm(x, (width,))
        return x + functional.gelu(h @ w["up"]) @ w["down"]

    def __call__(self, p):
        import numpy as np
        from PIL import Image

        from modules import sd_models, shared

        torch, state = self.torch, shared.state
        # as after a real load: the selected checkpoint counts as loaded (no "model.loading" for the
        # whole job, which would keep the model bar's spinner turning)
        data = getattr(sd_models, "model_data", None)
        if getattr(data, "forge_loading_parameters", None):
            data.forge_hash = str(data.forge_loading_parameters)
        steps = max(1, int(getattr(p, "steps", 20) or 20))
        width, height = int(getattr(p, "width", 512) or 512), int(getattr(p, "height", 512) or 512)
        images = max(1, int(getattr(p, "n_iter", 1) or 1))  # batch count: images one after another
        state.job_count, state.job_no, state.sampling_steps = images, 0, steps
        side = max(8, min(width, height) // 8)  # a latent-sized preview, as the RGB approximation makes
        with torch.inference_mode():
            for job_no in range(images):
                if state.interrupted:
                    break
                state.job_no, state.sampling_step, state.skipped = job_no, 0, False
                x = torch.randn(1, self.TOKENS, self.WIDTH, device=self.device, dtype=self.dtype) * 0.1
                for step in range(steps):
                    if state.interrupted or state.skipped:
                        break
                    for _ in range(self.blocks):
                        x = self.block(x) * 0.5
                    # the k-diffusion callback: step counter, then the live preview (Sampler.callback_state)
                    emit(e="step", t=time.time(), step=step)
                    state.sampling_step = step
                    if shared.opts.live_previews_enable and shared.opts.show_progress_every_n_steps > 0:
                        grid = int(self.TOKENS**0.5)
                        pixels = x[0, : grid * grid, :3].float().reshape(grid, grid, 3)
                        pixels = ((pixels - pixels.amin()) / (pixels.amax() - pixels.amin() + 1e-6) * 255).to(torch.uint8).cpu().numpy()
                        state.assign_current_image(Image.fromarray(np.ascontiguousarray(pixels)).resize((side, side)))
                        state.current_image_sampling_step = step
        info = f"{getattr(p, 'prompt', '')}\nSteps: {steps}, Sampler: synthetic ({self.blocks} blocks), Seed: {getattr(p, 'seed', -1)}, Size: {width}x{height}"
        image = Image.new("RGB", (width, height), (96, 96, 128))
        from types import SimpleNamespace

        return SimpleNamespace(images=[image], infotexts=[info], info=info, index_of_first_image=0, extra_images=[], js=lambda: "{}")


def _import_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _rss_peak_mb() -> int | None:
    """Host process peak RSS in MiB (normalized from macOS bytes or Linux KiB)."""
    try:
        import resource
    except ImportError:
        return None
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(maxrss / 2**20)
    return round(maxrss / 1024)


def _sample_device_memory(torch_mod=None) -> tuple[int | None, int | None]:
    """Return ``(allocated_bytes, reserved_bytes)`` for CUDA, XPU, or MPS, else ``(None, None)``."""
    torch = _import_torch() if torch_mod is None else torch_mod
    if torch is None:
        return None, None
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        alloc_fn = getattr(cuda, "max_memory_allocated", None)
        res_fn = getattr(cuda, "max_memory_reserved", None)
        return (alloc_fn() if callable(alloc_fn) else None), (res_fn() if callable(res_fn) else None)
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and callable(getattr(xpu, "is_available", None)) and xpu.is_available():
        alloc_fn = getattr(xpu, "max_memory_allocated", None)
        res_fn = getattr(xpu, "max_memory_reserved", None)
        return (alloc_fn() if callable(alloc_fn) else None), (res_fn() if callable(res_fn) else None)
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and callable(getattr(mps_backend, "is_available", None)) and mps_backend.is_available():
        mps = getattr(torch, "mps", None)
        alloc_fn = getattr(mps, "current_allocated_memory", None)
        res_fn = getattr(mps, "driver_allocated_memory", None)
        return (alloc_fn() if callable(alloc_fn) else None), (res_fn() if callable(res_fn) else None)
    return None, None


def _reset_device_peak_memory(torch_mod=None) -> None:
    """Reset peak memory counters on CUDA/XPU when supported (no-op on MPS/CPU)."""
    torch = _import_torch() if torch_mod is None else torch_mod
    if torch is None:
        return
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        reset_fn = getattr(cuda, "reset_peak_memory_stats", None)
        if callable(reset_fn):
            reset_fn()
        return
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and callable(getattr(xpu, "is_available", None)) and xpu.is_available():
        reset_fn = getattr(xpu, "reset_peak_memory_stats", None)
        if callable(reset_fn):
            reset_fn()


def sample_memory(torch_mod=None) -> dict[str, int | None]:
    """Sample device allocated/reserved memory and host RSS peak in MiB across CUDA, XPU, MPS, and CPU."""
    alloc, reserved = _sample_device_memory(torch_mod)
    return {
        "peak_mb": round(alloc / 2**20) if alloc is not None else None,
        "peak_reserved_mb": round(reserved / 2**20) if reserved is not None else None,
        "rss_peak_mb": _rss_peak_mb(),
    }


class StageClock:
    """Seconds and peak memory per stage of one ``process_images`` or ``forge_model_reload`` call."""

    def __init__(self) -> None:
        self.open: list[list] = []  # [start, seconds spent in nested stages, peak_alloc_bytes]
        self.reset()

    def reset(self) -> None:
        self.stages: dict[str, float] = {}
        self.dit_steps: list[float] = []
        self.stage_peak_mb: dict[str, int] = {}
        self._scope_peak_alloc: int | None = None
        self._scope_peak_reserved: int | None = None

    def _record_memory_sample(self) -> tuple[int | None, int | None]:
        alloc, reserved = _sample_device_memory()
        if alloc is not None:
            self._scope_peak_alloc = alloc if self._scope_peak_alloc is None else max(self._scope_peak_alloc, alloc)
            if self.open:
                cur = self.open[-1][2]
                self.open[-1][2] = alloc if cur is None else max(cur, alloc)
        if reserved is not None:
            self._scope_peak_reserved = reserved if self._scope_peak_reserved is None else max(self._scope_peak_reserved, reserved)
        return alloc, reserved

    def begin_scope(self) -> None:
        _reset_device_peak_memory()
        self._record_memory_sample()

    def end_scope(self) -> dict[str, int | None]:
        self._record_memory_sample()
        return {
            "peak_mb": round(self._scope_peak_alloc / 2**20) if self._scope_peak_alloc is not None else None,
            "peak_reserved_mb": round(self._scope_peak_reserved / 2**20) if self._scope_peak_reserved is not None else None,
            "rss_peak_mb": _rss_peak_mb(),
        }

    @staticmethod
    def now() -> float:
        torch = _import_torch()
        if torch is not None:
            cuda = getattr(torch, "cuda", None)
            xpu = getattr(torch, "xpu", None)
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
                sync = getattr(cuda, "synchronize", None)
                if callable(sync):
                    sync()
            elif xpu is not None and callable(getattr(xpu, "is_available", None)) and xpu.is_available():
                sync = getattr(xpu, "synchronize", None)
                if callable(sync):
                    sync()
            elif mps_backend is not None and callable(getattr(mps_backend, "is_available", None)) and mps_backend.is_available():
                mps = getattr(torch, "mps", None)
                sync = getattr(mps, "synchronize", None)
                if callable(sync):
                    sync()
        return time.perf_counter()

    def wrap(self, name: str, fn):
        @functools.wraps(fn)
        def timed(*args, **kwargs):
            self._record_memory_sample()
            _reset_device_peak_memory()
            start = self.now()
            start_alloc, start_reserved = _sample_device_memory()
            if start_alloc is not None:
                self._scope_peak_alloc = start_alloc if self._scope_peak_alloc is None else max(self._scope_peak_alloc, start_alloc)
            if start_reserved is not None:
                self._scope_peak_reserved = start_reserved if self._scope_peak_reserved is None else max(self._scope_peak_reserved, start_reserved)
            entry: list = [start, 0.0, start_alloc]
            self.open.append(entry)
            try:
                return fn(*args, **kwargs)
            finally:
                spent = self.now() - entry[0]
                self._record_memory_sample()
                self.open.pop()
                stage_peak = entry[2]
                if self.open:
                    self.open[-1][1] += spent
                    if stage_peak is not None:
                        parent_peak = self.open[-1][2]
                        self.open[-1][2] = stage_peak if parent_peak is None else max(parent_peak, stage_peak)
                self.stages[name] = self.stages.get(name, 0.0) + spent - entry[1]
                if name == "dit":
                    self.dit_steps.append(round(spent - entry[1], 5))
                if name != "other" and stage_peak is not None:
                    peak_mb = round(stage_peak / 2**20)
                    prev = self.stage_peak_mb.get(name)
                    self.stage_peak_mb[name] = peak_mb if prev is None else max(prev, peak_mb)
                _reset_device_peak_memory()

        return timed


_clock = StageClock()

STAGES = {
    "backend.memory_management": (("load", "load_models_gpu"),),
    "backend.nn.anima_quant": (("quantize_on_load", "quantize_on_load"),),
    "backend.patcher.vae": (("vae_encode", "VAE.encode"), ("vae_encode", "VAE.encode_tiled"), ("vae_decode", "VAE.decode"), ("vae_decode", "VAE.decode_tiled")),
    "modules.images": (("save", "save_image"),),
    "modules.processing": (("text", "StableDiffusionProcessing.setup_conds"), ("text", "StableDiffusionProcessingTxt2Img.calculate_hr_conds")),
    "modules.sd_models": (("load", "forge_model_reload"),),
    "modules.sd_samplers_cfg_denoiser": (("dit", "sampling_function"),),
    "modules.upscaler": (("upscale", "Upscaler.upscale"),),
}
"""The timed functions, by the module whose name for them the callers use."""


def _fp8_trace_snapshot() -> dict:
    quant_ops = sys.modules.get("backend.quant_ops")
    if quant_ops is None or not hasattr(quant_ops, "get_fp8_telemetry"):
        return {"fp8_mode": None, "int8_backend": None, "rowwise_fallback_total": 0}
    telemetry = quant_ops.get_fp8_telemetry()
    return {
        "fp8_mode": telemetry.get("fp8_mode"),
        "int8_backend": telemetry.get("int8_backend"),
        "rowwise_fallback_total": int(telemetry.get("rowwise_fallback_total", telemetry.get("rowwise_fallback_count", 0))),
    }


def _wrap_top_level_reload(fn):
    timed_reload = _clock.wrap("load", fn)

    @functools.wraps(fn)
    def forge_model_reload(*args, **kwargs):
        if _clock.open:  # reload triggered inside an active process_images() request
            return timed_reload(*args, **kwargs)
        _clock.reset()
        _clock.begin_scope()
        try:
            return timed_reload(*args, **kwargs)
        finally:
            mem = _clock.end_scope()
            stages = {stage_name: round(seconds, 4) for stage_name, seconds in _clock.stages.items()}
            emit(
                e="reload",
                t=time.time(),
                total=round(sum(stages.values()), 4),
                stages=stages,
                peak_mb=mem["peak_mb"],
                peak_reserved_mb=mem["peak_reserved_mb"],
                rss_peak_mb=mem["rss_peak_mb"],
                stage_peak_mb=dict(_clock.stage_peak_mb),
            )

    return forge_model_reload


def _patch_stages(module) -> None:
    for name, path in STAGES[module.__name__]:
        *parents, attribute = path.split(".")
        owner = functools.reduce(getattr, parents, module)
        original = getattr(owner, attribute)
        if module.__name__ == "modules.sd_models" and path == "forge_model_reload":
            setattr(owner, attribute, _wrap_top_level_reload(original))
        else:
            setattr(owner, attribute, _clock.wrap(name, original))
    if module.__name__ != "modules.processing":
        return
    timed = _clock.wrap("other", module.process_images)

    @functools.wraps(timed)
    def process_images(p):
        if _clock.open:  # ADetailer's passes belong to the request that runs them
            return timed(p)
        _clock.reset()
        _clock.begin_scope()
        before_fallbacks = _fp8_trace_snapshot()["rowwise_fallback_total"]
        try:
            return timed(p)
        finally:
            mem = _clock.end_scope()
            stages = {name: round(seconds, 4) for name, seconds in _clock.stages.items()}
            after_fp8 = _fp8_trace_snapshot()
            rowwise_fallbacks = after_fp8["rowwise_fallback_total"] - before_fallbacks
            emit(
                e="stages",
                t=time.time(),
                total=round(sum(stages.values()), 4),
                stages=stages,
                dit_steps=_clock.dit_steps,
                peak_mb=mem["peak_mb"],
                peak_reserved_mb=mem["peak_reserved_mb"],
                rss_peak_mb=mem["rss_peak_mb"],
                stage_peak_mb=dict(_clock.stage_peak_mb),
                fp8_mode=after_fp8["fp8_mode"],
                int8_backend=after_fp8["int8_backend"],
                rowwise_fallback_count=rowwise_fallbacks,
            )

    module.process_images = process_images


def _patch_processing(module) -> None:
    blocks = os.environ.get("REMI_PERF_FAKE_SAMPLER")
    if not blocks:
        return
    sampler = None

    def process_images(p):
        nonlocal sampler
        if sampler is None:
            sampler = _FakeSampler(int(blocks))
        return sampler(p)

    module.process_images = process_images


def _patch_spa(module) -> None:
    dist = os.environ.get("REMI_PERF_DIST")
    if dist:
        module.DIST = Path(dist).resolve()


PATCHES = {
    "modules.shared_state": [_patch_shared_state],
    "modules.sd_samplers_common": [_patch_samplers],
    "modules.processing": [_patch_processing],
    "remi.realtime": [_patch_realtime],
    "remi.server.ws": [_patch_ws],
    "remi.server.spa": [_patch_spa],
}
if os.environ.get("REMI_PERF_STAGES") == "1":
    for _name in STAGES:
        PATCHES.setdefault(_name, []).append(_patch_stages)


class _PostImport(importlib.abc.MetaPathFinder):
    """Runs a patch right after its module is executed."""

    def find_spec(self, name, path, target=None):
        if name not in PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            for patch in PATCHES[name]:
                patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


def main() -> None:
    sys.meta_path.insert(0, _PostImport())
    emit(e="process", t=time.time(), argv=sys.argv[1:])
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.argv = [str(ROOT / "launch.py"), *sys.argv[1:]]
    runpy.run_path(str(ROOT / "launch.py"), run_name="__main__")


if __name__ == "__main__":
    main()
