"""Optional Apple Silicon MLX / ``mflux`` sidecar adapter implementing :class:`WorkerProtocol`.

Keeps zero PyTorch or Forge core imports: communicates with ``mflux`` (when
installed on Apple Silicon macOS) via an isolated command runner or injectable
test runner, writing outputs into the shared :class:`~remi.files.FileStore`
and returning standard :class:`WorkerResult` envelopes.
"""

from __future__ import annotations

import importlib.util
import math
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from remi.files import FileStore
from remi.worker.protocol import (
    JobEnvelope,
    PreviewCallback,
    ProgressCallback,
    WorkerCapabilities,
    WorkerHeartbeat,
    WorkerProgress,
    WorkerResult,
    _BaseWorker,
    _to_json_dict,
    terminate_process,
)

MLX_SUPPORTED_FAMILIES = ("flux",)
"""The sidecar only ever invokes ``mflux-generate --model schnell|dev`` (FLUX.1)."""
MLX_QUANT_FORMATS = ("4bit", "6bit", "8bit", "bf16")
DEFAULT_MLX_JOB_TIMEOUT = 3600.0


@dataclass(frozen=True)
class MlxEnvironment:
    available: bool
    platform_supported: bool
    mlx_version: str | None = None
    mflux_version: str | None = None
    unified_memory_mb: int | None = None
    supported_families: tuple[str, ...] = MLX_SUPPORTED_FAMILIES
    reason: str | None = None

    to_dict = _to_json_dict


def _unified_memory_mb() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int((pages * page_size) // (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        return None
    return None


def _pkg_version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:
        return "installed"


def detect_mlx_environment() -> MlxEnvironment:
    """Probe Apple Silicon + ``mlx`` / ``mflux`` availability safely without importing PyTorch."""

    is_apple_silicon = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    if not is_apple_silicon:
        return MlxEnvironment(False, False, reason="MLX sidecar requires Apple Silicon (macOS arm64)")
    mem_mb = _unified_memory_mb()
    mlx_ver, mflux_ver = _pkg_version("mlx"), _pkg_version("mflux")
    if mlx_ver is None:
        return MlxEnvironment(False, True, None, mflux_ver, mem_mb, reason="Python package 'mlx' is not installed (optional: pip install mlx mflux)")
    if shutil.which("mflux-generate") is None:
        # the runner shells the CLI: the package alone is not a usable sidecar
        return MlxEnvironment(False, True, mlx_ver, mflux_ver, mem_mb, reason="Command 'mflux-generate' is not on PATH (optional: pip install mflux)")
    return MlxEnvironment(True, True, mlx_ver, mflux_ver or "cli", mem_mb)


MlxRunner = Callable[[JobEnvelope, Path, ProgressCallback | None, threading.Event], dict[str, Any]]
"""``(envelope, output_path, on_progress, cancel_event) -> {"infotext"?: str, "model"?: str}``."""


def build_mflux_command(envelope: JobEnvelope, output_path: Path, *, quantize: int = 8) -> list[str]:
    """Translate a :class:`JobEnvelope` into an ``mflux-generate`` CLI invocation."""

    core = envelope.core or {}
    scripts = envelope.scripts or {}
    raw_sampler = scripts.get("sampler")
    sampler = raw_sampler if isinstance(raw_sampler, dict) else {}
    raw_seed = scripts.get("seed")
    seed_cfg = raw_seed if isinstance(raw_seed, dict) else {}

    prompt = str(core.get("prompt") or "")
    width = int(core.get("width") or 1024)
    height = int(core.get("height") or 1024)
    steps = int(sampler.get("steps") or core.get("steps") or 20)
    raw_seed = seed_cfg.get("seed")
    seed = -1 if raw_seed is None else int(raw_seed)
    raw_quant = envelope.meta.get("mlx_quantize")
    quant_val = quantize if raw_quant is None else int(raw_quant)
    model_name = str(envelope.model_checkpoint or envelope.meta.get("mlx_model") or "schnell")

    cmd = [
        shutil.which("mflux-generate") or "mflux-generate",
        f"--model={model_name}",  # one item: a model name starting with "-" is not read as an option
        f"--prompt={prompt}",  # one item: a prompt starting with "-" is not read as an option
        "--width",
        str(width),
        "--height",
        str(height),
        "--steps",
        str(steps),
        "--quantize",
        str(quant_val),
        "--output",
        str(output_path),
    ]
    if seed >= 0:
        cmd.extend(["--seed", str(seed)])
    return cmd


def _default_mflux_runner(
    envelope: JobEnvelope,
    output_path: Path,
    on_progress: ProgressCallback | None,
    cancel_event: threading.Event,
    *,
    timeout: float = DEFAULT_MLX_JOB_TIMEOUT,
) -> dict[str, Any]:
    cmd = build_mflux_command(envelope, output_path)
    if on_progress is not None:
        on_progress(WorkerProgress(job_id=envelope.job_id, seq=envelope.seq, step=0, steps=1, progress=0.05, text="MLX sidecar generating"))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    deadline = (time.monotonic() + max(0.0, float(timeout))) if math.isfinite(timeout) else None
    try:
        # communicate() reads both pipes while it waits (mflux's progress output would otherwise fill
        # one and block it); a timed-out call loses nothing and is simply called again
        while True:
            if cancel_event.is_set():
                terminate_process(proc, term_timeout=3.0, kill_timeout=2.0)
                raise InterruptedError("cancelled")
            if deadline is not None and time.monotonic() >= deadline:
                terminate_process(proc, term_timeout=3.0, kill_timeout=2.0)
                raise TimeoutError(f"mflux-generate timed out after {timeout:g}s")
            try:
                stdout_text, stderr_text = proc.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()
    if proc.returncode != 0:
        raise RuntimeError(f"mflux-generate failed (code={proc.returncode}): {(stderr_text or stdout_text).strip()[-300:]}")
    if on_progress is not None:
        on_progress(WorkerProgress(job_id=envelope.job_id, seq=envelope.seq, step=1, steps=1, progress=1.0, text="MLX sidecar done"))
    prompt = str(envelope.core.get("prompt") or "")
    return {"infotext": f"{prompt}\nBackend: MLX Sidecar, Model: {envelope.model_checkpoint or 'mflux'}"}


class MlxSidecarWorker(_BaseWorker):
    """Apple Silicon MLX / ``mflux`` sidecar implementing :class:`WorkerProtocol`."""

    def __init__(
        self,
        worker_id: str = "worker-mlx-0",
        *,
        env_probe: Callable[[], MlxEnvironment] = detect_mlx_environment,
        runner: MlxRunner | None = None,
    ) -> None:
        self._env_probe = env_probe
        self._runner = runner or _default_mflux_runner
        self._env = env_probe()
        now = time.time() if self._env.available else 0.0
        self._init_worker_state(
            worker_id,
            state="idle" if self._env.available else "unavailable",
            started_at=now,
            last_heartbeat=now or None,
        )
        self._cancel_event: threading.Event | None = None
        self._loaded_model: str | None = None

    def start(self) -> None:
        with self._lock:
            self._env = self._env_probe()
            if self._env.available:
                self._state = "idle"
                self._started_at = time.time()
                self._last_heartbeat = self._started_at
            else:
                self._state = "unavailable"

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()
            self._state = "stopped"
            self._current_job_id = None

    def restart(self) -> WorkerHeartbeat:
        with self._lock:
            self._restarts += 1
        self.stop()
        self.start()
        return self.status()

    def is_alive(self) -> bool:
        with self._lock:
            return self._state in ("idle", "busy")

    def capabilities(self) -> WorkerCapabilities:
        with self._lock:
            return WorkerCapabilities(
                backend="mlx-mflux",
                device="mlx",
                gpu_name="Apple Silicon MLX" if self._env.platform_supported else None,
                vram_total_mb=self._env.unified_memory_mb,
                vram_free_mb=None,  # unified system memory: the total is not a free reading
                supported_families=self._env.supported_families,
                loaded_model=self._loaded_model,
                quant_formats=MLX_QUANT_FORMATS,
            )

    def status(self) -> WorkerHeartbeat:
        with self._lock:
            alive = self._state in ("idle", "busy")
            return self._build_heartbeat(
                pid=os.getpid() if alive else None,
                state=self._state,
                capabilities=self.capabilities(),
                alive=alive,
            )

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if self._current_job_id == job_id and self._cancel_event is not None:
                self._cancel_event.set()
                return True
            return False

    def execute(
        self,
        envelope: JobEnvelope,
        *,
        on_progress: ProgressCallback | None = None,
        on_preview: PreviewCallback | None = None,
    ) -> WorkerResult:
        with self._lock:
            if self._state == "unavailable":
                return WorkerResult(
                    job_id=envelope.job_id,
                    status="failed",
                    error=self._env.reason or "MLX sidecar is unavailable on this machine",
                )
            if self._state == "stopped":
                return WorkerResult(
                    job_id=envelope.job_id,
                    status="failed",
                    error="MLX sidecar is stopped",
                )
            if self._state == "busy":
                return WorkerResult(
                    job_id=envelope.job_id,
                    status="failed",
                    error="MLX sidecar is busy",
                )
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev
            self._current_job_id = envelope.job_id
            self._state = "busy"

        try:
            with tempfile.TemporaryDirectory(prefix="remi-mlx-") as tmpdir:
                out_path = Path(tmpdir) / "output.png"
                info = self._runner(envelope, out_path, on_progress, cancel_ev) or {}
                if cancel_ev.is_set():
                    return WorkerResult(job_id=envelope.job_id, status="cancelled", error="Cancelled")
                if not out_path.is_file():
                    raise RuntimeError("MLX sidecar completed without writing output image")
                infotext = info.get("infotext") if isinstance(info, dict) else None
                outputs: list[dict[str, Any]] = []
                file_ids: list[str] = []
                warnings: list[dict[str, Any]] = []
                if envelope.file_store_root:
                    from PIL import Image

                    from remi.jobs.runner import JobResult, register_result_outputs

                    files = FileStore(envelope.file_store_root)
                    try:
                        with Image.open(out_path) as image:
                            image.load()
                            pixels = image.copy()
                        # Use the same save, index retry and warnings as Forge jobs.
                        report = register_result_outputs(files, envelope.job_id, envelope.tab, JobResult(images=[pixels], infotexts=[infotext or ""], info=infotext))
                        outputs = list(report.outputs)
                        file_ids = [output["id"] for output in outputs]
                        warnings = report.notes()
                        if report.error is not None:
                            self._finish_job("failed", job_id=envelope.job_id)
                            return WorkerResult(job_id=envelope.job_id, status="failed", error=report.error, warnings=warnings)
                    finally:
                        files.close()
                with self._lock:
                    if self._runner is not _default_mflux_runner:
                        # the real mflux-generate exits with the job: nothing stays loaded
                        self._loaded_model = envelope.model_checkpoint or info.get("model") or self._loaded_model
                    self._last_heartbeat = time.time()
                self._finish_job("completed", job_id=envelope.job_id)
                return WorkerResult(
                    job_id=envelope.job_id,
                    status="completed",
                    output_file_ids=file_ids,
                    outputs=outputs,
                    infotext=infotext,
                    warnings=warnings,
                )
        except InterruptedError:
            return WorkerResult(job_id=envelope.job_id, status="cancelled", error="Cancelled")
        except Exception as error:
            self._finish_job("failed", job_id=envelope.job_id)
            return WorkerResult(job_id=envelope.job_id, status="failed", error=f"{type(error).__name__}: {error}")
        finally:
            self._finish_job("cancelled", job_id=envelope.job_id)
            with self._lock:
                if self._cancel_event is cancel_ev:
                    self._cancel_event = None


__all__ = [
    "MLX_QUANT_FORMATS",
    "MLX_SUPPORTED_FAMILIES",
    "MlxEnvironment",
    "MlxRunner",
    "MlxSidecarWorker",
    "build_mflux_command",
    "detect_mlx_environment",
]
