"""IPC / JSON-lines protocol between the FastAPI control plane and inference workers.

All job payloads, progress ticks, preview frames, capabilities snapshots,
cancellation requests and results are pure JSON-serialisable structures using
shared :class:`~remi.files.FileStore` IDs (no cross-process PIL/tensor objects).
"""

from __future__ import annotations

import base64
import contextlib
import functools
import json
import math
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Literal, Protocol, get_args, get_origin, get_type_hints, runtime_checkable

from remi.realtime import FORMAT_JPEG, FORMAT_WEBP, PreviewFrame

PROTOCOL_VERSION = 1

WorkerState = Literal["starting", "idle", "busy", "restarting", "stopped", "error", "unavailable"]
WorkerBackend = Literal["inprocess", "forge-pytorch", "mlx-mflux"]
MessageType = Literal["run_job", "cancel", "skip", "stop_generating", "heartbeat", "ping", "pong", "progress", "preview", "result", "capabilities", "shutdown", "error"]


def _to_json_dict(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        val = getattr(obj, f.name)
        if isinstance(val, dict):
            out[f.name] = dict(val)
        elif isinstance(val, (list, tuple)):
            out[f.name] = list(val)
        else:
            out[f.name] = val
    return out


def _lit(value: Any, allowed: tuple[str, ...], default: str) -> Any:
    s = str(value) if value is not None else default
    return s if s in allowed else default


def _coerce_field(raw: Any, tp: Any, name: str, default: Any, lit_fallback: str | None) -> Any:
    origin, args = get_origin(tp), get_args(tp)
    if args and type(None) in args:
        return None if raw is None else _coerce_field(raw, next(a for a in args if a is not type(None)), name, default, lit_fallback)
    if origin is Literal:
        return _lit(raw, args, lit_fallback if lit_fallback is not None else (default if default is not MISSING else args[0]))
    if tp is str:
        return (str(default) if default is not MISSING and default else "") if (raw is None or (raw == "" and default not in (MISSING, ""))) else str(raw)
    if tp in (int, float):
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be {tp.__name__}")
        return tp(raw)
    if origin is dict or tp is dict:
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"{name} must be a mapping")
        return dict(raw)
    if origin in (list, tuple) or tp in (list, tuple):
        if raw is None:
            return [] if (origin is list or tp is list) else ()
        if not isinstance(raw, (list, tuple)):
            raise ValueError(f"{name} must be a sequence")
        if origin is list or tp is list:
            return list(raw)
        return tuple(str(x) for x in raw) if (args and args[0] is str) else tuple(raw)
    return raw


@functools.cache
def _dataclass_hints(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _from_json_dict(cls: Any, data: Mapping[str, Any], *, literal_fallbacks: Mapping[str, str] | None = None) -> Any:
    hints = _dataclass_hints(cls)
    fallbacks = literal_fallbacks or {}
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce_field(data[f.name], hints[f.name], f.name, f.default, fallbacks.get(f.name))
        elif f.default is MISSING and f.default_factory is MISSING:
            raise KeyError(f.name)
    return cls(**kwargs)


def terminate_process(
    proc: subprocess.Popen[Any] | None,
    *,
    graceful_timeout: float = 0.0,
    term_timeout: float = 2.0,
    kill_timeout: float = 2.0,
) -> None:
    """Wait (optionally), then escalate ``terminate()`` -> ``kill()`` with bounded waits."""

    if proc is None or proc.poll() is not None:
        return
    if graceful_timeout > 0:
        try:
            proc.wait(timeout=graceful_timeout)
            return
        except subprocess.TimeoutExpired:
            pass
    with contextlib.suppress(OSError):
        proc.terminate()
    try:
        proc.wait(timeout=term_timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=kill_timeout)


@dataclass(frozen=True)
class JobEnvelope:
    job_id: str
    seq: int = 0
    tab: str = "txt2img"
    core: dict[str, Any] = field(default_factory=dict)
    scripts: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    file_store_root: str = ""
    gpu_id: str | None = None
    model_checkpoint: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    user: str | None = None
    cancel_token: str | None = None

    to_dict = _to_json_dict
    from_dict = classmethod(_from_json_dict)


@dataclass(frozen=True)
class WorkerProgress:
    job_id: str
    seq: int = 0
    step: int = 0
    steps: int = 0
    job_no: int = 0
    job_count: int = 1
    progress: float = 0.0
    eta: float | None = None
    text: str | None = None

    to_dict = _to_json_dict
    from_dict = classmethod(_from_json_dict)


@dataclass(frozen=True)
class PreviewChunk:
    job_id: str
    seq: int = 0
    step: int = 0
    fmt: Literal["jpeg", "webp"] = "jpeg"
    data_b64: str = ""

    to_dict = _to_json_dict
    from_dict = classmethod(_from_json_dict)

    def to_preview_frame(self) -> PreviewFrame:
        fmt_code = FORMAT_JPEG if self.fmt == "jpeg" else FORMAT_WEBP
        raw = base64.b64decode(self.data_b64.encode("ascii")) if self.data_b64 else b""
        return PreviewFrame(fmt=fmt_code, job_seq=self.seq, step=self.step, data=raw)

    @classmethod
    def from_bytes(cls, job_id: str, seq: int, step: int, data: bytes, fmt: Literal["jpeg", "webp"] = "jpeg") -> PreviewChunk:
        return cls(job_id=job_id, seq=seq, step=step, fmt=fmt, data_b64=base64.b64encode(data).decode("ascii"))


@dataclass(frozen=True)
class WorkerResult:
    job_id: str
    status: Literal["completed", "failed", "interrupted", "cancelled"] = "completed"
    output_file_ids: list[str] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    infotext: str | None = None
    error: str | None = None
    errors: list[dict[str, Any]] | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)

    to_dict = _to_json_dict

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkerResult:
        return _from_json_dict(cls, data, literal_fallbacks={"status": "failed"})


@dataclass(frozen=True)
class WorkerCapabilities:
    backend: WorkerBackend = "inprocess"
    device: str = "cpu"
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    supported_families: tuple[str, ...] = ()
    loaded_model: str | None = None
    quant_formats: tuple[str, ...] = ()

    to_dict = _to_json_dict
    from_dict = classmethod(_from_json_dict)


@dataclass(frozen=True)
class WorkerHeartbeat:
    worker_id: str
    pid: int | None
    state: WorkerState
    uptime_s: float = 0.0
    current_job_id: str | None = None
    jobs_completed: int = 0
    jobs_failed: int = 0
    restarts: int = 0
    last_heartbeat: float | None = None
    capabilities: WorkerCapabilities = field(default_factory=WorkerCapabilities)

    def to_status_dict(self, iso: Callable[[float | None], str | None] | None = None) -> dict[str, Any]:
        hb_val = iso(self.last_heartbeat) if (iso is not None and self.last_heartbeat is not None) else self.last_heartbeat
        return {
            "worker_id": self.worker_id,
            "pid": self.pid,
            "state": self.state,
            **self.capabilities.to_dict(),
            "current_job_id": self.current_job_id,
            "jobs_completed": self.jobs_completed,
            "jobs_failed": self.jobs_failed,
            "restarts": self.restarts,
            "uptime_s": round(max(0.0, self.uptime_s), 2),
            "last_heartbeat": hb_val,
        }


@dataclass(frozen=True)
class WorkerMessage:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    protocol_version: int = PROTOCOL_VERSION
    timestamp: float = field(default_factory=time.time)

    to_dict = _to_json_dict


def encode_message(message: WorkerMessage) -> bytes:
    """Serialize a :class:`WorkerMessage` as a single UTF-8 JSON line."""

    return (json.dumps(message.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode_message(raw: str | bytes) -> WorkerMessage:
    """Parse a JSON line into a :class:`WorkerMessage`."""

    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    data = json.loads(text)
    if not isinstance(data, Mapping) or not isinstance(data.get("type"), str):
        raise ValueError("invalid worker message: missing 'type'")
    raw_version = data.get("protocol_version", PROTOCOL_VERSION)
    if isinstance(raw_version, bool):
        raise ValueError("invalid worker protocol version")
    try:
        version = int(raw_version)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid worker protocol version: {raw_version!r}") from error
    if version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported worker protocol version {version} (expected {PROTOCOL_VERSION})")
    payload = data.get("payload")
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise ValueError("worker message payload must be an object")
    raw_ts = data.get("timestamp", time.time())
    if isinstance(raw_ts, bool):
        raise ValueError("invalid worker message timestamp")
    try:
        ts = float(raw_ts)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid worker message timestamp: {raw_ts!r}") from error
    if not math.isfinite(ts):
        raise ValueError("worker message timestamp must be finite")
    return WorkerMessage(
        type=data["type"],
        payload=dict(payload),
        protocol_version=version,
        timestamp=ts,
    )


ProgressCallback = Callable[[WorkerProgress], None]
PreviewCallback = Callable[[PreviewChunk], None]


@runtime_checkable
class WorkerProtocol(Protocol):
    """Unified interface implemented by in-process, subprocess, and MLX sidecar workers."""

    worker_id: str

    def start(self) -> None: ...

    def stop(self, timeout: float = 5.0) -> None: ...

    def restart(self) -> WorkerHeartbeat: ...

    def is_alive(self) -> bool: ...

    def status(self) -> WorkerHeartbeat: ...

    def capabilities(self) -> WorkerCapabilities: ...

    def execute(
        self,
        envelope: JobEnvelope,
        *,
        on_progress: ProgressCallback | None = None,
        on_preview: PreviewCallback | None = None,
    ) -> WorkerResult: ...

    def cancel(self, job_id: str) -> bool: ...


class _BaseWorker:
    """Shared lock, counter, and heartbeat assembly for :class:`WorkerProtocol`
    implementations (:class:`InProcessWorker`, :class:`SubprocessWorker`,
    :class:`MlxSidecarWorker`)."""

    worker_id: str
    _lock: threading.RLock
    _state: WorkerState
    _started_at: float
    _last_heartbeat: float | None
    _current_job_id: str | None
    _jobs_completed: int
    _jobs_failed: int
    _restarts: int

    def _init_worker_state(
        self,
        worker_id: str,
        *,
        state: WorkerState = "stopped",
        started_at: float = 0.0,
        last_heartbeat: float | None = None,
    ) -> None:
        self.worker_id = worker_id
        self._lock = threading.RLock()
        self._state = state
        self._started_at = started_at
        self._last_heartbeat = last_heartbeat
        self._current_job_id = None
        self._jobs_completed = 0
        self._jobs_failed = 0
        self._restarts = 0

    def _finish_job(self, status: str, *, job_id: str | None = None) -> None:
        with self._lock:
            if job_id is None or self._current_job_id == job_id:
                self._current_job_id = None
                if self._state == "busy":
                    self._state = "idle"
            if status == "completed":
                self._jobs_completed += 1
            elif status == "failed":
                self._jobs_failed += 1

    def _build_heartbeat(
        self,
        *,
        pid: int | None,
        state: WorkerState,
        capabilities: WorkerCapabilities,
        alive: bool,
        last_heartbeat: float | None = None,
    ) -> WorkerHeartbeat:
        uptime = (time.time() - self._started_at) if (alive and self._started_at > 0) else 0.0
        return WorkerHeartbeat(
            worker_id=self.worker_id,
            pid=pid,
            state=state,
            uptime_s=uptime,
            current_job_id=self._current_job_id,
            jobs_completed=self._jobs_completed,
            jobs_failed=self._jobs_failed,
            restarts=self._restarts,
            last_heartbeat=self._last_heartbeat if last_heartbeat is None else last_heartbeat,
            capabilities=capabilities,
        )


__all__ = [
    "PROTOCOL_VERSION",
    "JobEnvelope",
    "MessageType",
    "PreviewCallback",
    "PreviewChunk",
    "ProgressCallback",
    "WorkerBackend",
    "WorkerCapabilities",
    "WorkerHeartbeat",
    "WorkerMessage",
    "WorkerProgress",
    "WorkerProtocol",
    "WorkerResult",
    "WorkerState",
    "_BaseWorker",
    "decode_message",
    "encode_message",
    "terminate_process",
]
