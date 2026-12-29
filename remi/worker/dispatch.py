"""Dispatch of claimed queue jobs to worker-pool children (``remi/worker/dispatch.py``).

:class:`QueueDispatch` is the bridge between :class:`~remi.jobs.queue.JobQueue`
and a :class:`~remi.worker.pool.WorkerPool`: the queue calls
:meth:`QueueDispatch.external` when it claims a job, prepares the
:class:`~remi.worker.protocol.JobEnvelope` under the generation lock (the
immutable ``shared.opts.data`` snapshot lives in it — secrets filtered out),
and executes IPC outside every lock. Worker children start lazily on the
first job so ``--worker-process`` does not double the startup cost of a
server that never runs one.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from remi.worker.mlx_sidecar import MlxSidecarWorker
from remi.worker.protocol import JobEnvelope, PreviewChunk, WorkerProgress, WorkerResult
from remi.worker.subprocess_worker import SubprocessWorker

if TYPE_CHECKING:
    from remi.files import FileStore
    from remi.jobs.store import Job
    from remi.realtime import EventBus
    from remi.worker.pool import WorkerPool

log = logging.getLogger(__name__)

_SENSITIVE_TAGS = ("auth", "secret", "password", "credential", "apikey", "api_key", "ngrok", "proxy", "cookie", "session")
"""option names carrying any of these never leave the process in a job envelope"""
_SENSITIVE_SUFFIXES = ("_token", "_tokens", "_key", "_keys", "_secret", "_passwd", "_url", "_urls")
"""names ending like a credential (``huggingface_token``) are secrets; a plain
occurrence is not — ``token_merging_ratio`` is an inference option, not a key."""
_SENSITIVE_EXACT = ("token", "key", "secret", "authorization", "bearer")


def _sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _SENSITIVE_EXACT or lowered.endswith(_SENSITIVE_SUFFIXES) or any(tag in lowered for tag in _SENSITIVE_TAGS)


def _scrub(value: Any) -> Any:
    """Drop sensitive keys nested inside a setting's map (recursively)."""

    if isinstance(value, dict):
        return {str(k): _scrub(v) for k, v in value.items() if not _sensitive_key(str(k))}
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    return value


def settings_snapshot(data: Any) -> dict[str, Any]:
    """An immutable deep JSON copy of ``shared.opts.data`` minus secrets —
    nested maps are scrubbed too, values that JSON cannot carry are dropped,
    and nothing in the snapshot aliases the live options (``{}`` without opts)."""

    if not isinstance(data, dict):
        return {}
    snapshot: dict[str, Any] = {}
    for key, value in data.items():
        if _sensitive_key(str(key)):
            continue
        try:
            copied = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            continue  # not JSON-serializable: the IPC cannot carry it
        snapshot[str(key)] = _scrub(copied)
    return snapshot


@dataclass
class _JobState:
    """One in-flight remote job: the worker that took it (for cancel), its
    last progress (for ``GET /jobs``), and flags shared with the loop."""

    job_id: str
    backend: str = ""
    worker: Any = None
    progress: WorkerProgress | None = None
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    stop_generating_requested: threading.Event = field(default_factory=threading.Event)
    skip_requested: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    delivering: bool = False


class QueueDispatch:
    """Runs claimed jobs on :class:`WorkerPool` workers (subprocess / MLX sidecar)."""

    ACQUIRE_TIMEOUT = 30.0
    """How long a claimed job waits for a busy worker before it fails."""

    def __init__(self, pool: WorkerPool, files: FileStore, bus: EventBus) -> None:
        self.pool = pool
        self.files = files
        self.bus = bus
        self._lock = threading.Lock()
        """guards :attr:`_states`; never held across IPC or worker.start()"""
        self._start_lock = threading.Lock()
        """serializes lazy worker starts (one Forge child boots at a time)"""
        self._states: dict[str, _JobState] = {}
        self._stopped = False
        """set by :meth:`shutdown`; :meth:`start` clears it for a services restart"""

    @property
    def width(self) -> int:
        """Jobs running at once: one per subprocess worker (>=1)."""

        return max(1, sum(1 for worker in self.pool.workers() if isinstance(worker, SubprocessWorker)))

    def external(self, job: Job) -> bool:
        """Whether ``job`` must run on a worker rather than the in-process executor."""

        return self.pool.mode != "inprocess" or bool((job.meta or {}).get("mlx_model"))

    def mlx_available(self) -> bool:
        """Whether a usable MLX sidecar is registered (submission gate → 409)."""

        return any(isinstance(worker, MlxSidecarWorker) and worker.status().state not in ("unavailable", "stopped") for worker in self.pool.workers())

    def claim(self, job: Job) -> None:
        """Accept signals as soon as the queue exposes a running job, even before prepare()."""
        self._state_for(job.id, "mlx-mflux" if (job.meta or {}).get("mlx_model") else "forge-pytorch")

    def _state_for(self, job_id: str, backend: str) -> _JobState:
        with self._lock:
            state = self._states.get(job_id)
            if state is None:
                state = self._states[job_id] = _JobState(job_id=job_id, backend=backend)
            return state

    def release(self, job_id: str) -> None:
        """End signal delivery, including when the job stopped before execute()."""
        with self._lock:
            state = self._states.pop(job_id, None)
            if state is not None:
                state.done.set()

    def prepare(self, job: Job) -> JobEnvelope:
        """The job's immutable IPC payload; called under the generation lock."""

        mlx_model = (job.meta or {}).get("mlx_model")
        settings = {} if mlx_model else self._settings_snapshot()
        checkpoint: str | None
        if mlx_model:
            checkpoint = str(mlx_model)
        else:
            selected = settings.get("sd_model_checkpoint")
            checkpoint = str(selected) if selected else None
        return JobEnvelope(
            job_id=job.id,
            seq=job.seq,
            tab=job.tab,
            core=dict(job.core or {}),
            scripts=dict(job.scripts or {}),
            meta=dict(job.meta or {}),
            file_store_root=str(self.files.root),
            model_checkpoint=checkpoint,
            settings=settings,
            user=job.user,
        )

    def _settings_snapshot(self) -> dict[str, Any]:
        import sys

        shared = sys.modules.get("modules.shared")
        opts = getattr(shared, "opts", None) if shared is not None else None
        if opts is None:
            return {}

        def snapshot() -> dict[str, Any]:
            data = dict(getattr(opts, "data", None) or {})
            labels = getattr(opts, "data_labels", None)
            if isinstance(labels, dict) and labels:
                # registered inference options only: stray keys set outside the
                # registry (extensions, internals) do not ride the IPC envelope
                data = {key: value for key, value in data.items() if key in labels}
            return settings_snapshot(data)

        lock = getattr(opts, "_lock", None)
        if lock is not None:
            # the read and the deep copy share the options lock: a nested map
            # must not mutate under json.dumps either
            with lock:
                return snapshot()
        return snapshot()

    def execute(self, job: Job, envelope: JobEnvelope, *, cancelled: Callable[[], bool] | None = None) -> WorkerResult:
        """Acquire a worker and run the job to its result (may take minutes).
        ``cancelled`` reads the queue's signal buckets (a stop/interrupt that
        landed while the job still waited for the lock). It is checked at
        every checkpoint along with the job's own cancel flag."""

        mlx = bool(envelope.meta.get("mlx_model"))
        backend = "mlx-mflux" if mlx else "forge-pytorch"
        state = self._state_for(job.id, backend)

        def on_progress(prog: WorkerProgress) -> None:
            if prog.job_id != job.id or prog.seq != envelope.seq:
                return
            state.progress = prog
            self.bus.publish("job.progress", tab=job.tab, **prog.to_dict())

        def on_preview(chunk: PreviewChunk) -> None:
            if chunk.job_id != job.id or chunk.seq != envelope.seq:
                return
            self.bus.publish_frame(chunk.to_preview_frame())

        def stopped_now() -> bool:
            return state.cancel_requested.is_set() or (cancelled is not None and cancelled())

        def cancel_result() -> WorkerResult:
            return WorkerResult(job_id=job.id, status="cancelled", error=None)

        try:
            if stopped_now():  # signalled before any of this ran
                return cancel_result()
            if self._stopped:
                return WorkerResult(job_id=job.id, status="failed", error="worker dispatch is shut down")
            try:
                self._ensure_started(backend)
            except Exception as error:
                return WorkerResult(job_id=job.id, status="failed", error=f"the {backend} worker did not start: {error}")
            if stopped_now():  # the cancel landed while the worker booted
                return cancel_result()
            if mlx and not self.mlx_available():
                return WorkerResult(job_id=job.id, status="failed", error="the MLX sidecar worker is unavailable")
            worker = self.pool.acquire_worker(
                preferred_model=envelope.model_checkpoint,
                preferred_backend=backend,
                model_family="flux" if mlx else None,
                timeout=self.ACQUIRE_TIMEOUT,
            )
            if worker is None:
                return WorkerResult(job_id=job.id, status="failed", error=f"no eligible {backend} worker is available")
            state.worker = worker
            try:
                if stopped_now():  # the cancel landed while waiting for the worker
                    return cancel_result()
                env = replace(envelope, gpu_id=getattr(worker, "gpu_id", None))
                result = worker.execute(env, on_progress=on_progress, on_preview=on_preview)
            finally:
                self.pool.release_worker(worker.worker_id)
                state.worker = None
            return self._checked_result(job, result)
        finally:
            self.release(job.id)

    def _ensure_started(self, backend: str) -> None:
        """Start the backend's workers that are not up yet (lazy worker start);
        serialized so two first jobs do not boot two Forge children together.
        A shutdown during a boot leaves no new child behind."""

        with self._start_lock:
            for worker in self.pool.workers():
                if self._stopped:
                    raise RuntimeError("worker dispatch is shut down")
                if worker.capabilities().backend != backend or worker.is_alive():
                    continue
                worker.start()
                if self._stopped:
                    # a shutdown raced this boot: the fresh child does not stay behind
                    with contextlib.suppress(Exception):
                        worker.stop()
                    raise RuntimeError("worker dispatch is shut down")

    def start(self) -> None:
        """Re-arm after a services restart cleared the pool's children: the
        stopped flag lifts and a sidecar ``stop`` left down re-probes."""

        self._stopped = False
        for worker in self.pool.workers():
            if isinstance(worker, MlxSidecarWorker) and worker.status().state == "stopped":
                worker.start()

    def _ensure_delivery_thread(self, state: _JobState) -> None:
        """Start at most one daemon delivery thread per job to flush pending
        ``cancel``, ``stop_generating``, and ``skip`` flags once the worker has
        taken the job — never expires during lazy startup or acquisition."""

        with self._lock:
            if state.delivering or state.done.is_set():
                return
            state.delivering = True

        def deliver() -> None:
            released = False
            try:
                while not state.done.is_set():
                    w = state.worker
                    if state.cancel_requested.is_set():
                        state.stop_generating_requested.clear()
                        state.skip_requested.clear()
                        if w is not None and w.cancel(state.job_id):
                            return
                    else:
                        if state.stop_generating_requested.is_set() and w is not None:
                            fn = getattr(w, "stop_generating", None)
                            if not callable(fn):
                                state.stop_generating_requested.clear()
                                state.cancel_requested.set()
                                continue
                            if fn(state.job_id):
                                state.stop_generating_requested.clear()
                        if state.skip_requested.is_set() and w is not None:
                            fn = getattr(w, "skip", None)
                            if not callable(fn) or fn(state.job_id):
                                state.skip_requested.clear()
                    with self._lock:
                        if (
                            not state.cancel_requested.is_set()
                            and not state.stop_generating_requested.is_set()
                            and not state.skip_requested.is_set()
                        ):
                            state.delivering = False
                            released = True
                            return
                    state.done.wait(0.02)
            finally:
                # Once released under the lock a newer delivery thread may already own the flag.
                if not released:
                    with self._lock:
                        state.delivering = False

        threading.Thread(target=deliver, name=f"dispatch-signals-{state.job_id}", daemon=True).start()

    def _deliver_signal(
        self,
        job_id: str,
        method: str,
        *,
        fallback_cancel: bool = False,
        mark_cancel: bool = False,
    ) -> bool:
        with self._lock:
            state = self._states.get(job_id)
        if state is None or state.done.is_set():
            return False
        if mark_cancel:
            state.cancel_requested.set()
            state.stop_generating_requested.clear()
            state.skip_requested.clear()
        elif state.cancel_requested.is_set():
            return fallback_cancel  # cancel supersedes stop_generating; a cancelled job cannot be skipped
        worker = state.worker
        if worker is not None:
            fn = getattr(worker, method, None)
            if not callable(fn):
                return self.cancel(job_id) if fallback_cancel else False
            if fn(job_id):
                return True
        elif mark_cancel:
            return True  # flagged: execute's checkpoints end it even with no line to write
        elif not any(callable(getattr(w, method, None)) for w in self.pool.workers() if w.capabilities().backend == state.backend):
            return self.cancel(job_id) if fallback_cancel else False

        if method == "stop_generating":
            state.stop_generating_requested.set()
        elif method == "skip":
            state.skip_requested.set()
        self._ensure_delivery_thread(state)
        return True

    def cancel(self, job_id: str) -> bool:
        """Cancel the running remote job — never blocks: the flag alone ends
        the job at the next checkpoint, and the worker's cancel line can only
        be written after its run_job line, so a small retry thread covers the
        narrow window where the worker is assigned but its job is not on it
        yet (or the worker is still booting)."""

        return self._deliver_signal(job_id, "cancel", mark_cancel=True)

    def skip(self, job_id: str) -> bool:
        """Skip the current batch iteration of the running remote job — never
        blocks; returns ``False`` when the job is not active or its worker
        backend does not support skip (e.g. MLX sidecar)."""

        return self._deliver_signal(job_id, "skip")

    def stop_generating(self, job_id: str) -> bool:
        """Ask the running remote job's worker to stop after the current batch
        iteration — never blocks; falls back to :meth:`cancel` when the worker
        does not implement ``stop_generating``."""

        return self._deliver_signal(job_id, "stop_generating", fallback_cancel=True)

    def progress(self, job_id: str) -> WorkerProgress | None:
        """The job's last worker progress tick (``GET /jobs`` of a remote job)."""

        with self._lock:
            state = self._states.get(job_id)
        return state.progress if state is not None else None

    def _checked_result(self, job: Job, result: WorkerResult) -> WorkerResult:
        """Truth check before the queue persists a result: the id must be the
        job's, and every claimed output must be a real ``output`` record of
        *this* job whose file is on disk (the child owns registration; the
        parent never resaves). ``output_file_ids`` given without ``outputs``
        is normalized into output entries from the stored records."""

        if result.job_id != job.id:
            return WorkerResult(job_id=job.id, status="failed", error=f"worker returned a result for another job ({result.job_id})")

        def fail(error: str) -> WorkerResult:
            return WorkerResult(job_id=job.id, status="failed", error=error)

        ids: list[str] = []
        for output in result.outputs or []:
            if not isinstance(output, dict) or not output.get("id"):
                return fail("worker returned a malformed output entry")
            ids.append(str(output["id"]))
        file_ids = [str(file_id) for file_id in result.output_file_ids or []]
        if len(ids) != len(set(ids)) or len(file_ids) != len(set(file_ids)):
            return fail("worker returned a duplicate output id")
        if file_ids and ids and set(file_ids) != set(ids):
            return fail("worker output_file_ids do not match its outputs")
        for file_id in ids or file_ids:
            record = self.files.get(file_id)
            if record is None:
                return fail(f"worker returned unregistered output {file_id!r}")
            if record.kind != "output":
                return fail(f"worker output {file_id!r} is not an output record")
            if record.job_id != job.id:
                return fail(f"worker output {file_id!r} belongs to job {record.job_id}")
            if not record.path or not os.path.isfile(record.path):
                return fail(f"worker output {file_id!r} has no file on disk")
        if file_ids and not ids:
            outputs = []
            for file_id in file_ids:
                record = self.files.get(file_id)
                assert record is not None
                outputs.append({"id": file_id, "kind": "image" if record.is_image else "file", "width": record.width, "height": record.height, "infotext": record.infotext})
            result = replace(result, outputs=outputs)
        return result

    def shutdown(self) -> None:
        """Mark every in-flight job cancelled and stop the pool's children;
        :meth:`execute` refuses new work from now on (``start`` re-arms)."""

        self._stopped = True
        with self._lock:
            states = list(self._states.values())
        for state in states:
            state.cancel_requested.set()
            if state.worker is not None:
                state.worker.cancel(state.job_id)
        self.pool.shutdown()


__all__ = ["QueueDispatch", "settings_snapshot"]
