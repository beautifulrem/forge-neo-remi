"""Local Multi-GPU worker pool scheduler (``--worker-gpus 0,1``) and default
in-process worker adapter.

Dispatches independent queued jobs across GPU workers using model-checkpoint
affinity (preferring an idle worker that already holds the requested checkpoint)
and load balancing (fewest completed jobs, highest free VRAM).
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from remi.worker.bridge import RuntimeBridge
from remi.worker.mlx_sidecar import MlxSidecarWorker, detect_mlx_environment
from remi.worker.protocol import (
    JobEnvelope,
    PreviewCallback,
    ProgressCallback,
    WorkerCapabilities,
    WorkerHeartbeat,
    WorkerProtocol,
    WorkerResult,
    WorkerState,
    _BaseWorker,
)
from remi.worker.subprocess_worker import FORGE_STARTUP_TIMEOUT, SubprocessWorker, forge_launch_args

log = logging.getLogger(__name__)


GPU_ID_RE = re.compile(r"[0-9]+|(?:GPU|MIG)-(?=[0-9A-Fa-f-]*[0-9A-Fa-f])[0-9A-Fa-f-]+")
"""what ``CUDA_VISIBLE_DEVICES`` takes: an ASCII index or a GPU / MIG UUID
(the UUID part needs at least one hex digit — ``GPU--`` is not a UUID)"""


def parse_worker_gpus(spec: str | Sequence[str | int] | None, *, strict: bool = False) -> list[str]:
    """Parse ``"0,1"`` or ``[0, 1]`` into deduplicated GPU id strings. A
    token that is no GPU id is left out with a warning (it would name a
    worker and go into ``CUDA_VISIBLE_DEVICES`` and ``--gpu`` as it is) —
    or, ``strict``, refuses the whole list: ``--worker-gpus`` must not
    silently shrink or fall back in-process. Decimal indices normalize
    leading zeros before dedupe (``"0,00"`` is one worker)."""

    if spec is None:
        return []
    raw = [str(part).strip() for part in (spec.split(",") if isinstance(spec, str) else spec)]
    if strict and (not raw or not all(raw)):
        raise ValueError("invalid --worker-gpus: expected a non-empty list of GPU indices or UUIDs")
    ids = []
    for token in dict.fromkeys(filter(None, raw)):
        if token.isascii() and token.isdigit():
            token = str(int(token))
        if not GPU_ID_RE.fullmatch(token):
            if strict:
                raise ValueError(f"invalid --worker-gpus token {token!r}: expected a GPU index or UUID")
            log.warning("ignoring worker GPU %r: not a GPU index or UUID", token)
            continue
        if token not in ids:
            ids.append(token)
    return ids


class InProcessWorker(_BaseWorker):
    """Adapter exposing the default in-process Forge worker through :class:`WorkerProtocol`."""

    def __init__(
        self,
        worker_id: str = "worker-inprocess",
        *,
        bridge: RuntimeBridge | None = None,
        executor: Callable[[JobEnvelope], WorkerResult] | None = None,
    ) -> None:
        self._init_worker_state(worker_id, state="idle", started_at=time.time())
        self.bridge = bridge or RuntimeBridge()
        self._executor = executor

    def start(self) -> None:
        with self._lock:
            self._state = "idle"
            self._started_at = time.time()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._state = "stopped"
            self._current_job_id = None

    def restart(self) -> WorkerHeartbeat:
        with self._lock:
            self._restarts += 1
            self._started_at = time.time()
            self._state = "idle"
            self._current_job_id = None
        return self.status()

    def is_alive(self) -> bool:
        with self._lock:
            return self._state != "stopped"

    def capabilities(self) -> WorkerCapabilities:
        return self.bridge.capabilities_snapshot()

    def status(self) -> WorkerHeartbeat:
        with self._lock:
            alive = self._state != "stopped"
            busy = self._current_job_id is not None or self.bridge.is_busy()
            state: WorkerState = "busy" if (busy and alive) else self._state
            return self._build_heartbeat(
                pid=os.getpid() if alive else None,
                state=state,
                capabilities=self.capabilities(),
                alive=alive,
                last_heartbeat=time.time(),
            )

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if self._current_job_id == job_id:
                self.bridge.interrupt()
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
            if self._state == "stopped":
                return WorkerResult(job_id=envelope.job_id, status="failed", error="in-process worker is stopped")
            if self._current_job_id is not None:
                return WorkerResult(job_id=envelope.job_id, status="failed", error="in-process worker is busy")
            self._state = "busy"
            self._current_job_id = envelope.job_id
        try:
            res = self._executor(envelope) if self._executor is not None else WorkerResult(job_id=envelope.job_id, status="failed", error="in-process executor runs through JobQueue directly")
            self._finish_job(res.status, job_id=envelope.job_id)
            return res
        except Exception as error:
            self._finish_job("failed", job_id=envelope.job_id)
            return WorkerResult(job_id=envelope.job_id, status="failed", error=f"{type(error).__name__}: {error}")
        finally:
            self._finish_job("cancelled", job_id=envelope.job_id)


class WorkerPool:
    """Multi-GPU / heterogeneous worker pool with affinity and load-balancing."""

    def __init__(self, workers: Sequence[WorkerProtocol] = (), *, mode: str = "inprocess", dispatch_active: bool = False) -> None:
        self.mode = mode
        self.dispatch_active = bool(dispatch_active)
        self._cv = threading.Condition()
        self._workers: dict[str, WorkerProtocol] = {}
        self._busy: set[str] = set()
        self._gen = 0
        for worker in workers:
            self._workers[worker.worker_id] = worker

    def add_worker(self, worker: WorkerProtocol) -> None:
        with self._cv:
            self._workers[worker.worker_id] = worker
            self._gen += 1
            self._cv.notify_all()

    def remove_worker(self, worker_id: str) -> bool:
        with self._cv:
            worker = self._workers.pop(worker_id, None)
            self._busy.discard(worker_id)
            self._gen += 1
            self._cv.notify_all()
        if worker is not None:
            worker.stop()
            return True
        return False

    def get_worker(self, worker_id: str) -> WorkerProtocol | None:
        with self._cv:
            return self._workers.get(worker_id)

    def workers(self) -> list[WorkerProtocol]:
        with self._cv:
            return list(self._workers.values())

    def start_all(self) -> None:
        for worker in self.workers():
            worker.start()

    def shutdown(self) -> None:
        for worker in self.workers():
            worker.stop()

    def list_statuses(self, iso: Callable[[float | None], str | None] | None = None) -> list[dict[str, Any]]:
        return [worker.status().to_status_dict(iso=iso) for worker in self.workers()]

    @staticmethod
    def _score_hb(hb: WorkerHeartbeat, *, preferred_model: str | None) -> tuple[int, int, int]:
        caps = hb.capabilities
        # Lower tuple sorts first:
        # 0) model affinity match (0 = exact loaded_model match, 1 = mismatch)
        affinity = 0 if (preferred_model and caps.loaded_model == preferred_model) else 1
        # 1) load-balancing: fewer completed jobs first
        load = hb.jobs_completed
        # 2) prefer higher free VRAM
        neg_vram = -(caps.vram_free_mb or 0)
        return (affinity, load, neg_vram)

    @staticmethod
    def _eligible_hb(hb: WorkerHeartbeat, *, preferred_backend: str | None, model_family: str | None) -> bool:
        if hb.state != "idle":
            return False
        caps = hb.capabilities
        if preferred_backend and caps.backend != preferred_backend:
            return False
        return not (model_family and caps.supported_families and model_family not in caps.supported_families)

    def _idle_snapshot(self) -> list[WorkerProtocol]:
        return [w for wid, w in self._workers.items() if wid not in self._busy]

    def _rank_candidates(
        self,
        snapshot: list[WorkerProtocol],
        *,
        preferred_model: str | None,
        preferred_backend: str | None,
        model_family: str | None,
    ) -> list[WorkerProtocol]:
        scored: list[tuple[tuple[int, int, int], int, WorkerProtocol]] = []
        for idx, worker in enumerate(snapshot):
            if not worker.is_alive():
                continue
            hb = worker.status()
            if not self._eligible_hb(hb, preferred_backend=preferred_backend, model_family=model_family):
                continue
            scored.append((self._score_hb(hb, preferred_model=preferred_model), idx, worker))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [worker for _score, _idx, worker in scored]

    def select_worker(
        self,
        *,
        preferred_model: str | None = None,
        preferred_backend: str | None = None,
        model_family: str | None = None,
    ) -> WorkerProtocol | None:
        """Pick the best idle worker using model affinity + load balancing."""

        with self._cv:
            snapshot = self._idle_snapshot()
        ranked = self._rank_candidates(
            snapshot,
            preferred_model=preferred_model,
            preferred_backend=preferred_backend,
            model_family=model_family,
        )
        return ranked[0] if ranked else None

    def acquire_worker(
        self,
        *,
        preferred_model: str | None = None,
        preferred_backend: str | None = None,
        model_family: str | None = None,
        timeout: float = 30.0,
    ) -> WorkerProtocol | None:
        deadline = time.monotonic() + timeout
        while True:
            with self._cv:
                seen_gen = self._gen
                snapshot = self._idle_snapshot()
                if not snapshot:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cv.wait(timeout=min(remaining, 0.2))
                    continue

            ranked = self._rank_candidates(
                snapshot,
                preferred_model=preferred_model,
                preferred_backend=preferred_backend,
                model_family=model_family,
            )

            with self._cv:
                for chosen in ranked:
                    if self._workers.get(chosen.worker_id) is chosen and chosen.worker_id not in self._busy:
                        self._busy.add(chosen.worker_id)
                        return chosen
                if self._gen != seen_gen:
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(timeout=min(remaining, 0.2))

    def release_worker(self, worker_id: str) -> None:
        with self._cv:
            self._busy.discard(worker_id)
            self._gen += 1
            self._cv.notify_all()

    def execute(
        self,
        envelope: JobEnvelope,
        *,
        on_progress: ProgressCallback | None = None,
        on_preview: PreviewCallback | None = None,
        preferred_backend: str | None = None,
        model_family: str | None = None,
        timeout: float = 30.0,
    ) -> WorkerResult:
        worker = self.acquire_worker(
            preferred_model=envelope.model_checkpoint,
            preferred_backend=preferred_backend,
            model_family=model_family,
            timeout=timeout,
        )
        if worker is None:
            return WorkerResult(job_id=envelope.job_id, status="failed", error="no eligible worker available in pool")
        try:
            return worker.execute(envelope, on_progress=on_progress, on_preview=on_preview)
        finally:
            self.release_worker(worker.worker_id)

    def dispatch_concurrent(
        self,
        envelopes: Sequence[JobEnvelope],
        *,
        preferred_backend: str | None = None,
        model_family: str | None = None,
    ) -> list[WorkerResult]:
        """Dispatch independent jobs concurrently across all workers in the pool."""

        if not envelopes:
            return []
        max_workers = max(1, len(self.workers()))
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="remi-pool") as pool:
            futures = [
                pool.submit(
                    self.execute,
                    env,
                    preferred_backend=preferred_backend,
                    model_family=model_family,
                )
                for env in envelopes
            ]
            return [fut.result() for fut in futures]


def create_default_pool(
    *,
    worker_process: bool = False,
    worker_gpus: str | Sequence[str | int] | None = None,
    enable_mlx: bool = False,
    bridge: RuntimeBridge | None = None,
) -> WorkerPool:
    """Create the server's worker pool according to launch configuration.
    Forge children get the whitelisted launch flags and the longer Forge
    startup timeout; they boot lazily on the first dispatched job."""

    gpus = parse_worker_gpus(worker_gpus, strict=True)
    forge_args = forge_launch_args() if (gpus or worker_process) else None
    workers: list[WorkerProtocol] = []
    if gpus:
        mode = "pool"
        for gpu in gpus:
            workers.append(SubprocessWorker(worker_id=f"worker-gpu-{gpu}", gpu_id=gpu, startup_timeout=FORGE_STARTUP_TIMEOUT, forge_args=forge_args))
    elif worker_process:
        mode = "subprocess"
        workers.append(SubprocessWorker(worker_id="worker-0", startup_timeout=FORGE_STARTUP_TIMEOUT, forge_args=forge_args))
    else:
        mode = "inprocess"
        workers.append(InProcessWorker(worker_id="worker-inprocess", bridge=bridge))

    if enable_mlx:
        env = detect_mlx_environment()
        if env.platform_supported:
            workers.append(MlxSidecarWorker(worker_id="worker-mlx-0"))
    return WorkerPool(workers, mode=mode)


__all__ = [
    "InProcessWorker",
    "WorkerPool",
    "create_default_pool",
    "parse_worker_gpus",
]
