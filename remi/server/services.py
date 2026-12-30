"""Process-wide services of the Remi server: the event bus, the file index,
the job queue and its worker, the network index and the realtime threads.

They outlive one app instance ("Reload UI" builds a new app, the queue keeps
running). Data lives under ``<data path>/remi-data``.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from remi.files import DEFAULT_MAX_UPLOAD, FileStore
from remi.jobs import ChainRunner, ChainStore, JobQueue, JobStore, run_job, run_on_main_thread
from remi.networks import NetworkIndex
from remi.realtime import EventBus, PreviewEncoder, ProgressMonitor
from remi.setting_values import OUTPUT_DIR_OPTIONS as OUTPUT_DIR_OPTIONS
from remi.setting_values import output_dirs as output_dirs
from remi.worker import RuntimeBridge, WorkerPool, create_default_pool, parse_worker_gpus
from remi.worker.dispatch import QueueDispatch
from remi.worker.mlx_sidecar import MlxSidecarWorker
from remi.worker.subprocess_worker import SubprocessWorker

log = logging.getLogger(__name__)


GPU_REQUESTS = 4
"""Requests (GPU actions, a local prompt upsampler) that may run or wait behind the
generation at once: each waits in one of the server's worker threads, which every
plain route needs too; more are refused (503) instead."""


@dataclass
class Services:
    root: Path
    bus: EventBus
    files: FileStore
    store: JobStore
    queue: JobQueue
    networks: NetworkIndex
    state: Callable[[], Any] | None = None
    """``shared.state`` getter for the realtime threads (tests pass a fake)"""
    realtime: bool = True
    housekeeping_enabled: bool = True
    worker_process: bool | None = None
    worker_gpus: str | None = None
    worker_mlx: bool | None = None
    chains: ChainRunner = field(init=False)
    bridge: RuntimeBridge = field(init=False)
    workers: WorkerPool = field(init=False)
    _threads: list[Any] = field(default_factory=list)
    _housekeeping_thread: threading.Thread | None = None
    _started: bool = False
    _stop: threading.Event = field(default_factory=threading.Event)
    gpu_requests: threading.BoundedSemaphore = field(default_factory=lambda: threading.BoundedSemaphore(GPU_REQUESTS), init=False)
    """slots of the requests that run behind the generation (:func:`remi.server.deps.behind_generation`)"""

    HOUSEKEEPING_INTERVAL: ClassVar[float] = 3600

    def _upsample_stage(self, stage: Any, upstream_prompt: str | None, upstream_outputs: Any) -> str:
        """A pipeline's ``prompt_upsample`` stage, with the provider the prompt tools are set to."""

        from remi import prompt_tools as pt
        from remi.jobs.chains import _default_upsampler

        return _default_upsampler(stage, upstream_prompt, upstream_outputs, config=pt.tools_for(self).translation_config())

    @staticmethod
    def _upsample_identity() -> str:
        """The provider, URL and model a ``prompt_upsample`` stage asks (no API key)."""

        from remi import prompt_tools as pt

        return pt.translation_config().cache_key

    def __post_init__(self) -> None:
        self.chains = ChainRunner(ChainStore(self.store), self.queue, self.files, self.bus, upsampler=self._upsample_stage, upsample_identity=self._upsample_identity)
        self.bridge = RuntimeBridge(state_getter=self.state)
        use_process = (os.environ.get("REMI_WORKER_PROCESS") == "1") if self.worker_process is None else bool(self.worker_process)
        use_gpus = (os.environ.get("REMI_WORKER_GPUS") or None) if self.worker_gpus is None else self.worker_gpus
        use_mlx = (os.environ.get("REMI_WORKER_MLX") == "1") if self.worker_mlx is None else bool(self.worker_mlx)
        self.workers = create_default_pool(
            worker_process=use_process,
            worker_gpus=use_gpus,
            enable_mlx=use_mlx,
            bridge=self.bridge,
        )
        # out-of-process dispatch: every job when the pool is subprocess/pool,
        # only explicit ``mlx_model`` jobs when just the sidecar is enabled
        if self.workers.mode != "inprocess" or any(isinstance(w, MlxSidecarWorker) for w in self.workers.workers()):
            dispatch = QueueDispatch(self.workers, self.files, self.bus)
            self.queue.workers = dispatch
            # active only with a real worker: a registered-but-unusable sidecar is not dispatch
            self.workers.dispatch_active = any(isinstance(w, SubprocessWorker) for w in self.workers.workers()) or dispatch.mlx_available()

            def _remote_progress() -> Any:
                # the current remote job's own tick — not the newest across the pool
                job_id = next(iter(self.queue.external_ids()), None)
                return dispatch.progress(job_id) if job_id is not None else None

            self.bridge._remote_progress = _remote_progress

            def _remote_capabilities() -> Any:
                for worker in self.workers.workers():
                    if isinstance(worker, SubprocessWorker) and worker.is_alive():
                        return worker.capabilities()
                return None

            self.bridge._remote_capabilities = _remote_capabilities
        self.queue.add_completion_hook(self._record_job_lineage)

    def _record_job_lineage(self, job: Any) -> None:
        outputs = getattr(job, "outputs", None) or []
        image_ids = [out["id"] for out in outputs if isinstance(out, dict) and out.get("kind", "image") == "image" and isinstance(out.get("id"), str)]
        if not image_ids:
            return
        try:
            from remi.library import gallery_for

            gallery_for(self.files).index_job_lineage(job, image_ids, job_store=self.store)
        except Exception:
            log.debug("lineage indexing skipped for job %s", getattr(job, "id", "?"), exc_info=True)

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        max_upload_bytes: int | Callable[[], int] = DEFAULT_MAX_UPLOAD,
        realtime: bool = True,
        housekeeping: bool = True,
        worker_process: bool | None = None,
        worker_gpus: str | None = None,
        worker_mlx: bool | None = None,
        **queue_options: Any,
    ) -> Services:
        """``queue_options`` go to :class:`JobQueue` (``executor``,
        ``dispatch``, ``lock``, ``validate``, ``state``, ``hash_layout``);
        ``realtime``/``housekeeping``: start those threads with the queue;
        ``worker_process``/``worker_gpus``/``worker_mlx``: worker isolation,
        multi-GPU pool, and optional Apple Silicon MLX sidecar selection."""

        worker_gpus = _worker_gpu_spec(worker_gpus)  # fail closed before any store opens the root
        root = Path(root)
        bus = EventBus()
        files = FileStore(root, max_upload_bytes=max_upload_bytes)
        store = JobStore(root / "jobs.db")
        queue_options.setdefault("executor", run_job)
        queue_options.setdefault("dispatch", run_on_main_thread)
        queue = JobQueue(store, files, bus, **queue_options)
        return cls(
            root,
            bus,
            files,
            store,
            queue,
            NetworkIndex(files, on_change=lambda kind: bus.publish("networks.changed", **({"kind": kind} if kind else {}))),
            state=queue_options.get("state"),
            realtime=realtime,
            housekeeping_enabled=housekeeping,
            worker_process=worker_process,
            worker_gpus=worker_gpus,
            worker_mlx=worker_mlx,
        )

    def start(self) -> None:
        """Start the worker (and the progress/preview threads); idempotent."""

        if self._started:
            return
        self._started = True
        self._stop.clear()
        if self.queue.workers is not None:
            self.queue.workers.start()  # a restart re-arms the dispatch's stopped flag
        self.queue.start()
        try:
            moved = self.chains.reconcile()  # after start(): jobs the last process left running are interrupted now
        except Exception:
            log.exception("settling the pipelines left by the last run")
        else:
            if moved:
                log.info("Settled %d pipeline(s) left running by the last shutdown", moved)
        if self.realtime:
            monitor = ProgressMonitor(self.bus, self.queue.current_ref, state=self.state, on_tick=self.queue.poll)
            # a step's progress goes out with its preview: one wake-up of the hub per step
            self._threads = [monitor, PreviewEncoder(self.bus, self.queue.current_ref, state=self.state, before_frame=monitor.publish_now)]
            for thread in self._threads:
                thread.start()
        if self.housekeeping_enabled and (self._housekeeping_thread is None or not self._housekeeping_thread.is_alive()):
            self._housekeeping_thread = threading.Thread(target=self._housekeeping_loop, name="remi-housekeeping", daemon=True)
            self._housekeeping_thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.stop()
        stopped = self.queue.stop()
        if self.queue.workers is not None:
            if not stopped:
                # interrupt the remote jobs, then stop the children so even a
                # hung worker cannot keep a queue thread (or the DB) waiting
                for job_id in self.queue.external_ids():
                    try:
                        self.queue.interrupt(job_id)
                    except Exception:
                        log.debug("stopping remote job %s", job_id, exc_info=True)
                stopped = self.queue.stop(timeout=3)
            # the dispatch marks its jobs cancelled and stops the pool: remote
            # job threads join before any store is closed, and a straggling
            # _ensure_started cannot spawn a fresh child behind the shutdown
            self.queue.workers.shutdown()
            if not stopped:
                stopped = self.queue.stop(timeout=3)
            if not stopped:
                log.warning("queue threads still running after worker shutdown; close() refuses to drop the stores under them")
        self._started = False

    def _housekeeping_loop(self) -> None:
        stop = self._stop
        while True:
            self.housekeeping()
            if stop.wait(self.HOUSEKEEPING_INTERVAL):
                return

    def close(self) -> None:
        """Stop everything and close the databases."""

        from remi import prompt_tools
        from remi.library import close_gallery
        from remi.recipes import close_recipes

        self.stop()
        if self._housekeeping_thread is not None:
            if self._housekeeping_thread is not threading.current_thread():
                self._housekeeping_thread.join(timeout=5.0)
            self._housekeeping_thread = None
        self.workers.shutdown()
        if not self.queue.stop(timeout=5):
            # a live queue thread still touches the stores: closing them under it
            # would corrupt the DBs; refuse rather than hang forever
            raise RuntimeError("queue threads did not stop; refusing to close the stores under them")
        self.chains.close()
        close_recipes(self.files)
        close_gallery(self.files)
        prompt_tools.forget(self)
        self.files.close()
        self.store.close()

    def housekeeping(self) -> None:
        """Prune old uploads, unsaved outputs, pipeline stage cache entries
        and gallery zips, and index outputs saved outside the queue (at
        start, then hourly)."""

        from remi.library import gallery_for
        from remi.server.settings import option

        def _retention_seconds() -> float:
            return _positive(option("remi_upload_retention_days", 7), 7) * 86400

        try:
            self.chains.store.prune_cache(time.time() - _retention_seconds(), files=self.files)
        except Exception:
            log.exception("pruning the pipeline stage cache")
        try:
            age = _retention_seconds()
            referenced = self.store.referenced_strings()
            removed = self.files.prune_uploads(age, keep=referenced)
            if removed:
                log.info("Removed %d old upload(s)", removed)
            # a starred image, one on a board, one of a starred job, or an active stage_cache output is kept
            kept = gallery_for(self.files).kept_ids() | self.store.starred_output_ids() | self.chains.store.cached_file_ids()
            removed = self.files.prune_unsaved(age, keep=referenced | kept)
            if removed:
                log.info("Removed %d old unsaved output(s)", removed)
        except Exception:
            log.exception("pruning uploads")
        try:
            gallery = gallery_for(self.files)
            gallery.prune_exports()
            gallery.prune_missing(_retention_seconds())
            gallery.prune_meta()
        except Exception:
            log.exception("pruning gallery exports")
        try:
            added = self.files.scan_outputs(output_dirs())
            if added:
                log.info("Indexed %d output image(s)", added)
        except Exception:
            log.exception("indexing outputs")


def _worker_gpu_spec(value: str | None) -> str | None:
    """The CLI/env ``--worker-gpus`` spec, strictly parsed and canonicalized:
    a configured-but-invalid list (empty entries, non-GPU tokens) raises
    instead of shrinking or falling back; unconfigured stays ``None``."""

    spec = (os.environ.get("REMI_WORKER_GPUS") or None) if value is None else value
    return ",".join(parse_worker_gpus(spec, strict=True)) or None


def worker_options_from_cmd_opts(cmd_opts: Any = None) -> tuple[bool, str | None, bool]:
    """Resolve ``(worker_process, worker_gpus, worker_mlx)`` from CLI flags
    (``--worker-process``, ``--worker-gpus``, ``--worker-mlx``) with
    ``REMI_WORKER_*`` environment variable fallbacks."""

    flags = cmd_opts
    if flags is None:
        try:
            from modules.shared_cmd_options import cmd_opts as active_opts

            flags = active_opts
        except Exception:
            flags = None

    cli_process = bool(getattr(flags, "worker_process", False)) if flags is not None else False
    raw_gpus = getattr(flags, "worker_gpus", None) if flags is not None else None
    cli_mlx = bool(getattr(flags, "worker_mlx", False)) if flags is not None else False

    use_process = cli_process or os.environ.get("REMI_WORKER_PROCESS") == "1"
    use_gpus = _worker_gpu_spec(raw_gpus)
    use_mlx = cli_mlx or os.environ.get("REMI_WORKER_MLX") == "1"
    if use_gpus and flags is not None and getattr(flags, "cpu", False):
        raise ValueError("--worker-gpus cannot be combined with --cpu: a GPU worker cannot run a CPU-only server")
    return use_process, use_gpus, use_mlx


_default: Services | None = None
_default_lock = threading.Lock()


def _positive(value: Any, default: float) -> float:
    """A size or a span: a finite number above zero, else ``default`` (an
    upload limit of 0 refused every upload). A registered setting is already
    within its slider here; this covers a reader without the registration."""

    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else default


def _within(value: float, limits: tuple[float, float]) -> float:
    return float(min(max(value, limits[0]), limits[1]))


def configured_upload_limit() -> int:
    """The setting "Largest upload" in bytes. Read on every request (the body
    limit): a value of the wrong kind reads as the default rather than failing
    them all, and a number as the nearest within the slider's range, 1 to 2048
    MB (``0`` or ``1e-9`` made a limit of 0 bytes that refused every upload,
    ``1e303`` overflowed into bytes)."""

    from remi.server.settings import UPLOAD_MB, option

    return int(_within(_positive(option("remi_upload_max_mb", 64), 64), UPLOAD_MB) * 1024 * 1024)


def prepare_data(root: Path) -> None:
    """Stamp, snapshot and migrate ``remi-data/`` before a store opens it (remi/data_version.py):
    the process's services are the only way in, and worker processes never create them."""

    from modules.shared_cmd_options import cmd_opts
    from remi import data_version
    from remi.release import current

    rel = current()
    taken = data_version.prepare(
        root,
        settings_file=getattr(cmd_opts, "ui_settings_file", None),
        version=rel.build or rel.version,
        channel=rel.channel,
        commit=rel.commit,
    )
    if taken is not None:
        log.warning("Remi data from another version: a snapshot was saved to %s (python -m remi.data_version list)", taken)


def default_services(factory: Callable[[Path], Services] | None = None) -> Services:
    """The services of this process (created on first use)."""

    global _default
    with _default_lock:
        if _default is None:
            from modules.paths_internal import data_path

            # Not "remi": the data path defaults to the repository root, where remi/ is the package
            root = Path(data_path) / "remi-data"
            if factory:
                _default = factory(root)
            else:
                # fail closed on a bad --worker-gpus before snapshotting or migrating data
                use_process, use_gpus, use_mlx = worker_options_from_cmd_opts()
                prepare_data(root)
                _default = Services.create(
                    root,
                    max_upload_bytes=configured_upload_limit,
                    worker_process=use_process,
                    worker_gpus=use_gpus,
                    worker_mlx=use_mlx,
                )
        return _default
