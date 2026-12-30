"""The generation queue: submission, ordering, and the single worker.

One worker thread takes the next queued job, holds the generation lock
(``modules.call_queue.queue_lock``, shared with ``/sdapi`` and GPU actions)
and runs the job on the WebUI main thread (``modules_forge.main_thread``)
through the named-value entry points. Events go to the :class:`EventBus`.

A claimed job only becomes *current* (``job.started``, progress, previews,
``shared.state`` interrupts) once the worker holds the lock: until then
someone else may be generating. Interrupts and skips that arrive before the
job's ``shared.state.begin()`` are recorded and applied right after it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from remi.worker.dispatch import QueueDispatch

import remi.jobs.completion as completion
from remi.core import JobContext
from remi.core.job import worker_skips
from remi.files import FileStore
from remi.jobs.runner import Executor, JobResult, RegisteredOutputs, register_result_outputs, run_job, run_on_main_thread
from remi.jobs.store import CANCELLED, COMPLETED, FAILED, FINISHED, INTERRUPTED, QUEUED, RUNNING, Job, JobError, JobStore
from remi.jobs.texts import DELETED, END_NOT_SAVED, MODEL_NOT_LOADED, OUT_OF_MEMORY
from remi.realtime import EventBus, JobRef
from remi.ui.sentence import Sentence

log = logging.getLogger(__name__)

TABS = ("txt2img", "img2img", "extras")
MAX_REPEAT = 100

Dispatch = Callable[..., Any]
Validator = Callable[[str, Any, Any], tuple[dict[str, Any], dict[str, Any]] | None]
"""Checks ``(tab, core, scripts)``, raising ``remi.ui.ValidationError``; returns
the ``(core, scripts)`` a job keeps, or None to keep them as sent."""

MAX_WARNINGS = 5

RETENTION_DAYS = {"1 day": 1, "3 days": 3, "7 days": 7, "14 days": 14, "30 days": 30, "90 days": 90, "Keep forever": 0}
"""``queue_history_retention_days`` (the Agent Scheduler's choices)"""
RETENTION_INTERVAL = 3600.0
"""seconds between two history clean-ups"""
MAX_ATTEMPTS = 3
"""runs of a failed job, in all, with ``queue_automatic_requeue_failed_task``"""
_SCRIPT_ERROR = re.compile(r"^Error running (\w+): (.+)$")


def _extension_in(error: BaseException | None) -> str | None:
    """The extension of the innermost traceback frame inside one, if any."""

    from remi.ui.manifest import extension_of

    found = None
    trace = error.__traceback__ if error is not None else None
    while trace is not None:
        found = extension_of(trace.tb_frame.f_code.co_filename) or found
        trace = trace.tb_next
    return found


@contextlib.contextmanager
def script_errors(sink: list[dict[str, Any]]) -> Generator[None, None, None]:
    """Collects what ``modules.errors.report`` reports meanwhile (a script
    hook that raised; the run goes on without it) as job warnings: notes
    ``{"message", "values"}`` with an English catalog key. Extensions →
    Diagnostics counts a hook that raised as the extension's hook error, and
    another report from the extension's code as its hook warning."""

    errors: Any = sys.modules.get("modules.errors")
    if errors is None:
        yield
        return
    from remi.ui.manifest import diagnostics, extension_of

    original = errors.report
    owner_tid = threading.get_ident()

    def report(message: str, *, exc_info: bool = False) -> None:
        original(message, exc_info=exc_info)
        if threading.get_ident() != owner_tid:
            return
        error = sys.exc_info()[1] if exc_info else None
        detail = f"{type(error).__name__}: {error}" if error is not None else ""
        match = _SCRIPT_ERROR.match(message.splitlines()[0] if message else "")
        if match:
            note = {"message": "{{script}} failed ({{hook}}): {{error}}", "values": {"script": os.path.basename(match[2]), "hook": match[1], "error": detail or "?"}}
            extension = extension_of(match[2])
            if extension is not None:  # Extensions → Diagnostics counts it against the script's extension
                diagnostics.record_hook_error(extension, f"{match[1]}: {detail or '?'}")
        else:
            note = {"message": "{{error}}", "values": {"error": f"{message.splitlines()[0] if message else ''} {detail}".strip()}}
            extension = _extension_in(error)
            if extension is not None:  # an extension's code that reported an error and went on: a warning
                diagnostics.record_hook_warning(extension, note["values"]["error"])
        if note not in sink and len(sink) < MAX_WARNINGS:
            sink.append(note)

    errors.report = report
    try:
        yield
    finally:
        errors.report = original


def submission_digest(submission: Submission) -> str:
    """Deterministic SHA-256 digest of a :class:`Submission` payload."""

    payload = {
        "tab": submission.tab,
        "core": submission.core,
        "scripts": submission.scripts,
        "priority": submission.priority,
        "repeat": submission.repeat,
        "forever": submission.forever,
        "upscale_from": submission.upscale_from,
        "meta": submission.meta,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_T = TypeVar("_T")


class IdempotencyCache(Generic[_T]):
    """In-memory TTL + LRU cache for ``Idempotency-Key`` submissions:
    ``(user, key) -> (timestamp, digest, value)``."""

    def __init__(self, *, ttl: float = 600.0, limit: int = 1000, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl, self.limit, self.clock = ttl, limit, clock
        self.lock = threading.Lock()
        self._answers: OrderedDict[tuple[str | None, str], tuple[float, str, _T]] = OrderedDict()

    def _expire(self) -> None:
        now = self.clock()
        while self._answers:
            key, (recorded, _digest, _val) = next(iter(self._answers.items()))
            if now - recorded < self.ttl:
                break
            del self._answers[key]

    def lookup(self, user: str | None, key: str) -> tuple[str, _T] | None:
        self._expire()
        entry = self._answers.get((user, key))
        return (entry[1], entry[2]) if entry is not None else None

    def put(self, user: str | None, key: str, value: _T, *, digest: str = "") -> None:
        self._expire()
        self._answers[(user, key)] = (self.clock(), digest, value)
        while len(self._answers) > self.limit:
            self._answers.popitem(last=False)

    @staticmethod
    def digest(payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def run(
        self,
        user: str | None,
        key: str | None,
        payload: Any,
        create: Callable[[], _T],
        *,
        on_conflict: Callable[[], Exception],
        digest: str | None = None,
    ) -> tuple[bool, _T]:
        """Run ``create()`` or replay a cached entry for ``(user, key)``; returns ``(replayed, value)``."""

        if key is None:
            return False, create()
        digest_val = self.digest(payload) if digest is None else digest
        with self.lock:
            found = self.lookup(user, key)
            if found is not None:
                prev_digest, cached = found
                if prev_digest and prev_digest != digest_val:
                    raise on_conflict()
                return True, cached
            created = create()
            self.put(user, key, created, digest=digest_val)
            return False, created


class RecentSubmissions(IdempotencyCache[list[Job]]):
    """The jobs each recent keyed submission queued (``Idempotency-Key``)."""


@dataclass
class Submission:
    tab: str
    core: dict[str, Any]
    scripts: dict[str, Any]
    priority: int = 0
    repeat: int = 1
    forever: bool = False
    upscale_from: str | None = None
    """txt2img only: Hires. fix this image (a file id) instead of generating
    the first pass (A1111's ✨ button; ``modules.txt2img.run_txt2img_upscale``)"""
    meta: dict[str, Any] | None = None
    """Optional extra job metadata (e.g. ``chain_id``, ``stage_index``, ``upstream_file_ids``)."""


def _state() -> Any:
    from modules import shared

    return shared.state


def _option(name: str, default: Any) -> Any:
    """A setting as the kind of ``default`` (``default`` without the WebUI, when
    unset or of another kind)."""

    from remi.setting_values import setting

    opts = getattr(sys.modules.get("modules.shared"), "opts", None)
    return default if opts is None else setting(name, default, opts=opts)


def _set_option(name: str, value: Any) -> None:
    """Changes and saves a setting (left as it is when settings are frozen)."""

    shared = sys.modules.get("modules.shared")
    opts = getattr(shared, "opts", None)
    if shared is None or opts is None:
        return
    try:
        opts.set(name, value)
        opts.save(shared.config_filename)
    except Exception:
        log.warning("could not reset the setting %s", name, exc_info=True)


def _lock() -> Any:
    from modules.call_queue import queue_lock

    return queue_lock


def layout_hash(tab: str) -> str:
    """A fingerprint of the tab's parameter layout (owners and argument
    names), recorded with each job."""

    from remi.core import forms
    from remi.core.tabs import runner_for

    runner = runner_for(tab)
    parts: list[Any] = [forms.core_layout(tab, runner).names]
    if runner is not None:
        parts += [(script.script_id, runner.layout_for(script).names) for script in runner.scripts]
    else:
        from modules import scripts
        from remi.core.extras import assign_args

        parts += [(layout.owner, layout.names) for _script, layout in assign_args(scripts.scripts_postproc, assign=False)]
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def validate_values(files: FileStore) -> Validator:
    """Checks a submission the way the entry point will (every bad value at
    once, as ``remi.ui.ValidationError``), uploads only by id."""

    def validate(tab: str, core: Any, scripts: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        from remi.core.tabs import carried_values, processing_args
        from remi.ui import Context

        processing_args(tab, core, scripts, Context(resolve_upload=files.check_upload), assign_slots=False)
        return carried_values(tab, core, scripts)

    return validate


def _summary(core: dict[str, Any], tab: str) -> str:
    prompt = core.get("prompt") if isinstance(core, dict) else None
    text = prompt if isinstance(prompt, str) and prompt.strip() else tab
    return " ".join(text.split())[:200]


@dataclass
class _Terminal:
    """The outcome :meth:`JobQueue._run` decided; :meth:`JobQueue._step`
    persists it and publishes its events outside the generation lock."""

    status: str
    outputs: list[dict[str, Any]] = field(default_factory=list)
    infotext: str | None = None
    error: str | None = None
    errors: list[dict[str, Any]] | None = None
    warnings: list[dict[str, Any]] = field(default_factory=list)
    failed: bool = False
    """emit ``job.failed`` rather than ``job.completed`` (a failure cancelled while it settled still does)"""
    retry: bool = False
    """eligible for ``queue_automatic_requeue_failed_task``"""
    repeat: bool = False
    """generate-forever: queue the next copy when the status stays ``completed``"""


class JobQueue:
    RETRY_DELAY = 2.0
    """Seconds the worker waits after its store failed before it asks again."""

    def __init__(
        self,
        store: JobStore,
        files: FileStore,
        bus: EventBus,
        *,
        executor: Executor = run_job,
        dispatch: Dispatch = run_on_main_thread,
        lock: Any = None,
        validate: Validator | None = None,
        state: Callable[[], Any] = _state,
        hash_layout: Callable[[str], str] = layout_hash,
        option: Callable[[str, Any], Any] = _option,
        set_option: Callable[[str, Any], None] = _set_option,
        when_done: Callable[[str], None] | None = None,
    ) -> None:
        self.store, self.files, self.bus = store, files, bus
        self.executor, self.dispatch = executor, dispatch
        self._lock = lock
        self.validate = validate if validate is not None else validate_values(files)
        self.state = state
        self.hash_layout = hash_layout
        self.option, self.set_option = option, set_option
        self.when_done = when_done if when_done is not None else self._perform_later
        self._spent_action: str | None = None
        """A completion action that ran although the setting could not be reset (frozen settings)"""
        self._retention_checked = 0.0
        self._cv = threading.Condition()
        self._claimed: Job | None = None
        """taken from the queue (maybe still waiting for the lock)"""
        self._external: dict[str, Job] = {}
        """claimed jobs running on a pool worker (``workers``) rather than here"""
        self.workers: QueueDispatch | None = None
        """out-of-process dispatch (``--worker-*``); ``None`` runs everything in-process"""
        self._current: Job | None = None
        self._current_ctx: JobContext | None = None
        self._done_lock = threading.Lock()
        """holding the lock, generating"""
        self._begun = False
        """``shared.state.begin()`` ran for the current job"""
        self._interrupted: set[str] = set()
        self._after_current: set[str] = set()
        """interrupts that stop after the current image (``interrupt_after_current``)"""
        self._cancelled: set[str] = set()
        self._skips: set[str] = set()
        self._skip_event: threading.Event | None = None
        self._settling: set[str] = set()
        """jobs whose outcome is still being persisted after a store failure"""
        self._holds = 0
        self._paused = store.get_meta("paused") == "1"
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
        """worker loops (``_thread`` plus one more per extra worker-pool slot)"""
        self._loading_model: str | None = None
        self._completion_hooks: list[Callable[[Job], None]] = []
        self._start_hooks: list[Callable[[Job], None]] = []
        self._busy_checks: list[Callable[[], bool]] = []
        self.recent = RecentSubmissions()
        """keyed submissions and their jobs (``submit(key=...)``)"""

    def _register_hook(self, hooks: list[Any], callback: Any) -> Callable[[], None]:
        with self._cv:
            hooks.append(callback)

        def remove() -> None:
            with self._cv:
                if callback in hooks:
                    hooks.remove(callback)

        return remove

    def add_start_hook(self, callback: Callable[[Job], None]) -> Callable[[], None]:
        """Register a callback invoked when a job starts, on the worker thread
        under the generation lock, once the model selection it runs with is applied."""
        return self._register_hook(self._start_hooks, callback)

    def add_busy_check(self, check: Callable[[], bool]) -> Callable[[], None]:
        """Register ``check``: work outside the queued jobs (a pipeline's
        inline stage) that keeps the queue from counting as done."""
        return self._register_hook(self._busy_checks, check)

    def _snapshot_hooks(self, hooks: list[Any]) -> list[Any]:
        with self._cv:
            return list(hooks)

    def _busy_elsewhere(self) -> bool:
        for check in self._snapshot_hooks(self._busy_checks):
            try:
                if check():
                    return True
            except Exception:
                log.exception("queue busy check")
        return False

    def _dispatch_job_hooks(self, hooks: list[Any], job: Job | None, label: str) -> None:
        if job is None:
            return
        for hook in self._snapshot_hooks(hooks):
            try:
                hook(job)
            except Exception:
                log.exception("job %s hook failed for %s", label, job.id)

    def _notify_started(self, job: Job) -> None:
        self._dispatch_job_hooks(self._start_hooks, job, "start")

    def add_completion_hook(self, callback: Callable[[Job], None]) -> Callable[[], None]:
        """Register a callback invoked whenever a job reaches a final status."""
        return self._register_hook(self._completion_hooks, callback)

    def _notify_finished(self, job: Job | None) -> None:
        self._dispatch_job_hooks(self._completion_hooks, job, "completion")

    # region Lifecycle

    @property
    def lock(self) -> Any:
        return self._lock if self._lock is not None else _lock()

    def start(self) -> None:
        self.apply_retention(force=True)
        with self._cv:
            if any(thread.is_alive() for thread in self._threads):
                return
            recovered = self.store.recover()
            if recovered:
                log.info("Marked %d job(s) interrupted by the last shutdown", recovered)
            self._stopping = False
            self._register_pending()
            width = self.workers.width if self.workers is not None else 1
            self._threads = []
            for index in range(max(1, width)):
                thread = threading.Thread(target=self._loop, name="remi-jobs" if index == 0 else f"remi-jobs-{index}", daemon=True)
                self._threads.append(thread)
                thread.start()
            self._thread = self._threads[0]

    def stop(self, timeout: float | None = 5, *, interrupt: bool = False) -> bool:
        """Stop the worker after the running job (``interrupt``: interrupt
        that job first); returns whether the worker ended in time. Queued
        jobs stay queued (persisted) for the next start."""

        with self._cv:
            self._stopping = True
            self._cv.notify_all()
            job = self._claimed
            remote = list(self._external)
        if interrupt:
            if job is not None:
                self._signal(job.id, self._interrupted)
            for job_id in remote:
                self._signal(job_id, self._interrupted)
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in self._threads:
            thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        stopped = not any(thread.is_alive() for thread in self._threads)
        # The process-wide progress registry mirrors a running queue: start() registers them again
        for queued in self.store.queued():
            self._pending_done(queued)
        return stopped

    @contextlib.contextmanager
    def hold(self) -> Generator[None, None, None]:
        """No job starts inside this block (UI reload); waits for the
        running one to finish first."""

        with self._cv:
            self._holds += 1
            while self._claimed is not None or self._external:
                self._cv.wait()
        try:
            yield
        finally:
            with self._cv:
                self._holds -= 1
                self._cv.notify_all()

    def wait_idle(self, timeout: float = 10) -> bool:
        """Until nothing runs and nothing runnable is queued (tests)."""

        with self._cv:
            return bool(self._cv.wait_for(lambda: self._claimed is None and not self._external and not self._settling and (self._paused or self._holds or self.store.count(QUEUED) == 0), timeout))

    # endregion

    # region Queries

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def current(self) -> Job | None:
        with self._cv:
            return self._current or next(iter(self._external.values()), None)

    @property
    def busy(self) -> bool:
        """A job is running or waiting for the generation lock."""

        return self._claimed is not None or bool(self._external)

    def current_ref(self) -> JobRef | None:
        """The job progress is about; a remote one reports ``begun=False`` so
        callers take its per-job worker progress instead of the local state's."""

        job = self.current
        if job is None:
            return None
        with self._cv:
            begun = self._begun and self._current is job
        return JobRef(job.id, job.seq, job.tab, begun)

    def status(self) -> dict[str, Any]:
        job = self.current
        out: dict[str, Any] = {"size": self.store.count(QUEUED), "paused": self._paused, "running": job.id if job else None}
        pending = self.storage_pending()
        if pending:
            out["storage_pending"] = pending
        return out

    def storage_pending(self) -> list[str]:
        """Job ids whose outcome is still being persisted after a store failure."""

        with self._cv:
            return sorted(self._settling)

    # endregion

    # region Submission and control

    def submit(self, submission: Submission, *, user: str | None = None, key: str | None = None) -> list[Job]:
        """Validate and queue (``repeat`` copies); raises
        ``remi.ui.ValidationError`` or :class:`JobError`. A submission with a
        ``key`` (``Idempotency-Key``) that ``user`` sent within the last minutes
        with the same parameters queues nothing and answers the jobs the first
        one queued (a double click, a retry after a lost answer); different
        parameters with the same key raise :class:`JobError` (409). A refused
        submission is not remembered."""

        # ``_cv`` spans the insert (``recent.run``'s create records its key before any
        # notification can fail) and the announcements: the worker claims under it, so
        # no job can start — and emit job.started — before its job.queued went out.
        with self._cv:
            if key is None:
                jobs = self._submit(submission, user=user)
            else:
                replayed, jobs = self.recent.run(
                    user,
                    key,
                    None,
                    lambda: self._submit(submission, user=user),
                    on_conflict=lambda: JobError(Sentence("Idempotency-Key was already used with different parameters"), status=409),
                    digest=submission_digest(submission),
                )
                if replayed:  # announced and marked pending when first submitted
                    return jobs
            try:
                for job in jobs:  # a lost announcement cannot reject the committed batch
                    try:
                        self._enqueued(job)
                    except Exception:
                        log.exception("announcing job %s", job.id)
            finally:
                self._cv.notify_all()
        self._changed()
        return jobs

    def _submit(self, submission: Submission, *, user: str | None) -> list[Job]:
        from remi.ui import ParamError, ValidationError
        from remi.ui.schema import SCHEMA_VERSION

        if submission.tab not in TABS:
            raise ValidationError([ParamError(Sentence("tab is one of {{tabs}}", tabs=", ".join(TABS)))])
        if not 1 <= submission.repeat <= MAX_REPEAT:
            raise ValidationError([ParamError(Sentence("repeat is between 1 and {{maximum}}", maximum=MAX_REPEAT))])
        core, scripts = self._checked(submission.tab, submission.core, submission.scripts)
        meta = dict(submission.meta) if submission.meta else None
        self._check_mlx(submission, meta)
        if submission.upscale_from is not None:
            self._check_upscale_source(submission.tab, submission.upscale_from)
            meta = {**(meta or {}), "upscale_from": submission.upscale_from}
        layout = self.hash_layout(submission.tab)
        template = Job(
            id="",
            seq=0,
            tab=submission.tab,
            core=core,
            scripts=scripts,
            layout_hash=layout,
            schema_version=SCHEMA_VERSION,
            priority=int(submission.priority),
            status=QUEUED,
            created=time.time(),
            summary=_summary(core, submission.tab),
            forever=submission.forever,
            user=user,
            meta=meta or {},
        )
        return self.store.add_many(template, submission.repeat)

    def _checked(self, tab: str, core: Any, scripts: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validated values as the job keeps them (:data:`Validator`)."""

        kept = self.validate(tab, core, scripts)
        return kept if kept is not None else (core or {}, scripts or {})

    def _check_mlx(self, submission: Submission, meta: dict[str, Any] | None) -> None:
        """An ``mlx_model`` submission is an explicit opt-in to the MLX sidecar:
        only the fields mflux maps honestly pass; anything unsupported is
        refused rather than silently dropped, and a missing/unavailable
        sidecar is a 409 — never a fallback to the in-process executor."""

        from remi.ui import ParamError, ValidationError

        model = (meta or {}).get("mlx_model")
        if model is None:
            return
        if model not in ("schnell", "dev"):
            raise ValidationError([ParamError(Sentence("mlx_model is one of {{models}}", models="'schnell', 'dev'"), param="mlx_model")])
        if submission.tab != "txt2img":
            raise ValidationError([ParamError("MLX jobs only run txt2img", param="mlx_model")])
        if submission.upscale_from is not None:
            raise ValidationError([ParamError("MLX jobs cannot upscale an existing image", param="mlx_model")])
        allowed_core = {"prompt", "width", "height"}
        rejected = [name for name in submission.core if name not in allowed_core]
        if rejected:
            raise ValidationError([ParamError(Sentence("MLX jobs do not support {{name}}", name=", ".join(sorted(rejected))), param="mlx_model")])
        allowed_scripts = {"sampler": {"steps"}, "seed": {"seed"}}
        for group, values in (submission.scripts or {}).items():
            if group not in allowed_scripts:
                raise ValidationError([ParamError(Sentence("MLX jobs do not support {{name}}", name=group), param="mlx_model")])
            if not isinstance(values, dict):
                raise ValidationError([ParamError(Sentence("MLX jobs need {{name}} parameters as a mapping", name=group), param="mlx_model")])
            rejected = [name for name in values if name not in allowed_scripts[group]]
            if rejected:
                raise ValidationError([ParamError(Sentence("MLX jobs do not support {{name}}", name=", ".join(sorted(rejected))), param="mlx_model")])
        self._require_mlx()

    def _require_mlx(self) -> None:
        """409 when no usable MLX sidecar exists — an ``mlx_model`` job may
        not run, retry, or be edited onto anything else (never a fallback)."""

        workers = self.workers
        if workers is None or not workers.mlx_available():
            raise JobError(Sentence("the MLX sidecar worker is not enabled or unavailable"), status=409)

    def _check_upscale_source(self, tab: str, file_id: str) -> None:
        from remi.ui import ParamError, ValidationError

        if tab != "txt2img":
            raise ValidationError([ParamError("only txt2img jobs Hires. fix an existing image", param="upscale_from")])
        record = self.files.get(file_id)
        if record is None or record.kind not in ("upload", "output") or not record.is_image:
            raise ValidationError([ParamError(Sentence("unknown image {{id}}", id=repr(file_id)), param="upscale_from")])

    def retry(self, job_id: str, *, user: str | None = None) -> Job:
        job = self.get(job_id)
        if job.status in (QUEUED, RUNNING):
            raise JobError(Sentence("the job has not finished"))
        return self._copy(job, user=user)

    def duplicate(self, job_id: str, *, user: str | None = None) -> Job:
        """Queue a copy of any job: right after it while it is queued, else at the end."""

        job = self.get(job_id)
        return self._copy(job, user=user, after=job.id if job.status == QUEUED else None)

    def _copy(self, job: Job, *, user: str | None, after: str | None = None) -> Job:
        if not job.replayable:
            raise JobError(Sentence("this job has arguments that do not map to the current parameters; open it in its form to queue it again"))
        self.validate(job.tab, job.core, job.scripts)  # the layout or its uploads may have changed
        if job.meta.get("mlx_model"):
            self._require_mlx()
        meta = {key: job.meta[key] for key in ("name", "upscale_from", "mlx_model") if job.meta.get(key)}
        new = self.store.add(job.tab, job.core, job.scripts, priority=job.priority, layout_hash=self.hash_layout(job.tab), schema_version=job.schema_version, summary=job.summary, user=user, retry_of=job.id, after=after, meta=meta or None)
        self._enqueued(new)
        self._changed()
        return new

    def update_params(self, job_id: str, core: dict[str, Any], scripts: dict[str, Any]) -> Job:
        """Replace a queued job's parameters (validated like a submission)."""

        from remi.ui.schema import SCHEMA_VERSION

        job = self.get(job_id)
        if job.status != QUEUED:
            raise JobError(Sentence("only queued jobs can be edited"))
        if job.meta.get("chain_id"):
            # its result is cached under the stage's parameters: edit the pipeline instead
            raise JobError(Sentence("this job is a pipeline stage; edit the pipeline and re-run it"))
        core, scripts = self._checked(job.tab, core, scripts)
        if job.meta.get("mlx_model"):
            self._check_mlx(Submission(job.tab, core, scripts), job.meta)
        updated = self.store.update_params(job_id, core, scripts, layout_hash=self.hash_layout(job.tab), schema_version=SCHEMA_VERSION, summary=_summary(core, job.tab))
        if updated is None:
            raise JobError(Sentence("the job started meanwhile"))
        self._changed()
        return updated

    def set_starred(self, ids: list[str], starred: bool) -> int:
        count = self.store.set_starred(ids, starred)
        self._changed()
        return count

    def clear_history(self, *, keep_starred: bool = True) -> int:
        count = self.store.clear_finished(keep_starred=keep_starred)
        self._changed()
        return count

    def add_imported(self, job: Job, *, source: str, source_id: str) -> Job:
        """Store an imported job (queued ones are announced like submissions)."""

        added = self.store.add_record(job, imported=(source, source_id))
        if added.status == QUEUED:
            self._enqueued(added)
        return added

    def changed(self) -> None:
        """Announce the queue state (after a batch of changes)."""

        self._changed()

    def interrupt(self, job_id: str) -> Job:
        """Stop the running job (keeping what it made) or cancel a queued one."""

        for _attempt in range(2):
            job = self.get(job_id)
            if job.status == RUNNING:
                self._user_interrupt(job_id)
            elif job.status == QUEUED and not self._cancel_queued(job):
                continue  # the worker claimed it between the read and the cancel: interrupt it
            break
        return self.get(job_id)

    def skip(self, job_id: str) -> None:
        if not self._signal(job_id, self._skips):
            raise JobError(Sentence("the job is not running"))

    def delete(self, job_id: str) -> None:
        """Cancel a running job, or remove a queued or finished one."""

        for _attempt in range(3):
            job = self.get(job_id)
            if job.status == RUNNING:
                if self._signal(job_id, self._cancelled):
                    return
                # not on the worker, yet still running in the store: the worker's end of it was
                # never saved (the store failed). It is over; record it so it can go.
                if self.get(job_id).status == RUNNING:
                    log.warning("job %s was left running by a store failure; it is marked interrupted", job_id)
                    message = END_NOT_SAVED
                    ended = self.store.finish(job_id, INTERRUPTED, error=message)
                    self._pending_done(job)  # the worker never got as far as dropping it from /internal/pending-tasks
                    # whoever waits for it (a pipeline stage) learns that it ended, as from the worker
                    self.bus.publish("job.failed", job_id=job.id, seq=job.seq, tab=job.tab, status=INTERRUPTED, error=message, errors=None, **({"outputs": ended.outputs} if ended and ended.outputs else {}))
                    self._notify_finished(ended)
            if self.store.delete(job_id):
                if job.status == QUEUED:
                    self._pending_done(job)
                    self._changed()
                    # it never ran: tell whoever waits for it (a pipeline stage) that it ended
                    self._notify_finished(replace(job, status=CANCELLED, error=DELETED))
                return
            # the worker claimed it between the read and the delete (the store keeps running
            # jobs): cancel it as the running job it now is
        raise JobError(Sentence("the job changed while it was being removed; try again"))

    def update(self, job_id: str, *, priority: int | None = None, forever: bool | None = None) -> Job:
        job = self.get(job_id)
        if forever and job.meta.get("chain_id"):
            # its copies would carry no chain and requeue each other on their own
            raise JobError(Sentence("a pipeline stage cannot generate forever"))
        updated = self.store.update(job_id, priority=priority, forever=forever)
        if updated is None:
            raise JobError(Sentence("no such job"), 404)
        self._changed()
        return updated

    def reorder(self, ids: list[str]) -> None:
        self.store.reorder(ids)
        self._changed()

    def move(self, job_id: str, *, after: str | None = None, before: str | None = None, priority: int | None = None) -> None:
        """Move a queued job next to a neighbour (see :meth:`JobStore.move`)."""

        self.get(job_id)
        if not self.store.move(job_id, after=after, before=before, priority=priority):
            raise JobError(Sentence("the job is not queued any more"))
        self._changed()

    def interrupt_all(self, *, clear_queue: bool = False, stop_forever: bool = True) -> None:
        """Interrupt whatever generates (also ``/sdapi`` requests)."""

        if stop_forever:
            self.store.clear_forever()
        if clear_queue:
            for job in self.store.queued():
                self._cancel_queued(job, notify=False)
        job = self._claimed
        if job is not None:
            self._user_interrupt(job.id)
        with self._cv:
            remote = list(self._external)
        for job_id in remote:
            self._user_interrupt(job_id)
        if job is None or self._current is None:
            self.state().interrupt()  # an /sdapi request or a GPU action
        self._changed()

    @contextlib.contextmanager
    def interruptible(self) -> Generator[Callable[[], bool], None, None]:
        """Around GPU work that is no job but that Interrupt stops (a local prompt upsampler):
        the caller holds :attr:`lock`, so :meth:`interrupt_all` flips the state for it. As a
        job's ``shared.state.begin()`` and end do, an interrupt left from before is cleared first
        (one pressed while nothing ran must not stop it at once) and the flag again afterwards
        (it must not reach whatever runs next). Yields whether Interrupt was pressed since."""

        def interrupted() -> bool:
            return bool(getattr(self.state(), "interrupted", False))

        def clear() -> None:
            state = self.state()
            if state is not None:
                state.interrupted = False

        clear()
        try:
            yield interrupted
        finally:
            clear()

    def set_paused(self, paused: bool) -> None:
        with self._cv:
            self._paused = paused
            self.store.set_meta("paused", "1" if paused else "0")
            self._cv.notify_all()
        self._changed()

    def stop_forever(self) -> int:
        count = self.store.clear_forever()
        self._changed()
        return count

    # endregion

    # region Internals

    def get(self, job_id: str) -> Job:
        job = self.store.get(job_id)
        if job is None:
            raise JobError(Sentence("no such job"), 404)
        return job

    @staticmethod
    def _requested_job_count(job: Job | None) -> int:
        if job is None or not isinstance(job.core, dict):
            return 0
        raw = job.core.get("batch_count")
        if raw is None:
            raw = job.core.get("n_iter")
        if isinstance(raw, bool):
            return 0
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    def _signal(self, job_id: str, bucket: set[str]) -> bool:
        """Record an interrupt/cancel (or skip, ``bucket`` ``_skips``) for
        the claimed job; flip ``shared.state`` now if the job has begun,
        else :meth:`_on_begin` does. False when ``job_id`` is not claimed.
        A job on a pool worker shares the signal buckets — its outcome is
        read back at :meth:`_finish` — but the signal goes to the worker
        (``shared.state`` is the parent's own)."""

        with self._cv:
            job = self._claimed
            if job is not None and job.id == job_id:
                bucket.add(job_id)
                if self._begun and self._current is job:
                    self._apply_signals(job_id)
                return True
            remote_job = self._external.get(job_id)
            if remote_job is None:
                return False
            workers = self.workers
            if bucket is self._skips:
                if job_id in self._cancelled:
                    raise JobError(Sentence("a job on a worker cannot be skipped"), status=409)
                action = "skip"
            else:
                bucket.add(job_id)
                after_current = job_id in self._after_current
                self._after_current.discard(job_id)
                if bucket is self._interrupted and job_id not in self._cancelled and after_current:
                    action = "stop_generating"
                else:
                    action = "cancel"
        if action == "skip":
            if workers is None or not workers.skip(job_id):
                raise JobError(Sentence("a job on a worker cannot be skipped"), status=409)
            return True
        if workers is not None:
            if action == "stop_generating":
                prog = workers.progress(job_id)
                job_count = prog.job_count if (prog is not None and prog.job_count > 0) else self._requested_job_count(remote_job)
                if job_count > 1:
                    workers.stop_generating(job_id)
                else:
                    workers.cancel(job_id)
            else:
                workers.cancel(job_id)
        return True

    def _user_interrupt(self, job_id: str) -> None:
        """Interrupt from the user. With ``interrupt_after_current`` the first
        one lets the image being made finish when the job makes more than
        one (A1111's "Don't Interrupt in the middle"); a second one stops at
        once."""

        with self._cv:
            if job_id not in self._interrupted and bool(self.option("interrupt_after_current", False)):
                self._after_current.add(job_id)
        self._signal(job_id, self._interrupted)

    def _apply_signals(self, job_id: str) -> None:
        state = self.state()
        after_current = job_id in self._after_current
        self._after_current.discard(job_id)
        job_count = getattr(state, "job_count", 0)
        if not isinstance(job_count, int) or job_count <= 0:
            job_count = self._requested_job_count(self._current or self._claimed)
        if job_id in self._interrupted and job_id not in self._cancelled and after_current and job_count > 1 and not getattr(state, "stopping_generation", False):
            self._skips.discard(job_id)
            if self._skip_event is not None:
                self._skip_event.clear()
            state.stop_generating()
        elif job_id in self._interrupted or job_id in self._cancelled:
            self._skips.discard(job_id)
            if self._skip_event is not None:
                self._skip_event.clear()
            state.interrupt()
        elif job_id in self._skips:
            self._skips.discard(job_id)
            if self._skip_event is not None:
                self._skip_event.set()
                return
            if self._current_ctx is not None:
                self._current_ctx.skipped = True
            state.skip()

    def _on_begin(self, job_id: str) -> None:
        """``JobContext.on_begin``: after ``shared.state.begin()`` reset the
        flags, apply what arrived before."""

        with self._cv:
            self._begun = True
            self._apply_signals(job_id)

    def _enqueued(self, job: Job) -> None:
        self._progress_pending(job)
        self.bus.publish("job.queued", job_id=job.id, seq=job.seq, tab=job.tab, position=self.store.count(QUEUED))
        with self._cv:
            self._cv.notify_all()

    def _cancel_queued(self, job: Job, *, notify: bool = True) -> bool:
        """False when ``job`` is not queued any more (the worker claimed it)."""

        if not self.store.cancel_queued(job.id):
            return False
        self._pending_done(job)
        self.bus.publish("job.failed", job_id=job.id, seq=job.seq, tab=job.tab, status=CANCELLED, error="Cancelled")
        self._notify_finished(self.store.get(job.id))
        if notify:
            self._changed()
        return True

    def _changed(self) -> None:
        try:
            self.bus.publish("queue.changed", **self.status())
        except Exception:  # a down store (status() counts it) must not take the worker loop with it
            log.exception("queue.changed")

    def _register_pending(self) -> None:
        for job in self.store.queued():
            self._progress_pending(job)

    @staticmethod
    def _progress_pending(job: Job) -> None:
        progress = sys.modules.get("modules.progress")
        if progress is not None:
            progress.add_task_to_queue(job.id_task)

    @staticmethod
    def _pending_done(job: Job) -> None:
        progress = sys.modules.get("modules.progress")
        if progress is not None:
            progress.pending_tasks.pop(job.id_task, None)

    def _runnable(self) -> bool:
        return self._stopping or (not self._paused and not self._holds and self.store.count(QUEUED) > 0)

    def _loop(self) -> None:
        while True:
            try:
                if not self._step():
                    return
            except Exception:  # the store failed (a full disk, a locked database): ask again later
                log.exception("job queue")
                with self._cv:
                    if self._stopping:
                        return
                    self._cv.wait(self.RETRY_DELAY)

    def _step(self) -> bool:
        """Claim and run the next job; ``False`` once the queue stops."""

        with self._cv:
            self._cv.wait_for(self._runnable)
            if self._stopping:
                return False
            job = self.store.claim_next()
            if job is not None:
                workers = self.workers
                remote = bool((job.meta or {}).get("mlx_model")) or (workers is not None and workers.external(job))
                if remote:
                    if workers is not None:
                        workers.claim(job)
                    self._external[job.id] = job
                else:
                    self._claimed = job
        if job is None:  # it cancelled queued jobs it cannot run: nothing is queued now
            self._changed()
            return True
        terminal: _Terminal | None = None
        finished: Job | None = None
        try:
            if remote:
                try:
                    terminal = self._run_remote(job)
                except BaseException as error:  # the worker outlives anything a job raises (SystemExit included)
                    log.exception("job %s", job.id)
                    terminal = self._failure_terminal(self._error_message(error))
                finally:
                    # A pre-dispatch stop or preparation failure never enters execute().
                    if workers is not None:
                        workers.release(job.id)
            else:
                try:
                    with self.lock:  # behind /sdapi requests and GPU actions
                        try:
                            terminal = self._run(job)
                        finally:
                            with self._cv:
                                self._begun = False  # before the lock goes: a signal past it is the next generation's
                except BaseException as error:  # the worker outlives anything a job raises (SystemExit included)
                    log.exception("job %s", job.id)
                    terminal = self._failure_terminal(self._error_message(error), retry=True)
            self._pending_done(job)
            # outside the lock: a recovering store may hold this for a while
            try:
                finished = self._finish(job, terminal.status, outputs=terminal.outputs, infotext=terminal.infotext, error=terminal.error, errors=terminal.errors, warnings=terminal.warnings)
            except BaseException:
                log.exception("settling job %s", job.id)
            if finished is not None and terminal is not None:
                # a lost finish answer is retried, and the read-back (finished) can disagree with
                # the planned terminal: the committed outcome wins, a failure cancelled while it
                # settled still publishes job.failed
                if finished.status == FAILED or (terminal.failed and finished.status in (CANCELLED, INTERRUPTED)):
                    self.bus.publish("job.failed", job_id=job.id, seq=job.seq, tab=job.tab, status=finished.status, error=finished.error, errors=finished.errors, **({"outputs": finished.outputs} if finished.outputs else {}))
                else:
                    warnings = finished.meta.get("warnings") or []
                    self.bus.publish("job.completed", job_id=job.id, seq=job.seq, tab=job.tab, status=finished.status, outputs=finished.outputs, infotext=finished.infotext, **({"warnings": warnings} if warnings else {}))
                self._notify_finished(finished)
                if finished.status == COMPLETED and terminal.repeat:  # reads the flag again: it may have been switched off while the job ran
                    again = self.store.requeue_forever(job.id)
                    if again is not None:
                        self._enqueued(again)
                elif finished.status == FAILED and terminal.status == FAILED and terminal.retry and self.option("queue_automatic_requeue_failed_task", False):
                    self._requeue_failed(job)
            # ``finished`` None: the job is gone, or the queue stopped with its outcome unsaved
        finally:
            with self._cv:
                if self._claimed is job:
                    self._claimed = None
                self._external.pop(job.id, None)
                if self._current is job:
                    self._current = None
                    self._current_ctx = None
                    self._skip_event = None
                self._begun = False
                self._interrupted.discard(job.id)
                self._after_current.discard(job.id)
                self._cancelled.discard(job.id)
                self._skips.discard(job.id)
                self._settling.discard(job.id)
                last = self._claimed is None and not self._external
                self._cv.notify_all()
        self._changed()
        if finished is not None and last:
            self._after_job(job.id)
        return True

    @staticmethod
    def _failure_terminal(message: str, *, errors: list[dict] | None = None, retry: bool = False) -> _Terminal:
        from remi.image_meta import utf8_text

        return _Terminal(status=FAILED, error=utf8_text(message), errors=errors, failed=True, retry=retry)
        # an exception naming a file that is not UTF-8 cannot be stored by SQLite

    def _finish(self, job: Job, status: str, **fields: Any) -> Job | None:
        """Persist the terminal outcome, retrying a store that fails. Answers the
        persisted job; ``None`` when nothing was saved and the queue is stopping
        (or the job is gone): the caller then emits no terminal notifications or
        followups. An already-finished job — a commit whose answer was lost — is
        returned as it is: the first successful commit wins, the planned status
        is never trusted over the persisted one. Retries back off quickly at
        first, then settle into one probe per :data:`RETRY_DELAY`, interruptible
        by :meth:`stop`."""

        delay, attempts = 0.03, 0
        while True:
            try:
                persisted = self.store.get(job.id)
                if persisted is None or persisted.status in FINISHED:
                    return persisted
                with self._cv:
                    if job.id in self._cancelled:
                        status = CANCELLED
                    elif job.id in self._interrupted:
                        status = INTERRUPTED
                return self.store.finish(job.id, status, **fields)
            except Exception:
                attempts += 1
                with self._cv:
                    first = job.id not in self._settling
                    self._settling.add(job.id)
                if first:
                    log.exception("saving the outcome of job %s", job.id)
                    self.bus.publish("queue.storage_pending", job_id=job.id)
                    self._changed()
                with self._cv:
                    if self._cv.wait_for(lambda: self._stopping, timeout=delay):
                        return None
                delay = self.RETRY_DELAY if attempts >= 3 else min(self.RETRY_DELAY, delay * 2)

    def _run(self, job: Job) -> _Terminal:
        """Run ``job``; the caller holds the generation lock. Answers the terminal
        outcome to persist — :meth:`_step` settles it outside the lock."""

        from remi.ui import ValidationError

        with self._cv:
            stopped = job.id in self._interrupted or job.id in self._cancelled
            if not stopped:
                self._current = job
        if stopped:  # interrupted while waiting for the lock: nothing made
            return _Terminal(status=CANCELLED if job.id in self._cancelled else INTERRUPTED)
        from remi import model_selection

        model_selection.apply_held()  # picked while the previous job ran: this job loads it
        self._notify_started(job)
        self.bus.publish("job.started", job_id=job.id, seq=job.seq, tab=job.tab)
        self._changed()
        ctx = JobContext(id_task=job.id_task, user=job.user, resolve_upload=self.files.resolve_upload, on_begin=lambda: self._on_begin(job.id))
        skip_event = threading.Event() if self.executor is run_job else None
        with self._cv:
            self._current_ctx = ctx
            self._skip_event = skip_event
        self._note_model_loading()
        warnings: list[dict[str, Any]] = []

        def _execute(j: Job, c: JobContext) -> Any:
            with worker_skips(skip_event), script_errors(warnings):
                return self.executor(j, c)

        try:
            result = self.dispatch(_execute, job, ctx)
        except ValidationError as error:
            return self._failure_terminal(str(error), errors=error.to_json()["errors"])
        except BaseException as error:  # an extension's sys.exit() fails its job, not the queue
            with self._cv:
                cancelled = job.id in self._cancelled
                interrupted = job.id in self._interrupted or ctx.interrupted
            if cancelled or interrupted:
                self._recover_from_oom(error)
                log.debug("job %s raised after %s", job.id, "cancel" if cancelled else "interrupt", exc_info=True)
                return _Terminal(status=CANCELLED if cancelled else INTERRUPTED, warnings=warnings[:MAX_WARNINGS])
            return self._failure_terminal(self._error_message(error), retry=True)
        finally:
            with self._cv:
                if self._current_ctx is ctx:
                    self._current_ctx = None
                if self._skip_event is skip_event:
                    self._skip_event = None
            self.poll()
        report = self._register(job, result or JobResult())
        outputs = report.outputs
        # an interrupt past the queue (/sdapi/v1/interrupt, an extension) flips the state only: the
        # job's context kept it (the state's flag is cleared when the job ends). Registration took a
        # moment — read the cancel/interrupt signals after it so they win over the storage report.
        interrupted = job.id in self._interrupted or ctx.interrupted
        status = CANCELLED if job.id in self._cancelled else INTERRUPTED if interrupted else COMPLETED
        notes = report.notes()
        warnings = [*notes, *(note for note in warnings if note not in notes)]
        for note in getattr(result, "warnings", None) or []:
            if note not in warnings:
                warnings.append(note)
        del warnings[MAX_WARNINGS:]
        info = (result.info if result else None) or next((output.get("infotext") for output in outputs if output.get("infotext")), None)
        if status == COMPLETED and report.error is not None:
            # every expected output failed to store: the run ends failed, keeping the outputs it did
            # save and its warnings; never requeued — a broken store fails every run the same way
            return _Terminal(status=FAILED, outputs=outputs, infotext=info, error=report.error, warnings=warnings, failed=True)
        return _Terminal(status=status, outputs=outputs, infotext=info, warnings=warnings, repeat=status == COMPLETED and not report.incomplete)

    def _remote_stopped(self, job_id: str) -> bool:
        """A signal the dispatch's own map may not know yet (it lands before
        ``execute`` registers): this job interrupted/cancelled, or stop."""

        with self._cv:
            return job_id in self._interrupted or job_id in self._cancelled or self._stopping

    def _run_remote(self, job: Job) -> _Terminal:
        """Run ``job`` on the worker pool: prepare the envelope under the
        generation lock (the options snapshot is taken there), then the IPC
        itself — a worker call that may run minutes — holds no lock."""

        workers = self.workers
        if workers is None:
            return self._failure_terminal("no worker dispatch is configured")
        from remi import model_selection

        with self.lock:  # only prepare/select options and snapshot; never execute IPC under this lock
            # a signal that landed while this job waited on the lock is honoured
            # before anything reaches a worker
            if self._remote_stopped(job.id):
                return _Terminal(status=CANCELLED if job.id in self._cancelled else INTERRUPTED)
            model_selection.apply_held()
            env = workers.prepare(job)
            self._notify_started(job)
        self.bus.publish("job.started", job_id=job.id, seq=job.seq, tab=job.tab)
        self._changed()
        result = workers.execute(job, env, cancelled=lambda: self._remote_stopped(job.id))
        warnings = list(result.warnings or [])[:MAX_WARNINGS]
        if result.status == FAILED and not result.errors:
            with self._cv:
                cancelled = job.id in self._cancelled
                interrupted = job.id in self._interrupted
            if cancelled or interrupted:
                log.debug("remote job %s failed after %s: %s", job.id, "cancel" if cancelled else "interrupt", result.error)
                return _Terminal(status=CANCELLED if cancelled else INTERRUPTED, outputs=list(result.outputs or []), infotext=result.infotext, warnings=warnings)
        from remi.jobs.runner import storage_partial

        return _Terminal(
            status=result.status,
            outputs=list(result.outputs or []),
            infotext=result.infotext,
            error=result.error,
            errors=result.errors,
            warnings=warnings,
            failed=result.status == FAILED,
            # the child registered its outputs: a completed run repeats, unless
            # its storage was partial — a gap must not requeue forever
            repeat=result.status == COMPLETED and not storage_partial(warnings),
        )

    def remote_progress(self, job_id: str) -> dict[str, Any] | None:
        """The last worker progress tick of a remote job (``GET /jobs``)."""

        workers = self.workers
        if workers is None:
            return None
        prog = workers.progress(job_id)
        if prog is None:
            return None
        return {
            "step": prog.step,
            "steps": prog.steps,
            "job_no": prog.job_no,
            "job_count": prog.job_count,
            "progress": round(prog.progress, 4),
            "eta": round(prog.eta, 2) if prog.eta is not None else None,
            "text": prog.text,
        }

    def external_ids(self) -> list[str]:
        """Job ids running on pool workers (services shutdown drains them)."""

        with self._cv:
            return list(self._external)

    def _requeue_failed(self, job: Job) -> None:
        """Queue a failed job again at the end (``queue_automatic_requeue_failed_task``),
        until it ran :data:`MAX_ATTEMPTS` times. Parameters the form rejects
        (``errors``) fail the same way every time: not retried."""

        attempt = job.meta.get("attempt", 1)
        attempt = attempt if isinstance(attempt, int) and attempt > 0 else 1
        if attempt >= MAX_ATTEMPTS or not job.replayable or job.meta.get("chain_id"):
            return  # a failed pipeline stage failed its chain: a retry would belong to nothing
        try:
            self.validate(job.tab, job.core, job.scripts)
        except Exception:
            return
        meta = {key: job.meta[key] for key in ("name", "upscale_from", "mlx_model") if job.meta.get(key)}
        # generate-forever as it is now: `job` is the run as it was claimed, before any stop
        again = self.store.requeue_failed(job, {**meta, "attempt": attempt + 1})
        log.info("Queued failed job #%d again as #%d (attempt %d of %d)", job.seq, again.seq, attempt + 1, MAX_ATTEMPTS)
        self._enqueued(again)

    def apply_retention(self, *, force: bool = False, now: float | None = None) -> int:
        """Deletes finished jobs older than ``queue_history_retention_days``
        (starred ones are kept; at most once an hour unless ``force``);
        returns how many went."""

        now = time.time() if now is None else now
        if not force and now - self._retention_checked < RETENTION_INTERVAL:
            return 0
        self._retention_checked = now
        days = RETENTION_DAYS.get(str(self.option("queue_history_retention_days", "Keep forever")), 0)
        if days <= 0:
            return 0
        count = self.store.clear_finished(keep_starred=True, before=now - days * 86400)
        if count:
            log.info("Deleted %d finished job(s) older than %d days from the queue history", count, days)
            self._changed()
        return count

    def _after_job(self, job_id: str) -> None:
        self.apply_retention()
        with self._cv:
            done = not self._stopping and self._claimed is None and not self._external and self.store.count(QUEUED) == 0
        last = self.store.get(job_id)
        # someone stopping the run by hand is at the computer
        if done and (last is None or last.status not in (INTERRUPTED, CANCELLED)) and not self._busy_elsewhere():
            self._queue_done()

    def recheck_done(self) -> None:
        """Work outside the queued jobs ended (a pipeline's last stage or its
        failure, off the worker): run ``queue_completion_action`` if that left
        the queue done. A job on the worker is left to ``_after_job``."""

        if self._idle():
            self._queue_done()

    def _queue_done(self) -> None:
        """The last queued job finished: ``queue_completion_action``, once
        (the setting goes back to "Do nothing", see remi/jobs/completion.py)."""

        with self._done_lock:  # the worker and a pipeline's upsampling thread may both get here
            action = str(self.option("queue_completion_action", completion.NOTHING))
            if action == completion.NOTHING or action not in completion.ACTIONS or action == self._spent_action:
                return
            self.set_option("queue_completion_action", completion.NOTHING)
            # frozen settings keep the action: run it once per process, not after every run
            self._spent_action = action if self.option("queue_completion_action", completion.NOTHING) == action else None
        self.when_done(action)

    def _idle(self) -> bool:
        with self._cv:
            idle = not self._stopping and self._claimed is None and not self._external and self._current is None and self.store.count(QUEUED) == 0
        return idle and not self._busy_elsewhere()

    def _perform_later(self, action: str) -> None:
        """The action after a short delay, unless a job started meanwhile (it then waits again)."""

        def rearm(action: str) -> None:
            with self._done_lock:
                current = str(self.option("queue_completion_action", completion.NOTHING))
                # another action is the user's pick meanwhile: theirs stands. The same one is
                # frozen settings keeping it (``_spent_action``): it has not run, so it is armed again.
                if current not in (completion.NOTHING, self._spent_action):
                    return
                self._spent_action = None
                if current == completion.NOTHING:
                    self.set_option("queue_completion_action", action)
            # the job that kept it waiting may have ended before the action was back: nothing
            # would run it then, so look again
            try:
                idle = self._idle()
            except Exception:
                log.exception("checking whether the queue is done")
                return
            if idle:
                self._queue_done()

        completion.perform_later(action, still_done=self._idle, rearm=rearm)

    @staticmethod
    def _recover_from_oom(error: BaseException) -> bool:
        # A failure before Forge starts must not initialize PyTorch and probe devices
        # just to format the error. A live backend supplies the OOM classifier.
        is_oom = getattr(sys.modules.get("backend.memory_management"), "is_oom", None)
        if is_oom is not None and isinstance(error, Exception) and is_oom(error):
            try:
                from modules import sd_models

                sd_models.unload_model_weights()
            except Exception:
                log.exception("unloading the model after running out of memory")
            return True
        return False

    @staticmethod
    def _error_message(error: BaseException) -> str:
        if JobQueue._recover_from_oom(error):
            return OUT_OF_MEMORY
        log.error("job failed", exc_info=error)
        return f"{type(error).__name__}: {error}"

    def _register(self, job: Job, result: JobResult) -> RegisteredOutputs:
        return register_result_outputs(self.files, job.id, job.tab, result)

    # endregion

    # region Model loading events

    def _note_model_loading(self) -> None:
        model = pending_model()
        if model is not None:
            self._loading_model = model
            self.bus.publish("model.loading", stage="loading", model=model)

    def poll(self) -> None:
        """Announce the end of a model load started by a job (called by the
        progress monitor and after each job)."""

        model = self._loading_model
        if model is None:
            return
        if pending_model() is None:
            self._loading_model = None
            self.bus.publish("model.loaded", model=model)
        elif self._current is None:
            self._loading_model = None
            self.bus.publish("model.loaded", model=model, error=MODEL_NOT_LOADED)

    # endregion


def pending_model() -> str | None:
    """The checkpoint the next generation will load, if it differs from the
    loaded one."""

    from remi import model_selection

    if (held := model_selection.held().get("sd_model_checkpoint")) is not None:
        return str(held)  # picked during the running job, loaded by the next one
    sd_models = sys.modules.get("modules.sd_models")
    data = getattr(sd_models, "model_data", None)
    params = getattr(data, "forge_loading_parameters", None)
    if not params or str(params) == getattr(data, "forge_hash", None):
        return None
    info = params.get("checkpoint_info") if isinstance(params, dict) else None
    return str(getattr(info, "title", None) or getattr(info, "name", None) or "model")
