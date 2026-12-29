"""What a generation entry point needs to know about the job running it."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event
from typing import Any

from remi.ui.context import Context, UploadResolver

_worker_skip: ContextVar[Event | None] = ContextVar("worker_skip", default=None)


@contextmanager
def worker_skips(event: Event | None) -> Generator[None, None, None]:
    """Bind the worker's skip requests to the processing thread for this job only."""
    token = _worker_skip.set(event)
    try:
        yield
    finally:
        _worker_skip.reset(token)


def consume_worker_skip(state: Any) -> bool:
    """Consume a pending request at a point where the current image can safely be skipped."""
    event = _worker_skip.get()
    if event is None or not event.is_set():
        return False
    event.clear()
    if not state.interrupted and not state.skipped:
        state.skip()
    return state.skipped


@dataclass
class JobContext:
    """Passed to ``run_txt2img`` / ``run_img2img`` / ``run_extras_named``.

    ``resolve_upload`` turns upload ids into PIL images / file paths (the
    jobs layer's upload store; batch inputs should carry their original file
    name as ``image.filename``); ``extra`` carries anything the caller wants
    the processing object to see (set as attributes on ``p``); ``on_begin``
    runs right after ``shared.state.begin()`` (the queue re-applies an
    interrupt or skip that arrived before the job started); ``interrupted``
    tells the caller afterwards whether ``shared.state`` was interrupted while
    the job ran (also past the queue: ``/sdapi/v1/interrupt``), and ``skipped``
    whether any iteration was skipped (even when a later iteration cleared
    ``shared.state.skipped``), since the flags themselves are cleared when the
    job ends."""

    id_task: str = ""
    user: str | None = None
    resolve_upload: UploadResolver | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    on_begin: Callable[[], None] | None = None
    interrupted: bool = False
    skipped: bool = False

    def context(self) -> Context:
        return Context(resolve_upload=self.resolve_upload)


@contextmanager
def job_state(job: JobContext) -> Generator[None, None, None]:
    """``shared.state`` and the progress registry around one job: a fresh state (so an
    interrupt or skip of the previous job does not leak into this one), the
    task marked current while it runs, and the flags cleared afterwards.
    Serialising jobs (one at a time, on the main thread) is the caller's."""

    from modules import progress, shared

    id_task = job.id_task or None
    state: Any = shared.state
    state.begin(job=job.id_task or "(remi)")
    progress.start_task(id_task)
    orig_skip = getattr(state, "skip", None)
    has_instance_skip = "skip" in getattr(state, "__dict__", {})
    wrapped_skip = False
    if callable(orig_skip):

        def _record_skip(*args: Any, **kwargs: Any) -> Any:
            job.skipped = True
            return orig_skip(*args, **kwargs)

        try:
            state.skip = _record_skip
            wrapped_skip = True
        except (AttributeError, TypeError):
            wrapped_skip = False
    try:
        if job.on_begin is not None:
            job.on_begin()
        yield
    finally:
        job.interrupted = job.interrupted or bool(state.interrupted)
        job.skipped = job.skipped or bool(state.skipped)
        if wrapped_skip and orig_skip is not None:
            if has_instance_skip:
                state.skip = orig_skip
            else:
                try:
                    delattr(state, "skip")
                except AttributeError:
                    state.skip = orig_skip
        progress.finish_task(id_task)
        state.end()
        state.skipped = False
        state.interrupted = False
        state.stopping_generation = False
        state.job_count = 0
        state.job = ""


def apply_job_extra(p: Any, job: JobContext) -> Any:
    """Attach caller-provided ``job.extra`` attributes onto processing object ``p``."""

    for name, value in job.extra.items():
        setattr(p, name, value)
    return p


def run_with_job(job: JobContext | None, fn: Callable[[], Any], *, log_stdout: bool = False) -> Any:
    """Run ``fn`` inside :func:`job_state` (when ``job`` is given) and optionally log ``processed.js()``."""

    import sys

    from remi.setting_values import setting

    if job is not None:
        with job_state(job):
            processed = fn()
    else:
        processed = fn()
    if log_stdout and setting("samples_log_stdout", False):
        sys.stdout.write(f"{processed.js()}\n")
    return processed


def run_processing(p: Any, script_runner: Any, *, job: JobContext | None = None, log_stdout: bool = False) -> Any:
    """Execute ``p`` through ``script_runner`` (falling back to ``process_images``) inside ``closing(p)``."""

    from contextlib import closing

    from modules import processing, shared

    def _exec() -> Any:
        with closing(p):
            processed = script_runner.run(p, *p.script_args)
            if processed is None:
                processed = processing.process_images(p)
        if shared.total_tqdm is not None:
            shared.total_tqdm.clear()
        return processed

    return run_with_job(job, _exec, log_stdout=log_stdout)
