"""The queue worker survives failures of its own store (a full disk, a locked
database), settles terminal outcomes against it (``_finish`` retries) and
commits repeat submissions atomically (``JobStore.add_many``)."""

from __future__ import annotations

import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from PIL import Image

from remi.files import FileStore
from remi.jobs import JobError, JobQueue, JobResult, JobStore, Submission, run_inline
from remi.jobs.store import CANCELLED, COMPLETED, FAILED, INTERRUPTED, QUEUED, RUNNING, Job
from remi.realtime import EventBus
from remi.server.testing import WS_URL, FakeState, StubExecutor, server_app


def wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_reporting_a_failure_does_not_start_the_backend(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "backend.memory_management":
            pytest.fail("An early job failure must not initialize the backend")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "backend.memory_management", raising=False)
    monkeypatch.setattr(builtins, "__import__", guard)
    assert JobQueue._error_message(RuntimeError("boom")) == "RuntimeError: boom"


def test_reporting_an_oom_still_unloads_the_model(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import modules
    from remi.jobs.texts import OUT_OF_MEMORY

    unload = Mock()
    monkeypatch.setitem(sys.modules, "backend.memory_management", SimpleNamespace(is_oom=lambda exc: isinstance(exc, MemoryError)))
    monkeypatch.setattr(modules, "sd_models", SimpleNamespace(unload_model_weights=unload), raising=False)
    assert JobQueue._error_message(MemoryError()) == OUT_OF_MEMORY
    unload.assert_called_once_with()


def test_a_store_error_while_claiming_does_not_end_the_worker(tmp_path, monkeypatch):
    files = FileStore(tmp_path / "files")
    jobs = JobStore(tmp_path / "jobs.db")
    state = FakeState()
    ran: list[str] = []

    def execute(job, ctx):
        ran.append(job.id)
        return JobResult(images=[Image.new("RGB", (8, 8))], infotexts=["x"], info="x")

    queue = JobQueue(jobs, files, EventBus(), executor=execute, dispatch=run_inline, lock=threading.Lock(), validate=lambda *a: None, state=lambda: state, hash_layout=lambda tab: "h")
    monkeypatch.setattr(JobQueue, "RETRY_DELAY", 0.05)
    claim = jobs.claim_next
    failures = {"left": 1}

    def flaky_claim():
        if failures["left"]:
            failures["left"] -= 1
            raise sqlite3.OperationalError("database or disk is full")
        return claim()

    monkeypatch.setattr(jobs, "claim_next", flaky_claim)
    queue.start()
    try:
        [job] = queue.submit(Submission(tab="txt2img", core={"prompt": "fox"}, scripts={}))
        assert wait_for(lambda: job.id in ran), "the worker stopped after the store failed once"
        assert queue._thread is not None and queue._thread.is_alive()
    finally:
        queue.stop()
        jobs.close()
        files.close()


def test_a_job_left_running_by_a_store_failure_can_be_deleted(webui, tmp_path):
    files = FileStore(tmp_path / "files")
    jobs = JobStore(tmp_path / "jobs.db")
    queue = JobQueue(jobs, files, EventBus(), executor=lambda job, ctx: None, dispatch=run_inline, lock=threading.Lock(), validate=lambda *a: None, state=FakeState, hash_layout=lambda tab: "h")
    from modules import progress  # the registry behind /internal/pending-tasks

    try:
        [job] = queue.submit(Submission(tab="txt2img", core={"prompt": "fox"}, scripts={}))
        assert job.id_task in progress.pending_tasks
        # the worker claimed it, then could not save its end: running in the store, on no worker
        assert jobs.claim_next().id == job.id
        ended = []
        queue.add_completion_hook(ended.append)  # a pipeline stage waiting for it
        queue.delete(job.id)
        assert jobs.get(job.id) is None
        assert [(j.id, j.status) for j in ended] == [(job.id, "interrupted")]
        assert job.id_task not in progress.pending_tasks  # nothing left "pending" for it
    finally:
        jobs.close()
        files.close()


@dataclass
class Rig:
    files: FileStore
    jobs: JobStore
    bus: EventBus
    queue: JobQueue
    events: list[dict[str, Any]] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)


@contextmanager
def rig(tmp_path, *, executor: Callable[..., Any] | None = None, option: Callable[..., Any] | None = None, when_done: Callable[[str], None] | None = None, paused: bool = False) -> Iterator[Rig]:
    files = FileStore(tmp_path / "files")
    jobs = JobStore(tmp_path / "jobs.db")
    bus = EventBus()
    state = FakeState()
    executed: list[str] = []

    def execute(job, ctx):
        executed.append(job.id)
        return JobResult()

    options: dict[str, Any] = {}
    if option is not None:
        options["option"] = option
    if when_done is not None:
        options["when_done"] = when_done
    queue = JobQueue(jobs, files, bus, executor=executor or execute, dispatch=run_inline, lock=threading.Lock(), validate=lambda *a: None, state=lambda: state, hash_layout=lambda tab: "h", **options)
    r = Rig(files, jobs, bus, queue, executed=executed)
    bus.subscribe(type("Sub", (), {"send_event": lambda self, e: r.events.append(e), "send_frame": lambda self, f: None})())
    queue.start()
    if paused:
        queue.set_paused(True)
    try:
        yield r
    finally:
        queue.stop()
        jobs.close()
        files.close()


def pending_tasks() -> int:
    progress = sys.modules.get("modules.progress")
    return len(getattr(progress, "pending_tasks", {})) if progress is not None else 0


# region Atomic repeat submissions


def reject_second(jobs: JobStore) -> Callable[[], None]:
    """A trigger aborting the second row of a batch while it is armed; the
    returned callable disarms it (no schema changes, just a flag row)."""

    jobs._db.execute("CREATE TABLE IF NOT EXISTS test_flags (name TEXT PRIMARY KEY, armed INTEGER)")
    jobs._db.execute("INSERT OR REPLACE INTO test_flags VALUES ('reject_second', 1)")
    jobs._db.execute("CREATE TEMP TRIGGER reject_second BEFORE INSERT ON jobs WHEN (SELECT COUNT(*) FROM jobs) = 1 AND (SELECT armed FROM test_flags WHERE name = 'reject_second') = 1 BEGIN SELECT RAISE(ABORT, 'second'); END")

    def disarm() -> None:
        jobs._db.execute("UPDATE test_flags SET armed = 0 WHERE name = 'reject_second'")

    return disarm


def test_atomic_repeat_inserts_all_or_nothing(tmp_path):
    """A batch whose second row fails commits nothing: no jobs, no events, no
    progress entries, no idempotency record; the same key then queues all 3."""

    with rig(tmp_path, paused=True) as r:
        progress_before = pending_tasks()
        disarm = reject_second(r.jobs)
        with pytest.raises(sqlite3.IntegrityError):
            r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-atomic")
        assert r.jobs.count(QUEUED) == 0
        assert not [e for e in r.events if e["type"] == "job.queued"]
        assert pending_tasks() == progress_before
        assert r.queue.recent.lookup(None, "k-atomic") is None
        disarm()
        jobs = r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-atomic")
        assert len(jobs) == 3 and len({job.id for job in jobs}) == 3
        assert r.jobs.count(QUEUED) == 3
        again = r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-atomic")
        assert [job.id for job in again] == [job.id for job in jobs]
        assert r.jobs.count(QUEUED) == 3


def test_atomic_repeat_announcements_see_the_whole_batch(tmp_path):
    """Every ``job.queued`` of a batch is published after all of it committed."""

    with rig(tmp_path, paused=True) as r:
        counts = []

        class Sub:
            def send_event(self, event):
                if event["type"] == "job.queued":
                    counts.append(r.jobs.count(QUEUED))

            def send_frame(self, frame):
                pass

        r.bus.subscribe(Sub())
        jobs = r.queue.submit(Submission("txt2img", {}, {}, repeat=3))
        assert len(jobs) == 3
        assert counts == [3, 3, 3]


def test_atomic_repeat_a_lost_answer_replays_the_committed_batch(tmp_path):
    """A response lost after the commit replays the same jobs when retried —
    even once they finished: nothing is announced or marked pending again."""

    with rig(tmp_path) as r:
        pending_before = pending_tasks()
        jobs = r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-fault")
        assert r.queue.wait_idle(10)
        assert all(r.jobs.get(job.id).status == COMPLETED for job in jobs)
        again = r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-fault")
        assert [job.id for job in again] == [job.id for job in jobs]
        assert len([e for e in r.events if e["type"] == "job.queued"]) == 3
        assert pending_tasks() == pending_before


def test_atomic_repeat_a_notification_error_does_not_reject_the_batch(tmp_path):
    """An announcement failure keeps the committed jobs and does not stop the
    announcements of the rest of the batch."""

    with rig(tmp_path, paused=True) as r:
        calls = {"n": 0}
        real = r.queue._enqueued

        def flaky(job):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("the subscriber dropped")
            real(job)

        r.queue._enqueued = flaky
        jobs = r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-notify")
        assert len(jobs) == 3 and calls["n"] == 3
        assert r.jobs.count(QUEUED) == 3
        announced = [e["job_id"] for e in r.events if e["type"] == "job.queued"]
        assert announced == [jobs[0].id, jobs[2].id]


def test_atomic_repeat_two_callers_share_one_batch(tmp_path):
    """Two same-key submissions racing on a barrier share a single batch."""

    with rig(tmp_path, paused=True) as r:
        barrier = threading.Barrier(3)
        answers: list[list[Job]] = []
        errors: list[BaseException] = []

        def caller() -> None:
            try:
                barrier.wait(5)
                answers.append(r.queue.submit(Submission("txt2img", {}, {}, repeat=3), key="k-race"))
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=caller) for _ in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait(5)
        for thread in threads:
            thread.join(5)
        assert not errors and len(answers) == 2
        assert [job.id for job in answers[0]] == [job.id for job in answers[1]]
        assert len(answers[0]) == 3 and r.jobs.count(QUEUED) == 3


def test_atomic_repeat_a_conflict_is_still_rejected(tmp_path):
    with rig(tmp_path, paused=True) as r:
        r.queue.submit(Submission("txt2img", {"prompt": "a"}, {}), key="k-conflict")
        with pytest.raises(JobError) as error:
            r.queue.submit(Submission("txt2img", {"prompt": "b"}, {}), key="k-conflict")
        assert error.value.status == 409
        assert r.jobs.count(QUEUED) == 1


def test_atomic_add_many_commits_one_transaction(tmp_path):
    jobs = JobStore(tmp_path / "solo.db")
    try:
        template = Job(id="", seq=0, tab="txt2img", core={"prompt": "x"}, scripts={}, created=time.time())
        made = jobs.add_many(template, 3)
        assert len(made) == 3 and len({job.id for job in made}) == 3
        assert all(job.status == QUEUED and job.seq for job in made)
        assert jobs.count(QUEUED) == 3
        assert [job.position for job in jobs.queued()] == sorted(job.position for job in made)
    finally:
        jobs.close()


# endregion

# region Settle: persisting a job's outcome against a failing store


def flaky_finish(jobs: JobStore, fail: Callable[[int], bool]) -> dict[str, int]:
    """Wrap ``store.finish``; ``fail(call_number)`` decides whether that call
    raises instead of committing. Returns the call counter."""

    real = jobs.finish
    calls = {"n": 0}

    def wrapped(job_id, status, **fields):
        calls["n"] += 1
        if fail(calls["n"]):
            raise sqlite3.OperationalError("database is locked")
        return real(job_id, status, **fields)

    jobs.finish = wrapped
    return calls


def test_settle_retries_a_pre_commit_failure(tmp_path):
    with rig(tmp_path) as r:
        calls = flaky_finish(r.jobs, lambda n: n == 1)
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == COMPLETED
        assert calls["n"] == 2 and len(r.executed) == 1
        assert len([e for e in r.events if e["type"] == "job.completed"]) == 1
        assert not [e for e in r.events if e["type"] == "job.failed"]
        assert len([e for e in r.events if e["type"] == "queue.storage_pending"]) == 1


def test_settle_a_post_commit_failure_is_not_rewritten(tmp_path):
    """A commit whose answer was lost is not finished a second time: the
    read-back disambiguates it and the first commit wins."""

    with rig(tmp_path) as r:
        real = r.jobs.finish
        calls = {"n": 0}

        def wrapped(job_id, status, **fields):
            calls["n"] += 1
            result = real(job_id, status, **fields)
            if calls["n"] == 1:
                raise sqlite3.OperationalError("the commit landed but the answer was lost")
            return result

        r.jobs.finish = wrapped
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == COMPLETED
        assert calls["n"] == 1
        assert len([e for e in r.events if e["type"] == "job.completed"]) == 1


def test_settle_storage_pending_until_recovery(tmp_path):
    with rig(tmp_path) as r:
        gate = threading.Event()
        flaky_finish(r.jobs, lambda n: not gate.is_set())
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert wait_for(lambda: r.queue.storage_pending() == [job.id], 10)
        assert not r.queue.wait_idle(0.4)  # unsettled: not idle
        assert r.queue.status()["storage_pending"] == [job.id]
        assert any(e.get("storage_pending") == [job.id] for e in r.events if e["type"] == "queue.changed")
        gate.set()
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == COMPLETED
        assert r.queue.storage_pending() == [] and "storage_pending" not in r.queue.status()
        assert len([e for e in r.events if e["type"] == "queue.storage_pending"]) == 1
        assert len([e for e in r.events if e["type"] == "job.completed"]) == 1


def test_settle_repeated_failures_recover_and_publish_once(tmp_path):
    with rig(tmp_path) as r:
        calls = flaky_finish(r.jobs, lambda n: n <= 3)
        hook_jobs: list[str] = []
        r.queue.add_completion_hook(lambda finished: hook_jobs.append(finished.id))
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert r.queue.wait_idle(10)
        assert calls["n"] == 4
        assert hook_jobs == [job.id]
        assert len([e for e in r.events if e["type"] == "queue.storage_pending"]) == 1
        assert len([e for e in r.events if e["type"] == "job.completed"]) == 1
        assert len(r.executed) == 1


def test_settle_an_interrupt_during_recovery_wins(tmp_path):
    """A signal arriving while the outcome settles still flips the status."""

    with rig(tmp_path) as r:
        gate = threading.Event()
        flaky_finish(r.jobs, lambda n: not gate.is_set())
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert wait_for(lambda: r.queue.storage_pending() == [job.id], 10)
        r.queue._user_interrupt(job.id)
        gate.set()
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == INTERRUPTED
        completed = [e for e in r.events if e["type"] == "job.completed"]
        assert len(completed) == 1 and completed[0]["status"] == INTERRUPTED


def test_settle_a_deleted_job_gets_no_terminal_events(tmp_path):
    with rig(tmp_path) as r:
        gate = threading.Event()
        flaky_finish(r.jobs, lambda n: not gate.is_set())
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert wait_for(lambda: r.queue.storage_pending() == [job.id], 10)
        r.jobs._exec("DELETE FROM jobs WHERE id = ?", (job.id,))
        gate.set()
        assert r.queue.wait_idle(10)
        assert r.jobs.get(job.id) is None
        assert not [e for e in r.events if e["type"] in ("job.completed", "job.failed")]


def test_settle_abandons_on_stop_and_recover_marks_interrupted(tmp_path):
    """Stopping while the store is down leaves the job running; the next
    ``start()`` marks it interrupted rather than re-inferring an outcome."""

    with rig(tmp_path) as r:
        flaky_finish(r.jobs, lambda n: True)  # the store never comes back
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert wait_for(lambda: r.queue.storage_pending() == [job.id], 10)
        assert r.queue.stop(timeout=10)
        assert r.jobs.get(job.id).status == RUNNING
        assert r.queue.storage_pending() == []
        assert not [e for e in r.events if e["type"] in ("job.completed", "job.failed")]
        r.queue.start()
        assert r.jobs.get(job.id).status == INTERRUPTED
        assert r.queue.wait_idle(5)


def test_settle_a_degraded_stop_runs_no_completion_action(tmp_path):
    """Nothing was saved when the queue stopped: ``_after_job`` does not run,
    so the queue completion action (even a power action) is never fired."""

    done: list[str] = []

    def option(name, default=None):
        return "Shut down" if name == "queue_completion_action" else default

    with rig(tmp_path, option=option, when_done=done.append) as r:
        flaky_finish(r.jobs, lambda n: True)
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert wait_for(lambda: r.queue.storage_pending() == [job.id], 10)
        assert r.queue.stop(timeout=10)
        assert done == []


def test_settle_an_interrupted_finish_runs_no_completion_action(tmp_path):
    """An outcome persisted as interrupted does not fire the completion action."""

    done: list[str] = []

    def option(name, default=None):
        return "Shut down" if name == "queue_completion_action" else default

    with rig(tmp_path, option=option, when_done=done.append) as r:
        gate = threading.Event()
        flaky_finish(r.jobs, lambda n: not gate.is_set())
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert wait_for(lambda: r.queue.storage_pending() == [job.id], 10)
        r.queue._user_interrupt(job.id)
        gate.set()
        assert r.queue.wait_idle(10)
        assert r.jobs.get(job.id).status == INTERRUPTED
        assert done == []


def test_settle_a_pre_dispatch_failure_is_terminal(tmp_path, monkeypatch):
    """A crash before dispatch (applying a held model selection) settles the
    job failed: it does not stay running for the next restart to find."""

    import remi.model_selection

    def boom() -> None:
        raise RuntimeError("held model failed to load")

    monkeypatch.setattr(remi.model_selection, "apply_held", boom)
    with rig(tmp_path) as r:
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == FAILED
        assert "held model failed to load" in (finished.error or "")
        assert len(r.executed) == 0
        assert len([e for e in r.events if e["type"] == "job.failed"]) == 1


def test_settle_chain_downstream_runs_exactly_once(tmp_path):
    """A stage whose outcome settles late still triggers its downstream once."""

    from test_remi_chain_lifecycle import rig as chain_rig
    from test_remi_chain_lifecycle import seeded

    with chain_rig(tmp_path) as r:
        calls = flaky_finish(r.jobs, lambda n: n == 1)
        chain = r.wait(r.runner.create_chain(seeded(42)).id)
        assert chain is not None and chain.status == "completed"
        assert [stage.status for stage in chain.stages] == ["completed", "completed"]
        assert len(r.executed) == 2
        assert calls["n"] == 3  # failed once + retried on stage 1, clean on stage 2


def test_settle_a_committed_failure_outranks_the_proposed_success(tmp_path):
    """A finish reply that was lost had actually committed FAILED: the read-back
    publishes that outcome — one ``job.failed`` with the stored error, never a
    ``job.completed`` — and the divergence is not re-queued."""

    with rig(tmp_path) as r:
        real = r.jobs.finish
        calls = {"n": 0}

        def wrapped(job_id, status, **fields):
            calls["n"] += 1
            if calls["n"] == 1:
                real(job_id, FAILED, error="the commit said no")
                raise sqlite3.OperationalError("the commit landed but the answer was lost")
            return real(job_id, status, **fields)

        r.jobs.finish = wrapped
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == FAILED and finished.error == "the commit said no"
        failed = [e for e in r.events if e["type"] == "job.failed"]
        assert len(failed) == 1 and failed[0]["status"] == FAILED and failed[0]["error"] == "the commit said no"
        assert not [e for e in r.events if e["type"] == "job.completed"]
        assert calls["n"] == 1 and r.jobs.count(QUEUED) == 0  # the first commit wins, nothing is rewritten


def test_settle_a_committed_success_outranks_the_proposed_failure(tmp_path):
    """The mirror divergence: the executor's failure was proposed but the lost
    reply had committed COMPLETED — ``job.completed`` is published instead of
    ``job.failed`` and the divergence is not re-queued even with auto-requeue on."""

    def boom(job, ctx):
        raise RuntimeError("the executor blew up")

    def option(name, default=None):
        return name == "queue_automatic_requeue_failed_task" or default

    with rig(tmp_path, executor=boom, option=option) as r:
        real = r.jobs.finish
        calls = {"n": 0}

        def wrapped(job_id, status, **fields):
            calls["n"] += 1
            if calls["n"] == 1:
                real(job_id, COMPLETED, outputs=[], infotext="won anyway")
                raise sqlite3.OperationalError("the commit landed but the answer was lost")
            return real(job_id, status, **fields)

        r.jobs.finish = wrapped
        job = r.queue.submit(Submission("txt2img", {}, {}))[0]
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished is not None and finished.status == COMPLETED and finished.infotext == "won anyway"
        completed = [e for e in r.events if e["type"] == "job.completed"]
        assert len(completed) == 1 and completed[0]["status"] == COMPLETED
        assert not [e for e in r.events if e["type"] == "job.failed"]
        assert r.jobs.count(QUEUED) == 0  # the proposed failure is not re-queued


def test_an_oom_after_an_interrupt_still_unloads_the_model(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import modules

    unload = Mock()
    monkeypatch.setitem(sys.modules, "backend.memory_management", SimpleNamespace(is_oom=lambda exc: isinstance(exc, MemoryError)))
    monkeypatch.setattr(modules, "sd_models", SimpleNamespace(unload_model_weights=unload), raising=False)

    def executor(job, ctx):
        ctx.interrupted = True
        raise MemoryError()

    with rig(tmp_path, executor=executor) as r:
        [job] = r.queue.submit(Submission("txt2img", {}, {}))
        assert r.queue.wait_idle(10)
        finished = r.jobs.get(job.id)
        assert finished.status == INTERRUPTED
        assert finished.error is None
        unload.assert_called_once_with()


@pytest.mark.parametrize(
    ("trigger", "expected_status"),
    [("interrupt", INTERRUPTED), ("cancel", CANCELLED), ("external", INTERRUPTED)],
)
def test_post_interrupt_exception_settles_cleanly_and_runs_next_job(webui, tmp_path, trigger, expected_status):
    """An exception raised after interrupt, cancel, or external ctx.interrupted
    settles as interrupted/cancelled with error=None and job.completed, then
    the next queued job runs and attributes its outputs cleanly."""

    state = FakeState()
    stub = StubExecutor(state)
    e1_started = threading.Event()
    e1_release = threading.Event()

    def executor(job, ctx):
        if job.core.get("prompt") == "early-int":
            state.begin()
            if ctx.on_begin is not None:
                ctx.on_begin()
            e1_started.set()
            assert e1_release.wait(10)
            if trigger == "external":
                ctx.interrupted = True
            raise TypeError("'NoneType' object is not iterable")
        return stub(job, ctx)

    with server_app(tmp_path, state=state, executor=executor) as server, server.client.websocket_connect(WS_URL) as socket:
        socket.receive_json()  # hello
        socket.receive_json()  # initial queue.changed

        e1_id = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "early-int"}, "scripts": {}}).json()["job_id"]
        assert e1_started.wait(10)
        e2_id = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "after-early-int"}, "scripts": {}}).json()["job_id"]

        if trigger == "interrupt":
            assert server.client.post(f"/api/v2/jobs/{e1_id}/interrupt").status_code == 200
        elif trigger == "cancel":
            assert server.client.delete(f"/api/v2/jobs/{e1_id}").status_code == 204
        e1_release.set()

        assert server.services.queue.wait_idle(10)

        ws_events: list[dict[str, Any]] = []
        while True:
            msg = socket.receive_json()
            ws_events.append(msg)
            if msg.get("type") in ("job.completed", "job.failed") and msg.get("job_id") == e2_id:
                break

        e1 = server.client.get(f"/api/v2/jobs/{e1_id}").json()
        assert e1["status"] == expected_status
        assert e1["error"] is None
        assert e1["outputs"] == []

        e2 = server.client.get(f"/api/v2/jobs/{e2_id}").json()
        assert e2["status"] == COMPLETED
        assert e2["error"] is None
        assert e2["core"] == {"prompt": "after-early-int"}
        assert e2["summary"] == "after-early-int"
        assert (e2["infotext"] or "").startswith("after-early-int")
        assert len(e2["outputs"]) == 1

        gallery = server.client.get("/api/v2/outputs").json()["items"]
        assert [item["id"] for item in gallery] == [e2["outputs"][0]["id"]]
        assert gallery[0]["job_id"] == e2_id

        lifecycle = [(e["type"], e.get("job_id"), e.get("status")) for e in ws_events if e.get("type") in ("job.started", "job.completed", "job.failed")]
        assert lifecycle == [
            ("job.started", e1_id, None),
            ("job.completed", e1_id, expected_status),
            ("job.started", e2_id, None),
            ("job.completed", e2_id, COMPLETED),
        ]


@pytest.mark.parametrize(
    ("trigger", "expected_status"),
    [("interrupt", INTERRUPTED), ("cancel", CANCELLED)],
)
def test_remote_failure_after_interrupt_or_cancel_settles_cleanly(tmp_path, trigger, expected_status):
    """A remote worker returning FAILED (without validation errors) after an
    interrupt or cancel settles as interrupted/cancelled with error=None and
    publishes job.completed rather than job.failed."""

    from remi.worker.protocol import WorkerResult

    started = threading.Event()
    release = threading.Event()

    class FakeWorkers:
        def claim(self, job: Job) -> None:
            pass

        def release(self, job_id: str) -> None:
            pass

        def external(self, job: Job) -> bool:
            return True

        def prepare(self, job: Job) -> dict[str, Any]:
            return {"job_id": job.id}

        def execute(self, job: Job, env: Any, *, cancelled: Callable[[], bool] | None = None) -> WorkerResult:
            started.set()
            assert release.wait(10)
            return WorkerResult(job_id=job.id, status=FAILED, error="TypeError: 'NoneType' object is not iterable", outputs=[{"id": "saved"}], infotext="partial batch")

        def cancel(self, job_id: str) -> None:
            pass

    with rig(tmp_path) as r:
        r.queue.workers = FakeWorkers()  # type: ignore[assignment]
        [job] = r.queue.submit(Submission("txt2img", {"prompt": "remote-int"}, {}))
        assert started.wait(10)
        if trigger == "interrupt":
            r.queue._user_interrupt(job.id)
        else:
            r.queue.delete(job.id)
        release.set()
        assert r.queue.wait_idle(10)

        finished = r.jobs.get(job.id)
        assert finished is not None
        assert finished.status == expected_status
        assert finished.error is None
        assert finished.outputs == [{"id": "saved"}]
        assert finished.infotext == "partial batch"
        completed = [e for e in r.events if e["type"] == "job.completed" and e.get("job_id") == job.id]
        assert len(completed) == 1 and completed[0]["status"] == expected_status
        assert not [e for e in r.events if e["type"] == "job.failed"]


# endregion
