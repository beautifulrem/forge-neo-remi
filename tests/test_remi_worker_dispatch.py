"""``JobQueue`` → ``QueueDispatch`` → real :class:`SubprocessWorker` children.

The services' queue claims jobs and executes them in child processes over the
JSON-lines protocol (``remi/worker/protocol.py``). These tests run real child
interpreters with a controlled ``handler_import`` (a file under ``tmp_path``):
the handler records what it saw (pid, ``CUDA_VISIBLE_DEVICES``, the settings
snapshot) in marker files and registers outputs into the shared
:class:`~remi.files.FileStore`, so the parent's result validation runs for
real. No model, no Forge bootstrap.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import psutil
import pytest

from remi.jobs import JobResult, Submission, run_inline
from remi.jobs.chains import StageSpec
from remi.jobs.queue import JobError
from remi.jobs.store import CANCELLED, COMPLETED, FAILED, INTERRUPTED, QUEUED, RUNNING
from remi.realtime import PreviewFrame
from remi.server import Services
from remi.testing import webui_state
from remi.ui import ValidationError
from remi.worker import InProcessWorker, MlxEnvironment, MlxSidecarWorker, SubprocessWorker, WorkerCapabilities, WorkerPool, WorkerResult
from remi.worker.dispatch import QueueDispatch
from remi.worker.protocol import JobEnvelope

HANDLER = """\
import json, os, time
from pathlib import Path
from remi.worker.protocol import PreviewChunk, WorkerProgress, WorkerResult

MARKERS = os.environ.get("REMI_TEST_MARKERS", "")

def _mark(name, data):
    if MARKERS:
        Path(MARKERS, name + ".json").write_text(json.dumps(data), encoding="utf-8")

def handle(envelope, emit_progress, emit_preview, cancel_event):
    core = envelope.core or {}
    _mark("job-" + envelope.job_id, {
        "pid": os.getpid(),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "settings": envelope.settings,
        "user": envelope.user,
        "seq": envelope.seq,
        "mlx_model": envelope.meta.get("mlx_model"),
    })
    emit_progress(WorkerProgress(job_id=envelope.job_id, seq=envelope.seq, step=1, steps=2, progress=0.5, text=str(core.get("progress_tag") or "half")))
    emit_preview(PreviewChunk.from_bytes(envelope.job_id, envelope.seq, 1, b"\\xff\\xd8\\xff\\xd9", fmt="jpeg"))
    action = core.get("action")
    if action == "crash":
        os._exit(137)
    if action == "stale_result":
        # a result line for another job id before the real one: the supervisor must ignore it
        print(json.dumps({"protocol_version": 1, "type": "result",
                          "payload": {"job_id": "someone-else", "status": "completed"}}), flush=True)
    if action == "bad_output":
        return WorkerResult(job_id=envelope.job_id, status="completed",
                            output_file_ids=["never-registered"],
                            outputs=[{"id": "never-registered", "kind": "image"}])
    if action == "no_outputs":
        return WorkerResult(job_id=envelope.job_id, status="completed")
    name = str(core.get("barrier") or "")
    if name:
        Path(MARKERS, "bar-" + name).write_text("x", encoding="utf-8")
        wait_for = list(core.get("wait_for") or [])
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if cancel_event.is_set():
                return WorkerResult(job_id=envelope.job_id, status="cancelled", error="Cancelled")
            if all((Path(MARKERS) / ("bar-" + other)).exists() for other in wait_for):
                break
            time.sleep(0.05)
    hold = float(core.get("hold_seconds") or 0)
    if hold > 0:
        deadline = time.monotonic() + hold
        while time.monotonic() < deadline:
            if cancel_event.is_set():
                return WorkerResult(job_id=envelope.job_id, status="cancelled", error="Cancelled")
            time.sleep(0.05)
    from PIL import Image
    from remi.files import FileStore
    files = FileStore(envelope.file_store_root)
    try:
        image = Image.new("RGB", (8, 8), (10, 20, 30))
        rec = files.save_output_image(image, "child:" + envelope.job_id, job_id=envelope.job_id, tab=envelope.tab)
    finally:
        files.close()
    _mark("out-" + envelope.job_id, {"id": rec.id, "path": rec.path})
    emit_progress(WorkerProgress(job_id=envelope.job_id, seq=envelope.seq, step=2, steps=2, progress=1.0, text="done"))
    warnings = []
    if action == "partial":
        # an output was written but not indexed: a completed run whose storage is partial
        from remi.jobs.texts import OUTPUT_INDEX_LOST
        warnings.append({"message": OUTPUT_INDEX_LOST, "values": {}})
    return WorkerResult(
        job_id=envelope.job_id,
        status="completed",
        output_file_ids=[rec.id],
        outputs=[{"id": rec.id, "kind": "image", "width": 8, "height": 8, "infotext": "child"}],
        infotext="child:" + envelope.job_id,
        warnings=warnings,
    )
"""


def _write_handler(tmp_path: Path, name: str = "dispatch_handler.py") -> str:
    handler = tmp_path / name
    handler.write_text(HANDLER, encoding="utf-8")
    return str(handler)


def _marker_dir(tmp_path: Path) -> Path:
    markers = tmp_path / "markers"
    markers.mkdir(exist_ok=True)
    return markers


def _worker(tmp_path: Path, markers: Path, worker_id: str, *, gpu: str | None = None, job_timeout: float = 30.0, **kwargs) -> SubprocessWorker:
    handler = _write_handler(tmp_path, f"handler_{worker_id}.py")
    return SubprocessWorker(
        worker_id=worker_id,
        gpu_id=gpu,
        handler_import=f"{handler}:handle",
        env={"REMI_TEST_MARKERS": str(markers)},
        startup_timeout=10.0,
        job_timeout=job_timeout,
        **kwargs,
    )


def _marker(markers: Path, name: str) -> dict:
    path = markers / f"{name}.json"
    assert path.is_file(), f"missing marker {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _dispatch_services(tmp_path: Path, pool: WorkerPool, **options) -> Services:
    """Services whose queue dispatches to ``pool`` (what ``--worker-*`` wiring does)."""

    options.setdefault("dispatch", run_inline)
    options.setdefault("realtime", False)
    options.setdefault("housekeeping", False)
    options.setdefault("lock", threading.Lock())
    # the test protocol keys ("action", "barrier", ...) are not form fields
    options.setdefault("validate", lambda tab, core, scripts: (core or {}, scripts or {}))
    # and there is no settings registry in these tests: defaults everywhere
    options.setdefault("option", lambda name, default: default)
    options.setdefault("set_option", lambda name, value: None)
    options.setdefault("hash_layout", lambda tab: f"test-{tab}")
    services = Services.create(tmp_path / "srv", **options)
    services.workers = pool
    services.queue.workers = QueueDispatch(pool, services.files, services.bus)
    return services


def _wait_status(services: Services, job_id: str, timeout: float = 60.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = services.store.get(job_id)
        if job is not None and job.status not in ("queued", "running"):
            return job.status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {services.store.get(job_id)}")


def test_independent_jobs_run_in_parallel_on_two_gpu_workers(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool(
        [
            _worker(tmp_path, markers, "worker-gpu-0", gpu="0"),
            _worker(tmp_path, markers, "worker-gpu-1", gpu="1"),
        ],
        mode="pool",
        dispatch_active=True,
    )
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        first = services.queue.submit(Submission("txt2img", {"prompt": "a", "action": "barrier", "barrier": "a", "wait_for": ["b"]}, {}))[0]
        second = services.queue.submit(Submission("txt2img", {"prompt": "b", "action": "barrier", "barrier": "b", "wait_for": ["a"]}, {}))[0]
        assert _wait_status(services, first.id) == COMPLETED
        assert _wait_status(services, second.id) == COMPLETED
        assert services.queue.wait_idle(10)
        # the barrier proves overlap: each handler only finished because the other was running
        marker_a, marker_b = _marker(markers, f"job-{first.id}"), _marker(markers, f"job-{second.id}")
        assert marker_a["pid"] != marker_b["pid"] and marker_a["pid"] != os.getpid()
        assert {marker_a["gpu"], marker_b["gpu"]} == {"0", "1"}
        for job in (first, second):
            out = _marker(markers, f"out-{job.id}")
            record = services.files.get(out["id"])
            assert record is not None and record.job_id == job.id and Path(record.path).is_file()
            assert services.store.get(job.id).outputs[0]["id"] == out["id"]
    finally:
        services.close()


def test_each_job_runs_exactly_once_with_own_progress_and_preview(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    events: list[dict] = []
    frames: list[PreviewFrame] = []

    class _Collector:
        def send_event(self, event):
            events.append(event)

        def send_frame(self, frame):
            frames.append(frame)

        def wants_frames(self):
            return True

    unsubscribe = services.bus.subscribe(_Collector())
    try:
        services.start()
        jobs = [services.queue.submit(Submission("txt2img", {"prompt": f"job {i}"}, {}))[0] for i in range(3)]
        statuses = [_wait_status(services, job.id) for job in jobs]
        assert statuses == [COMPLETED] * 3
        assert services.queue.wait_idle(10)
        for job in jobs:
            assert _marker(markers, f"job-{job.id}")["seq"] == job.seq  # one marker per job: ran once
            progress = [e for e in events if e.get("type") == "job.progress" and e.get("job_id") == job.id]
            assert progress and all(e.get("seq") == job.seq for e in progress)
            assert any(f.job_seq == job.seq for f in frames), job.id
        pids = {_marker(markers, f"job-{job.id}")["pid"] for job in jobs}
        assert len(pids) == 1  # one sequential worker, three runs
    finally:
        unsubscribe()
        services.close()


def test_a_chain_runs_its_stages_on_workers_exactly_once(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        chain = services.chains.create_chain(
            [
                StageSpec(kind="generate", tab="txt2img", core={"prompt": "stage one"}),
                StageSpec(kind="generate", tab="txt2img", core={"prompt": "stage two"}),
            ],
            name="remote chain",
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            chain = services.chains.store.get_chain(chain.id)
            if chain.status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert chain.status == "completed", [s.status for s in chain.stages]
        job_ids = [stage.job_id for stage in chain.stages]
        assert all(job_ids)
        for stage, job_id in zip(chain.stages, job_ids, strict=True):
            assert stage.status == "completed"
            assert _marker(markers, f"job-{job_id}")  # ran in the child
            assert services.store.get(job_id).outputs
        # stage two's job was queued only after stage one's outputs existed: exactly once each
        seqs = [services.store.get(job_id).seq for job_id in job_ids]
        assert seqs == sorted(seqs)
    finally:
        services.close()


def test_interrupt_stops_only_the_signalled_remote_job(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool(
        [_worker(tmp_path, markers, "worker-gpu-0", gpu="0"), _worker(tmp_path, markers, "worker-gpu-1", gpu="1")],
        mode="pool",
        dispatch_active=True,
    )
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        victim = services.queue.submit(Submission("txt2img", {"prompt": "victim", "action": "barrier", "barrier": "victim", "wait_for": ["never"]}, {}))[0]
        deadline = time.monotonic() + 30
        while not (markers / "bar-victim").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (markers / "bar-victim").is_file()
        survivor = services.queue.submit(Submission("txt2img", {"prompt": "survivor"}, {}))[0]
        services.queue.interrupt(victim.id)
        assert _wait_status(services, victim.id) == INTERRUPTED
        assert _wait_status(services, survivor.id) == COMPLETED
    finally:
        services.close()


def test_a_worker_crash_fails_the_job_and_the_next_job_succeeds(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        crashed = services.queue.submit(Submission("txt2img", {"prompt": "boom", "action": "crash"}, {}))[0]
        assert _wait_status(services, crashed.id) == FAILED
        assert "crashed" in (services.store.get(crashed.id).error or "").lower()
        # the supervisor respawned the worker: the next job runs on a new pid
        nxt = services.queue.submit(Submission("txt2img", {"prompt": "after"}, {}))[0]
        assert _wait_status(services, nxt.id) == COMPLETED
        assert _marker(markers, f"job-{nxt.id}")["pid"] != _marker(markers, f"job-{crashed.id}")["pid"]
        heartbeat = services.workers.get_worker("worker-0").status()
        assert heartbeat.state == "idle" and heartbeat.restarts == 1
    finally:
        services.close()


def test_stale_and_unregistered_results_are_rejected(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        # a result line carrying another job id is ignored; the real result completes the job
        stale = services.queue.submit(Submission("txt2img", {"prompt": "s", "action": "stale_result"}, {}))[0]
        assert _wait_status(services, stale.id) == COMPLETED
        # an output id the child never registered fails the job instead of being resaved
        bad = services.queue.submit(Submission("txt2img", {"prompt": "b", "action": "bad_output"}, {}))[0]
        assert _wait_status(services, bad.id) == FAILED
        error = services.store.get(bad.id).error or ""
        assert "never-registered" in error or "unregistered" in error.lower() or "unknown output" in error.lower()
    finally:
        services.close()


def test_settings_snapshot_filters_secrets_and_is_immutable(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        with webui_state():
            from modules import shared

            shared.opts.data["sd_model_checkpoint"] = "tiny-anima.safetensors"
            shared.opts.data["a_secret_api_key"] = "s3cret-value"
            shared.opts.data["ngrok_token"] = "tok"
            shared.opts.data["service_url"] = "https://internal.example"
            shared.opts.data["unserializable"] = object()
            services.start()
            job = services.queue.submit(Submission("txt2img", {"prompt": "settings"}, {}), user="tester")[0]
            assert _wait_status(services, job.id) == COMPLETED
            marker = _marker(markers, f"job-{job.id}")
            assert marker["user"] == "tester"
            settings = marker["settings"]
            assert settings.get("sd_model_checkpoint") == "tiny-anima.safetensors"
            assert "a_secret_api_key" not in settings and "ngrok_token" not in settings
            assert "service_url" not in settings and "unserializable" not in settings
            # the envelope is an immutable copy made when the job was prepared
            earlier = services.queue.workers.prepare(job)
            shared.opts.data["sd_model_checkpoint"] = "changed-later.safetensors"
            later = services.queue.workers.prepare(job)
            assert earlier.settings["sd_model_checkpoint"] == "tiny-anima.safetensors"
            assert earlier.settings is not shared.opts.data
            assert later.settings["sd_model_checkpoint"] == "changed-later.safetensors"
    finally:
        services.close()


def test_the_in_process_executor_is_never_a_fallback(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    calls = []

    def must_not_run(job, ctx):  # a local executor used as fallback would hide a dead worker
        calls.append(job.id)
        return JobResult()

    services = _dispatch_services(tmp_path, pool, executor=must_not_run)
    try:
        services.start()
        job = services.queue.submit(Submission("txt2img", {"prompt": "remote only"}, {}))[0]
        assert _wait_status(services, job.id) == COMPLETED
        assert calls == []
        assert _marker(markers, f"job-{job.id}")["pid"] != os.getpid()
    finally:
        services.close()


def test_services_stop_interrupts_remote_jobs_and_shuts_workers_down(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    services.start()
    job = services.queue.submit(Submission("txt2img", {"prompt": "hold", "action": "barrier", "barrier": "held", "wait_for": ["never"]}, {}))[0]
    deadline = time.monotonic() + 30
    while not (markers / "bar-held").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert (markers / "bar-held").is_file()
    proc = services.workers.get_worker("worker-0").status().pid
    assert proc is not None and proc != os.getpid()
    services.stop()
    assert services.queue.wait_idle(10)
    assert services.store.get(job.id).status in (INTERRUPTED, CANCELLED, FAILED)
    # no orphan: the child process is gone after the pool shutdown
    for _ in range(200):
        if not psutil.pid_exists(proc):
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"worker child {proc} survived services.stop()")
    services.close()


def test_the_queue_restarts_after_a_clean_stop(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        services.stop()
        services.start()
        job = services.queue.submit(Submission("txt2img", {"prompt": "again"}, {}))[0]
        assert _wait_status(services, job.id) == COMPLETED
    finally:
        services.close()


# region MLX jobs


def _mlx_env(available: bool) -> MlxEnvironment:
    return MlxEnvironment(available=available, platform_supported=True, mlx_version="0.22", mflux_version="0.6") if available else MlxEnvironment(available=False, platform_supported=False, reason="mlx missing")


def _fake_mlx_runner(envelope: JobEnvelope, output_path: Path, on_progress, cancel_event):
    from PIL import Image

    Image.new("RGB", (16, 16), (0, 200, 120)).save(output_path, format="PNG")
    return {"infotext": f"Backend: MLX Sidecar, Model: {envelope.model_checkpoint}", "model": envelope.model_checkpoint}


def _mlx_services(tmp_path: Path, *, mlx_worker: MlxSidecarWorker | None) -> Services:
    workers: list = [InProcessWorker(worker_id="worker-inprocess")]
    if mlx_worker is not None:
        workers.append(mlx_worker)
    pool = WorkerPool(workers, mode="inprocess", dispatch_active=True)
    return _dispatch_services(tmp_path, pool)


def test_mlx_jobs_run_on_the_sidecar_and_preserve_their_route(tmp_path):
    sidecar = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    services = _mlx_services(tmp_path, mlx_worker=sidecar)
    try:
        services.start()
        created = services.queue.submit(Submission("txt2img", {"prompt": "a cat", "width": 64, "height": 64}, {"sampler": {"steps": 4}, "seed": {"seed": 7}}, meta={"mlx_model": "schnell"}))[0]
        assert _wait_status(services, created.id) == COMPLETED
        job = services.store.get(created.id)
        assert job.meta.get("mlx_model") == "schnell" and job.outputs
        assert sidecar.status().jobs_completed == 1

        # the route survives a retry
        retried = services.queue.retry(created.id)
        assert retried.meta.get("mlx_model") == "schnell"
        assert _wait_status(services, retried.id) == COMPLETED
        assert sidecar.status().jobs_completed == 2
    finally:
        services.close()


def test_mlx_jobs_are_rejected_when_the_worker_is_missing_or_unavailable(tmp_path):
    # no sidecar at all
    services = _mlx_services(tmp_path, mlx_worker=None)
    try:
        with pytest.raises(JobError) as raised:
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {}, meta={"mlx_model": "schnell"}))
        assert raised.value.status == 409
    finally:
        services.close()

    # a sidecar whose environment is not usable
    services = _mlx_services(tmp_path, mlx_worker=MlxSidecarWorker(env_probe=lambda: _mlx_env(False)))
    try:
        with pytest.raises(JobError) as raised:
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {}, meta={"mlx_model": "schnell"}))
        assert raised.value.status == 409
    finally:
        services.close()

    # no dispatch configured at all (plain in-process services)
    services = _dispatch_services(tmp_path / "plain", WorkerPool([InProcessWorker(worker_id="worker-inprocess")], mode="inprocess"))
    services.queue.workers = None  # what plain in-process services look like
    try:
        with pytest.raises(JobError) as raised:
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {}, meta={"mlx_model": "schnell"}))
        assert raised.value.status == 409
    finally:
        services.close()


def test_mlx_submissions_only_allow_basic_txt2img_values(tmp_path):
    sidecar = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    services = _mlx_services(tmp_path, mlx_worker=sidecar)
    try:
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("img2img", {"prompt": "x"}, {}, meta={"mlx_model": "schnell"}))
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x", "styles": ["a"]}, {}, meta={"mlx_model": "schnell"}))
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {"enable_hr": {"scale": 2}}, meta={"mlx_model": "schnell"}))
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {}, upscale_from="up-1", meta={"mlx_model": "schnell"}))
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {}, meta={"mlx_model": "pro"}))
    finally:
        services.close()


# endregion


def test_prepare_builds_the_envelope_and_execute_validates_outputs(tmp_path):
    """Direct QueueDispatch coverage: prepare carries store root/meta/user; a
    result whose outputs are absent from the file store is failed, not resaved."""

    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    dispatch = services.queue.workers
    try:
        job = services.store.add("txt2img", {"prompt": "env"}, {})
        env = dispatch.prepare(job)
        assert env.job_id == job.id and env.seq == job.seq and env.tab == "txt2img"
        assert env.file_store_root == str(services.files.root)
        assert isinstance(env.settings, dict)

        # a WorkerResult naming a file id that does not exist must fail
        bad = dispatch._checked_result(job, WorkerResult(job_id=job.id, status="completed", output_file_ids=["ghost"], outputs=[{"id": "ghost"}]))
        assert bad.status == "failed" and "ghost" in (bad.error or "")
        wrong = dispatch._checked_result(job, WorkerResult(job_id="someone-else", status="completed"))
        assert wrong.status == "failed"
    finally:
        services.close()


# region Job isolation and cancellation


def test_settings_snapshot_deep_copies_redacts_nested_and_keeps_inference_keys(tmp_path):
    """The snapshot is a real JSON copy: nested secrets are scrubbed, later
    mutation of the options cannot reach the envelope, and legitimate
    inference settings like ``token_merging_ratio`` survive the filter."""

    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        with webui_state():
            from modules import shared
            from modules.options import OptionInfo

            shared.opts.add_option("nested_test_map", OptionInfo(default={}, label="nested map"))
            shared.opts.data["sd_model_checkpoint"] = "tiny-anima.safetensors"
            shared.opts.data["token_merging_ratio"] = 0.4  # an inference option, not a credential
            shared.opts.data["nested_test_map"] = {"inner_api_key": "s3cret", "keep": [1, 2]}
            services.start()
            job = services.queue.submit(Submission("txt2img", {"prompt": "nested"}, {}))[0]
            assert _wait_status(services, job.id) == COMPLETED
            settings = _marker(markers, f"job-{job.id}")["settings"]
            assert settings.get("token_merging_ratio") == 0.4
            assert settings.get("sd_model_checkpoint") == "tiny-anima.safetensors"
            nested = settings.get("nested_test_map")
            assert nested is not None and "inner_api_key" not in nested, settings
            # a snapshot taken before a mutation does not see it (deep copy)
            earlier = services.queue.workers.prepare(services.store.get(job.id))
            shared.opts.data["nested_test_map"]["keep"].append(99)
            assert earlier.settings["nested_test_map"]["keep"] == [1, 2]
            fresh = services.queue.workers.prepare(services.store.get(job.id))
            assert fresh.settings["nested_test_map"]["keep"] == [1, 2, 99]
    finally:
        services.close()


def test_each_remote_job_reports_its_own_progress(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool(
        [_worker(tmp_path, markers, "worker-gpu-0", gpu="0"), _worker(tmp_path, markers, "worker-gpu-1", gpu="1")],
        mode="pool",
        dispatch_active=True,
    )
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        first = services.queue.submit(Submission("txt2img", {"prompt": "a", "action": "barrier", "barrier": "pa", "wait_for": ["pb"], "progress_tag": "tag-a", "hold_seconds": 8}, {}))[0]
        second = services.queue.submit(Submission("txt2img", {"prompt": "b", "action": "barrier", "barrier": "pb", "wait_for": ["pa"], "progress_tag": "tag-b", "hold_seconds": 8}, {}))[0]
        deadline = time.monotonic() + 30
        progress_a = progress_b = None
        while time.monotonic() < deadline:
            progress_a = services.queue.remote_progress(first.id)
            progress_b = services.queue.remote_progress(second.id)
            if progress_a is not None and progress_b is not None:
                break
            time.sleep(0.05)
        assert progress_a is not None and progress_b is not None, (progress_a, progress_b)
        assert progress_a["text"] == "tag-a" and progress_b["text"] == "tag-b"  # not the first job's tick for both
        assert _wait_status(services, first.id) == COMPLETED
        assert _wait_status(services, second.id) == COMPLETED
    finally:
        services.close()


def test_a_cancel_reaches_a_job_while_it_waits_for_the_generation_lock(tmp_path):
    """An interrupt landing between the claim and ``execute`` registering its
    state (the job waits on the generation lock) must still stop the job:
    the dispatch checks the queue's signal buckets, not only its own map."""

    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        with services.queue.lock:  # the claimed job waits on the generation lock
            job = services.queue.submit(Submission("txt2img", {"prompt": "blocked"}, {}))[0]
            deadline = time.monotonic() + 10
            while services.store.get(job.id).status == QUEUED and time.monotonic() < deadline:
                time.sleep(0.02)
            assert services.store.get(job.id).status == RUNNING
            services.queue.interrupt(job.id)
        assert _wait_status(services, job.id) in (INTERRUPTED, CANCELLED)
        assert not (markers / f"job-{job.id}.json").exists()  # the job never reached the child
    finally:
        services.close()


def test_a_cancel_reaches_a_job_while_its_worker_is_still_starting(tmp_path):
    markers = _marker_dir(tmp_path)
    worker = _worker(tmp_path, markers, "worker-0")
    original_start = worker.start

    def slow_start() -> None:
        time.sleep(2.0)
        original_start()

    worker.start = slow_start  # type: ignore[method-assign]
    pool = WorkerPool([worker], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        job = services.queue.submit(Submission("txt2img", {"prompt": "not yet"}, {}))[0]
        deadline = time.monotonic() + 10
        while services.store.get(job.id).status == QUEUED and time.monotonic() < deadline:
            time.sleep(0.02)
        services.queue.interrupt(job.id)  # lands while the child is still booting
        assert _wait_status(services, job.id) in (INTERRUPTED, CANCELLED)
        assert not (markers / f"job-{job.id}.json").exists()  # the job never reached the child
    finally:
        services.close()


def test_a_partial_remote_result_does_not_repeat_forever(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        job = services.queue.submit(Submission("txt2img", {"prompt": "p", "action": "partial"}, {}, forever=True))[0]
        assert _wait_status(services, job.id) == COMPLETED
        assert services.queue.wait_idle(15)
        time.sleep(0.5)
        others, _cursor, _total = services.store.history(limit=50)
        assert [other.id for other in others if other.id != job.id] == []  # no requeue stood on partial storage
    finally:
        services.close()


def test_remote_workers_do_not_reuse_the_parent_stage_cache(tmp_path):
    """With an out-of-process pool the parent cannot know the child's model or
    settings: the fingerprint is empty, so a remote stage neither reuses a
    cached stage nor leaves a reusable entry (conservative limitation)."""

    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    try:
        services.start()
        services.chains.model_fingerprint = lambda: "fp:parent"  # a real fp would leak into remote cache keys
        assert services.chains._fingerprint() == ""
        chain = services.chains.create_chain(
            [StageSpec(kind="generate", tab="txt2img", core={"prompt": "a cat"}, scripts={"seed": {"seed": 5}})],
            name="remote cache",
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            chain = services.chains.store.get_chain(chain.id)
            if chain.status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert chain.status == "completed", [s.status for s in chain.stages]
        assert not services.chains.store.cached_file_ids()  # nothing reusable was written
        # a second identical chain runs the stage again rather than reusing it
        second = services.chains.create_chain(
            [StageSpec(kind="generate", tab="txt2img", core={"prompt": "a cat"}, scripts={"seed": {"seed": 5}})],
            name="remote cache again",
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            second = services.chains.store.get_chain(second.id)
            if second.status in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)
        assert second.status == "completed"
        assert second.stages[0].job_id != chain.stages[0].job_id
        assert _marker(markers, f"job-{second.stages[0].job_id}")  # it really ran again
    finally:
        services.close()


# endregion


# region MLX route hardening


def test_a_persisted_mlx_job_fails_when_the_sidecar_is_gone_never_local(tmp_path):
    """A queued ``mlx_model`` job that outlived its sidecar (server restarted
    without ``--worker-mlx``) fails: it must never run on the local executor."""

    pool = WorkerPool([InProcessWorker(worker_id="worker-inprocess")], mode="inprocess")
    services = _dispatch_services(tmp_path, pool)
    services.queue.workers = None  # restarted without any dispatch: the sidecar is gone
    calls: list[str] = []

    def must_not_run(job, ctx):
        calls.append(job.id)
        return JobResult()

    services.queue.executor = must_not_run
    try:
        job = services.store.add(
            "txt2img",
            {"prompt": "x", "width": 8, "height": 8},
            {"sampler": {"steps": 1}, "seed": {"seed": 1}},
            meta={"mlx_model": "schnell"},
        )
        services.start()
        assert _wait_status(services, job.id) == FAILED
        assert calls == []
    finally:
        services.close()


def test_mlx_output_storage_failure_fails_the_job_with_the_storage_note(tmp_path):
    """The sidecar reports a storage failure as a failed job with a warning."""

    from remi.files import FileStore
    from remi.jobs.texts import OUTPUT_WRITE_FAILED

    sidecar = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    services = _mlx_services(tmp_path, mlx_worker=sidecar)
    try:
        services.start()

        def refuse(self, *args, **kwargs):
            raise OSError("disk full")

        original = FileStore.save_output_image
        FileStore.save_output_image = refuse
        try:
            job = services.queue.submit(Submission("txt2img", {"prompt": "x", "width": 8, "height": 8}, {"sampler": {"steps": 1}, "seed": {"seed": 1}}, meta={"mlx_model": "schnell"}))[0]
            assert _wait_status(services, job.id) == FAILED
        finally:
            FileStore.save_output_image = original
        stored = services.store.get(job.id)
        warnings = stored.meta.get("warnings") or []
        assert any(note.get("message") == OUTPUT_WRITE_FAILED for note in warnings), stored.meta
    finally:
        services.close()


def test_mlx_routes_stay_rejected_when_the_sidecar_is_unavailable(tmp_path):
    sidecar = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    services = _mlx_services(tmp_path, mlx_worker=sidecar)
    try:
        services.start()
        job = services.queue.submit(Submission("txt2img", {"prompt": "x", "width": 8, "height": 8}, {"sampler": {"steps": 1}, "seed": {"seed": 1}}, meta={"mlx_model": "schnell"}))[0]
        assert _wait_status(services, job.id) == COMPLETED
        sidecar.stop()
        with pytest.raises(JobError) as raised:
            services.queue.retry(job.id)
        assert raised.value.status == 409
        with pytest.raises(JobError) as raised:
            services.queue.duplicate(job.id)
        assert raised.value.status == 409
        # a queued mlx job cannot be edited past the sidecar either
        queued = services.store.add("txt2img", {"prompt": "x", "width": 8, "height": 8}, {"sampler": {"steps": 1}}, meta={"mlx_model": "schnell"})
        with pytest.raises(JobError) as raised:
            services.queue.update_params(queued.id, {"prompt": "y", "width": 8, "height": 8}, {"sampler": {"steps": 1}})
        assert raised.value.status == 409
    finally:
        services.close()


def test_mlx_submissions_reject_malformed_and_multi_seed_groups(tmp_path):
    sidecar = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    services = _mlx_services(tmp_path, mlx_worker=sidecar)
    try:
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {"seed": {"seeds": [1, 2]}}, meta={"mlx_model": "schnell"}))
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {"seed": "not-a-map"}, meta={"mlx_model": "schnell"}))
        with pytest.raises(ValidationError):
            services.queue.submit(Submission("txt2img", {"prompt": "x"}, {"sampler": "not-a-map"}, meta={"mlx_model": "schnell"}))
    finally:
        services.close()


def test_checked_result_requires_real_output_records_of_the_job(tmp_path):
    markers = _marker_dir(tmp_path)
    pool = WorkerPool([_worker(tmp_path, markers, "worker-0")], mode="subprocess", dispatch_active=True)
    services = _dispatch_services(tmp_path, pool)
    dispatch = services.queue.workers
    try:
        # a valid registered output of this job
        services.start()
        real = services.queue.submit(Submission("txt2img", {"prompt": "make"}, {}))[0]
        assert _wait_status(services, real.id) == COMPLETED
        real_id = _marker(markers, f"out-{real.id}")["id"]

        other = services.store.add("txt2img", {"prompt": "env2"}, {})
        # an output registered for ANOTHER job must not pass
        stolen = dispatch._checked_result(other, WorkerResult(job_id=other.id, status="completed", output_file_ids=[real_id], outputs=[{"id": real_id, "kind": "image"}]))
        assert stolen.status == "failed"
        # duplicates are rejected
        dup = dispatch._checked_result(other, WorkerResult(job_id=other.id, status="completed", output_file_ids=[real_id, real_id], outputs=[{"id": real_id}, {"id": real_id}]))
        assert dup.status == "failed"
        # an id-only result is normalized from the store records
        normalized = dispatch._checked_result(real, WorkerResult(job_id=real.id, status="completed", output_file_ids=[real_id]))
        assert normalized.status == "completed" and normalized.outputs and normalized.outputs[0]["id"] == real_id
    finally:
        services.close()


# endregion


# region Worker lifecycle and configuration


def test_the_mlx_capabilities_are_the_real_adapter_contract(tmp_path):
    """The sidecar only ever invokes ``mflux-generate --model schnell|dev``
    (FLUX.1): one family, no free-VRAM guess (unified memory is not a free
    reading), and nothing "loaded" after the command exits."""

    from remi.files import FileStore

    mlx = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    caps = mlx.capabilities()
    assert caps.supported_families == ("flux",)
    assert caps.vram_free_mb is None
    assert caps.loaded_model is None
    files = FileStore(tmp_path / "files")
    try:
        res = mlx.execute(JobEnvelope(job_id="j1", seq=1, tab="txt2img", core={"prompt": "x"}, model_checkpoint="schnell", file_store_root=str(files.root)))
        assert res.status == "completed"
        assert mlx.capabilities().loaded_model == "schnell"  # an injected runner's report is kept
    finally:
        files.close()
    # a pool only offers the sidecar for the family it really serves
    pool = WorkerPool([mlx], mode="inprocess")
    assert pool.select_worker(preferred_backend="mlx-mflux", model_family="qwen21") is None
    assert pool.select_worker(preferred_backend="mlx-mflux", model_family="flux") is mlx


def test_a_services_restart_re_arms_the_stopped_sidecar(tmp_path):
    """``services.stop`` -> ``start``: the dispatch re-probes a sidecar the pool
    shutdown left stopped — a usable MLX job does not die with the restart."""

    sidecar = MlxSidecarWorker(env_probe=lambda: _mlx_env(True), runner=_fake_mlx_runner)
    services = _mlx_services(tmp_path, mlx_worker=sidecar)
    services.start()
    services.stop()
    assert sidecar.status().state == "stopped"
    assert not services.queue.workers.mlx_available()
    try:
        services.start()
        assert sidecar.status().state == "idle"
        assert services.queue.workers.mlx_available()
        created = services.queue.submit(Submission("txt2img", {"prompt": "x"}, {}, meta={"mlx_model": "schnell"}))[0]
        assert _wait_status(services, created.id) == COMPLETED
    finally:
        services.close()


class _SlowBootWorker:
    """A forge-pytorch worker whose ``start`` blocks until the test releases it."""

    worker_id = "worker-slow-0"

    def __init__(self) -> None:
        self.booting = threading.Event()
        self.release_boot = threading.Event()
        self.stops = 0

    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(backend="forge-pytorch", device="cpu")

    def is_alive(self) -> bool:
        return False

    def start(self) -> None:
        self.booting.set()
        self.release_boot.wait(30)

    def stop(self) -> None:
        self.stops += 1

    def execute(self, envelope: JobEnvelope, **kwargs) -> WorkerResult:  # pragma: no cover - never reached
        raise AssertionError("a raced-boot worker must never run a job")


def test_a_worker_finishing_its_boot_after_shutdown_is_stopped_not_kept(tmp_path):
    """``shutdown`` during ``_ensure_started``: the fresh child is stopped on
    the spot — a late boot never survives the dispatch going down."""

    worker = _SlowBootWorker()
    services = _dispatch_services(tmp_path, WorkerPool([worker], mode="subprocess"))
    dispatch = services.queue.workers
    errors: list[BaseException] = []

    def boot() -> None:
        try:
            dispatch._ensure_started("forge-pytorch")
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=boot, daemon=True)
    try:
        thread.start()
        assert worker.booting.wait(10)
        dispatch.shutdown()  # pool.shutdown() stops the worker once already
        worker.release_boot.set()
        thread.join(10)
        assert errors and "shut down" in str(errors[0])
        assert worker.stops >= 2  # the pool shutdown and the raced-boot cleanup
    finally:
        worker.release_boot.set()
        thread.join(10)
        services.close()


def test_close_refuses_to_close_stores_while_queue_threads_live(tmp_path, monkeypatch):
    """A ``queue.stop`` that cannot finish keeps the stores open: closing them
    under a live queue thread would corrupt the DBs, so ``close`` refuses."""

    services = _dispatch_services(tmp_path, WorkerPool([InProcessWorker(worker_id="worker-inprocess")], mode="inprocess"))
    services.start()
    monkeypatch.setattr(services.queue, "stop", lambda *args, **kwargs: False)
    try:
        with pytest.raises(RuntimeError, match="did not stop"):
            services.close()
    finally:
        monkeypatch.undo()
        services.close()  # nothing live: the real close works


def test_worker_gpus_and_cpu_is_refused(tmp_path):
    """``--cpu`` + ``--worker-gpus``: a GPU worker cannot run a CPU-only server."""

    from types import SimpleNamespace

    from remi.server.services import worker_options_from_cmd_opts

    flags = SimpleNamespace(worker_process=False, worker_gpus="0", worker_mlx=False, cpu=True)
    with pytest.raises(ValueError, match="cpu"):
        worker_options_from_cmd_opts(flags)
    assert worker_options_from_cmd_opts(SimpleNamespace(worker_process=False, worker_gpus="0", worker_mlx=False, cpu=False)) == (False, "0", False)


INVALID_GPU_SPECS = ["", "   ", ", ", "0,,1", ",0", "0,", "GPU--", "1,bad", "٤"]
"""every way ``--worker-gpus`` used to silently shrink or fall back in-process"""


@pytest.mark.parametrize("spec", INVALID_GPU_SPECS)
def test_invalid_worker_gpus_fail_closed(tmp_path, monkeypatch, spec):
    """An empty or garbage ``--worker-gpus`` refuses startup everywhere the
    spec is consumed — it may not inherit the environment list, shrink, or
    quietly fall back to the in-process worker."""

    from types import SimpleNamespace

    from remi.server.launch import worker_mode_summary
    from remi.server.services import worker_options_from_cmd_opts
    from remi.worker.pool import create_default_pool

    monkeypatch.setenv("REMI_WORKER_GPUS", "2")  # an explicit invalid flag must not inherit this
    flags = SimpleNamespace(worker_process=False, worker_gpus=spec, worker_mlx=False, cpu=False)
    with pytest.raises(ValueError, match="worker-gpus"):
        worker_options_from_cmd_opts(flags)
    with pytest.raises(ValueError, match="worker-gpus"):
        worker_mode_summary(flags)
    root = tmp_path / "never-created"
    with pytest.raises(ValueError, match="worker-gpus"):
        Services.create(root, worker_gpus=spec, realtime=False, housekeeping=False)
    assert not root.exists()
    with pytest.raises(ValueError, match="worker-gpus"):
        create_default_pool(worker_process=True, worker_gpus=spec)


def test_worker_gpu_env_alone_is_strict_too(tmp_path, monkeypatch):
    """No ``--worker-gpus`` flag + ``REMI_WORKER_GPUS=' , '``: still refused
    (the env list goes through the same strict parse)."""

    from types import SimpleNamespace

    from remi.server.services import worker_options_from_cmd_opts

    monkeypatch.setenv("REMI_WORKER_GPUS", " , ")
    with pytest.raises(ValueError, match="worker-gpus"):
        worker_options_from_cmd_opts(SimpleNamespace(worker_process=False, worker_mlx=False, cpu=False))
    root = tmp_path / "never-created"
    with pytest.raises(ValueError, match="worker-gpus"):
        Services.create(root, realtime=False, housekeeping=False)
    assert not root.exists()


def test_worker_gpu_env_blank_keeps_default_inprocess(tmp_path, monkeypatch):
    """``REMI_WORKER_GPUS=''`` (set but empty) is "not configured": default
    in-process startup, no error."""

    from types import SimpleNamespace

    from remi.server.launch import worker_mode_summary
    from remi.server.services import worker_options_from_cmd_opts

    monkeypatch.setenv("REMI_WORKER_GPUS", "")
    flags = SimpleNamespace(worker_process=False, worker_mlx=False, cpu=False)
    assert worker_options_from_cmd_opts(flags) == (False, None, False)
    assert worker_mode_summary(flags) is None


def test_worker_gpus_decimal_ids_normalize_and_dedupe(monkeypatch):
    """``0,00, 01,1`` names two workers (``0`` and ``1``): decimal ids are
    canonicalized before dedupe, and the canonical string propagates."""

    from types import SimpleNamespace

    from remi.server.launch import worker_mode_summary
    from remi.server.services import worker_options_from_cmd_opts
    from remi.worker.pool import parse_worker_gpus

    monkeypatch.delenv("REMI_WORKER_GPUS", raising=False)
    assert parse_worker_gpus("0,00, 01,1", strict=True) == ["0", "1"]
    flags = SimpleNamespace(worker_process=False, worker_gpus="0,00, 01,1", worker_mlx=False, cpu=False)
    assert worker_options_from_cmd_opts(flags) == (False, "0,1", False)
    assert worker_mode_summary(flags) == "Worker mode: pool (GPUs: 0, 1)"


def test_parse_worker_gpus_contract_edges():
    """Strict rejects an explicitly empty list; the permissive utility keeps
    its old drop-with-warning behaviour for non-CLI callers."""

    from remi.worker.pool import parse_worker_gpus

    with pytest.raises(ValueError, match="worker-gpus"):
        parse_worker_gpus([], strict=True)
    assert parse_worker_gpus("0,,1") == ["0", "1"]
    assert parse_worker_gpus(None, strict=True) == []
    assert parse_worker_gpus("GPU-ab12-CD", strict=True) == ["GPU-ab12-CD"]


# endregion
