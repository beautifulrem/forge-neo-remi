"""The persistent job queue and its routes (stub executor, no model)."""

import sqlite3
import threading
import time

import pytest

from remi.jobs import JobStore
from remi.jobs.store import CANCELLED, COMPLETED, FAILED, INTERRUPTED, QUEUED, RUNNING
from remi.server.testing import FakeState, StubExecutor, server_app
from remi.testing import webui_state


def submit(server, prompt="a cat", **extra):
    response = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": prompt}, "scripts": {}, **extra})
    assert response.status_code == 201, response.text
    return response.json()


def wait_until(predicate, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def events_of(services):
    seen = []

    class Recorder:
        def send_event(self, event):
            seen.append(event)

        def send_frame(self, frame):
            seen.append(frame)

    services.bus.subscribe(Recorder())
    return seen


# region Lifecycle


def test_a_job_runs_and_its_outputs_are_served(server):
    events = events_of(server.services)
    created = submit(server, "a red fox")
    assert server.services.queue.wait_idle()

    job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
    assert job["status"] == "completed"
    assert job["core"] == {"prompt": "a red fox"} and job["layout_hash"] and job["schema_version"] == 1
    assert job["summary"] == "a red fox" and job["infotext"].startswith("a red fox")
    [output] = job["outputs"]
    assert output["kind"] == "image" and (output["width"], output["height"]) == (16, 8)

    image = server.client.get(f"/api/v2/files/{output['id']}")
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    gallery = server.client.get("/api/v2/outputs").json()
    assert [item["id"] for item in gallery["items"]] == [output["id"]] and gallery["items"][0]["job_id"] == created["job_id"]

    types = [event["type"] for event in events if isinstance(event, dict)]
    assert types.index("job.queued") < types.index("job.started") < types.index("job.completed")
    completed = next(event for event in events if isinstance(event, dict) and event["type"] == "job.completed")
    assert completed["job_id"] == created["job_id"] and completed["seq"] == created["seq"] and completed["outputs"][0]["id"] == output["id"]


def test_outputs_whose_file_is_gone_are_marked_missing(server):
    """History rows tell the client which thumbnails no longer exist, so it shows
    a placeholder instead of requesting them (a 404 in the browser console each)."""

    import os

    created = submit(server, "a fox")
    assert server.services.queue.wait_idle()
    [output] = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()["outputs"]
    assert not output.get("missing")
    os.remove(server.services.files.get(output["id"]).path)
    listed = next(job for job in server.client.get("/api/v2/jobs").json()["items"] if job["id"] == created["job_id"])
    assert [item["missing"] for item in listed["outputs"]] == [True]
    assert server.client.get(f"/api/v2/jobs/{created['job_id']}").json()["outputs"][0]["missing"] is True


def test_a_page_of_jobs_looks_its_outputs_up_in_one_query(server):
    import os

    made = [submit(server, f"fox {index}")["job_id"] for index in range(3)]
    assert server.services.queue.wait_idle()
    gone = server.client.get(f"/api/v2/jobs/{made[1]}").json()["outputs"][0]["id"]
    os.remove(server.services.files.get(gone).path)
    statements: list[str] = []
    db = server.services.files._db
    db.set_trace_callback(statements.append)
    try:
        listed = {job["id"]: job for job in server.client.get("/api/v2/jobs").json()["items"]}
    finally:
        db.set_trace_callback(None)
    assert [[bool(output.get("missing")) for output in listed[job_id]["outputs"]] for job_id in made] == [[False], [True], [False]]
    assert len([sql for sql in statements if "FROM files" in sql]) == 1


def test_the_executor_gets_the_named_values_and_an_upload_resolver(server):
    submit(server, "dog", priority=3)
    assert server.services.queue.wait_idle()
    job, ctx = server.executor.calls[-1]
    assert job.tab == "txt2img" and job.core == {"prompt": "dog"} and job.priority == 3
    assert ctx.id_task == f"task(remi-{job.id})" and ctx.resolve_upload == server.services.files.resolve_upload


def test_invalid_values_are_rejected_before_queueing(server):
    response = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"width": "wide", "cfg_scale": "nan"}, "scripts": {"nope": {}}})
    assert response.status_code == 422
    errors = {(error["owner"], error["param"]) for error in response.json()["errors"]}
    assert ("core", "width") in errors and ("nope", None) in errors
    assert server.services.store.count(QUEUED) == 0 and server.client.get("/api/v2/jobs").json()["total"] == 0


def test_img2img_needs_its_source_image_and_known_uploads(server):
    response = server.client.post("/api/v2/jobs", json={"tab": "img2img", "core": {"init_img": "unknownupload1234"}})
    assert response.status_code == 422
    assert any(error["param"] == "init_img" for error in response.json()["errors"])


def test_a_failing_job_reports_its_error(webui, tmp_path):
    state = FakeState()
    executor = StubExecutor(state, error=RuntimeError("boom"))
    with server_app(tmp_path, state=state, executor=executor) as server:
        events = events_of(server.services)
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == FAILED and job["error"] == "RuntimeError: boom" and job["outputs"] == []
        failed = [event for event in events if isinstance(event, dict) and event["type"] == "job.failed"]
        assert failed and failed[0]["error"] == "RuntimeError: boom"


def test_a_job_refusing_values_when_it_runs_keeps_their_fields(webui, tmp_path):
    """A value the job refused only when it ran (a style deleted while it waited): the stored
    errors and the job.failed event name its owner and param next to the sentence, as the 422
    of a submission does, so the UI can say which field it is about."""

    from remi.ui import ParamError, Sentence, ValidationError

    refused = ValidationError([ParamError(Sentence("unknown style {{name}}", name="'gone'"), owner="core", param="styles"), ParamError("unknown parameter", owner="sampler", param="nope")])
    state = FakeState()
    executor = StubExecutor(state, error=refused)
    with server_app(tmp_path, state=state, executor=executor) as server:
        events = events_of(server.services)
        created = submit(server)
        assert server.services.queue.wait_idle()
        expected = [
            {"owner": "core", "param": "styles", "message": "unknown style 'gone'", "template": "unknown style {{name}}", "params": {"name": "'gone'"}},
            {"owner": "sampler", "param": "nope", "message": "unknown parameter"},
        ]
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == FAILED and job["errors"] == [{**entry, "template": entry.get("template"), "params": entry.get("params")} for entry in expected]
        listed = next(item for item in server.client.get("/api/v2/jobs").json()["items"] if item["id"] == created["job_id"])
        assert listed["errors"] == job["errors"]
        [failed] = [event for event in events if isinstance(event, dict) and event["type"] == "job.failed"]
        assert failed["errors"] == expected


def test_a_job_failing_with_text_utf8_cannot_hold_still_ends_failed(webui, tmp_path):
    """An exception naming a file whose name is not UTF-8 (Linux keeps its bytes as
    surrogates): SQLite refused the error text, so the job never ended."""

    state = FakeState()
    executor = StubExecutor(state, error=OSError("cannot open x\udc80.png"))
    with server_app(tmp_path, state=state, executor=executor) as server:
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == FAILED and job["error"] == "OSError: cannot open x\ufffd.png"


def test_script_errors_during_a_job_become_its_warnings(webui, tmp_path, monkeypatch):
    """A script hook that raises is reported by the script runner and skipped; the job
    completes and says so (history and the job.completed event) instead of failing silently.
    The failure also counts against the script's extension in Extensions → Diagnostics."""

    from modules import errors, paths_internal
    from remi import ui

    monkeypatch.setattr(paths_internal, "extensions_dir", "/x/extensions")
    ui.diagnostics.reset("ADetailer")

    state = FakeState()
    stub = StubExecutor(state)

    def executor(job, ctx):
        if stub.calls:  # only the first job hits the error
            return stub(job, ctx)
        try:
            raise ModuleNotFoundError("No module named 'ultralytics'")
        except ModuleNotFoundError:
            errors.report("Error running postprocess_image: /x/extensions/ADetailer/scripts/adetailer.py", exc_info=True)
            errors.report("Error running postprocess_image: /x/extensions/ADetailer/scripts/adetailer.py", exc_info=True)  # once per note
        return stub(job, ctx)

    with server_app(tmp_path, state=state, executor=executor) as server:
        events = events_of(server.services)
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        note = {"message": "{{script}} failed ({{hook}}): {{error}}", "values": {"script": "adetailer.py", "hook": "postprocess_image", "error": "ModuleNotFoundError: No module named 'ultralytics'"}}
        assert job["status"] == COMPLETED and job["outputs"] and job["warnings"] == [note]
        completed = [event for event in events if isinstance(event, dict) and event["type"] == "job.completed"]
        assert completed[0]["warnings"] == [note]
        assert errors.report.__name__ == "report" and errors.report.__module__ == "modules.errors"  # restored
        record = ui.diagnostics.get("ADetailer")
        assert record is not None and record.hook_errors == 2
        assert record.last_error == "postprocess_image: ModuleNotFoundError: No module named 'ultralytics'"
        # a clean job has none
        clean = submit(server)
        assert server.services.queue.wait_idle()
        assert server.client.get(f"/api/v2/jobs/{clean['job_id']}").json()["warnings"] == []


def test_an_error_an_extension_reports_during_a_job_is_its_warning(webui, tmp_path, monkeypatch):
    """An error an extension's own code reports while a job runs, without its hook failing (a
    cache it could not read, a helper it skipped), counts as a hook warning of that extension:
    Extensions → Diagnostics showed "degraded" for warnings no code ever recorded."""

    from modules import errors, paths_internal
    from remi import ui

    monkeypatch.setattr(paths_internal, "extensions_dir", "/x/extensions")
    ui.diagnostics.reset("CacheExt")
    namespace: dict = {}
    exec(compile("def read_cache():\n    raise ValueError('cache.json is broken')\n", "/x/extensions/CacheExt/scripts/cache.py", "exec"), namespace)

    state = FakeState()
    stub = StubExecutor(state)

    def executor(job, ctx):
        try:
            namespace["read_cache"]()
        except ValueError:
            errors.report("Could not read the tag cache", exc_info=True)
        try:
            raise OSError("not an extension's")
        except OSError:
            errors.report("Could not read the WebUI's own file", exc_info=True)
        return stub(job, ctx)

    with server_app(tmp_path, state=state, executor=executor) as server:
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == COMPLETED and len(job["warnings"]) == 2
        record = ui.diagnostics.get("CacheExt")
        assert record is not None and (record.hook_warnings, record.hook_errors) == (1, 0)
        assert record.last_error == "Could not read the tag cache ValueError: cache.json is broken"
        assert [name for name, rec in ui.diagnostics.snapshot().items() if rec.hook_warnings] == ["CacheExt"]


def test_processing_comments_become_job_warnings(webui, tmp_path):
    """``p.comment()`` notes (e.g. Sparse Attention running its slower
    reference implementation on this device) reach the job's warnings
    instead of being dropped."""
    from types import SimpleNamespace

    from remi.jobs.runner import _from_processed, comment_notes

    state = FakeState()
    stub = StubExecutor(state)
    skipped = "Sparse Attention Integrated used the reference implementation (CUDA device is required): slower than regular attention"

    def executor(job, ctx):
        result = stub(job, ctx)
        result.warnings = comment_notes(f"{skipped}\n{skipped}\n")
        return result

    with server_app(tmp_path, state=state, executor=executor) as server:
        events = events_of(server.services)
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        note = {"message": "{{note}}", "values": {"note": skipped}}
        assert job["status"] == COMPLETED and job["warnings"] == [note]
        assert [event["warnings"] for event in events if isinstance(event, dict) and event["type"] == "job.completed"] == [[note]]

    processed = SimpleNamespace(images=[], infotexts=[], info="", comments=f"{skipped}\n")
    assert _from_processed(processed).warnings == [note]
    assert _from_processed(SimpleNamespace(images=[], infotexts=[], info="", comments="")).warnings == []


def test_processing_comments_keep_their_sentence(webui, monkeypatch):
    """A note the processing left as a ``Sentence`` (model advice) reaches
    the job's warnings as its template and values, which the UI translates;
    ``Processed`` keeps only the joined English, so the runner gives the
    processing a comments dict of its own (the real ``prepare`` and
    ``StableDiffusionProcessing.comment`` here)."""
    from types import SimpleNamespace

    from modules import processing, txt2img
    from remi.core import JobContext
    from remi.jobs import runner
    from remi.ui.sentence import Sentence

    ctx, said = runner.collect_comments(JobContext(extra={"remi_job": 1}))
    p = txt2img.prepare_txt2img({"prompt": "cat"}, {}, ctx)
    assert p.remi_job == 1
    advice = Sentence("Anima-Turbo checkpoint with CFG {{cfg}} / {{steps}} steps: it is distilled for CFG 1 and 8-12 steps (see the Official Turbo preset); higher values over-cook it.", cfg="4.5", steps=36)
    p.comment(advice)
    p.comment(Sentence(str(advice)))  # the same English: once
    p.comment("LoRA not found or failed to load: x")
    monkeypatch.setattr(processing, "state", SimpleNamespace(job_timestamp="0"))  # (no generation ran)
    notes = runner._from_processed(processing.Processed(p, []), said).warnings
    assert notes == [
        {"message": advice.template, "values": {"cfg": "4.5", "steps": "36"}},
        {"message": "{{note}}", "values": {"note": "LoRA not found or failed to load: x"}},
    ]
    # a note only in the joined text (a script's own processing object) still shows, once
    other = SimpleNamespace(images=[], infotexts=[], info="", comments=f"{advice}\nother\n")
    assert runner._from_processed(other, said).warnings == [*notes, {"message": "{{note}}", "values": {"note": "other"}}]
    # a list param (capability names) stays a list: the UI translates each name
    listed = runner.comment_notes([Sentence("Requires {{capabilities}}", capabilities=["Inpainting", "Edit"])])
    assert listed == [{"message": "Requires {{capabilities}}", "values": {"capabilities": ["Inpainting", "Edit"]}}]


def test_repeat_queues_copies(server):
    server.services.queue.set_paused(True)
    created = submit(server, repeat=3)
    assert len(created["job_ids"]) == 3 and created["job_id"] == created["job_ids"][0]
    assert server.client.get("/api/v2/queue").json() == {"size": 3, "paused": True, "running": None}
    server.client.post("/api/v2/queue/resume")
    assert server.services.queue.wait_idle()
    assert server.services.store.count(COMPLETED) == 3


def post_keyed(server, key, prompt="a cat", **extra):
    return server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": prompt}, "scripts": {}, **extra}, headers={"Idempotency-Key": key})


def test_a_repeated_idempotency_key_answers_the_first_submission_again(server):
    """A double click or a retry after a lost answer sends the same key and payload:
    one job, the same answer; reusing the key with different parameters returns 409."""

    server.services.queue.set_paused(True)
    first = post_keyed(server, "press-1", repeat=2)
    again = post_keyed(server, "press-1", repeat=2)
    assert first.status_code == again.status_code == 201
    assert again.json() == first.json() and len(first.json()["job_ids"]) == 2
    assert server.services.store.count(QUEUED) == 2
    conflict = post_keyed(server, "press-1", "edited meanwhile", repeat=2)
    assert conflict.status_code == 409
    assert server.services.store.count(QUEUED) == 2
    other = post_keyed(server, "press-2")
    assert other.status_code == 201 and other.json()["job_id"] not in first.json()["job_ids"]
    assert submit(server)["job_id"] != submit(server)["job_id"]  # no key: every request queues
    assert server.services.store.count(QUEUED) == 5


def test_a_rejected_submission_is_not_remembered_under_its_key(server):
    bad = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"width": "wide"}}, headers={"Idempotency-Key": "k"})
    assert bad.status_code == 422
    assert post_keyed(server, "k").status_code == 201
    assert server.client.get("/api/v2/jobs").json()["total"] == 1


def test_an_idempotency_key_is_at_most_255_characters(server):
    assert post_keyed(server, "x" * 256).status_code == 422
    assert server.client.get("/api/v2/jobs").json()["total"] == 0


def test_the_same_key_sent_twice_at_once_queues_one_job(webui, tmp_path):
    from remi.jobs import Submission

    entered, release = threading.Event(), threading.Event()
    calls = []

    def validate(tab, core, scripts):
        calls.append(tab)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)

    with server_app(tmp_path, validate=validate) as server:
        queue = server.services.queue
        queue.set_paused(True)
        answers = []
        first = threading.Thread(target=lambda: answers.append(queue.submit(Submission("txt2img", {}, {}), key="k")))
        first.start()
        assert entered.wait(5)
        second = threading.Thread(target=lambda: answers.append(queue.submit(Submission("txt2img", {}, {}), key="k")))
        second.start()
        time.sleep(0.05)  # the second submission now waits for the first
        release.set()
        first.join(5)
        second.join(5)
        first_ids, second_ids = ([job.id for job in jobs] for jobs in answers)
        assert first_ids == second_ids
        assert server.services.store.count(QUEUED) == 1 and len(calls) == 1


def test_idempotency_keys_belong_to_their_user_and_expire(server):
    from remi.jobs import Submission
    from remi.jobs.queue import RecentSubmissions

    now = [1000.0]
    queue = server.services.queue
    queue.recent = RecentSubmissions(ttl=600, limit=3, clock=lambda: now[0])
    queue.set_paused(True)
    submission = Submission("txt2img", {}, {})
    ann = queue.submit(submission, user="ann", key="k")
    assert queue.submit(submission, user="ann", key="k") == ann
    bob = queue.submit(submission, user="bob", key="k")
    assert bob[0].id != ann[0].id
    now[0] += 601
    assert queue.submit(submission, user="ann", key="k")[0].id != ann[0].id
    assert server.services.store.count(QUEUED) == 3


def test_the_remembered_keys_are_bounded_oldest_first(server):
    from remi.jobs import Submission
    from remi.jobs.queue import RecentSubmissions

    queue = server.services.queue
    queue.recent = RecentSubmissions(ttl=600, limit=2)
    queue.set_paused(True)
    submission = Submission("txt2img", {}, {})
    first = queue.submit(submission, key="a")
    second = queue.submit(submission, key="b")
    queue.submit(submission, key="c")  # "a" is forgotten
    assert queue.submit(submission, key="b") == second
    assert queue.submit(submission, key="a")[0].id != first[0].id
    assert server.services.store.count(QUEUED) == 4


# endregion

# region Ordering, pause, priority


def test_priority_then_order_decide_what_runs_next(server):
    queue = server.services.queue
    queue.set_paused(True)
    first = submit(server, "first")["job_id"]
    second = submit(server, "second")["job_id"]
    urgent = submit(server, "urgent", priority=5)["job_id"]
    third = submit(server, "third")["job_id"]
    assert [job.id for job in server.services.store.queued()] == [urgent, first, second, third]

    assert server.client.post("/api/v2/queue/reorder", json={"order": [urgent, third, third, "missing", first]}).status_code == 200
    assert [item["id"] for item in server.client.get("/api/v2/queue/items").json()] == [urgent, third, second, first]

    server.client.patch(f"/api/v2/jobs/{second}", json={"priority": 9})
    assert server.services.store.queued()[0].id == second

    queue.set_paused(False)
    assert queue.wait_idle()
    ran = [job.core["prompt"] for job, _ctx in server.executor.calls]
    assert ran == ["second", "urgent", "third", "first"]


def pending_tasks():
    from modules import progress

    return progress.get_pending_tasks().tasks


def test_the_progress_registry_only_lists_jobs_of_a_running_queue(webui, tmp_path):
    """A failed job and a stopped queue leave nothing "pending" in /internal/pending-tasks
    (the registry is process-wide; the next start registers the queued jobs again)."""

    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state, error=RuntimeError("boom"))) as server:
        failed = submit(server)
        assert server.services.queue.wait_idle()
        assert f"task(remi-{failed['job_id']})" not in pending_tasks()
        server.services.queue.set_paused(True)
        queued = submit(server)
        assert f"task(remi-{queued['job_id']})" in pending_tasks()
    assert f"task(remi-{queued['job_id']})" not in pending_tasks()
    with server_app(tmp_path) as server:
        assert f"task(remi-{queued['job_id']})" in pending_tasks()
        server.client.delete(f"/api/v2/jobs/{queued['job_id']}")
    assert pending_tasks() == []


def test_pause_is_persisted(webui, tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    store.set_meta("paused", "1")
    store.close()
    with server_app(tmp_path) as server:
        assert server.client.get("/api/v2/queue").json()["paused"] is True
        submit(server)
        time.sleep(0.1)
        assert server.services.store.count(QUEUED) == 1


def test_history_is_paged_newest_first(server):
    server.services.queue.set_paused(True)
    ids = [submit(server, f"p{index}")["job_id"] for index in range(5)]
    page = server.client.get("/api/v2/jobs", params={"limit": 2}).json()
    assert [item["id"] for item in page["items"]] == ids[:-3:-1] and page["total"] == 5 and page["next_cursor"]
    rest = server.client.get("/api/v2/jobs", params={"limit": 10, "cursor": page["next_cursor"]}).json()
    assert [item["id"] for item in rest["items"]] == ids[2::-1] and rest["next_cursor"] is None
    assert server.client.get("/api/v2/jobs", params={"status": "completed"}).json()["total"] == 0


def test_a_new_job_goes_after_jobs_moved_to_the_end(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    a, b, c = (store.add("txt2img", {"prompt": name}, {}).id for name in "abc")
    assert store.move(a, after=c) and store.move(b, after=a)
    d = store.add("txt2img", {"prompt": "d"}, {}).id
    assert [job.id for job in store.queued()] == [c, a, b, d]
    store.close()


def test_a_cursor_beyond_sqlite_integers_reads_the_first_page(tmp_path):
    from remi.files import FileStore
    from remi.library import GalleryIndex, _cursor
    from remi.sqlite_util import encode_cursor

    store = JobStore(tmp_path / "jobs.db")
    job = store.add("txt2img", {"prompt": "cat"}, {})
    jobs, _next, _total = store.history(cursor=encode_cursor(1.0, 10**20))
    assert [item.id for item in jobs] == [job.id]
    store.close()
    files = FileStore(tmp_path / "data")
    assert files.list_outputs(cursor=encode_cursor(1.0, 10**20))[0] == []
    index = GalleryIndex(files, folders=list)
    assert index.list(cursor=_cursor(1.0, 10**20))[0] == []
    index.close()
    files.close()


def test_history_search_finds_non_ascii_words_and_escaped_literals_in_the_parameters(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job = store.add("txt2img", {"prompt": "cat", "negative_prompt": "低品質, lowres"}, {}, summary="cat", meta={"name": "猫の絵", "path": r"a\_b"})
    store.add("txt2img", {"prompt": "dog"}, {}, summary="dog")
    for query in ("低品質", "lowres", "猫の絵", '"cat"', r"a\_b"):
        jobs, _cursor, total = store.history(query=query)
        assert [item.id for item in jobs] == [job.id] and total == 1, query
    store.close()


# endregion

# region Interrupt, skip, cancel, delete, retry


def blocked_server(tmp_path):
    state = FakeState()
    executor = StubExecutor(state, gate=threading.Event())
    return server_app(tmp_path, state=state, executor=executor)


def test_interrupting_the_running_job_keeps_its_results(webui, tmp_path):
    with blocked_server(tmp_path) as server:
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        assert server.client.get("/api/v2/queue").json()["running"] == job_id
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        assert server.state.interrupted
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED and len(job["outputs"]) == 1


def test_an_interrupt_past_the_queue_records_the_running_job_as_interrupted(webui, tmp_path):
    # /sdapi/v1/interrupt (or an extension) interrupts shared.state itself, past the queue: the
    # job stops as with /api/v2/interrupt and must be recorded the same way, not as completed
    with blocked_server(tmp_path) as server:
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        server.state.interrupt()  # what /sdapi/v1/interrupt does to shared.state
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED and len(job["outputs"]) == 1


def test_interrupt_after_current_lets_the_current_image_finish_first(webui, tmp_path, monkeypatch):
    # The setting "Don't Interrupt in the middle": the first interrupt of a
    # job making several images stops after the current one; a second stops at once
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", True)
    with blocked_server(tmp_path) as server:
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        server.state.job_count = 3
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        assert server.state.stopping_generation and not server.state.interrupted
        assert server.client.post("/api/v2/interrupt", json={}).status_code in (200, 204)
        assert server.state.interrupted
        assert server.services.queue.wait_idle()
        assert server.client.get(f"/api/v2/jobs/{job_id}").json()["status"] == INTERRUPTED

    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", False)
    with blocked_server(tmp_path / "off") as server:
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        server.state.job_count = 3
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        assert server.state.interrupted and not server.state.stopping_generation
        assert server.services.queue.wait_idle()


def test_interrupt_after_current_uses_requested_batch_count_when_job_count_is_uninitialized(webui, tmp_path, monkeypatch):
    # shared.state.begin() initializes job_count = -1 before process_images_inner()
    # sets state.job_count = p.n_iter; an early interrupt on a multi-image job must
    # still call state.stop_generating() instead of state.interrupt().
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", True)
    with blocked_server(tmp_path) as server:
        response = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "batch", "batch_count": 3}, "scripts": {}})
        assert response.status_code == 201, response.text
        job_id = response.json()["job_id"]
        assert server.executor.started.wait(5)
        server.state.job_count = -1
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        assert server.state.stopping_generation and not server.state.interrupted
        server.executor.gate.set()
        assert server.services.queue.wait_idle()
        assert server.client.get(f"/api/v2/jobs/{job_id}").json()["status"] == INTERRUPTED


def test_skip_flips_the_skip_flag_of_the_running_job_only(webui, tmp_path):
    with blocked_server(tmp_path) as server:
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 204
        assert server.state.skipped
        server.executor.gate.set()
        assert server.services.queue.wait_idle()
        assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 409


@pytest.mark.parametrize("skipped", [False, True])
def test_a_skipped_or_uninterrupted_job_raising_still_fails(webui, tmp_path, skipped):
    state = FakeState()
    executor = StubExecutor(state, gate=threading.Event(), error=RuntimeError("boom"))
    with server_app(tmp_path, state=state, executor=executor) as server:
        events = events_of(server.services)
        job_id = submit(server)["job_id"]
        assert executor.started.wait(5)
        if skipped:
            assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 204
            assert state.skipped
        executor.gate.set()
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == FAILED and job["error"] == "RuntimeError: boom"
        failed = [e for e in events if isinstance(e, dict) and e["type"] == "job.failed"]
        assert len(failed) == 1 and failed[0]["job_id"] == job_id and failed[0]["status"] == FAILED and failed[0]["error"] == "RuntimeError: boom"
        assert not [e for e in events if isinstance(e, dict) and e["type"] == "job.completed"]


def test_deleting_the_running_job_cancels_it(webui, tmp_path):
    with blocked_server(tmp_path) as server:
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        assert server.client.delete(f"/api/v2/jobs/{job_id}").status_code == 204
        assert server.services.queue.wait_idle()
        assert server.services.store.get(job_id).status == CANCELLED


def test_a_job_waiting_for_the_generation_lock_is_not_current_and_its_interrupt_waits(webui, tmp_path):
    # Someone else (/sdapi, a GPU action) generates: the claimed job must not
    # flip shared.state (that would interrupt them) nor claim their progress.
    lock = threading.Lock()
    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state), lock=lock) as server:
        events = events_of(server.services)
        with lock:
            job_id = submit(server)["job_id"]
            assert wait_until(lambda: server.services.queue.busy)
            assert server.services.queue.current_ref() is None
            assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
            assert not state.interrupted
        assert server.services.queue.wait_idle()
        assert server.services.store.get(job_id).status == INTERRUPTED
        assert server.executor.calls == []
        types = [event["type"] for event in events if isinstance(event, dict)]
        assert "job.started" not in types and "job.completed" in types


def test_a_skip_that_arrives_before_the_job_begins_is_applied_after_begin(webui, tmp_path):
    lock = threading.Lock()
    state = FakeState()
    executor = StubExecutor(state, gate=threading.Event())
    with server_app(tmp_path, state=state, executor=executor, lock=lock) as server:
        with lock:
            job_id = submit(server)["job_id"]
            assert wait_until(lambda: server.services.queue.busy)
            assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 204
            assert not state.skipped
        assert executor.started.wait(5)
        assert state.skipped  # begin() reset it, on_begin re-applied it
        executor.gate.set()
        assert server.services.queue.wait_idle()
        assert server.services.store.get(job_id).status == COMPLETED


def test_interrupt_all_while_a_job_waits_interrupts_the_other_caller(webui, tmp_path):
    lock = threading.Lock()
    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state), lock=lock) as server:
        with lock:
            job_id = submit(server)["job_id"]
            assert wait_until(lambda: server.services.queue.busy)
            assert server.client.post("/api/v2/interrupt").status_code == 200
            assert state.interrupted  # what holds the lock is generating
        assert server.services.queue.wait_idle()
        assert server.services.store.get(job_id).status == INTERRUPTED


def test_queued_jobs_can_be_cancelled_deleted_and_retried(server):
    server.services.queue.set_paused(True)
    cancel = submit(server, "cancel me")["job_id"]
    remove = submit(server, "remove me")["job_id"]
    assert server.client.post(f"/api/v2/jobs/{cancel}/interrupt").json()["status"] == CANCELLED
    assert server.client.delete(f"/api/v2/jobs/{remove}").status_code == 204
    assert server.client.get(f"/api/v2/jobs/{remove}").status_code == 404
    assert server.client.post(f"/api/v2/jobs/{remove}/retry").status_code == 404

    retried = server.client.post(f"/api/v2/jobs/{cancel}/retry")
    assert retried.status_code == 201
    new_id = retried.json()["job_id"]
    assert server.services.store.get(new_id).retry_of == cancel
    assert server.client.post(f"/api/v2/jobs/{new_id}/retry").status_code == 409  # not finished
    server.services.queue.set_paused(False)
    assert server.services.queue.wait_idle()
    assert server.services.store.get(new_id).status == COMPLETED


@pytest.mark.parametrize("action", ["interrupt", "delete"])
def test_a_cancel_racing_the_worker_claiming_the_job_still_stops_it(webui, tmp_path, action):
    """The job was queued when the request read it and claimed by the worker before the store
    cancelled (or deleted) it: the request stops it as the running job instead of doing nothing."""
    lock = threading.Lock()
    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state), lock=lock) as server:
        queue, store = server.services.queue, server.services.store
        queue.set_paused(True)
        job_id = submit(server)["job_id"]
        claim = store.cancel_queued if action == "interrupt" else store.delete

        def claimed_first(job_id):
            queue.set_paused(False)
            assert wait_until(lambda: queue.busy)  # claimed; it waits for the generation lock
            return claim(job_id)

        with lock:
            setattr(store, claim.__name__, claimed_first)
            if action == "interrupt":
                assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
            else:
                assert server.client.delete(f"/api/v2/jobs/{job_id}").status_code == 204
        assert queue.wait_idle()
        assert server.executor.calls == []
        assert store.get(job_id).status == (INTERRUPTED if action == "interrupt" else CANCELLED)


def test_interrupt_all_can_clear_the_queue(webui, tmp_path):
    with blocked_server(tmp_path) as server:
        running = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        waiting = submit(server)["job_id"]
        assert server.client.post("/api/v2/interrupt", json={"clear_queue": True}).status_code == 200
        assert server.services.queue.wait_idle()
        assert server.services.store.get(running).status == INTERRUPTED
        assert server.services.store.get(waiting).status == CANCELLED


def test_generate_forever_requeues_until_stopped(server):
    job_id = submit(server, "loop", forever=True)["job_id"]
    assert wait_until(lambda: len(server.executor.calls) >= 3)
    assert server.client.post("/api/v2/queue/stop-forever").json()["paused"] is False
    assert server.services.queue.wait_idle()
    jobs = server.client.get("/api/v2/jobs", params={"limit": 200}).json()["items"]
    assert all(not item["forever"] for item in jobs) and any(item["retry_of"] == job_id for item in jobs)
    count = len(server.executor.calls)
    time.sleep(0.1)
    assert len(server.executor.calls) == count


def test_pausing_keeps_generate_forever_going_after_resume(webui, tmp_path):
    with blocked_server(tmp_path) as server:
        first = submit(server, "loop", forever=True)["job_id"]
        assert server.executor.started.wait(5)
        server.services.queue.set_paused(True)
        server.executor.gate.set()
        assert server.services.queue.wait_idle()
        assert server.services.store.get(first).status == COMPLETED
        [again] = server.services.store.queued()
        assert again.forever and again.retry_of == first
        server.services.queue.stop_forever()
        server.services.queue.set_paused(False)
        assert server.services.queue.wait_idle()
        assert server.services.store.get(again.id).status == COMPLETED


# endregion

# region Persistence


def test_queued_jobs_survive_a_restart_and_running_ones_become_interrupted(webui, tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    left_running = store.add("txt2img", {"prompt": "was running"}, {})
    store.claim_next()
    waiting = store.add("txt2img", {"prompt": "still queued"}, {}, priority=1)
    store.close()

    with server_app(tmp_path) as server:
        assert server.services.queue.wait_idle()
        assert server.services.store.get(left_running.id).status == INTERRUPTED
        assert server.services.store.get(left_running.id).error
        assert server.services.store.get(waiting.id).status == COMPLETED
        assert [job.core["prompt"] for job, _ctx in server.executor.calls] == ["still queued"]


# region Queue settings (the Agent Scheduler's keys)


def settings(queue, **values):
    """Point the queue at these settings; returns what it changed and ran."""

    changed, ran = {}, []
    queue.option = lambda name, default: values.get(name, default)

    def set_option(name, value):
        values[name] = value
        changed[name] = value

    queue.set_option = set_option
    queue.when_done = ran.append
    return changed, ran


def test_failed_jobs_are_queued_again_up_to_three_attempts(webui, tmp_path):
    state = FakeState()
    executor = StubExecutor(state, error=RuntimeError("boom"))
    with server_app(tmp_path, state=state, executor=executor) as server:
        settings(server.services.queue, queue_automatic_requeue_failed_task=True)
        first = submit(server, "flaky")
        assert wait_until(lambda: len(executor.calls) == 3 and server.services.store.count(QUEUED) == 0)
        assert server.services.queue.wait_idle()
        jobs = server.client.get("/api/v2/jobs", params={"status": "failed"}).json()["items"]
        assert len(jobs) == 3 and all(job["summary"] == "flaky" for job in jobs)
        chain = {job["id"]: job.get("retry_of") for job in jobs}
        assert chain[first["job_id"]] is None and len([value for value in chain.values() if value]) == 2

    # off (the default): failed once, stays failed
    executor = StubExecutor(state, error=RuntimeError("boom"))
    with server_app(tmp_path / "off", state=state, executor=executor) as server:
        settings(server.services.queue)
        submit(server)
        assert server.services.queue.wait_idle() and len(executor.calls) == 1


# The retry of a failed run copied "generate forever" from the job as it was claimed: stopping
# generate-forever while that run went on did not reach the retry, which started the loop again
def test_a_retry_keeps_generate_forever_stopped(webui, tmp_path):
    state = FakeState()
    stub = StubExecutor(state, gate=threading.Event())

    def executor(job, ctx):
        result = stub(job, ctx)  # the first run waits for the gate
        if len(stub.calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return result

    with server_app(tmp_path, state=state, executor=executor) as server:
        settings(server.services.queue, queue_automatic_requeue_failed_task=True)
        first = submit(server, "loop", forever=True)["job_id"]
        assert wait_until(lambda: len(stub.calls) == 1)
        assert server.client.post("/api/v2/queue/stop-forever").status_code == 200
        stub.gate.set()
        assert wait_until(lambda: len(stub.calls) >= 2)
        time.sleep(0.3)
        runs = len(stub.calls)
        server.services.queue.stop_forever()  # ends a loop the retry started, so the test ends
        assert server.services.queue.wait_idle()
        retry = stub.calls[1][0]
        assert retry.retry_of == first and not retry.forever
        assert runs == 2


def test_history_retention_deletes_old_unstarred_jobs(server):
    queue, store = server.services.queue, server.services.store
    ids = [submit(server, f"p{index}")["job_id"] for index in range(3)]
    assert queue.wait_idle()
    old = time.time() - 10 * 86400
    with store._lock:
        store._db.execute("UPDATE jobs SET finished = ? WHERE id IN (?, ?)", (old, ids[0], ids[1]))
    store.set_starred([ids[1]], True)
    settings(queue)
    assert queue.apply_retention(force=True) == 0  # "Keep forever" by default
    settings(queue, queue_history_retention_days="7 days")
    assert queue.apply_retention(force=True) == 1
    assert store.get(ids[0]) is None and store.get(ids[1]) is not None and store.get(ids[2]) is not None
    assert queue.apply_retention() == 0  # at most once an hour


def test_the_completion_action_runs_once_when_the_queue_is_done(webui, tmp_path):
    state = FakeState()
    gate = threading.Event()
    executor = StubExecutor(state, gate=gate)
    with server_app(tmp_path, state=state, executor=executor) as server:
        changed, ran = settings(server.services.queue, queue_completion_action="Shut down")
        submit(server, "one")
        submit(server, "two")
        assert wait_until(lambda: len(executor.calls) == 1)
        assert ran == []
        gate.set()
        assert server.services.queue.wait_idle() and wait_until(lambda: ran == ["Shut down"])
        assert changed == {"queue_completion_action": "Do nothing"} and len(executor.calls) == 2
        submit(server, "three")
        assert server.services.queue.wait_idle() and ran == ["Shut down"]

    # a run stopped by hand does not end in the action
    executor = StubExecutor(state, gate=threading.Event())
    with server_app(tmp_path / "interrupted", state=state, executor=executor) as server:
        changed, ran = settings(server.services.queue, queue_completion_action="Stop webui")
        created = submit(server)
        assert wait_until(lambda: len(executor.calls) == 1)
        server.client.post(f"/api/v2/jobs/{created['job_id']}/interrupt")
        executor.gate.set()
        assert server.services.queue.wait_idle() and ran == [] and changed == {}


def test_a_completion_action_that_cannot_be_reset_runs_only_once(webui, tmp_path):
    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state)) as server:
        queue = server.services.queue
        _changed, ran = settings(queue, queue_completion_action="Shut down")
        queue.set_option = lambda name, value: None  # frozen settings: the reset is refused
        submit(server, "one")
        assert queue.wait_idle() and wait_until(lambda: ran == ["Shut down"])
        submit(server, "two")
        assert queue.wait_idle() and not wait_until(lambda: len(ran) > 1, timeout=1)


def test_a_delayed_completion_action_waits_when_a_job_starts_meanwhile(monkeypatch):
    from remi.jobs import completion

    performed, rearmed = [], []
    monkeypatch.setattr(completion, "perform", performed.append)
    fired = threading.Event()
    completion.perform_later("Shut down", delay=0.01, still_done=lambda: False, rearm=lambda action: (rearmed.append(action), fired.set()))
    assert fired.wait(5)
    assert performed == [] and rearmed == ["Shut down"]


def test_a_store_failure_before_the_delayed_action_keeps_it_for_the_next_run(monkeypatch):
    from remi.jobs import completion

    performed, rearmed = [], []
    monkeypatch.setattr(completion, "perform", performed.append)
    fired = threading.Event()

    def locked():
        raise sqlite3.OperationalError("database is locked")

    completion.perform_later("Shut down", delay=0.01, still_done=locked, rearm=lambda action: (rearmed.append(action), fired.set()))
    assert fired.wait(5)
    assert performed == [] and rearmed == ["Shut down"]


def _rearm_of(queue, monkeypatch):
    """Starts ``queue``'s delayed completion action and returns the callback that puts it back."""

    from remi.jobs import completion

    calls = []
    monkeypatch.setattr(completion, "perform_later", lambda action, **kwargs: calls.append(kwargs))
    queue._perform_later("Shut down")
    [kwargs] = calls
    return kwargs["rearm"]


def test_putting_the_completion_action_back_keeps_one_the_user_picked_meanwhile(webui, tmp_path, monkeypatch):
    with server_app(tmp_path) as server:
        queue = server.services.queue
        rearm = _rearm_of(queue, monkeypatch)
        changed, ran = settings(queue, queue_completion_action="Sleep")
        rearm("Shut down")
        assert changed == {} and ran == []


def test_a_frozen_completion_action_put_back_before_it_ran_runs_after_the_next_job(webui, tmp_path, monkeypatch):
    with server_app(tmp_path) as server:
        queue = server.services.queue
        _changed, ran = settings(queue, queue_completion_action="Shut down")
        queue.set_option = lambda name, value: None  # frozen settings: the reset is refused
        assert queue.wait_idle()
        queue.recheck_done()  # the queue is done: the action is spent once...
        assert ran == ["Shut down"]
        rearm = _rearm_of(queue, monkeypatch)
        busy = queue.add_busy_check(lambda: True)  # ...but work started before it ran
        rearm("Shut down")
        busy()
        queue.recheck_done()
        assert ran == ["Shut down", "Shut down"]


def test_a_completion_action_put_back_after_the_queue_emptied_still_runs(webui, tmp_path, monkeypatch):
    with server_app(tmp_path) as server:
        queue = server.services.queue
        rearm = _rearm_of(queue, monkeypatch)
        _changed, ran = settings(queue)
        assert queue.wait_idle()
        rearm("Shut down")  # the job that held it back ended before the action was back
        assert ran == ["Shut down"]


def test_completion_actions_run_the_systems_commands():
    from remi.jobs import completion

    calls, stops = [], []

    def perform(action, platform):
        return completion.perform(action, platform=platform, run=calls.append, stop_server=lambda: stops.append(action))

    assert not perform("Do nothing", "linux") and not perform("Format the disk", "linux")
    assert perform("Stop webui", "win32") and calls == [] and stops == ["Stop webui"]
    assert perform("Shut down", "linux") and calls[-1] == ["systemctl", "poweroff"] and stops[-1] == "Shut down"
    assert perform("Restart", "win32") and calls[-1] == ["shutdown", "/r", "/t", "0"]
    assert perform("Sleep", "darwin") and calls[-1] == ["pmset", "sleepnow"] and stops[-1] == "Restart"  # sleeping keeps the server
    assert perform("Hibernate", "linux") and calls[-1] == ["systemctl", "hibernate"]
    assert set(completion.ACTIONS) == {"Do nothing", "Stop webui", "Sleep", "Hibernate", "Restart", "Shut down"}


def test_queue_settings_keep_the_agent_scheduler_keys(webui):
    from modules import shared, shared_options
    from remi.jobs import completion
    from remi.jobs.queue import RETENTION_DAYS

    labels = shared.opts.data_labels
    assert labels["queue_history_retention_days"].default == "Keep forever"
    assert list(labels["queue_history_retention_days"].component_args["choices"]) == list(RETENTION_DAYS)
    assert [value for _label, value in labels["queue_completion_action"].component_args["choices"]] == list(completion.ACTIONS)
    assert labels["queue_completion_action"].restrict_api and "queue_completion_action" in shared_options.restricted_opts
    assert labels["queue_automatic_requeue_failed_task"].default is False


LEGACY_QUEUE_SETTINGS = [
    "queue_paused",
    "queue_button_hide_checkpoint",
    "queue_button_placement",
    "queue_ui_placement",
    "queue_history_retention_days",
    "queue_automatic_requeue_failed_task",
    "queue_grid_page_size",
    "queue_keyboard_shortcut",
    "queue_completion_action",
]
"""every setting the Agent Scheduler registered before the port
(``scripts/task_scheduler.py`` ``on_ui_settings`` at d23761c08: 9 keys)"""


def test_every_old_agent_scheduler_setting_is_kept_or_explained(webui):
    import re
    from pathlib import Path

    from modules import shared

    readme = (Path(__file__).resolve().parents[1] / "extensions-builtin" / "agent-scheduler" / "README.md").read_text(encoding="utf8")
    kept_table, gone_table = readme.split("## Settings of the old extension", 1)[1].split("### Not carried over", 1)
    documented = set(re.findall(r"^\| `(queue_\w+)` \| .+ \|$", kept_table, re.MULTILINE))
    explained = dict(re.findall(r"^\| `(queue_\w+)` \| (.+) \|$", gone_table, re.MULTILINE))
    registered = {key for key in LEGACY_QUEUE_SETTINGS if key in shared.opts.data_labels}
    assert sorted(set(LEGACY_QUEUE_SETTINGS) - registered - set(explained)) == []
    # a kept setting is a real setting and documented as kept; the table only lists what is gone, each with a reason
    assert documented == registered and registered.isdisjoint(explained) and set(explained) <= set(LEGACY_QUEUE_SETTINGS)
    assert all(len(reason) > 30 for reason in explained.values())
    assert all(shared.opts.data_labels[key].section[0] == "queue" for key in registered)


# endregion


def test_store_round_trips_a_job(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    job = store.add("img2img", {"prompt": "x", "init_img": "abc"}, {"seed": {"seed": 5}}, priority=2, layout_hash="h", summary="x", forever=True, user="ann")
    assert store.get(job.id) == job and job.status == QUEUED and job.forever and job.user == "ann"
    claimed = store.claim_next()
    assert claimed.id == job.id and claimed.status == RUNNING and claimed.started
    done = store.finish(job.id, COMPLETED, outputs=[{"id": "f1"}], infotext="info")
    assert done.outputs == [{"id": "f1"}] and done.infotext == "info" and done.finished
    with pytest.raises(ValueError):
        store.finish(job.id, RUNNING)
    assert "abc" not in store.referenced_strings()
    store.close()


# endregion


def test_numpy_extra_images_become_pil_outputs():
    """ControlNet adds its detected maps to ``extra_images`` as numpy arrays."""

    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from remi.jobs.runner import _from_processed

    image = Image.new("RGB", (8, 8))
    detected = np.zeros((4, 6, 3), dtype=np.uint8)
    result = _from_processed(SimpleNamespace(images=[image], extra_images=[detected], infotexts=["info"], info="info"))
    assert result.images[0] is image and isinstance(result.images[1], Image.Image) and result.images[1].size == (6, 4)
    assert result.infotexts == ["info", "info"]


# region Worker robustness


def test_a_job_that_raises_system_exit_fails_and_the_queue_runs_on(webui, tmp_path):
    state = FakeState()
    executor = StubExecutor(state, error=SystemExit(2))  # an extension calling sys.exit()
    with server_app(tmp_path, state=state, executor=executor) as server:
        first = submit(server, "exits")["job_id"]
        assert wait_until(lambda: server.services.store.get(first).status == FAILED)
        assert "SystemExit" in server.services.store.get(first).error
        executor.error = None
        second = submit(server, "after")["job_id"]
        assert wait_until(lambda: server.services.store.get(second).status == COMPLETED)


def test_generate_forever_switched_on_while_the_job_runs_queues_a_copy(webui, tmp_path):
    state = FakeState()
    gate = threading.Event()
    executor = StubExecutor(state, gate=gate)
    with server_app(tmp_path, state=state, executor=executor) as server:
        job_id = submit(server, "loop")["job_id"]
        assert wait_until(lambda: len(executor.calls) == 1)
        assert server.client.patch(f"/api/v2/jobs/{job_id}", json={"forever": True}).status_code == 200
        gate.set()
        assert wait_until(lambda: len(executor.calls) >= 2)
        server.services.queue.stop_forever()
        assert server.services.queue.wait_idle()
        assert any(job.retry_of == job_id for job, _ctx in executor.calls)


def test_a_claimed_job_shows_no_progress_before_it_begins(server):
    queue = server.services.queue
    with queue.lock:  # behind an /sdapi request: claimed (running), not begun
        job_id = submit(server, "waits")["job_id"]
        assert wait_until(lambda: server.services.store.get(job_id).status == RUNNING)
        listed = server.client.get("/api/v2/jobs", params={"status": "running"}).json()["items"]
        assert [item["id"] for item in listed] == [job_id] and listed[0].get("progress") is None
        assert server.client.get(f"/api/v2/jobs/{job_id}").json().get("progress") is None
        from remi.server.app import snapshot_events

        assert [event["type"] for event in snapshot_events(server.services)] == ["queue.changed"]
    assert queue.wait_idle()


def test_the_job_that_began_shows_its_progress(webui, tmp_path):
    state = FakeState()
    gate = threading.Event()
    executor = StubExecutor(state, gate=gate)
    with server_app(tmp_path, state=state, executor=executor) as server:
        job_id = submit(server, "runs")["job_id"]
        assert executor.started.wait(5)
        assert server.client.get(f"/api/v2/jobs/{job_id}").json().get("progress") is not None
        gate.set()
        assert server.services.queue.wait_idle()


def test_the_completion_action_waits_for_a_running_pipeline(webui, tmp_path):
    with server_app(tmp_path) as server:
        changed, ran = settings(server.services.queue, queue_completion_action="Shut down")
        busy = [True]
        unhook = server.services.queue.add_busy_check(lambda: busy[0])
        submit(server, "before the pipeline's next stage")
        assert server.services.queue.wait_idle() and ran == [] and changed == {}
        busy[0] = False
        submit(server, "the last stage")
        assert server.services.queue.wait_idle() and wait_until(lambda: ran == ["Shut down"])
        unhook()


def test_job_store_mutations_are_atomic_and_nan_cursors_are_ignored(tmp_path):
    """multi-statement JobStore mutations roll back cleanly on error,
    and NaN/Infinity pagination cursors are ignored."""

    import sqlite3

    from remi.sqlite_util import encode_cursor

    store = JobStore(tmp_path / "jobs.db")
    try:
        j1 = store.add("txt2img", {"prompt": "one"}, {})
        j2 = store.add("txt2img", {"prompt": "two"}, {})
        assert len(store.history(cursor=encode_cursor("nan", 999))[0]) == 2
        assert len(store.history(cursor=encode_cursor("inf", 999))[0]) == 2

        # Trigger failure on UPDATE inside JobStore.add must roll back the INSERT too
        store._db.execute("CREATE TEMP TRIGGER refuse_pos BEFORE UPDATE OF position ON jobs BEGIN SELECT RAISE(ABORT, 'refused'); END")
        with pytest.raises(sqlite3.IntegrityError):
            store.add("txt2img", {"prompt": "three"}, {})
        assert store.count(QUEUED) == 2
        store._db.execute("DROP TRIGGER refuse_pos")

        # Trigger failure inside JobStore.reorder must leave original positions intact
        before = [(j.id, j.position) for j in store.queued()]
        store._db.execute(f"CREATE TEMP TRIGGER refuse_second BEFORE UPDATE OF position ON jobs WHEN NEW.id = '{j1.id}' BEGIN SELECT RAISE(ABORT, 'refused'); END")
        with pytest.raises(sqlite3.IntegrityError):
            store.reorder([j2.id, j1.id])
        store._db.execute("DROP TRIGGER refuse_second")
        assert [(j.id, j.position) for j in store.queued()] == before
    finally:
        store.close()


def test_launch_serve_calls_services_close_on_stop_and_restart(monkeypatch):
    """remi.server.launch.serve() calls services.close() on stop and restart."""

    import contextlib
    import sys
    import types
    from types import SimpleNamespace

    from remi import server as server_pkg
    from remi.server import launch, runtime

    def run_for(command):
        closed = []
        restarted = []
        fake_services = SimpleNamespace(
            queue=SimpleNamespace(stop=lambda **kw: True, hold=lambda: contextlib.nullcontext()),
            stop=lambda: None,
            workers=SimpleNamespace(shutdown=lambda: None),
            close=lambda: closed.append(True),
        )
        fake_server = SimpleNamespace(url="http://127.0.0.1:7860/", stop=lambda: True)
        monkeypatch.setattr(server_pkg, "default_services", lambda: fake_services)
        monkeypatch.setattr(server_pkg, "create_app", lambda **kw: object())
        monkeypatch.setattr(runtime, "prepare", lambda: None)
        monkeypatch.setattr(launch, "bind_host", lambda _opts: "127.0.0.1")
        monkeypatch.setattr(launch, "pick_port", lambda _h, _r, _d: 7860)
        monkeypatch.setattr(launch, "exposure_warnings", lambda _opts: [])
        monkeypatch.setattr(launch, "worker_mode_summary", lambda _opts: None)
        monkeypatch.setattr(launch, "_start_server", lambda *a, **kw: fake_server)
        monkeypatch.setattr(launch, "_wait_for_command", lambda: command)
        monkeypatch.setattr(launch, "setting", lambda name, default=None: False)

        import modules

        fake_restart = types.ModuleType("modules.restart")
        fake_restart.restart_program = lambda: restarted.append(True)
        monkeypatch.setitem(sys.modules, "modules.restart", fake_restart)
        monkeypatch.setattr(modules, "restart", fake_restart, raising=False)

        from modules import extension_route_guard, script_callbacks, shared_cmd_options

        monkeypatch.setattr(shared_cmd_options.cmd_opts, "port", 7860, raising=False)
        monkeypatch.setattr(shared_cmd_options.cmd_opts, "share", False, raising=False)
        monkeypatch.setattr(shared_cmd_options.cmd_opts, "ngrok", None, raising=False)
        monkeypatch.setattr(script_callbacks, "before_ui_callback", lambda: None)
        monkeypatch.setattr(script_callbacks, "app_started_callback", lambda *a: None)
        monkeypatch.setattr(extension_route_guard, "snapshot_routes", lambda app: set())
        monkeypatch.setattr(extension_route_guard, "guard_new_routes", lambda app, before: None)

        launch.serve(webui=False)
        assert closed == [True]
        assert restarted == ([True] if command == launch.RESTART_PROGRAM else [])

    for cmd in ("stop", launch.RESTART_PROGRAM):
        run_for(cmd)


def test_deep_nested_job_payloads_round_trip_without_server_error(tmp_path):
    """Deeply nested finite payloads (>= 256 levels) accepted by POST /api/v2/jobs
    must round-trip via GET /api/v2/jobs/{job_id} (200) and GET /api/v2/jobs (200)
    without hitting Pydantic's 255-level serialization depth limit."""

    import json

    from fastapi.testclient import TestClient

    def build_nested(leaf: object, depth: int, *, mixed: bool) -> dict:
        val: object = leaf
        for idx in range(depth):
            val = [val] if (mixed and idx % 2 == 1) else {"a": val}
        return {"nested": val}

    def canonical(value: object) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    state = FakeState()
    with webui_state(), server_app(tmp_path, executor=StubExecutor(state, count=1, steps=0), state=state, validate=lambda *a: None) as srv:
        srv.services.queue.set_paused(True)
        client = TestClient(srv.app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860")
        for depth in (256, 260, 1100):
            for mixed in (False, True):
                for field in ("core", "scripts"):
                    leaf = f"upload-{depth}-{int(mixed)}-{field}" if field == "core" else {f"leaf_{depth}": 1.0}
                    nested = build_nested(leaf, depth, mixed=mixed)
                    payload = {"tab": "txt2img", "core": nested if field == "core" else {}, "scripts": {"custom": nested} if field == "scripts" else {}}
                    created = client.post("/api/v2/jobs", content=canonical(payload), headers={"Content-Type": "application/json"})
                    assert created.status_code == 201, (depth, mixed, field, created.status_code, created.text)
                    job_id = created.json()["job_id"]

                    detail = client.get(f"/api/v2/jobs/{job_id}")
                    assert detail.status_code == 200, (depth, mixed, field, detail.status_code, detail.text)
                    body = detail.json()
                    assert canonical(body[field]) == canonical(payload[field]), (depth, mixed, field)

        listed = client.get("/api/v2/jobs", params={"limit": 50})
        assert listed.status_code == 200 and listed.json()["total"] == 12
        assert "upload-1100-1-core" in srv.services.store.referenced_strings()


# endregion


def test_sdapi_info_carries_the_job_notes(webui, monkeypatch):
    """``/sdapi/v1`` returns ``Processed.js()`` as ``info``: a unit ControlNet skipped (or any other
    ``p.comment``) was said only in the Remi job's warnings, an API client saw the job succeed with
    no word. ``info["comments"]`` has the notes, one per line."""
    import json
    from types import SimpleNamespace

    from modules import processing, txt2img
    from remi.core import JobContext
    from remi.ui.sentence import Sentence

    p = txt2img.prepare_txt2img({"prompt": "cat"}, {}, JobContext())
    p.comment(Sentence("ControlNet unit {{unit}} did not run: {{reason}}", unit=1, reason="no model"))
    monkeypatch.setattr(processing, "state", SimpleNamespace(job_timestamp="0"))
    info = json.loads(processing.Processed(p, []).js())
    assert info["comments"] == "ControlNet unit 1 did not run: no model\n"


# region Output storage failures


def test_output_failure_fails_the_job_once(webui, tmp_path, monkeypatch):
    """Every image write fails: the job must end failed (not completed with no
    outputs, the old probe's result), and neither generate-forever nor the
    automatic retry may burn runs on a failure that repeats identically."""

    state = FakeState()
    executor = StubExecutor(state, count=2)

    def capped(job, ctx):
        # a wrongly requeued storage failure would loop the model: cap the runs
        if len(executor.calls) >= 3:
            raise RuntimeError("the job ran too many times")
        return executor(job, ctx)

    with server_app(tmp_path, state=state, executor=capped) as server:
        settings(server.services.queue, queue_automatic_requeue_failed_task=True)
        monkeypatch.setattr(server.services.files, "save_output_image", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left on device")))
        events = events_of(server.services)
        created = submit(server, forever=True)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        from remi.jobs import texts

        assert job["status"] == FAILED and job["error"] == texts.OUTPUT_SAVE_FAILED and job["outputs"] == []
        assert job["warnings"] == [{"message": texts.OUTPUT_WRITE_FAILED, "values": {}}]
        assert len(executor.calls) == 1 and server.services.store.count(QUEUED) == 0
        types = [event["type"] for event in events if isinstance(event, dict)]
        assert types.count("job.failed") == 1 and "job.completed" not in types


def test_partial_output_failure_warns_and_stops_forever(webui, tmp_path, monkeypatch):
    """One of two images fails to write: the survivor stays a valid output, the
    job completes with a warning, and generate-forever stops instead of looping
    on a storage problem."""

    state = FakeState()
    executor = StubExecutor(state, count=2)

    def capped(job, ctx):
        # a wrongly requeued storage failure would loop the model: cap the runs
        if len(executor.calls) >= 3:
            raise RuntimeError("the job ran too many times")
        return executor(job, ctx)

    with server_app(tmp_path, state=state, executor=capped) as server:
        files = server.services.files
        real = files.save_output_image
        calls: list = []

        def fail_first(image, *args, **kwargs):
            calls.append(image)
            if len(calls) == 1:
                raise OSError("No space left on device")
            return real(image, *args, **kwargs)

        monkeypatch.setattr(files, "save_output_image", fail_first)
        created = submit(server, forever=True)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        from remi.jobs import texts

        assert job["status"] == COMPLETED and len(job["outputs"]) == 1
        assert job["warnings"] == [{"message": texts.OUTPUT_WRITE_FAILED, "values": {}}]
        assert server.client.get(f"/api/v2/files/{job['outputs'][0]['id']}").status_code == 200
        assert not wait_until(lambda: server.services.store.count(QUEUED) > 0 or len(executor.calls) > 1, timeout=1)


def test_output_index_failure_fails_and_refresh_recovers(webui, tmp_path, monkeypatch):
    """The PNG is written but indexing keeps failing: the job fails with the
    index text (which tells to refresh), the file is not written again, and a
    fixed store + POST /outputs/refresh indexes it — without re-running."""

    state = FakeState()
    executor = StubExecutor(state)
    with server_app(tmp_path, state=state, executor=executor) as server:
        files = server.services.files

        def locked(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

        with monkeypatch.context() as broken:
            broken.setattr(files, "register_output", locked)
            created = submit(server)
            assert server.services.queue.wait_idle()
            job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
            from remi.jobs import texts

            assert job["status"] == FAILED and job["error"] == texts.OUTPUT_INDEX_FAILED and job["outputs"] == []
            assert job["warnings"] == [{"message": texts.OUTPUT_INDEX_LOST, "values": {}}]
            written = list(files.outputs_dir.glob("*.png"))
            assert len(written) == 1 and len(executor.calls) == 1
        assert server.client.post("/api/v2/outputs/refresh").json() == {"added": 1}
        [item] = server.client.get("/api/v2/outputs").json()["items"]
        assert server.client.get(f"/api/v2/files/{item['id']}").status_code == 200
        assert len(executor.calls) == 1


def test_output_index_error_retries_on_the_same_file(webui, tmp_path, monkeypatch):
    """The second ``register_output`` attempt indexes the file the first wrote:
    no second PNG, no warning."""

    state = FakeState()
    executor = StubExecutor(state)
    with server_app(tmp_path, state=state, executor=executor) as server:
        files = server.services.files
        real = files.register_output
        calls: list[str] = []

        def flaky(path, **kwargs):
            calls.append(str(path))
            if len(calls) == 1:
                raise sqlite3.OperationalError("database is locked")
            return real(path, **kwargs)

        monkeypatch.setattr(files, "register_output", flaky)
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == COMPLETED and len(job["outputs"]) == 1 and job["warnings"] == []
        assert calls == [calls[0], calls[0]] and len(list(files.outputs_dir.glob("*.png"))) == 1
        assert server.client.get(f"/api/v2/files/{job['outputs'][0]['id']}").status_code == 200


def test_output_failure_keeps_surviving_outputs(webui, tmp_path, monkeypatch):
    """The batch image cannot be written but its grid can: the job fails (its
    expected output is missing) yet the grid it made stays an output."""

    from PIL import Image

    from remi.jobs import JobResult

    state = FakeState()
    executor = StubExecutor(state)
    grid, main = Image.new("RGB", (16, 8), (1, 2, 3)), Image.new("RGB", (16, 8), (4, 5, 6))

    def with_grid(job, ctx):
        executor(job, ctx)  # records the call and the state fields
        return JobResult(images=[grid, main], infotexts=["grid", "main"], info="main", roles=["grid", None])

    with server_app(tmp_path, state=state, executor=with_grid) as server:
        files = server.services.files
        real = files.save_output_image

        def fail_main(image, *args, **kwargs):
            if image is main:
                raise OSError("No space left on device")
            return real(image, *args, **kwargs)

        monkeypatch.setattr(files, "save_output_image", fail_main)
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        from remi.jobs import texts

        assert job["status"] == FAILED and job["error"] == texts.OUTPUT_SAVE_FAILED
        [output] = job["outputs"]
        assert output["role"] == "grid"
        assert server.client.get(f"/api/v2/files/{output['id']}").status_code == 200


def test_output_failure_with_a_video_result(webui, tmp_path, monkeypatch):
    """The clip registered fine although the extra image could not be written:
    an expected output exists, so the job completes with a warning."""

    from PIL import Image

    from remi.jobs import JobResult

    state = FakeState()
    executor = StubExecutor(state)
    frame = Image.new("RGB", (16, 8), (9, 9, 9))

    def with_clip(job, ctx):
        executor(job, ctx)
        video = server.services.files.outputs_dir / "clip.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        return JobResult(images=[frame], infotexts=["frame"], info="clip", roles=["extra"], files=[str(video)])

    with server_app(tmp_path, state=state, executor=with_clip) as server:
        monkeypatch.setattr(server.services.files, "save_output_image", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left on device")))
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        from remi.jobs import texts

        assert job["status"] == COMPLETED
        [output] = job["outputs"]
        assert output["kind"] == "video"
        assert job["warnings"] == [{"message": texts.OUTPUT_WRITE_FAILED, "values": {}}]
        assert server.client.get(f"/api/v2/files/{output['id']}").status_code == 200


def test_output_failure_for_a_gone_saved_file(webui, tmp_path, monkeypatch):
    """``already_saved_as`` names a file that is gone: the run warns, then keeps
    the real in-memory image by writing it as an unsaved output (no re-run)."""

    from PIL import Image

    from remi.jobs import JobResult

    state = FakeState()
    executor = StubExecutor(state)
    gone = Image.new("RGB", (16, 8), (7, 7, 7))
    gone.already_saved_as = str(tmp_path / "never-written.png")

    def with_gone(job, ctx):
        executor(job, ctx)
        return JobResult(images=[gone], infotexts=["x"], info="x")

    with server_app(tmp_path, state=state, executor=with_gone) as server:
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        from remi.jobs import texts

        assert job["status"] == COMPLETED and len(job["outputs"]) == 1
        assert job["warnings"] == [{"message": texts.OUTPUT_WRITE_FAILED, "values": {}}]
        image = server.client.get(f"/api/v2/files/{job['outputs'][0]['id']}")
        assert image.status_code == 200 and image.headers["content-type"] == "image/png"
        assert server.services.files.get(job["outputs"][0]["id"]).path != gone.already_saved_as
        assert len(executor.calls) == 1


def test_output_failure_for_a_missing_file_result(webui, tmp_path, monkeypatch):
    """A ``result.files`` path that does not exist cannot fall back to an
    in-memory image: the job fails."""

    from remi.jobs import JobResult

    state = FakeState()
    executor = StubExecutor(state)

    def with_missing(job, ctx):
        executor(job, ctx)
        return JobResult(info="clip", files=[str(tmp_path / "never-written.mp4")])

    with server_app(tmp_path, state=state, executor=with_missing) as server:
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        from remi.jobs import texts

        assert job["status"] == FAILED and job["error"] == texts.OUTPUT_SAVE_FAILED and job["outputs"] == []
        assert job["warnings"] == [{"message": texts.OUTPUT_WRITE_FAILED, "values": {}}]


def test_output_failure_leaves_a_cancelled_job_cancelled(webui, tmp_path, monkeypatch):
    """Cancellation wins over the storage report: a job interrupted while its
    outputs could not be written ends INTERRUPTED, not FAILED."""

    state = FakeState()
    executor = StubExecutor(state, gate=threading.Event())
    with server_app(tmp_path, state=state, executor=executor) as server:
        monkeypatch.setattr(server.services.files, "save_output_image", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left on device")))
        job_id = submit(server)["job_id"]
        assert server.executor.started.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED and job["outputs"] == []


def test_no_output_failure_on_a_legitimate_empty_result(webui, tmp_path, monkeypatch):
    """A result with no images and no files is legitimate (an extras pass that
    only updates the info): no expected output, no failure."""

    state = FakeState()
    executor = StubExecutor(state, count=0)
    with server_app(tmp_path, state=state, executor=executor) as server:
        monkeypatch.setattr(server.services.files, "save_output_image", lambda *a, **k: (_ for _ in ()).throw(OSError("must not be called")))
        created = submit(server)
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == COMPLETED and job["outputs"] == [] and job["warnings"] == []


def test_storage_pending_jobs_are_listed_until_the_terminal_write_lands(server, monkeypatch):
    """A store outage during the terminal ``finish`` shows up on
    ``GET /api/v2/queue/storage`` — and only there, since ``GET /queue`` keeps
    its exact legacy ``{size, paused, running}`` shape — then recovers once the
    store writes again."""

    queue = server.services.queue
    store = server.services.store
    original = store.finish
    recover = threading.Event()

    def finish(*args, **kwargs):
        if not recover.is_set():
            raise sqlite3.OperationalError("test outage")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "finish", finish)
    monkeypatch.setattr(queue, "RETRY_DELAY", 0.03)
    try:
        job_id = submit(server)["job_id"]
        assert wait_until(lambda: server.client.get("/api/v2/queue/storage").json() == [job_id])
        assert set(server.client.get("/api/v2/queue").json()) == {"size", "paused", "running"}
    finally:
        recover.set()
    assert queue.wait_idle()
    assert server.client.get("/api/v2/queue/storage").json() == []
    assert store.get(job_id).status == COMPLETED


# endregion

# region Incomplete and skipped batch image filtering


def _install_simulated_txt2img(
    monkeypatch,
    out_dir,
    *,
    started_order: list[str],
    pause_at: tuple[str, int, int] | None = None,
    reached: threading.Event | None = None,
    resume: threading.Event | None = None,
    on_step=None,
):
    """Install a ``modules.txt2img.run_txt2img`` stand-in that mirrors
    ``modules/processing.py``'s save/skip/interrupt/grid lifecycle inside
    ``remi.core.job.job_state`` so ``remi.jobs.runner.run_job`` and ``JobQueue``
    run end-to-end without loading a diffusion model."""

    from types import SimpleNamespace

    from PIL import Image

    from modules import images as mod_images
    from modules import shared, txt2img
    from modules.processing import OutputImageMeta
    from remi.core.job import consume_worker_skip, job_state
    from remi.setting_values import setting

    state = FakeState()
    monkeypatch.setattr(shared, "state", state)
    out_dir.mkdir(parents=True, exist_ok=True)
    counter = [0]
    group_counter = [0]

    def _run_txt2img(core, scripts, ctx):
        prompt = str(core.get("prompt", ""))
        n_iter = int(core.get("batch_count", 1))
        batch_size = int(core.get("batch_size", 1))
        steps = int((scripts.get("sampler") or {}).get("steps", 1))

        with job_state(ctx):
            state = shared.state
            state.job_count = n_iter
            state.job_no = 0
            state.sampling_steps = steps
            started_order.append(ctx.id_task)

            output_images: list[Image.Image] = []
            infotexts: list[str] = []
            image_meta: list[OutputImageMeta] = []
            group_counter[0] += 1
            grid_group = group_counter[0]

            for n in range(n_iter):
                if state.skipped:
                    state.skipped = False
                if state.interrupted or state.stopping_generation:
                    break
                state.job_no = n
                state.sampling_step = 0
                has_latent = False
                for step in range(steps):
                    if pause_at is not None and (prompt, n, step) == pause_at:
                        if reached is not None:
                            reached.set()
                        if resume is not None:
                            resume.wait(5)
                    if on_step is not None:
                        on_step(prompt, n, step)
                    if state.interrupted or state.skipped:
                        break
                    state.sampling_step = step + 1
                    has_latent = True
                    consume_worker_skip(state)

                if not has_latent:
                    raise TypeError("'NoneType' object is not iterable")

                consume_worker_skip(state)

                # Mirror modules/processing.py:save_samples() and iteration_complete
                iteration_complete = not state.interrupted and not state.skipped
                save_samples = bool(setting("samples_save", True)) and (bool(setting("save_incomplete_images", False)) or iteration_complete)
                for b in range(batch_size):
                    idx = n * batch_size + b
                    group_counter[0] += 1
                    sample_group = group_counter[0]
                    img = Image.new("RGB", (16, 16), ((idx * 40) % 256, 100, 150))
                    text = f"{prompt}\nSteps: {steps}, Seed: {idx}"
                    img.info["parameters"] = text
                    if save_samples:
                        counter[0] += 1
                        path = str(out_dir / f"sample-{counter[0]}.png")
                        img.save(path)
                        img.already_saved_as = path
                    output_images.append(img)
                    infotexts.append(text)
                    image_meta.append(OutputImageMeta(kind="sample", grid_group=grid_group, sample_group=sample_group, complete=iteration_complete, batch_size=batch_size, infotext=text))

            index_of_first_image = 0
            grid_only_if_multiple = bool(setting("grid_only_if_multiple", True))
            unwanted = len(output_images) < 2 and grid_only_if_multiple
            if output_images and not unwanted:
                grid = mod_images.image_grid(output_images, batch_size)
                grid_text = infotexts[0]
                grid.info["parameters"] = grid_text
                output_images.insert(0, grid)
                infotexts.insert(0, grid_text)
                image_meta.insert(
                    0,
                    OutputImageMeta(kind="grid", grid_group=grid_group, sample_group=None, complete=True, batch_size=batch_size, infotext=grid_text),
                )
                index_of_first_image = 1

            return SimpleNamespace(
                images=output_images,
                infotexts=infotexts,
                info=infotexts[0] if infotexts else f"{prompt}\nSteps: {steps}",
                index_of_first_image=index_of_first_image,
                batch_size=batch_size,
                extra_images=[],
                comments="",
                image_meta=image_meta,
            )

    monkeypatch.setattr(txt2img, "run_txt2img", _run_txt2img)


def _submit_batch(server, prompt: str, *, batch_count: int = 1, steps: int = 1) -> str:
    response = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": prompt, "batch_count": batch_count}, "scripts": {"sampler": {"steps": steps}}})
    assert response.status_code == 201, response.text
    return response.json()["job_id"]


def test_interrupt_repro_filters_partial_images_and_preserves_queue_order(webui, tmp_path, monkeypatch):
    """Shortest interrupt repro: pause queue, submit A (n_iter=3, steps=8), B, C, D,
    delete C, resume, interrupt A at job_no=1, step=1/8. A keeps only its 1 completed
    image without a stale grid; B and D complete in FIFO order with matching infotexts."""

    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", False)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("prompt A", 1, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        server.services.queue.set_paused(True)
        a_id = _submit_batch(server, "prompt A", batch_count=3, steps=8)
        b_id = _submit_batch(server, "prompt B", batch_count=1, steps=1)
        c_id = _submit_batch(server, "prompt C", batch_count=1, steps=1)
        d_id = _submit_batch(server, "prompt D", batch_count=1, steps=1)

        assert server.client.delete(f"/api/v2/jobs/{c_id}").status_code == 204
        server.services.queue.set_paused(False)

        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{a_id}/interrupt").status_code == 200
        resume.set()
        assert server.services.queue.wait_idle()

        job_a = server.client.get(f"/api/v2/jobs/{a_id}").json()
        assert job_a["status"] == INTERRUPTED
        assert job_a["error"] is None
        assert len(job_a["outputs"]) == 1
        assert [output.get("role") for output in job_a["outputs"]] == [None]

        assert started_order == [f"task(remi-{a_id})", f"task(remi-{b_id})", f"task(remi-{d_id})"]
        assert server.client.get(f"/api/v2/jobs/{c_id}").status_code == 404

        for job_id, expected_prompt in ((b_id, "prompt B"), (d_id, "prompt D")):
            job = server.client.get(f"/api/v2/jobs/{job_id}").json()
            assert job["status"] == COMPLETED
            assert len(job["outputs"]) == 1
            assert job["outputs"][0]["infotext"].startswith(expected_prompt)


def test_skip_repro_filters_skipped_iteration_and_rebuilds_grid(webui, tmp_path, monkeypatch):
    """Shortest skip repro: submit S (n_iter=3, steps=8) and skip at job_no=0, step=1/8.
    S completes with 3 outputs (rebuilt grid + 2 completed images)."""

    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("prompt S", 0, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        s_id = _submit_batch(server, "prompt S", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{s_id}/skip").status_code == 204
        resume.set()
        assert server.services.queue.wait_idle()

        job_s = server.client.get(f"/api/v2/jobs/{s_id}").json()
        assert job_s["status"] == COMPLETED
        assert len(job_s["outputs"]) == 3
        assert [output.get("role") for output in job_s["outputs"]] == ["grid", None, None]
        assert [output["infotext"] for output in job_s["outputs"][1:]] == ["prompt S\nSteps: 8, Seed: 1", "prompt S\nSteps: 8, Seed: 2"]


def test_save_incomplete_images_true_keeps_partial_images_and_grid(webui, tmp_path, monkeypatch):
    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", False)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("keep partial", 1, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        job_id = _submit_batch(server, "keep partial", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        resume.set()
        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED
        assert len(job["outputs"]) == 3
        assert [output.get("role") for output in job["outputs"]] == ["grid", None, None]


def test_samples_save_false_preserves_completed_iterations_on_interrupt(webui, tmp_path, monkeypatch):
    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", False)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("no samples save", 1, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        job_id = _submit_batch(server, "no samples save", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        resume.set()
        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED
        assert len(job["outputs"]) == 1
        assert [output.get("role") for output in job["outputs"]] == [None]
        assert job["outputs"][0]["infotext"] == "no samples save\nSteps: 8, Seed: 0"


def test_deleting_running_job_cancels_without_saving_partial_images(webui, tmp_path, monkeypatch):
    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("cancel me", 1, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        job_id = _submit_batch(server, "cancel me", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.delete(f"/api/v2/jobs/{job_id}").status_code == 204
        resume.set()
        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == CANCELLED
        assert len(job["outputs"]) == 1
        assert [output.get("role") for output in job["outputs"]] == [None]


def test_early_interrupt_before_first_iteration_finishes_has_no_outputs_or_error(webui, tmp_path, monkeypatch):
    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", False)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("early stop", 0, 0), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        job_id = _submit_batch(server, "early stop", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        resume.set()
        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED
        assert job["outputs"] == []
        assert job["error"] is None


def test_interrupt_after_current_preserves_completed_iteration(webui, tmp_path, monkeypatch):
    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "interrupt_after_current", True)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("finish current", 0, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        job_id = _submit_batch(server, "finish current", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/interrupt").status_code == 200
        resume.set()
        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == INTERRUPTED
        assert len(job["outputs"]) == 1
        assert [output.get("role") for output in job["outputs"]] == [None]
        assert job["outputs"][0]["infotext"] == "finish current\nSteps: 8, Seed: 0"


def test_skip_only_with_samples_save_false_filters_skipped_iteration(webui, tmp_path, monkeypatch):
    """Skip-only with samples_save=False drops the skipped iteration, rebuilds the
    grid from the completed iterations, and preserves their exact infotexts."""

    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("skip unsaved", 0, 1), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        s_id = _submit_batch(server, "skip unsaved", batch_count=3, steps=8)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{s_id}/skip").status_code == 204
        resume.set()
        assert server.services.queue.wait_idle()

        job_s = server.client.get(f"/api/v2/jobs/{s_id}").json()
        assert job_s["status"] == COMPLETED
        assert len(job_s["outputs"]) == 3
        assert [output.get("role") for output in job_s["outputs"]] == ["grid", None, None]
        assert [output["infotext"] for output in job_s["outputs"]] == [
            "skip unsaved\nSteps: 8, Seed: 1",
            "skip unsaved\nSteps: 8, Seed: 1",
            "skip unsaved\nSteps: 8, Seed: 2",
        ]


def test_inprocess_early_skip_before_begin_defers_until_first_latent(webui, tmp_path, monkeypatch):
    """A skip arriving before _on_begin (while the job waits on the generation lock)
    is deferred through worker_skips until step 0 stores a latent instead of crashing."""

    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    lock = threading.Lock()
    started_order: list[str] = []
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job, lock=lock) as server:
        with lock:
            job_id = _submit_batch(server, "pre begin skip", batch_count=3, steps=8)
            assert wait_until(lambda: server.services.queue.busy)
            assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 204
            assert not shared.state.skipped
        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == COMPLETED
        assert job["error"] is None
        assert len(job["outputs"]) == 3
        assert [output.get("role") for output in job["outputs"]] == ["grid", None, None]
        assert [output["infotext"] for output in job["outputs"][1:]] == [
            "pre begin skip\nSteps: 8, Seed: 1",
            "pre begin skip\nSteps: 8, Seed: 2",
        ]


def test_inprocess_early_skip_at_step_zero_finishes_batch_and_queued_followup(webui, tmp_path, monkeypatch):
    """An early skip at job_no=0, step=0 on an in-process 3-image batch skips only
    the first image, finishes the remaining 2 images, and runs queued follow-up job B."""

    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    started_order: list[str] = []
    reached, resume = threading.Event(), threading.Event()
    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, pause_at=("prompt A", 0, 0), reached=reached, resume=resume)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        a_id = _submit_batch(server, "prompt A", batch_count=3, steps=8)
        b_id = _submit_batch(server, "prompt B", batch_count=1, steps=4)
        assert reached.wait(5)
        assert server.client.post(f"/api/v2/jobs/{a_id}/skip").status_code == 204
        assert not shared.state.skipped
        resume.set()
        assert server.services.queue.wait_idle()

        job_a = server.client.get(f"/api/v2/jobs/{a_id}").json()
        assert job_a["status"] == COMPLETED
        assert job_a["error"] is None
        assert len(job_a["outputs"]) == 3
        assert [output.get("role") for output in job_a["outputs"]] == ["grid", None, None]
        assert [output["infotext"] for output in job_a["outputs"][1:]] == [
            "prompt A\nSteps: 8, Seed: 1",
            "prompt A\nSteps: 8, Seed: 2",
        ]

        job_b = server.client.get(f"/api/v2/jobs/{b_id}").json()
        assert job_b["status"] == COMPLETED
        assert job_b["error"] is None
        assert len(job_b["outputs"]) == 1
        assert job_b["outputs"][0]["infotext"] == "prompt B\nSteps: 4, Seed: 0"
        assert started_order == [f"task(remi-{a_id})", f"task(remi-{b_id})"]


def test_inprocess_repeated_skips_across_iterations_rearm_skip_event(webui, tmp_path, monkeypatch):
    """Skipping iteration 0 and iteration 1 at step 0 re-arms the per-job skip event
    cleanly and completes iteration 2 without error."""

    from modules import shared
    from remi.jobs import runner

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    started_order: list[str] = []
    reached_0, resume_0 = threading.Event(), threading.Event()
    reached_1, resume_1 = threading.Event(), threading.Event()

    def _on_step(prompt: str, n: int, step: int) -> None:
        if (prompt, n, step) == ("repeat skip", 0, 0):
            reached_0.set()
            resume_0.wait(5)
        elif (prompt, n, step) == ("repeat skip", 1, 0):
            reached_1.set()
            resume_1.wait(5)

    _install_simulated_txt2img(monkeypatch, tmp_path / "saved", started_order=started_order, on_step=_on_step)

    with server_app(tmp_path, state=shared.state, executor=runner.run_job) as server:
        job_id = _submit_batch(server, "repeat skip", batch_count=3, steps=8)
        assert reached_0.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 204
        resume_0.set()

        assert reached_1.wait(5)
        assert server.client.post(f"/api/v2/jobs/{job_id}/skip").status_code == 204
        resume_1.set()

        assert server.services.queue.wait_idle()

        job = server.client.get(f"/api/v2/jobs/{job_id}").json()
        assert job["status"] == COMPLETED
        assert job["error"] is None
        assert len(job["outputs"]) == 1
        assert [output.get("role") for output in job["outputs"]] == [None]
        assert job["outputs"][0]["infotext"] == "repeat skip\nSteps: 8, Seed: 2"


# endregion
