"""Pipeline (chain) regressions: stage-cache keys, the chain state machine
across every way a stage job can end, restart recovery and stage inputs."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from remi.files import FileStore
from remi.jobs import ChainRunner, ChainStore, JobError, JobQueue, JobResult, JobStore, StageSpec, run_inline
from remi.jobs.chains import ChainError
from remi.realtime import EventBus
from remi.server.testing import FakeState


@dataclass
class Rig:
    files: FileStore
    jobs: JobStore
    queue: JobQueue
    runner: ChainRunner
    bus: EventBus
    model: dict[str, str]
    executed: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)

    def wait(self, chain_id: str, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            chain = self.runner.store.get_chain(chain_id)
            if chain is not None and chain.status in ("completed", "failed", "cancelled"):
                return chain
            time.sleep(0.02)
        return self.runner.store.get_chain(chain_id)

    def statuses(self, chain_id: str) -> list[str]:
        chain = self.runner.store.get_chain(chain_id)
        assert chain is not None
        return [stage.status for stage in chain.stages]

    def new_runner(self) -> ChainRunner:
        """Another runner on the same databases (what a restart starts with)."""

        self.runner.close()
        self.runner = ChainRunner(ChainStore(self.jobs), self.queue, self.files, self.bus, upsampler=lambda s, p, o: f"{p or s.core.get('prompt')}+", model_fingerprint=lambda: self.model["fp"])
        return self.runner


@contextmanager
def rig(tmp_path, *, upsampler=None, option=None, start: bool = True) -> Iterator[Rig]:
    files = FileStore(tmp_path / "files")
    jobs = JobStore(tmp_path / "jobs.db")
    bus = EventBus()
    state = FakeState()
    model = {"fp": "model-a"}
    holder: dict[str, Rig] = {}

    def execute(job, ctx):
        r = holder["rig"]
        r.executed.append({"kind": job.meta.get("stage_kind"), "core": dict(job.core), "model": model["fp"]})
        if r.result.get("during") is not None:
            r.result["during"]()
        if r.result.get("images") is not None:
            return JobResult(images=r.result["images"], infotexts=["x"] * len(r.result["images"]), info="x", roles=r.result.get("roles", []))
        color = (len(r.executed) * 40 % 255, 10, 20)
        return JobResult(images=[Image.new("RGB", (8, 8), color)], infotexts=["x"], info="x")

    options = {"option": option} if option is not None else {}
    queue = JobQueue(jobs, files, bus, executor=execute, dispatch=run_inline, lock=threading.Lock(), validate=lambda *a: None, state=lambda: state, hash_layout=lambda tab: "h", **options)
    runner = ChainRunner(ChainStore(jobs), queue, files, bus, upsampler=upsampler or (lambda s, p, o: f"{p or s.core.get('prompt')}+"), model_fingerprint=lambda: model["fp"])
    r = Rig(files, jobs, queue, runner, bus, model)
    holder["rig"] = r
    bus.subscribe(type("Sub", (), {"send_event": lambda self, e: r.events.append(e), "send_frame": lambda self, f: None})())
    # a queue that never started would leave its jobs in the process-wide progress registry;
    # "not started" here is a paused worker
    queue.start()
    if not start:
        queue.set_paused(True)
    try:
        yield r
    finally:
        queue.stop()
        r.runner.close()
        jobs.close()
        files.close()


def seeded(seed: int | None, prompt: str = "fox") -> list[StageSpec]:
    scripts = {"seed": {"seed": seed}} if seed is not None else {}
    return [StageSpec(kind="generate", tab="txt2img", core={"prompt": prompt}, scripts=scripts), StageSpec(kind="refine", tab="img2img", core={}, scripts=scripts)]


# region Stage-cache keys


def test_a_random_seed_reruns_in_a_new_chain_but_not_in_its_own_rerun(tmp_path):
    with rig(tmp_path) as r:
        first = r.wait(r.runner.create_chain(seeded(-1)).id)
        assert first.status == "completed"
        second = r.wait(r.runner.create_chain(seeded(-1)).id)
        assert [s.status for s in second.stages] == ["completed", "completed"]  # new images, not the old ones
        again = r.wait(r.runner.rerun_chain(first.id).id)
        assert [s.status for s in again.stages] == ["cached", "cached"]
        assert again.stages[1].output_file_ids == first.stages[1].output_file_ids
        assert len(r.executed) == 4


def test_no_seed_counts_as_random_and_a_fixed_seed_is_shared(tmp_path):
    with rig(tmp_path) as r:
        r.wait(r.runner.create_chain(seeded(None)).id)
        assert [s.status for s in r.wait(r.runner.create_chain(seeded(None)).id).stages] == ["completed", "completed"]
        r.wait(r.runner.create_chain(seeded(7)).id)
        assert [s.status for s in r.wait(r.runner.create_chain(seeded(7)).id).stages] == ["cached", "cached"]


def test_a_random_variation_seed_only_counts_with_a_strength(tmp_path):
    from remi.jobs.chains import uses_random_seed

    assert not uses_random_seed(StageSpec(kind="generate", scripts={"seed": {"seed": 3, "subseed": -1, "subseed_strength": 0}}))
    assert uses_random_seed(StageSpec(kind="generate", scripts={"seed": {"seed": 3, "subseed": -1, "subseed_strength": 0.4}}))
    assert not uses_random_seed(StageSpec(kind="finish", tab="extras"))  # upscaling draws no seed
    assert uses_random_seed(StageSpec(kind="generate", core={"seed": "-1"}))


def test_a_rerun_after_a_model_switch_runs_again(tmp_path):
    with rig(tmp_path) as r:
        chain = r.wait(r.runner.create_chain(seeded(5)).id)
        r.model["fp"] = "model-b"
        again = r.wait(r.runner.rerun_chain(chain.id).id)
        assert [s.status for s in again.stages] == ["completed", "completed"]
        assert r.executed[-1]["model"] == "model-b"


def test_outputs_are_cached_under_the_model_the_job_ran_on(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5)[:1])
        r.model["fp"] = "model-b"  # picked while the stage waited in the queue
        r.queue.set_paused(False)
        assert r.wait(chain.id).status == "completed"
        assert r.executed[0]["model"] == "model-b"
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5)[:1])] == [True]
        r.model["fp"] = "model-a"
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5)[:1])] == [False]


def test_a_setting_changed_while_the_job_runs_does_not_rekey_its_output(tmp_path):
    with rig(tmp_path) as r:
        r.result["during"] = lambda: r.model.update(fp="model-b")  # e.g. clip skip changed mid-run
        assert r.wait(r.runner.create_chain(seeded(5)[:1]).id).status == "completed"
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5)[:1])] == [False]
        r.model["fp"] = "model-a"
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5)[:1])] == [True]


def test_a_client_fingerprint_is_salt_not_a_substitute(tmp_path):
    with rig(tmp_path) as r:
        r.wait(r.runner.create_chain(seeded(5), model_fingerprint="client").id)
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5), model_fingerprint="client")] == [True, True]
        r.model["fp"] = "model-b"  # the client still claims the same fingerprint
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5), model_fingerprint="client")] == [False, False]


def test_the_plan_matches_the_run_around_a_disabled_stage(tmp_path):
    stages = [StageSpec(kind="generate", tab="txt2img", core={"prompt": "p"}, scripts={"seed": {"seed": 1}}), StageSpec(kind="refine", enabled=False), StageSpec(kind="finish", tab="extras", core={})]
    with rig(tmp_path) as r:
        r.wait(r.runner.create_chain(stages).id)
        planned = [p["cache_hit"] for p in r.runner.plan_chain(stages)]
        actual = r.statuses(r.wait(r.runner.create_chain(stages).id).id)
        assert planned == [True, False, True]
        assert actual == ["cached", "skipped", "cached"]


def test_editing_a_queued_stage_job_is_refused(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5)[:1])
        job_id = r.runner.store.get_chain(chain.id).stages[0].job_id
        with pytest.raises(JobError, match="pipeline stage"):
            r.queue.update_params(job_id, {"prompt": "other"}, {})


def test_a_stage_job_cannot_generate_forever(tmp_path):
    """Its copies would carry no chain and requeue each other on their own."""

    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5)[:1])
        job_id = r.runner.store.get_chain(chain.id).stages[0].job_id
        with pytest.raises(JobError, match="pipeline stage") as refused:
            r.queue.update(job_id, forever=True)
        assert refused.value.status == 409 and not r.jobs.get(job_id).forever
        assert r.queue.update(job_id, forever=False, priority=3).priority == 3  # the rest still applies


# endregion

# region Chain state machine


def test_resume_while_the_stage_job_waits_finishes_the_chain(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        assert r.runner.pause_chain(chain.id).status == "paused"
        assert r.runner.resume_chain(chain.id).status == "running"
        r.queue.set_paused(False)
        done = r.wait(chain.id)
        assert done.status == "completed", r.statuses(chain.id)


def test_a_paused_chain_waits_for_its_resume(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        r.runner.pause_chain(chain.id)
        r.queue.set_paused(False)
        assert r.queue.wait_idle(timeout=5)
        assert r.runner.store.get_chain(chain.id).status == "paused"
        assert r.statuses(chain.id) == ["completed", "pending"]
        r.runner.resume_chain(chain.id)
        assert r.wait(chain.id).status == "completed"


def test_deleting_a_queued_stage_job_cancels_the_chain(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        r.queue.delete(r.runner.store.get_chain(chain.id).stages[0].job_id)
        done = r.runner.store.get_chain(chain.id)
        assert done.status == "cancelled" and "deleted" in (done.error or "")
        assert r.statuses(chain.id) == ["cancelled", "pending"]
        assert r.runner.rerun_chain(chain.id).status == "running"  # not stuck: it can run again


def test_a_pipeline_ends_with_a_sentence_the_ui_translates(tmp_path):
    """A stage job cancelled while queued ended the pipeline with its status word ("cancelled"),
    which names no reason: the pipeline says its stage job was stopped. Every fixed sentence a
    pipeline ends with is a catalog key (``texts.CHAIN_TEXTS``, collected for the core catalog), so
    the pipelines list says it in the UI language."""

    from remi.jobs import texts

    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        r.queue.interrupt(r.runner.store.get_chain(chain.id).stages[0].job_id)
        done = r.runner.store.get_chain(chain.id)
        assert done.status == "cancelled" and done.error == texts.STAGE_JOB_STOPPED
    assert {texts.STAGE_SERVER_STOPPED, texts.STAGE_JOB_DELETED, texts.STAGE_NO_IMAGE, texts.STAGE_JOB_FAILED, texts.STAGE_JOB_STOPPED, texts.UPSAMPLE_NOTHING} <= set(texts.CHAIN_TEXTS)


def test_cancelling_a_finished_chain_is_refused(tmp_path):
    with rig(tmp_path) as r:
        chain = r.wait(r.runner.create_chain(seeded(5)[:1]).id)
        finished = chain.finished
        with pytest.raises(ChainError) as error:
            r.runner.cancel_chain(chain.id)
        assert error.value.status == 409
        again = r.runner.store.get_chain(chain.id)
        assert again.status == "completed" and again.finished == finished


def test_a_failed_stage_job_is_not_requeued_on_its_own(tmp_path):
    def option(name, default):
        return True if name == "queue_automatic_requeue_failed_task" else default

    with rig(tmp_path, option=option) as r:
        r.queue.executor = lambda job, ctx: (_ for _ in ()).throw(RuntimeError("gpu oom"))
        chain = r.wait(r.runner.create_chain(seeded(5)[:1]).id)
        assert chain.status == "failed"
        assert r.queue.wait_idle(timeout=5)
        assert r.jobs.count("failed") == 1  # no orphan retries ran after the chain had failed


def test_chain_updated_carries_the_whole_chain(tmp_path):
    with rig(tmp_path) as r:
        chain = r.wait(r.runner.create_chain(seeded(5)[:1]).id)
        last = [e for e in r.events if e["type"] == "chain.updated" and e["chain_id"] == chain.id][-1]
        assert last["id"] == chain.id and last["status"] == "completed"
        assert last["updated_at"] and last["created_at"] and last["stages"][0]["output_file_ids"]


# endregion

# region Restart recovery


def test_reconcile_cancels_a_chain_whose_job_the_restart_interrupted(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        job_id = r.runner.store.get_chain(chain.id).stages[0].job_id
        r.jobs.claim_next()  # the previous process was running it
        r.queue._pending_done(r.jobs.get(job_id))  # (and took it off the process-wide progress registry)
        r.jobs.recover()
        assert r.new_runner().reconcile() == 1
        done = r.runner.store.get_chain(chain.id)
        assert done.status == "cancelled" and r.statuses(chain.id) == ["cancelled", "pending"]
        assert job_id


def test_reconcile_records_a_job_that_finished_unseen_and_goes_on(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        stage_job = r.runner.store.get_chain(chain.id).stages[0].job_id
        output = r.files.save_output_image(Image.new("RGB", (8, 8)), "x", job_id=stage_job, tab="txt2img")
        r.jobs.claim_next()
        r.queue._pending_done(r.jobs.get(stage_job))  # the previous process ran it to the end
        r.jobs.finish(stage_job, "completed", outputs=[{"id": output.id, "kind": "image"}], infotext="x")
        r.new_runner().reconcile()
        assert r.statuses(chain.id) == ["completed", "running"]
        r.queue.set_paused(False)
        assert r.wait(chain.id).status == "completed"


def test_reconcile_cancels_an_upsample_nobody_runs_and_a_vanished_job(tmp_path):
    with rig(tmp_path, start=False) as r:
        pup = r.runner.store.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "x"})], status="running")
        r.runner.store.update_stage(pup.id, 0, status="running")
        gone = r.runner.store.create_chain(seeded(5), status="running")
        r.runner.store.update_stage(gone.id, 0, status="running", job_id="no-such-job")
        queued = r.runner.store.create_chain(seeded(5), status="queued")
        assert r.new_runner().reconcile() == 3
        assert r.runner.store.get_chain(pup.id).status == "cancelled"
        assert r.runner.store.get_chain(gone.id).status == "cancelled"
        assert r.statuses(queued.id)[0] == "running"  # submitted: it goes on


def test_reconcile_cancels_a_paused_chain_whose_job_the_restart_interrupted(tmp_path):
    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5))
        job_id = r.runner.store.get_chain(chain.id).stages[0].job_id
        r.runner.pause_chain(chain.id)
        r.jobs.claim_next()
        r.queue._pending_done(r.jobs.get(job_id))
        r.jobs.recover()
        resting = r.runner.store.create_chain(seeded(5), status="paused")
        assert r.new_runner().reconcile() == 1
        assert r.runner.store.get_chain(chain.id).status == "cancelled"
        assert r.runner.store.get_chain(resting.id).status == "paused"  # nothing ran: it waits


def test_forced_stages_survive_a_restart(tmp_path):
    with rig(tmp_path) as r:
        chain = r.wait(r.runner.create_chain(seeded(5)).id)
        r.queue.set_paused(True)
        r.runner.rerun_chain(chain.id, from_stage=1)
        assert r.runner.store.get_forced(chain.id) == {1}
        r.new_runner()
        r.queue.set_paused(False)
        done = r.wait(chain.id)
        assert [s.status for s in done.stages] == ["cached", "completed"]
        assert r.runner.store.get_forced(chain.id) == set()


# endregion

# region Stage inputs and prompt upsampling


def test_the_next_stage_gets_the_image_not_the_grid_or_extras(tmp_path):
    with rig(tmp_path) as r:
        grid, image, extra = (Image.new("RGB", (8, 8), c) for c in ((1, 1, 1), (2, 2, 2), (3, 3, 3)))
        r.result.update(images=[grid, image, extra], roles=["grid", None, "extra"])
        chain = r.wait(r.runner.create_chain(seeded(5)).id)
        assert chain.status == "completed"
        assert len(chain.stages[0].output_file_ids) == 1
        assert r.executed[1]["core"]["init_img"] == chain.stages[0].output_file_ids[0]


def test_a_stage_without_an_image_fails_the_chain(tmp_path):
    with rig(tmp_path) as r:
        r.result.update(images=[])
        chain = r.wait(r.runner.create_chain(seeded(5)).id)
        assert chain.status == "failed" and "no image" in (chain.error or "")
        assert [s.status for s in chain.stages] == ["failed", "pending"]
        assert len(r.executed) == 1


def test_upsampling_with_a_local_model_runs_behind_the_generation_lock_and_off_the_request(tmp_path):
    seen: dict[str, Any] = {}
    gate = threading.Event()

    def upsampler(stage, prompt, outputs):
        seen["locked"] = r.queue.lock.locked()
        seen["thread"] = threading.current_thread().name
        gate.wait(5)
        return "big prompt"

    with rig(tmp_path, upsampler=upsampler) as r:
        chain = r.runner.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "x"}, config={"local_model_path": "/models/llm"}), *seeded(5)[:1]])
        assert chain.status == "running"  # the request did not wait for the upsampler
        assert r.runner.busy()  # no stage job is queued yet: the queue is not done
        gate.set()
        done = r.wait(chain.id)
        assert done.status == "completed"
        assert not r.runner.busy()
        assert seen["locked"] is True and seen["thread"].startswith("remi-chain-upsample")
        assert r.executed[0]["core"]["prompt"] == "fox"  # the stage's own prompt wins


def test_upsampling_through_an_endpoint_leaves_the_generation_lock_free(tmp_path):
    """A stage that asks the prompt tools' endpoint only waits on the network: it must not hold
    the queue's lock (no job could start) or the main thread for the whole request."""

    seen: dict[str, Any] = {}

    def upsampler(stage, prompt, outputs):
        seen["locked"] = r.queue.lock.locked()
        seen["thread"] = threading.current_thread().name
        return "big prompt"

    with rig(tmp_path, upsampler=upsampler) as r:
        chain = r.runner.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "x"}), *seeded(5)[:1]])
        assert r.wait(chain.id).status == "completed"
        assert seen["locked"] is False and seen["thread"].startswith("remi-chain-upsample")


def _wait_for(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize("stale", ["fails", "answers"])
def test_a_cancelled_upsampling_request_that_answers_late_leaves_the_rerun_alone(tmp_path, stale):
    """Cancel while the endpoint is slow, then re-run: the cancelled request's late failure must not
    fail the re-run, and its late answer must not stand in for the re-run's own."""

    gates: list[threading.Event] = []

    def upsampler(stage, prompt, outputs):
        gate = threading.Event()
        gates.append(gate)
        first = len(gates) == 1
        assert gate.wait(10)
        if first and stale == "fails":
            raise TimeoutError("endpoint timed out")
        return "stale prompt" if first else "fresh prompt"

    with rig(tmp_path, upsampler=upsampler) as r:
        chain = r.runner.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "x"}), *seeded(5)[:1]])
        _wait_for(lambda: len(gates) == 1)
        r.runner.cancel_chain(chain.id)
        r.runner.rerun_chain(chain.id, force_stages=[0])
        _wait_for(lambda: len(gates) == 2)
        gates[0].set()  # the cancelled request answers while the re-run's is still going
        _wait_for(lambda: len(r.runner._threads) == 1)  # the cancelled run's thread is done
        middle = r.runner.store.get_chain(chain.id)
        assert middle.status == "running" and middle.stages[0].status == "running"
        gates[1].set()
        done = r.wait(chain.id)
        assert done.status == "completed"
        assert done.stages[0].output_prompt == "fresh prompt"


def completion_action(queue, action: str) -> list[str]:
    """Arm ``queue_completion_action``; returns the actions the queue ran."""

    values, ran = {"queue_completion_action": action}, []
    queue.option = lambda name, default: values.get(name, default)
    queue.set_option = values.__setitem__
    queue.when_done = ran.append
    return ran


def test_a_pipeline_that_ends_in_upsampling_runs_the_completion_action(tmp_path):
    with rig(tmp_path) as r:
        ran = completion_action(r.queue, "Shut down")
        chain = r.runner.create_chain([*seeded(5)[:1], StageSpec(kind="prompt_upsample", core={"prompt": "x"})])
        assert r.wait(chain.id).status == "completed"
        assert r.runner.wait_idle()
        assert ran == ["Shut down"]  # the last stage ran off the worker: no job's end saw the queue done


def test_a_pipeline_whose_upsampling_fails_runs_the_completion_action(tmp_path):
    def upsampler(stage, prompt, outputs):
        raise RuntimeError("model missing")

    with rig(tmp_path, upsampler=upsampler) as r:
        ran = completion_action(r.queue, "Shut down")
        chain = r.runner.create_chain([*seeded(5)[:1], StageSpec(kind="prompt_upsample", core={"prompt": "x"}), *seeded(5)[1:]])
        assert r.wait(chain.id).status == "failed"
        assert r.runner.wait_idle()
        assert ran == ["Shut down"]


def test_a_pipeline_that_ends_during_the_request_does_not_run_the_completion_action(tmp_path):
    with rig(tmp_path) as r:
        first = r.wait(r.runner.create_chain(seeded(5)).id)
        assert first.status == "completed" and r.queue.wait_idle()
        ran = completion_action(r.queue, "Shut down")
        again = r.runner.rerun_chain(first.id)
        assert again.status == "completed"  # every stage cached: done before the request answers
        assert r.runner.wait_idle() and r.queue.wait_idle()
        assert ran == []  # the person who clicked is at the computer


def test_the_completion_action_runs_once_when_two_threads_find_the_queue_done(tmp_path):
    with rig(tmp_path) as r:
        ran = completion_action(r.queue, "Shut down")
        read = r.queue.option

        def slow_read(name, default):  # widens the window between reading the action and switching it off
            value = read(name, default)
            time.sleep(0.02)
            return value

        r.queue.option = slow_read
        threads = [threading.Thread(target=r.queue.recheck_done) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert ran == ["Shut down"]


def test_a_pipeline_cancelled_by_hand_does_not_run_the_completion_action(tmp_path):
    gate = threading.Event()

    def upsampler(stage, prompt, outputs):
        gate.wait(5)
        return "late"

    with rig(tmp_path, upsampler=upsampler) as r:
        ran = completion_action(r.queue, "Shut down")
        chain = r.runner.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "x"}), *seeded(5)[:1]])
        r.runner.cancel_chain(chain.id)
        gate.set()
        assert r.runner.wait_idle()
        assert ran == []


def test_cancel_during_upsampling_drops_its_result(tmp_path):
    gate = threading.Event()

    def upsampler(stage, prompt, outputs):
        gate.wait(5)
        return "late"

    with rig(tmp_path, upsampler=upsampler) as r:
        chain = r.runner.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "x"}), *seeded(5)[:1]])
        r.runner.cancel_chain(chain.id)
        gate.set()
        assert r.runner.wait_idle()
        done = r.runner.store.get_chain(chain.id)
        assert done.status == "cancelled" and [s.status for s in done.stages] == ["cancelled", "cancelled"]
        assert r.executed == []


# endregion


def test_a_stale_upsampling_thread_does_not_write_into_a_rerun(tmp_path):
    gate = threading.Event()

    def upsampler(stage, prompt, outputs):
        if stage.core.get("prompt") == "old":
            gate.wait(5)
        return f"{stage.core.get('prompt')}!"

    def stages(prompt: str) -> list[StageSpec]:
        return [StageSpec(kind="prompt_upsample", core={"prompt": prompt}), StageSpec(kind="generate", tab="txt2img", core={}, scripts={"seed": {"seed": 5}})]

    with rig(tmp_path, upsampler=upsampler) as r:
        chain = r.runner.create_chain(stages("old"))
        r.runner.cancel_chain(chain.id)
        r.runner.rerun_chain(chain.id, stages=stages("new"))  # its thread waits behind the old one
        gate.set()
        done = r.wait(chain.id)
        assert done.status == "completed"
        assert done.stages[0].output_prompt == "new!"
        assert [e["core"]["prompt"] for e in r.executed] == ["new!"]


def test_deleting_a_chain_waits_for_the_runner(tmp_path):
    """A delete between a resume's status change and its next stage job would
    leave that job without its chain: delete takes the runner's lock too."""

    with rig(tmp_path, start=False) as r:
        chain = r.runner.create_chain(seeded(5), run_now=False)
        deleted = threading.Event()
        thread = threading.Thread(target=lambda: r.runner.delete_chain(chain.id) and deleted.set())
        with r.runner._lock:
            thread.start()
            assert not deleted.wait(0.3)
        thread.join(5)
        assert deleted.is_set() and r.runner.store.get_chain(chain.id) is None


def test_a_stage_that_cannot_start_fails_the_chain(tmp_path, monkeypatch):
    """An error while the next stage is looked up or queued must not leave the
    chain running with no stage running (busy() would hold the queue's done state)."""

    with rig(tmp_path) as r:

        def broken(*args, **kwargs):
            raise RuntimeError("the hash broke")

        monkeypatch.setattr(r.runner, "_stage_hash", broken)
        chain = r.runner.create_chain(seeded(5))
        assert chain.status == "failed" and "the hash broke" in (chain.error or "")
        assert r.statuses(chain.id) == ["failed", "pending"] and not r.runner.busy()


def test_an_upsample_thread_that_cannot_start_is_not_waited_for(tmp_path, monkeypatch):
    with rig(tmp_path) as r:

        def refuse(self):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", refuse)
        chain = r.runner.create_chain([StageSpec(kind="prompt_upsample", core={"prompt": "fox"}), *seeded(5)[:1]])
        assert chain.status == "failed" and not r.runner._threads
        monkeypatch.undo()
        assert r.runner.wait_idle(1)


def test_reconcile_links_orphaned_job_after_crash_between_submit_and_update_stage(tmp_path):
    """if a crash happens after queue.submit() commits a stage job and before
    update_stage(..., status='running', job_id=...) writes the link, reconcile() on
    restart links the existing job instead of submitting a duplicate."""

    with rig(tmp_path, start=False) as r:
        chain = r.runner.store.create_chain(seeded(5), status="running")
        now = time.time()
        r.runner.store.update_stage(chain.id, 0, stage_hash="h0", cached=False, started=now)
        sub = r.runner._build_stage_submission(chain, chain.stages[0], [], None)
        sub.meta = {**(sub.meta or {}), "stage_started": now}
        [job] = r.queue.submit(sub, user=chain.user)
        # Simulate crash before update_stage sets status='running' and job_id=job.id:
        assert r.runner.store.get_chain(chain.id).stages[0].status == "pending"
        assert r.runner.store.get_chain(chain.id).stages[0].job_id is None

        # Restart reconcile() links the orphaned job rather than submitting a second one
        r.new_runner().reconcile()
        reloaded = r.runner.store.get_chain(chain.id)
        assert reloaded.stages[0].status == "running"
        assert reloaded.stages[0].job_id == job.id
        assert r.jobs.count("queued") == 1

        r.queue.set_paused(False)
        done = r.wait(chain.id)
        assert done.status == "completed"
        assert len(r.executed) == 2


# region Output storage failures


def test_output_failure_fails_the_chain(tmp_path, monkeypatch):
    """Storage failure on the only output: the job is failed, the chain ends
    there, and the next stage never runs."""

    from remi.jobs import texts

    with rig(tmp_path) as r:
        monkeypatch.setattr(r.files, "save_output_image", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left on device")))
        chain = r.wait(r.runner.create_chain(seeded(5)).id)
        assert chain.status == "failed" and chain.error == texts.OUTPUT_SAVE_FAILED
        assert r.statuses(chain.id) == ["failed", "pending"]
        assert len(r.executed) == 1
        assert r.jobs.count("failed") == 1


def test_partial_output_failure_is_not_cached(tmp_path, monkeypatch):
    """The main image is usable but the extra could not be written: the stage
    completes with its surviving image (the pipeline goes on) yet is not put in
    the stage cache — a re-run must not stand on a partial result."""

    grid, image, extra = (Image.new("RGB", (8, 8), c) for c in ((1, 1, 1), (2, 2, 2), (3, 3, 3)))
    with rig(tmp_path) as r:
        r.result.update(images=[grid, image, extra], roles=["grid", None, "extra"])
        real = r.files.save_output_image

        def fail_extra(img, *a, **k):
            if img is extra:
                raise OSError("No space left on device")
            return real(img, *a, **k)

        monkeypatch.setattr(r.files, "save_output_image", fail_extra)
        chain = r.wait(r.runner.create_chain(seeded(5)[:1]).id)
        assert chain.status == "completed", chain.error
        [stage] = chain.stages
        assert len(stage.output_file_ids) == 1
        job = r.jobs.get(stage.job_id)
        assert job.status == "completed" and job.meta.get("warnings")
        # no cache entry: a re-run executes the stage again
        assert [p["cache_hit"] for p in r.runner.plan_chain(seeded(5)[:1])] == [False]
        before = len(r.executed)
        assert r.wait(r.runner.rerun_chain(chain.id).id).status == "completed"
        assert len(r.executed) == before + 1


# endregion


# region Model-fingerprint stage keys — the conditioning-settings policy and the
# file identities a run is keyed on

_FP_OPTS = {
    "sd_model_checkpoint": "",
    "forge_preset": "moss",
    "sd_vae": "Automatic",
    "forge_additional_modules": [],
    "sd_lora": "None",
    "forge_unet_storage_dtype": "Automatic",
    "CLIP_stop_at_last_layers": 1,
    "emphasis": "Original",
    "eta_noise_seed_delta": 0,
    "randn_source": "GPU",
    "s_min_uncond": 0.0,
    "upcast_sampling": False,
    "extra_networks_default_multiplier": 1.0,
}


def _stub_setting(values: dict[str, Any]):
    return lambda name, default=None, **kw: values.get(name, default)


def _stitch_stages(reference_id: str, prompt: str = "fox") -> list[StageSpec]:
    return [
        StageSpec(
            kind="generate",
            tab="txt2img",
            core={"prompt": prompt},
            scripts={"seed": {"seed": 42}, "imagestitch_integrated": {"images": [reference_id]}},
        )
    ]


def _fingerprint_rig(rig: Rig, monkeypatch, values: dict[str, Any]) -> None:
    """Drive the real ``_default_model_fingerprint`` off a settings dictionary."""

    from remi.jobs import fingerprint as fp

    monkeypatch.setattr("remi.setting_values.setting", _stub_setting(values))
    rig.runner.model_fingerprint = fp._default_model_fingerprint


def test_fingerprint_an_unchanged_run_is_reused(tmp_path, monkeypatch, clean_dynamic_args):
    with rig(tmp_path) as r:
        _fingerprint_rig(r, monkeypatch, dict(_FP_OPTS))
        reference = r.files.save_output_image(Image.new("RGB", (8, 8)), "ref")
        first = r.wait(r.runner.create_chain(_stitch_stages(reference.id)).id)
        assert [s.status for s in first.stages] == ["completed"]
        second = r.wait(r.runner.create_chain(_stitch_stages(reference.id)).id)
        assert [s.status for s in second.stages] == ["cached"]
        assert second.stages[0].output_file_ids == first.stages[0].output_file_ids
        assert len(r.executed) == 1


@pytest.mark.parametrize(
    "preset,key,old,new",
    [
        ("moss", "moss_do_reference", "ai-toolkit", "Disable"),
        ("moss", "moss_vision_size", 768, 512),
        ("moss", "moss_ref_strength", 1.0, 0.25),
        ("moss", "moss_kv_cache", True, False),
        ("moss", "moss_negative_vision", False, True),
        ("anima", "anima_semantic_negative", False, True),
        ("qwen", "qwen_edit_prompt_format", "first", "second"),
        ("qwen", "qwen_edit_ref_timestep", "Auto", "Zero (2511)"),
        ("qwen", "qwen_shift", 1.15, 2.0),
        ("zit", "zimage_do_reference", True, False),
    ],
    ids=[
        "do_reference",
        "vision_size",
        "ref_strength",
        "kv_cache",
        "negative_vision",
        "anima_semantic_negative",
        "qwen_edit_prompt_format",
        "qwen_edit_ref_timestep",
        "qwen_shift",
        "zimage_do_reference",
    ],
)
def test_fingerprint_a_conditioning_setting_change_is_a_preview_miss_and_a_rerun(tmp_path, monkeypatch, clean_dynamic_args, preset, key, old, new):
    """Changing one of the family's conditioning settings changes the stage hash:
    a plan reports the miss and a new chain re-executes into new output ids."""

    with rig(tmp_path) as r:
        values = dict(_FP_OPTS, forge_preset=preset, **{key: old})
        _fingerprint_rig(r, monkeypatch, values)
        reference = r.files.save_output_image(Image.new("RGB", (8, 8)), "ref")
        stages = _stitch_stages(reference.id)
        first = r.wait(r.runner.create_chain(stages).id)
        assert first.stages[0].status == "completed"

        values[key] = new
        assert r.runner.plan_chain(stages)[0]["cache_hit"] is False
        second = r.wait(r.runner.create_chain(stages).id)
        assert [s.status for s in second.stages] == ["completed"]
        assert second.stages[0].output_file_ids != first.stages[0].output_file_ids
        assert len(r.executed) == 2

        third = r.wait(r.runner.create_chain(stages).id)  # the new setting cached its own entry
        assert [s.status for s in third.stages] == ["cached"]
        assert third.stages[0].output_file_ids == second.stages[0].output_file_ids


def test_fingerprint_an_unrelated_familys_setting_does_not_invalidate(tmp_path, monkeypatch, clean_dynamic_args):
    """An SD run does not hash MOSS conditioning settings: flipping them keeps the cache."""

    with rig(tmp_path) as r:
        values = dict(_FP_OPTS, forge_preset="sd", moss_ref_strength=1.0)
        _fingerprint_rig(r, monkeypatch, values)
        first = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert first.stages[0].status == "completed"

        values["moss_ref_strength"] = 0.25
        values["moss_negative_vision"] = True
        assert r.runner.plan_chain(seeded(42)[:1])[0]["cache_hit"] is True
        second = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert second.stages[0].status == "cached"
        assert len(r.executed) == 1


def test_fingerprint_live_engine_flags_apply_the_family_policy(tmp_path, monkeypatch):
    """The preset may say ``sd``, but a live MOSS engine reads MOSS conditioning settings —
    hashing them while it is the engine that runs is what keeps reuse correct."""

    from backend.args import dynamic_args

    with rig(tmp_path) as r:
        values = dict(_FP_OPTS, forge_preset="sd", moss_ref_strength=1.0)
        _fingerprint_rig(r, monkeypatch, values)
        monkeypatch.setattr(dynamic_args, "moss", True)
        first = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert first.stages[0].status == "completed"

        values["moss_ref_strength"] = 0.25
        second = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert second.stages[0].status == "completed"
        assert len(r.executed) == 2


def test_fingerprint_zimage_omni_flag_includes_zimage_and_edit_settings(tmp_path, monkeypatch, clean_dynamic_args):
    """When ``dynamic_args.zimage_omni`` is live, ``_default_model_fingerprint`` hashes
    ``zimage_do_reference`` and ``_EDIT_SETTINGS`` even under an ``sd`` preset."""

    import json

    from backend.args import dynamic_args
    from remi.jobs import fingerprint as fp

    values = dict(_FP_OPTS, forge_preset="sd", zimage_do_reference=True, reference_max_side=1024, img2img_background_color="#ffffff")
    monkeypatch.setattr("remi.setting_values.setting", _stub_setting(values))

    sd_before = fp._default_model_fingerprint()
    assert json.loads(sd_before)["conditioning"] == {}
    values["zimage_do_reference"] = False
    assert fp._default_model_fingerprint() == sd_before

    values["zimage_do_reference"] = True
    monkeypatch.setattr(dynamic_args, "zimage_omni", True)
    omni_on = fp._default_model_fingerprint()
    cond = json.loads(omni_on)["conditioning"]
    assert cond["zimage_do_reference"] is True
    for key in fp._EDIT_SETTINGS:
        assert key in cond

    values["zimage_do_reference"] = False
    omni_off = fp._default_model_fingerprint()
    assert omni_off != omni_on
    assert json.loads(omni_off)["conditioning"]["zimage_do_reference"] is False

    values["reference_max_side"] = 768
    assert fp._default_model_fingerprint() != omni_off

    with rig(tmp_path) as r:
        _fingerprint_rig(r, monkeypatch, values)
        first = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert first.stages[0].status == "completed"
        values["zimage_do_reference"] = True
        assert r.runner.plan_chain(seeded(42)[:1])[0]["cache_hit"] is False
        second = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert second.stages[0].status == "completed"
        assert len(r.executed) == 2


def test_fingerprint_qwen_flag_includes_qwen_settings_under_non_qwen_preset(tmp_path, monkeypatch, clean_dynamic_args):
    """When ``dynamic_args.qwen`` is live (plain T2I Qwen-Image, ``edit=False``),
    ``_default_model_fingerprint`` hashes all Qwen conditioning settings even under an ``sd`` preset."""

    import json

    from backend.args import dynamic_args
    from remi.jobs import fingerprint as fp

    values = dict(
        _FP_OPTS,
        forge_preset="sd",
        qwen_edit_prompt_format="Auto",
        qwen_edit_ref_timestep="Auto",
        qwen_shift=1.15,
        reference_max_side=1024,
        img2img_background_color="#ffffff",
    )
    monkeypatch.setattr("remi.setting_values.setting", _stub_setting(values))

    # With both qwen and edit off under preset="sd", Qwen settings do not affect the fingerprint
    sd_before = fp._default_model_fingerprint()
    assert json.loads(sd_before)["conditioning"] == {}
    values["qwen_edit_ref_timestep"] = "Zero (2511)"
    values["qwen_shift"] = 2.0
    assert fp._default_model_fingerprint() == sd_before

    # With dynamic_args.qwen=True and edit=False, Qwen settings participate
    values["qwen_edit_ref_timestep"] = "Auto"
    values["qwen_shift"] = 1.15
    monkeypatch.setattr(dynamic_args, "qwen", True)
    qwen_on = fp._default_model_fingerprint()
    cond = json.loads(qwen_on)["conditioning"]
    assert cond["qwen_edit_prompt_format"] == "Auto"
    assert cond["qwen_edit_ref_timestep"] == "Auto"
    assert cond["qwen_shift"] == 1.15

    values["qwen_edit_ref_timestep"] = "Zero (2511)"
    qwen_ts = fp._default_model_fingerprint()
    assert qwen_ts != qwen_on

    values["qwen_shift"] = 2.0
    qwen_shift_changed = fp._default_model_fingerprint()
    assert qwen_shift_changed != qwen_ts

    # End-to-end chain cache invalidation on qwen_shift and qwen_edit_ref_timestep
    with rig(tmp_path) as r:
        _fingerprint_rig(r, monkeypatch, values)
        first = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert first.stages[0].status == "completed"

        values["qwen_shift"] = 1.5
        assert r.runner.plan_chain(seeded(42)[:1])[0]["cache_hit"] is False
        second = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert second.stages[0].status == "completed"
        assert len(r.executed) == 2

        values["qwen_edit_ref_timestep"] = "Noisy (2509)"
        assert r.runner.plan_chain(seeded(42)[:1])[0]["cache_hit"] is False
        third = r.wait(r.runner.create_chain(seeded(42)[:1]).id)
        assert third.stages[0].status == "completed"
        assert len(r.executed) == 3

    # Backward compatibility: toggling only dynamic_args.edit also tracks Qwen settings
    monkeypatch.setattr(dynamic_args, "qwen", False)
    monkeypatch.setattr(dynamic_args, "edit", True)
    edit_only = fp._default_model_fingerprint()
    edit_cond = json.loads(edit_only)["conditioning"]
    assert edit_cond["qwen_edit_ref_timestep"] == "Noisy (2509)"
    assert edit_cond["qwen_shift"] == 1.5


def test_fingerprint_an_unreliable_fingerprint_disables_reuse(tmp_path):
    """An empty fingerprint hashes to a fresh ``uncached:`` nonce: the stage runs and
    writes nothing a later run could reuse — not even with a chain salt."""

    with rig(tmp_path) as r:
        r.model["fp"] = ""
        first = r.wait(r.runner.create_chain(seeded(42)).id)
        assert [s.status for s in first.stages] == ["completed", "completed"]
        assert all(s.stage_hash and s.stage_hash.startswith("uncached:") for s in first.stages)
        second = r.wait(r.runner.create_chain(seeded(42)).id)
        assert [s.status for s in second.stages] == ["completed", "completed"]
        assert len(r.executed) == 4
        assert r.runner.store.get_cached(first.stages[0].stage_hash or "") is None


@pytest.mark.parametrize("fixed_ctime", [False, True])
def test_fingerprint_a_reference_replaced_in_place_reruns(tmp_path, monkeypatch, clean_dynamic_args, fixed_ctime):
    """A same-size rewrite with restored mtime must also invalidate on Windows."""

    import os

    from remi.jobs import fingerprint as fp

    if fixed_ctime:
        # Windows reports creation time for st_ctime, even after an in-place write.
        stat_identity = fp._stat_identity
        monkeypatch.setattr(fp, "_stat_identity", lambda st: {**stat_identity(st), "ctime_ns": 1})
        monkeypatch.setattr(fp, "_CTIME_IS_CREATION_TIME", True)

    with rig(tmp_path) as r:
        _fingerprint_rig(r, monkeypatch, dict(_FP_OPTS))
        reference = r.files.save_output_image(Image.new("RGB", (8, 8)), "ref")
        path = Path(reference.path)
        stages = _stitch_stages(reference.id)
        r.wait(r.runner.create_chain(stages).id)

        before = path.stat()
        payload = bytearray(path.read_bytes())
        payload[10:20] = b"0123456789"  # same length, different content
        path.write_bytes(bytes(payload))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))  # mtime restored

        assert r.runner.plan_chain(stages)[0]["cache_hit"] is False
        second = r.wait(r.runner.create_chain(stages).id)
        assert second.stages[0].status == "completed"
        assert len(r.executed) == 2


def test_fingerprint_a_cached_output_replaced_on_disk_fails_closed(tmp_path):
    """Same output id, other bytes: the stored ``output_identities`` no longer
    match the file — the cached stage reruns instead of serving it."""

    with rig(tmp_path) as r:
        first = r.wait(r.runner.create_chain(seeded(42)).id)
        assert [s.status for s in first.stages] == ["completed", "completed"]
        out_id = first.stages[0].output_file_ids[0]
        path = Path(r.files.get(out_id).path)
        path.write_bytes(b"not the image the id was written for")

        second = r.wait(r.runner.create_chain(seeded(42)).id)
        assert second.stages[0].status == "completed"
        assert second.stages[0].output_file_ids != first.stages[0].output_file_ids
        third = r.wait(r.runner.create_chain(seeded(42)).id)
        assert third.stages[0].status == "cached"
        assert third.stages[0].output_file_ids == second.stages[0].output_file_ids
        assert len(r.executed) == 4


def test_fingerprint_a_lora_swapped_mid_run_caches_under_the_start_snapshot(tmp_path, monkeypatch):
    """The stage hash is captured when the job starts: a LoRA file replaced while it
    runs is keyed under the old identity, so the next chain misses and re-runs."""

    import sys
    from types import SimpleNamespace

    lora_dir = tmp_path / "models" / "Lora"
    lora_dir.mkdir(parents=True)
    lora_file = lora_dir / "style.safetensors"
    lora_file.write_bytes(b"lora-v1")

    fake_paths = SimpleNamespace(models_path=str(tmp_path / "models"))
    fake_shared = SimpleNamespace(cmd_opts=SimpleNamespace(lora_dir=str(lora_dir), lora_dirs=[], lyco_dir_backcompat=None))
    monkeypatch.setitem(sys.modules, "modules.paths", fake_paths)
    monkeypatch.setitem(sys.modules, "modules.shared", fake_shared)
    monkeypatch.setattr("modules.paths", fake_paths, raising=False)
    monkeypatch.setattr("modules.shared", fake_shared, raising=False)

    with rig(tmp_path) as r:
        stages = [StageSpec(kind="generate", tab="txt2img", core={"prompt": "fox <lora:style:0.8>"}, scripts={"seed": {"seed": 42}})]
        r.result["during"] = lambda: lora_file.write_bytes(b"lora-v2 swapped while running")
        first = r.wait(r.runner.create_chain(stages).id)
        assert first.stages[0].status == "completed"
        r.result["during"] = None

        # the new file resolves under a new hash: the entry written mid-swap is not a hit
        second = r.wait(r.runner.create_chain(stages).id)
        assert second.stages[0].status == "completed"
        assert second.stages[0].stage_hash != first.stages[0].stage_hash

        third = r.wait(r.runner.create_chain(stages).id)  # the second run's identity is now the stable key
        assert third.stages[0].status == "cached"
        assert len(r.executed) == 2


def test_fingerprint_a_missing_stage_file_disables_reuse(tmp_path):
    """A stage that references a file id the store cannot resolve runs, but its
    hash is a nonce — nothing caches it for a later chain to pick up."""

    with rig(tmp_path) as r:
        stages = _stitch_stages("missingfileid")
        first = r.wait(r.runner.create_chain(stages).id)
        assert first.stages[0].status == "completed"
        assert first.stages[0].stage_hash and first.stages[0].stage_hash.startswith("uncached:")
        second = r.wait(r.runner.create_chain(stages).id)
        assert second.stages[0].status == "completed"
        assert len(r.executed) == 2


def test_fingerprint_a_pre_column_cache_row_fails_closed(tmp_path):
    """A stage_cache written before ``output_identities`` existed: the column is
    added on open and the legacy row's reuse check fails closed."""

    import sqlite3

    db_path = tmp_path / "chains.db"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE stage_cache (stage_hash TEXT PRIMARY KEY, kind TEXT NOT NULL, output_file_ids TEXT NOT NULL DEFAULT '[]', output_prompt TEXT, infotext TEXT, job_id TEXT, created REAL NOT NULL)")
    db.execute("INSERT INTO stage_cache (stage_hash, kind, output_file_ids, created) VALUES ('h1', 'generate', '[\"file0001\"]', 0)")
    db.commit()
    db.close()

    files = FileStore(tmp_path / "files")
    jobs = JobStore(tmp_path / "jobs.db")
    bus = EventBus()
    queue = JobQueue(jobs, files, bus, executor=lambda j, c: None, dispatch=run_inline, lock=threading.Lock(), validate=lambda *a: None, state=FakeState, hash_layout=lambda t: "h")
    runner = ChainRunner(ChainStore(db_path), queue, files, bus, model_fingerprint=lambda: "m")
    try:
        entry = runner.store.get_cached("h1")
        assert entry is not None and entry.output_identities is None
        assert runner._cache_valid(entry) is False
    finally:
        runner.close()
        jobs.close()
        files.close()


@pytest.mark.parametrize(
    "core,scripts,caches",
    [
        ({"hr_checkpoint_name": "model-b [abcd]"}, {}, False),
        ({"hr_additional_modules": ["model-b.safetensors"]}, {}, False),
        ({"hr_additional_modules": ["Use same choices"]}, {}, True),
        ({"override_settings": ["Model: model-b"]}, {}, False),
        ({}, {"refiner": {"enable_refiner": True, "refiner_checkpoint": "model-b.safetensors"}}, False),
        ({}, {"refiner": {"enable_refiner": False, "refiner_checkpoint": "model-b.safetensors"}}, True),
        ({}, {"adetailer": {"ad_tab_enable": True, "ad_model": "face_yolo.pt"}}, False),
        ({}, {"adetailer": {"ad_tab_enable": False, "ad_model": "face_yolo.pt"}}, True),
        ({}, {"adetailer": {"ad_tab_enable": True, "ad_model": "None"}}, True),
        ({}, {"controlnet": {"units": [{"model": "control_v11.safetensors", "module": "canny"}]}}, False),
        ({}, {"controlnet": {"units": [{"model": "None", "module": "canny"}]}}, True),
    ],
    ids=["hr_checkpoint", "hr_modules", "hr_same_choices", "override_model", "refiner", "refiner_disabled", "adetailer", "adetailer_disabled", "adetailer_none", "controlnet_named", "controlnet_none"],
)
def test_fingerprint_external_weight_overrides_and_named_units_disable_reuse(tmp_path, core, scripts, caches):
    """Mid-run weight swaps the fingerprint cannot name — a hires or refiner
    checkpoint override, a named ControlNet unit — never reuse a cached stage.
    A preprocessor-only unit (``model: None``) still caches."""

    with rig(tmp_path) as r:
        merged_core = {"prompt": "fox", **core}
        merged_scripts = {"seed": {"seed": 42}, **scripts}
        stages = [StageSpec(kind="generate", tab="txt2img", core=merged_core, scripts=merged_scripts)]
        first = r.wait(r.runner.create_chain(stages).id)
        second = r.wait(r.runner.create_chain(stages).id)
        assert first.stages[0].status == "completed"
        assert first.stages[0].stage_hash.startswith("uncached:") == (not caches)
        if caches:
            assert second.stages[0].status == "cached" and len(r.executed) == 1
        else:
            assert second.stages[0].status == "completed" and len(r.executed) == 2


def test_fingerprint_an_empty_fingerprint_with_a_resolved_lora_is_still_uncached(tmp_path, monkeypatch):
    """A prompt LoRA suffix must not make an empty fingerprint truthy — the run
    stays ``uncached:`` even with a chain salt."""

    import sys
    from types import SimpleNamespace

    lora_dir = tmp_path / "models" / "Lora"
    lora_dir.mkdir(parents=True)
    (lora_dir / "style.safetensors").write_bytes(b"lora-v1")
    fake_paths = SimpleNamespace(models_path=str(tmp_path / "models"))
    fake_shared = SimpleNamespace(cmd_opts=SimpleNamespace(lora_dir=str(lora_dir), lora_dirs=[], lyco_dir_backcompat=None))
    monkeypatch.setitem(sys.modules, "modules.paths", fake_paths)
    monkeypatch.setitem(sys.modules, "modules.shared", fake_shared)
    monkeypatch.setattr("modules.paths", fake_paths, raising=False)
    monkeypatch.setattr("modules.shared", fake_shared, raising=False)

    with rig(tmp_path) as r:
        r.model["fp"] = ""
        stages = [StageSpec(kind="generate", tab="txt2img", core={"prompt": "fox <lora:style:0.8>"}, scripts={"seed": {"seed": 42}})]
        first = r.wait(r.runner.create_chain(stages, model_fingerprint="caller-salt").id)
        assert first.stages[0].status == "completed" and first.stages[0].stage_hash.startswith("uncached:")
        second = r.wait(r.runner.create_chain(stages, model_fingerprint="caller-salt").id)
        assert second.stages[0].status == "completed" and len(r.executed) == 2


def test_fingerprint_module_order_is_positional(tmp_path, monkeypatch):
    """``Module N`` slots are positional: the same two files in another order
    must not read as the same fingerprint."""

    import sys
    import types

    from remi.jobs import fingerprint as fp

    mod_dir = tmp_path / "models" / "VAE"
    mod_dir.mkdir(parents=True)
    m1, m2 = mod_dir / "one.safetensors", mod_dir / "two.safetensors"
    m1.write_bytes(b"module-1")
    m2.write_bytes(b"module-2")

    values = dict(_FP_OPTS, forge_additional_modules=[str(m1), str(m2)])
    monkeypatch.setattr("remi.setting_values.setting", _stub_setting(values))
    fake_shared = types.SimpleNamespace(cmd_opts=types.SimpleNamespace(vae_dirs=[], text_encoder_dirs=[], lora_dir=None, lyco_dir_backcompat=None))
    monkeypatch.setitem(sys.modules, "modules.shared", fake_shared)
    monkeypatch.setattr("modules.shared", fake_shared, raising=False)

    forward = fp._default_model_fingerprint()
    values["forge_additional_modules"] = [str(m2), str(m1)]
    assert fp._default_model_fingerprint() != forward


def test_fingerprint_a_prompt_upsample_tracks_provider_and_salt_not_the_model(tmp_path):
    """The upsampler's own endpoint/model (or local file) and the caller's salt
    key its cache — the loaded DiT's fingerprint does not."""

    with rig(tmp_path) as r:
        stages = [StageSpec(kind="prompt_upsample", core={"prompt": "fox"})]
        first = r.wait(r.runner.create_chain(stages).id)
        assert first.stages[0].status == "completed"

        r.model["fp"] = "model-b"  # a different loaded model: the prompt stage's answer is the same
        second = r.wait(r.runner.create_chain(stages).id)
        assert second.stages[0].status == "cached" and len(r.executed) == 0

        third = r.wait(r.runner.create_chain(stages, model_fingerprint="other-caller").id)
        assert third.stages[0].status == "completed"

        local = tmp_path / "up.safetensors"
        local.write_bytes(b"upscaler-v1")
        local_stages = [StageSpec(kind="prompt_upsample", core={"prompt": "fox"}, config={"local_model_path": str(local)})]
        fourth = r.wait(r.runner.create_chain(local_stages).id)
        assert fourth.stages[0].status == "completed"
        fifth = r.wait(r.runner.create_chain(local_stages).id)
        assert fifth.stages[0].status == "cached"
        local.write_bytes(b"upscaler-v2 another file")
        sixth = r.wait(r.runner.create_chain(local_stages).id)
        assert sixth.stages[0].status == "completed"  # the local model file is in the key

        gone = [StageSpec(kind="prompt_upsample", core={"prompt": "fox"}, config={"local_model_path": str(tmp_path / "gone.safetensors")})]
        seventh = r.wait(r.runner.create_chain(gone).id)
        assert seventh.stages[0].status == "completed" and seventh.stages[0].stage_hash.startswith("uncached:")
        eighth = r.wait(r.runner.create_chain(gone).id)
        assert eighth.stages[0].status == "completed"  # unresolvable local model never reuses


# endregion
