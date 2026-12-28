"""remi.jobs.runner: the tab dispatch of a job, the conversion of what the
WebUI's processing returns into a JobResult, and running on the WebUI main
thread (``modules_forge.main_thread``) with the result or exception handed
back to the worker."""

from __future__ import annotations

import sys
import threading
import types
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from remi.core import JobContext
from remi.jobs import runner
from remi.jobs.store import Job


def make_job(tab: str, core=None, scripts=None) -> Job:
    return Job(id="job-1", seq=1, tab=tab, core=core or {"prompt": "a fox"}, scripts=scripts or {"seed": {"seed": 7}})


def image_with_infotext(text: str | None, color=(255, 0, 0)) -> Image.Image:
    image = Image.new("RGB", (8, 8), color)
    if text is not None:
        image.info["parameters"] = text
    return image


@pytest.fixture
def stub_module(monkeypatch):
    """Install ``modules.<name>`` with the given attributes (the real ones
    need the whole WebUI and a model)."""

    def install(name: str, **attributes):
        module = types.ModuleType(f"modules.{name}")
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, f"modules.{name}", module)
        return module

    return install


# region Tab dispatch


@pytest.mark.parametrize(("tab", "module", "entry"), [("txt2img", "txt2img", "run_txt2img"), ("img2img", "img2img", "run_img2img")])
def test_generation_tabs_call_their_named_entry_point(stub_module, tab, module, entry):
    calls = []
    first, second = image_with_infotext(None), image_with_infotext(None, (0, 0, 255))
    processed = SimpleNamespace(images=[first, second], infotexts=["fox\nSteps: 20, Seed: 7", "fox\nSteps: 20, Seed: 8"], info="ignored")

    def run(core, scripts, ctx):
        calls.append((core, scripts, ctx))
        return processed

    stub_module(module, **{entry: run})
    job, ctx = make_job(tab), JobContext(id_task="task-1")
    result = runner.run_job(job, ctx)
    # the context the tab gets carries the comments dict p takes on (job warnings keep each note's template)
    assert calls == [(job.core, job.scripts, replace(ctx, extra={"comments": {}}))]
    assert result.images == [first, second]
    assert result.infotexts == ["fox\nSteps: 20, Seed: 7", "fox\nSteps: 20, Seed: 8"]
    assert result.info == "fox\nSteps: 20, Seed: 7" and result.files == []


def test_unknown_tabs_are_refused():
    with pytest.raises(ValueError, match="unknown tab 'png-info'"):
        runner.run_job(make_job("png-info"), JobContext())


def test_extras_results_become_images_files_and_infotexts(stub_module):
    own = image_with_infotext("upscaled\nPostprocess upscale by: 2")
    plain = image_with_infotext(None)
    frame = np.zeros((4, 6, 3), dtype=np.uint8)  # a video operation's last frame
    frame[..., 1] = 200
    seen = []

    def run_extras_named(core, scripts, ctx):
        seen.append((core, scripts, ctx))
        return [own, None, "/out/clip.mp4", plain, frame], "Postprocess upscale by: 2, Postprocess upscaler: R-ESRGAN 4x+\n"

    stub_module("postprocessing", run_extras_named=run_extras_named)
    job, ctx = make_job("extras", core={"image": "upload-1"}, scripts={"upscale": {"upscaling_resize": 2}}), JobContext()
    result = runner.run_job(job, ctx)
    assert seen == [(job.core, job.scripts, ctx)]
    assert result.files == ["/out/clip.mp4"]
    assert result.images[:2] == [own, plain]
    converted = result.images[2]
    assert isinstance(converted, Image.Image) and converted.size == (6, 4) and converted.getpixel((0, 0)) == (0, 200, 0)
    info = "Postprocess upscale by: 2, Postprocess upscaler: R-ESRGAN 4x+"
    assert result.info == info
    # an image's own infotext wins, the others get the job's
    assert result.infotexts == ["upscaled\nPostprocess upscale by: 2", info, info]


@pytest.mark.parametrize("info", [None, "", "  \n"])
def test_extras_without_output_or_infotext(stub_module, info):
    stub_module("postprocessing", run_extras_named=lambda core, scripts, ctx: (None, info))
    result = runner.run_job(make_job("extras"), JobContext())
    assert result == runner.JobResult(images=[], infotexts=[], info=None, files=[])


def test_validation_errors_reach_the_caller(stub_module):
    from remi import ui

    def run(core, scripts, ctx):
        raise ui.ValidationError([ui.ParamError("too large", param="width")])

    stub_module("txt2img", run_txt2img=run)
    with pytest.raises(ui.ValidationError):
        runner.run_job(make_job("txt2img"), JobContext())


@pytest.mark.parametrize(("tab", "module", "entry"), [("txt2img", "txt2img", "run_txt2img"), ("img2img", "img2img", "run_img2img")])
def test_interrupted_inner_context_propagates_to_caller_context(stub_module, tab, module, entry):
    processed = SimpleNamespace(images=[], infotexts=[], info=None)

    def run(core, scripts, inner):
        inner.interrupted = True
        return processed

    stub_module(module, **{entry: run})
    ctx = JobContext(id_task="task-interrupt")
    runner.run_job(make_job(tab), ctx)
    assert ctx.interrupted is True


@pytest.mark.parametrize(("tab", "module", "entry"), [("txt2img", "txt2img", "run_txt2img"), ("img2img", "img2img", "run_img2img")])
def test_interrupted_inner_context_propagates_even_on_exception(stub_module, tab, module, entry):
    def run(core, scripts, inner):
        inner.interrupted = True
        raise RuntimeError("aborted mid-step")

    stub_module(module, **{entry: run})
    ctx = JobContext(id_task="task-interrupt-err")
    with pytest.raises(RuntimeError, match="aborted mid-step"):
        runner.run_job(make_job(tab), ctx)
    assert ctx.interrupted is True


def test_upscale_from_txt2img_propagates_interrupted_context(stub_module):
    source_image = image_with_infotext("fox\nSteps: 20")
    processed = SimpleNamespace(images=[source_image], infotexts=["fox\nSteps: 20"], info=None)

    def run_upscale(core, scripts, inner, image, infotext):
        inner.interrupted = True
        return processed

    stub_module("images", read_info_from_image=lambda image: ("fox\nSteps: 20", {}))
    stub_module("txt2img", run_txt2img_upscale=run_upscale)
    job = Job(id="job-up", seq=2, tab="txt2img", core={"prompt": "a fox"}, scripts={"seed": {"seed": 7}}, meta={"upscale_from": "out-1"})
    ctx = JobContext(id_task="task-up", resolve_upload=lambda param, fid: source_image)
    runner.run_job(job, ctx)
    assert ctx.interrupted is True


@pytest.mark.parametrize(("tab", "module", "entry"), [("txt2img", "txt2img", "run_txt2img"), ("img2img", "img2img", "run_img2img")])
def test_skipped_inner_context_propagates_to_caller_context(stub_module, tab, module, entry):
    processed = SimpleNamespace(images=[], infotexts=[], info=None)

    def run(core, scripts, inner):
        inner.skipped = True
        return processed

    stub_module(module, **{entry: run})
    ctx = JobContext(id_task="task-skip")
    runner.run_job(make_job(tab), ctx)
    assert ctx.skipped is True


def test_job_state_tracks_skipped_after_next_iteration_clears_state(webui, monkeypatch):
    from modules import shared
    from remi.core.job import job_state
    from remi.server.testing import FakeState

    state = FakeState()
    monkeypatch.setattr(shared, "state", state)
    ctx = JobContext(id_task="task-multi-skip")
    with job_state(ctx):
        shared.state.skip()
        assert shared.state.skipped is True
        # modules/processing.py clears state.skipped at the start of the next iteration
        shared.state.skipped = False
    assert ctx.skipped is True
    assert shared.state.skipped is False
    assert "skip" not in shared.state.__dict__


# endregion

# region Processed results


def test_extra_images_are_converted_and_get_the_infotext_of_their_position():
    detected = np.full((2, 3, 3), 9, dtype=np.uint8)  # e.g. ControlNet's detected map
    own = image_with_infotext("from the file")
    processed = SimpleNamespace(images=[image_with_infotext(None), None, own], extra_images=[detected], infotexts=["first", 42], info="job info")
    result = runner._from_processed(processed)
    assert len(result.images) == 3 and isinstance(result.images[2], Image.Image) and result.images[2].size == (3, 2)
    # strings only; later images fall back to their own infotext, then the first one
    assert result.infotexts == ["first", "from the file", "first"]
    assert result.info == "first"


def test_processed_without_infotexts_uses_its_info_string_only():
    assert runner._from_processed(SimpleNamespace(images=[image_with_infotext(None)], info="the info")).infotexts == ["the info"]
    non_str = runner._from_processed(SimpleNamespace(images=[image_with_infotext(None)], info={"not": "a string"}))
    assert non_str.info is None and non_str.infotexts == [""]
    result = runner._from_processed(SimpleNamespace(images=[], info={"not": "a string"}))
    assert result.info is None and result.images == [] and result.infotexts == []
    assert runner._from_processed(None) == runner.JobResult()


def _saved_image(text: str, path: str, color=(255, 0, 0)) -> Image.Image:
    image = image_with_infotext(text, color)
    image.already_saved_as = path
    return image


def test_filter_incomplete_drops_unsaved_on_interrupt_and_omits_single_grid(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    saved = _saved_image("prompt\nSeed: 1", "/out/1.png", (255, 0, 0))
    partial = image_with_infotext("prompt\nSeed: 2", (0, 255, 0))
    processed = SimpleNamespace(
        images=[stale_grid, saved, partial],
        index_of_first_image=1,
        infotexts=["grid info", "prompt\nSeed: 1", "prompt\nSeed: 2"],
        info="grid info",
        batch_size=1,
    )
    result = runner._from_processed(processed, interrupted=True)
    assert result.images == [saved]
    assert result.roles == [None]
    assert result.infotexts == ["prompt\nSeed: 1"]
    assert result.info == "prompt\nSeed: 1"


def test_filter_incomplete_rebuilds_grid_on_skip_and_aligns_infotexts(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    skipped_img = image_with_infotext("prompt\nSeed: 0", (100, 0, 0))
    saved1 = _saved_image("prompt\nSeed: 1", "/out/1.png", (0, 255, 0))
    saved2 = _saved_image("prompt\nSeed: 2", "/out/2.png", (0, 0, 255))
    processed = SimpleNamespace(
        images=[stale_grid, skipped_img, saved1, saved2],
        index_of_first_image=1,
        infotexts=["grid info", "prompt\nSeed: 0", "prompt\nSeed: 1", "prompt\nSeed: 2"],
        info="grid info",
        batch_size=1,
    )
    result = runner._from_processed(processed, skipped=True)
    assert result.roles == ["grid", None, None]
    assert result.images[0] is not stale_grid
    assert result.images[1:] == [saved1, saved2]
    assert result.infotexts == ["prompt\nSeed: 1", "prompt\nSeed: 1", "prompt\nSeed: 2"]
    assert result.info == "prompt\nSeed: 1"


def test_filter_incomplete_rebuilds_single_image_grid_when_grid_only_if_multiple_false(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", False)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    saved = _saved_image("prompt\nSeed: 1", "/out/1.png", (255, 0, 0))
    partial = image_with_infotext("prompt\nSeed: 2", (0, 255, 0))
    processed = SimpleNamespace(
        images=[stale_grid, saved, partial],
        index_of_first_image=1,
        infotexts=["grid info", "prompt\nSeed: 1", "prompt\nSeed: 2"],
        info="grid info",
        batch_size=1,
    )
    result = runner._from_processed(processed, interrupted=True)
    assert result.roles == ["grid", None]
    assert result.images[0] is not stale_grid
    assert result.images[1] is saved


def test_filter_incomplete_early_interrupt_returns_no_images(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    partial = image_with_infotext("prompt\nSeed: 0", (0, 255, 0))
    processed = SimpleNamespace(images=[partial], index_of_first_image=0, infotexts=["prompt\nSeed: 0"], info="prompt\nSeed: 0", batch_size=1)
    result = runner._from_processed(processed, interrupted=True)
    assert result.images == [] and result.roles == [] and result.infotexts == []


def test_filter_incomplete_keeps_partial_when_save_incomplete_images_true(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    saved = _saved_image("prompt\nSeed: 1", "/out/1.png", (255, 0, 0))
    partial = image_with_infotext("prompt\nSeed: 2", (0, 255, 0))
    processed = SimpleNamespace(
        images=[stale_grid, saved, partial],
        index_of_first_image=1,
        infotexts=["grid info", "prompt\nSeed: 1", "prompt\nSeed: 2"],
        info="grid info",
        batch_size=1,
    )
    result = runner._from_processed(processed, interrupted=True)
    assert result.images == [stale_grid, saved, partial]
    assert result.roles == ["grid", None, None]


def test_filter_incomplete_samples_save_false_drops_trailing_batch_on_interrupt(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    imgs = [image_with_infotext(f"prompt\nSeed: {i}", (i * 50, 0, 0)) for i in range(4)]
    processed = SimpleNamespace(
        images=[stale_grid, *imgs],
        index_of_first_image=1,
        infotexts=["grid info", *(f"prompt\nSeed: {i}" for i in range(4))],
        info="grid info",
        batch_size=2,
    )
    interrupted_result = runner._from_processed(processed, interrupted=True)
    assert interrupted_result.roles == ["grid", None, None]
    assert interrupted_result.images[0] is not stale_grid
    assert interrupted_result.images[1:] == imgs[:2]
    assert interrupted_result.infotexts == ["prompt\nSeed: 0", "prompt\nSeed: 0", "prompt\nSeed: 1"]

    skipped_result = runner._from_processed(processed, skipped=True)
    assert skipped_result.images == [stale_grid, *imgs]
    assert skipped_result.roles == ["grid", None, None, None, None]


# endregion

# region Main thread


@pytest.fixture(scope="module")
def main_thread_loop():
    """The WebUI's main-thread loop, as webui.py runs it (on a daemon thread
    here; it polls its queue)."""

    from modules_forge import main_thread

    thread = threading.Thread(target=main_thread.loop, name="test-main-thread", daemon=True)
    thread.start()
    return thread


def test_run_on_main_thread_returns_the_result_from_that_thread(main_thread_loop):
    threads = []

    def work(a, b):
        threads.append(threading.current_thread())
        return a + b

    assert runner.run_on_main_thread(work, 2, 3) == 5
    assert threads == [main_thread_loop]


def test_run_on_main_thread_raises_the_exception_on_the_caller(main_thread_loop):
    from remi import ui

    class Interrupted(BaseException):
        pass

    def fail(kind):
        raise kind

    error = ui.ValidationError([ui.ParamError("must be at least 1", param="steps")])
    with pytest.raises(ui.ValidationError) as caught:
        runner.run_on_main_thread(fail, error)
    assert caught.value is error
    # not only Exception: the worker must see KeyboardInterrupt-like errors too
    with pytest.raises(Interrupted):
        runner.run_on_main_thread(fail, Interrupted())
    # the main thread survives and runs the next job
    assert runner.run_on_main_thread(lambda: "next") == "next"


def test_run_on_main_thread_returns_none_for_procedures(main_thread_loop):
    assert runner.run_on_main_thread(lambda: None) is None


def test_run_inline_calls_on_the_calling_thread():
    assert runner.run_inline(lambda *args: (threading.current_thread(), args), 1, 2) == (threading.current_thread(), (1, 2))


# endregion
