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


def _build_processed(
    entries: list[tuple[Image.Image, str, str, bool, int | None]],
    *,
    grid: tuple[Image.Image, str] | None = None,
    batch_size: int = 1,
    grid_group: int = 1,
):
    """Build a ``SimpleNamespace`` mirroring ``modules.processing.Processed`` with
    ``OutputImageMeta`` provenance. Each entry is ``(image, kind, text, complete, sample_group)``."""

    from modules.processing import OutputImageMeta

    images: list[Image.Image] = []
    infotexts: list[str] = []
    image_meta: list[OutputImageMeta] = []
    index_of_first_image = 0

    if grid is not None:
        grid_img, grid_text = grid
        images.append(grid_img)
        infotexts.append(grid_text)
        image_meta.append(
            OutputImageMeta(kind="grid", grid_group=grid_group, sample_group=None, complete=True, batch_size=batch_size, infotext=grid_text)
        )
        index_of_first_image = 1

    for img, kind, text, complete, sample_group in entries:
        images.append(img)
        if kind == "sample":
            infotexts.append(text)
        image_meta.append(
            OutputImageMeta(kind=kind, grid_group=grid_group, sample_group=sample_group, complete=complete, batch_size=batch_size, infotext=text)
        )

    return SimpleNamespace(
        images=images,
        index_of_first_image=index_of_first_image,
        infotexts=infotexts,
        info=infotexts[0] if infotexts else "",
        batch_size=batch_size,
        image_meta=image_meta,
    )


def test_filter_incomplete_drops_unsaved_on_interrupt_and_omits_single_grid(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    saved = _saved_image("prompt\nSeed: 1", "/out/1.png", (255, 0, 0))
    partial = image_with_infotext("prompt\nSeed: 2", (0, 255, 0))
    processed = _build_processed(
        [(saved, "sample", "prompt\nSeed: 1", True, 10), (partial, "sample", "prompt\nSeed: 2", False, 11)],
        grid=(stale_grid, "grid info"),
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
    processed = _build_processed(
        [
            (skipped_img, "sample", "prompt\nSeed: 0", False, 10),
            (saved1, "sample", "prompt\nSeed: 1", True, 11),
            (saved2, "sample", "prompt\nSeed: 2", True, 12),
        ],
        grid=(stale_grid, "grid info"),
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
    processed = _build_processed(
        [(saved, "sample", "prompt\nSeed: 1", True, 10), (partial, "sample", "prompt\nSeed: 2", False, 11)],
        grid=(stale_grid, "grid info"),
    )
    result = runner._from_processed(processed, interrupted=True)
    assert result.roles == ["grid", None]
    assert result.images[0] is not stale_grid
    assert result.images[1] is saved
    assert result.infotexts == ["prompt\nSeed: 1", "prompt\nSeed: 1"]


def test_filter_incomplete_early_interrupt_returns_no_images(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    partial = image_with_infotext("prompt\nSeed: 0", (0, 255, 0))
    processed = _build_processed([(partial, "sample", "prompt\nSeed: 0", False, 10)])
    result = runner._from_processed(processed, interrupted=True)
    assert result.images == [] and result.roles == [] and result.infotexts == []


def test_filter_incomplete_keeps_partial_when_save_incomplete_images_true(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    saved = _saved_image("prompt\nSeed: 1", "/out/1.png", (255, 0, 0))
    partial = image_with_infotext("prompt\nSeed: 2", (0, 255, 0))
    processed = _build_processed(
        [(saved, "sample", "prompt\nSeed: 1", True, 10), (partial, "sample", "prompt\nSeed: 2", False, 11)],
        grid=(stale_grid, "grid info"),
    )
    result = runner._from_processed(processed, interrupted=True)
    assert result.images == [stale_grid, saved, partial]
    assert result.roles == ["grid", None, None]
    assert result.infotexts == ["grid info", "prompt\nSeed: 1", "prompt\nSeed: 2"]


def test_filter_incomplete_samples_save_false_filters_interrupted_and_skip_only(webui, monkeypatch):
    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    imgs = [image_with_infotext(f"prompt\nSeed: {i}", (i * 50, 0, 0)) for i in range(4)]

    interrupted_processed = _build_processed(
        [
            (imgs[0], "sample", "prompt\nSeed: 0", True, 10),
            (imgs[1], "sample", "prompt\nSeed: 1", True, 11),
            (imgs[2], "sample", "prompt\nSeed: 2", False, 12),
            (imgs[3], "sample", "prompt\nSeed: 3", False, 13),
        ],
        grid=(stale_grid, "grid info"),
        batch_size=2,
    )
    interrupted_result = runner._from_processed(interrupted_processed, interrupted=True)
    assert interrupted_result.roles == ["grid", None, None]
    assert interrupted_result.images[0] is not stale_grid
    assert interrupted_result.images[1:] == imgs[:2]
    assert interrupted_result.infotexts == ["prompt\nSeed: 0", "prompt\nSeed: 0", "prompt\nSeed: 1"]
    assert interrupted_result.info == "prompt\nSeed: 0"

    # Skip-only case with samples_save=False: skipped first iteration is dropped, completed ones retained
    skipped_processed = _build_processed(
        [
            (imgs[0], "sample", "prompt\nSeed: 0", False, 20),
            (imgs[1], "sample", "prompt\nSeed: 1", False, 21),
            (imgs[2], "sample", "prompt\nSeed: 2", True, 22),
            (imgs[3], "sample", "prompt\nSeed: 3", True, 23),
        ],
        grid=(stale_grid, "grid info"),
        batch_size=2,
    )
    skipped_result = runner._from_processed(skipped_processed, skipped=True)
    assert skipped_result.roles == ["grid", None, None]
    assert skipped_result.images[0] is not stale_grid
    assert skipped_result.images[1:] == imgs[2:]
    assert skipped_result.infotexts == ["prompt\nSeed: 2", "prompt\nSeed: 2", "prompt\nSeed: 3"]
    assert skipped_result.info == "prompt\nSeed: 2"


def test_filter_incomplete_late_interrupt_preserves_completed_batch(webui, monkeypatch):
    """An interrupt arriving after the final completed iteration (e.g. during
    grid construction or postprocessing) must not drop completed samples."""

    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    single = image_with_infotext("prompt\nSeed: 0", (255, 0, 0))
    single_processed = _build_processed([(single, "sample", "prompt\nSeed: 0", True, 10)], batch_size=1)
    single_result = runner._from_processed(single_processed, interrupted=True)
    assert single_result.images == [single]
    assert single_result.roles == [None]
    assert single_result.infotexts == ["prompt\nSeed: 0"]
    assert single_result.info == "prompt\nSeed: 0"

    grid = image_with_infotext("grid info", (10, 10, 10))
    img0 = image_with_infotext("prompt\nSeed: 0", (255, 0, 0))
    img1 = image_with_infotext("prompt\nSeed: 1", (0, 255, 0))
    batch_processed = _build_processed(
        [(img0, "sample", "prompt\nSeed: 0", True, 10), (img1, "sample", "prompt\nSeed: 1", True, 11)],
        grid=(grid, "grid info"),
        batch_size=2,
    )
    batch_result = runner._from_processed(batch_processed, interrupted=True)
    assert batch_result.images == [grid, img0, img1]
    assert batch_result.roles == ["grid", None, None]
    assert batch_result.infotexts == ["grid info", "prompt\nSeed: 0", "prompt\nSeed: 1"]
    assert batch_result.info == "grid info"


def test_filter_incomplete_masks_with_samples_save_true_and_false(webui, monkeypatch):
    """Completed masks (without ``already_saved_as``) are preserved when
    ``samples_save=True, save_mask=False``, while an interrupted sample's full
    group (image + mask + mask composite) is dropped in both save modes."""

    from modules import shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    # 1. samples_save=True, save_mask=False: completed sample has already_saved_as, its masks do not
    monkeypatch.setitem(shared.opts.data, "samples_save", True)
    stale_grid = image_with_infotext("grid info", (10, 10, 10))
    saved0 = _saved_image("prompt\nSeed: 0", "/out/0.png", (255, 0, 0))
    mask0 = image_with_infotext(None, (128, 128, 128))
    comp0 = image_with_infotext(None, (200, 200, 200))
    partial1 = image_with_infotext("prompt\nSeed: 1", (0, 255, 0))
    mask1 = image_with_infotext(None, (64, 64, 64))
    comp1 = image_with_infotext(None, (32, 32, 32))

    processed_save_on = _build_processed(
        [
            (saved0, "sample", "prompt\nSeed: 0", True, 10),
            (mask0, "mask", "prompt\nSeed: 0", True, 10),
            (comp0, "mask", "prompt\nSeed: 0", True, 10),
            (partial1, "sample", "prompt\nSeed: 1", False, 11),
            (mask1, "mask", "prompt\nSeed: 1", False, 11),
            (comp1, "mask", "prompt\nSeed: 1", False, 11),
        ],
        grid=(stale_grid, "grid info"),
        batch_size=1,
    )
    res_save_on = runner._from_processed(processed_save_on, interrupted=True)
    assert res_save_on.roles == ["grid", None, None, None]
    assert res_save_on.images[0] is not stale_grid
    assert res_save_on.images[1:] == [saved0, mask0, comp0]
    assert res_save_on.infotexts == ["prompt\nSeed: 0", "prompt\nSeed: 0", "prompt\nSeed: 0", "prompt\nSeed: 0"]
    assert res_save_on.info == "prompt\nSeed: 0"

    # 2. samples_save=False, batch_size=1, return_mask=True: interrupting the only
    #    iteration drops BOTH the partial image and its mask (not just the mask)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    only_partial = image_with_infotext("prompt\nSeed: 0", (0, 255, 0))
    only_mask = image_with_infotext(None, (64, 64, 64))
    only_grid = image_with_infotext("grid info", (10, 10, 10))
    processed_single_interrupted = _build_processed(
        [
            (only_partial, "sample", "prompt\nSeed: 0", False, 20),
            (only_mask, "mask", "prompt\nSeed: 0", False, 20),
        ],
        grid=(only_grid, "grid info"),
        batch_size=1,
    )
    res_empty = runner._from_processed(processed_single_interrupted, interrupted=True)
    assert res_empty.images == []
    assert res_empty.roles == []
    assert res_empty.infotexts == []

    # 3. samples_save=False, batch_size=1, return_mask=True with one completed and
    #    one interrupted iteration retains completed image + mask and drops both partials
    done0 = image_with_infotext("prompt\nSeed: 0", (255, 0, 0))
    done_mask0 = image_with_infotext(None, (128, 128, 128))
    processed_save_off = _build_processed(
        [
            (done0, "sample", "prompt\nSeed: 0", True, 30),
            (done_mask0, "mask", "prompt\nSeed: 0", True, 30),
            (partial1, "sample", "prompt\nSeed: 1", False, 31),
            (mask1, "mask", "prompt\nSeed: 1", False, 31),
        ],
        grid=(stale_grid, "grid info"),
        batch_size=1,
    )
    res_save_off = runner._from_processed(processed_save_off, interrupted=True)
    assert res_save_off.roles == ["grid", None, None]
    assert res_save_off.images[0] is not stale_grid
    assert res_save_off.images[1:] == [done0, done_mask0]
    assert res_save_off.infotexts == ["prompt\nSeed: 0", "prompt\nSeed: 0", "prompt\nSeed: 0"]
    assert res_save_off.info == "prompt\nSeed: 0"


def _fake_p(prompt="cat", *, seed=100, batch_size=2, steps=20):
    return SimpleNamespace(
        prompt=prompt,
        negative_prompt="",
        seed=seed,
        subseed=0,
        subseed_strength=0.0,
        cfg_scale=7.0,
        image_cfg_scale=None,
        sampler_name="Euler",
        steps=steps,
        width=64,
        height=64,
        batch_size=batch_size,
        n_iter=1,
        resize_mode=0,
        override_settings={},
        comments=[],
        restore_faces=False,
        sd_model_name="m",
        sd_model_hash="h",
        sd_vae_name="v",
        sd_vae_hash="vh",
        seed_resize_from_w=0,
        seed_resize_from_h=0,
        denoising_strength=0.5,
        extra_generation_params={},
        styles=[],
        token_merging_ratio=0.0,
        token_merging_ratio_hr=0.0,
        eta=0.0,
        ddim_discretize="uniform",
        s_churn=0.0,
        s_tmin=0.0,
        s_tmax=0.0,
        s_noise=1.0,
        s_min_uncond=0.0,
        sampler_noise_scheduler_override="",
        is_using_inpainting_conditioning=False,
        all_prompts=[prompt],
        all_negative_prompts=[""],
        all_seeds=[seed],
        all_subseeds=[0],
        init_images=[],
    )


def test_filter_incomplete_two_img2img_inputs_preserves_grid_boundaries(webui, monkeypatch):
    """Aggregating two img2img inputs via ``modules.img2img.process_batch`` carries
    each input's grid and sample-group identity so filtering drops or rebuilds only
    the affected input's grid while keeping the completed input's grid intact."""

    from modules import img2img, processing, shared
    from modules.processing import OutputImageMeta, Processed
    from remi.server.testing import FakeState

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "samples_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_show_results_limit", -1)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_use_original_name", False)

    state = FakeState()
    state.job_timestamp = "20261229000000"
    monkeypatch.setattr(shared, "state", state)
    monkeypatch.setattr(img2img, "state", state)
    monkeypatch.setattr(processing, "state", state)
    monkeypatch.setattr(img2img.modules.scripts.scripts_img2img, "run", lambda p, *args: None)

    grid1 = image_with_infotext("input1 grid", (10, 10, 10))
    a1 = image_with_infotext("input1\nSeed: 100", (255, 0, 0))
    b1 = image_with_infotext("input1\nSeed: 101", (200, 50, 0))
    grid2 = image_with_infotext("input2 grid", (20, 20, 20))
    a2 = image_with_infotext("input2\nSeed: 200", (0, 255, 0))
    b2 = image_with_infotext("input2\nSeed: 201", (0, 200, 50))
    c2 = image_with_infotext("input2\nSeed: 202", (0, 0, 255))
    d2 = image_with_infotext("input2\nSeed: 203", (50, 0, 200))

    # Case 1: input 1 completes, input 2 is interrupted on its only batch -> grid2 + a2 + b2 all dropped
    p1 = _fake_p()
    procs_drop_second = iter(
        [
            Processed(
                p1,
                [grid1, a1, b1],
                seed=100,
                info="input1 grid",
                index_of_first_image=1,
                infotexts=["input1 grid", "input1\nSeed: 100", "input1\nSeed: 101"],
                image_meta=[
                    OutputImageMeta("grid", 101, None, True, 2, "input1 grid"),
                    OutputImageMeta("sample", 101, 1001, True, 2, "input1\nSeed: 100"),
                    OutputImageMeta("sample", 101, 1002, True, 2, "input1\nSeed: 101"),
                ],
            ),
            Processed(
                p1,
                [grid2, a2, b2],
                seed=200,
                info="input2 grid",
                index_of_first_image=1,
                infotexts=["input2 grid", "input2\nSeed: 200", "input2\nSeed: 201"],
                image_meta=[
                    OutputImageMeta("grid", 102, None, True, 2, "input2 grid"),
                    OutputImageMeta("sample", 102, 2001, False, 2, "input2\nSeed: 200"),
                    OutputImageMeta("sample", 102, 2002, False, 2, "input2\nSeed: 201"),
                ],
            ),
        ]
    )
    monkeypatch.setattr(img2img, "process_images", lambda _p: next(procs_drop_second))
    inputs = [Image.new("RGB", (64, 64), (1, 1, 1)), Image.new("RGB", (64, 64), (2, 2, 2))]
    batch_res = img2img.process_batch(p1, inputs, "", "", ())

    # save_incomplete_images=True keeps both inputs and marks both grids as "grid"
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    kept_all = runner._from_processed(batch_res, interrupted=True)
    assert kept_all.images == [grid1, a1, b1, grid2, a2, b2]
    assert kept_all.roles == ["grid", None, None, "grid", None, None]
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)

    filtered = runner._from_processed(batch_res, interrupted=True)
    assert filtered.images == [grid1, a1, b1]
    assert filtered.roles == ["grid", None, None]
    assert filtered.infotexts == ["input1 grid", "input1\nSeed: 100", "input1\nSeed: 101"]
    assert filtered.info == "input1 grid"

    # Case 2: input 1 completes, input 2 has 2 completed + 2 interrupted samples ->
    # grid1 stays untouched, grid2 is rebuilt from [a2, b2] only
    p2 = _fake_p()
    procs_rebuild_second = iter(
        [
            Processed(
                p2,
                [grid1, a1, b1],
                seed=100,
                info="input1 grid",
                index_of_first_image=1,
                infotexts=["input1 grid", "input1\nSeed: 100", "input1\nSeed: 101"],
                image_meta=[
                    OutputImageMeta("grid", 201, None, True, 2, "input1 grid"),
                    OutputImageMeta("sample", 201, 3001, True, 2, "input1\nSeed: 100"),
                    OutputImageMeta("sample", 201, 3002, True, 2, "input1\nSeed: 101"),
                ],
            ),
            Processed(
                p2,
                [grid2, a2, b2, c2, d2],
                seed=200,
                info="input2 grid",
                index_of_first_image=1,
                infotexts=["input2 grid", "input2\nSeed: 200", "input2\nSeed: 201", "input2\nSeed: 202", "input2\nSeed: 203"],
                image_meta=[
                    OutputImageMeta("grid", 202, None, True, 2, "input2 grid"),
                    OutputImageMeta("sample", 202, 4001, True, 2, "input2\nSeed: 200"),
                    OutputImageMeta("sample", 202, 4002, True, 2, "input2\nSeed: 201"),
                    OutputImageMeta("sample", 202, 4003, False, 2, "input2\nSeed: 202"),
                    OutputImageMeta("sample", 202, 4004, False, 2, "input2\nSeed: 203"),
                ],
            ),
        ]
    )
    monkeypatch.setattr(img2img, "process_images", lambda _p: next(procs_rebuild_second))
    batch_res2 = img2img.process_batch(p2, inputs, "", "", ())
    filtered2 = runner._from_processed(batch_res2, interrupted=True)
    assert filtered2.roles == ["grid", None, None, "grid", None, None]
    assert filtered2.images[0] is grid1
    assert filtered2.images[1:3] == [a1, b1]
    assert filtered2.images[3] is not grid2
    assert filtered2.images[4:6] == [a2, b2]
    assert filtered2.infotexts == ["input1 grid", "input1\nSeed: 100", "input1\nSeed: 101", "input2\nSeed: 200", "input2\nSeed: 200", "input2\nSeed: 201"]
    assert filtered2.info == "input1 grid"


def test_ensure_image_meta_synthesizes_fallback_and_process_batch_respects_limit(webui, monkeypatch):
    from modules import img2img, processing, shared
    from modules.processing import OutputImageMeta, Processed, ensure_image_meta
    from remi.server.testing import FakeState

    grid0 = image_with_infotext("g0", (10, 10, 10))
    img0 = image_with_infotext("p0", (255, 0, 0))
    legacy = SimpleNamespace(images=[grid0, img0], index_of_first_image=1, infotexts=["g0", "p0"], batch_size=1)
    meta = ensure_image_meta(legacy)
    assert len(meta) == 2
    assert meta[0].kind == "grid" and meta[0].sample_group is None and meta[0].complete is True and meta[0].infotext == "g0"
    assert meta[1].kind == "sample" and meta[1].grid_group == meta[0].grid_group and meta[1].complete is True and meta[1].infotext == "p0"

    monkeypatch.setitem(shared.opts.data, "img2img_batch_show_results_limit", 2)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_use_original_name", False)
    state = FakeState()
    state.job_timestamp = "20261229000000"
    monkeypatch.setattr(shared, "state", state)
    monkeypatch.setattr(img2img, "state", state)
    monkeypatch.setattr(processing, "state", state)
    monkeypatch.setattr(img2img.modules.scripts.scripts_img2img, "run", lambda p, *args: None)

    p = _fake_p(seed=1, steps=10, batch_size=1)
    img1 = image_with_infotext("p1", (0, 255, 0))
    img2 = image_with_infotext("p2", (0, 0, 255))
    procs = iter(
        [
            Processed(p, [img0, img1], seed=1, info="p0", infotexts=["p0", "p1"], image_meta=[OutputImageMeta("sample", 1, 10, True, 1, "p0"), OutputImageMeta("sample", 1, 11, True, 1, "p1")]),
            Processed(p, [img2], seed=2, info="p2", infotexts=["p2"], image_meta=[OutputImageMeta("sample", 2, 12, True, 1, "p2")]),
        ]
    )
    monkeypatch.setattr(img2img, "process_images", lambda _p: next(procs))
    res = img2img.process_batch(p, [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))], "", "", ())
    assert len(res.images) == 2 and len(res.infotexts) == 2 and len(res.image_meta) == 2


@pytest.mark.parametrize("return_grid", [True, False])
def test_saved_grid_uses_finished_images_and_is_also_the_returned_grid(webui, monkeypatch, tmp_path, return_grid):
    from modules import processing, shared
    from modules.processing import OutputImageMeta
    from remi.files import FileStore

    for key, value in {"save_incomplete_images": False, "return_grid": return_grid, "grid_save": True, "grid_only_if_multiple": True, "grid_format": "png"}.items():
        monkeypatch.setitem(shared.opts.data, key, value)
    p = _fake_p(batch_size=1)
    p.all_seeds = [11, 12, 13]
    p.all_prompts = ["skip", "a", "b"]
    p.outpath_grids = str(tmp_path / "grids")
    dropped, a, b = [Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue")]
    outputs = [dropped, a, b]
    texts = list(p.all_prompts)
    meta = [OutputImageMeta("sample", 901, 910 + i, i != 0, 1, texts[i], image=im) for i, im in enumerate(outputs)]
    saved = []
    target = tmp_path / "grids" / "complete.png"

    def save(image, directory, prefix, seed, prompt, extension, **kwargs):
        assert (directory, prefix, seed, prompt, extension) == (p.outpath_grids, "grid", 12, "a", "png")
        assert kwargs["info"] == "a" and kwargs["grid"]
        target.parent.mkdir()
        image.save(target)
        image.already_saved_as = str(target)
        saved.append(image)

    monkeypatch.setattr(processing.images, "save_image", save)
    offset = processing._add_output_grid(p, outputs, meta, texts, "stale")
    result = runner._from_processed(SimpleNamespace(images=outputs, image_meta=meta, infotexts=texts, index_of_first_image=offset))
    assert len(saved) == 1
    assert saved[0].tobytes() == processing.images.image_grid([a, b], 1).tobytes()
    assert result.images == ([saved[0], a, b] if return_grid else [a, b])
    if return_grid:
        assert result.images[0] is saved[0]
        with FileStore(tmp_path / "store") as files:
            report = runner.register_result_outputs(files, "job-grid", "txt2img", result)
            assert report.outputs[0]["role"] == "grid"
            assert str(files.get(report.outputs[0]["id"]).path) == str(target)


def test_prompt_matrix_ordinary_and_interrupted_runs_align_metadata_and_stored_outputs(webui, monkeypatch, tmp_path):
    """Prompt Matrix prepends an annotated grid after process_images returns:
    - Ordinary run preserves [grid, A, B] with roles ['grid', None, None],
      exact infotexts [A, A, B], exact image identity, and matching stored outputs.
    - Interrupted run with B incomplete omits the stale annotated matrix grid
      and drops B, keeping only A (both with interrupted=True and after flags clear).
    - Interrupted 4-combination run with [grid, A, B, C_incomplete] omits the
      annotated matrix grid rather than replacing it with an unannotated grid.
    """
    import importlib

    import modules.processing as processing
    import modules.shared as shared
    from modules.processing import OutputImageMeta, Processed
    from remi.files import FileStore
    from remi.server.testing import FakeState

    pm_module = importlib.import_module("scripts.prompt_matrix")
    script = pm_module.PromptMatrix()

    state = FakeState()
    state.job_timestamp = "20261229000000"
    monkeypatch.setattr(shared, "state", state)
    monkeypatch.setattr(processing, "state", state)
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "grid_save", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    def _make_p(prompt: str):
        p = _fake_p(prompt, batch_size=1)
        p.width = p.height = 8
        p.do_not_save_grid = False
        p.prompt_for_display = prompt
        p.outpath_grids = str(tmp_path / "grids")
        return p

    def _pm_img(text: str, color: tuple[int, int, int]) -> Image.Image:
        img = Image.new("RGB", (64, 64), color)
        img.info["parameters"] = text
        return img

    # 1. Ordinary 2-combination Prompt Matrix run: [grid, A, B]
    img_a = _pm_img("cat\nSeed: 100", (200, 10, 10))
    img_b = _pm_img("cat, hat\nSeed: 100", (10, 200, 10))

    def fake_process_ordinary(p):
        return Processed(
            p,
            [img_a, img_b],
            seed=100,
            info="cat\nSeed: 100",
            infotexts=["cat\nSeed: 100", "cat, hat\nSeed: 100"],
            image_meta=[
                OutputImageMeta("sample", 701, 7001, True, 1, "cat\nSeed: 100", image=img_a),
                OutputImageMeta("sample", 701, 7002, True, 1, "cat, hat\nSeed: 100", image=img_b),
            ],
        )

    monkeypatch.setattr(pm_module, "process_images", fake_process_ordinary)
    processed_ok = script.run(_make_p("cat | hat"), False, False, "positive", "comma", 0)

    assert len(processed_ok.images) == 3
    assert len(processed_ok.image_meta) == 3
    grid_ok = processed_ok.images[0]
    assert processed_ok.image_meta[0].kind == "grid"
    assert processed_ok.image_meta[0].rebuildable is False
    assert processed_ok.image_meta[0].image is grid_ok
    assert processed_ok.image_meta[1].image is img_a
    assert processed_ok.image_meta[2].image is img_b

    res_ok = runner._from_processed(processed_ok)
    assert res_ok.roles == ["grid", None, None]
    assert res_ok.infotexts == ["cat\nSeed: 100", "cat\nSeed: 100", "cat, hat\nSeed: 100"]
    assert res_ok.info == "cat\nSeed: 100"
    assert len(res_ok.images) == 3
    assert res_ok.images[0] is grid_ok
    assert res_ok.images[1] is img_a
    assert res_ok.images[2] is img_b

    store_ok = FileStore(tmp_path / "store_ok")
    report_ok = runner.register_result_outputs(store_ok, "job-pm-ok", "txt2img", res_ok)
    assert len(report_ok.outputs) == 3
    assert [o.get("role") for o in report_ok.outputs] == ["grid", None, None]
    assert [o["infotext"] for o in report_ok.outputs] == ["cat\nSeed: 100", "cat\nSeed: 100", "cat, hat\nSeed: 100"]
    with Image.open(store_ok.get(report_ok.outputs[1]["id"]).path) as stored_a:
        assert stored_a.getpixel((0, 0)) == (200, 10, 10)
    with Image.open(store_ok.get(report_ok.outputs[2]["id"]).path) as stored_b:
        assert stored_b.getpixel((0, 0)) == (10, 200, 10)

    # 2. Interrupted 2-combination Prompt Matrix run: B incomplete -> omit grid, drop B, keep A
    img_a2 = _pm_img("cat\nSeed: 100", (200, 10, 10))
    img_b2 = _pm_img("cat, hat\nSeed: 100", (10, 10, 200))

    def fake_process_interrupted_2(p):
        return Processed(
            p,
            [img_a2, img_b2],
            seed=100,
            info="cat\nSeed: 100",
            infotexts=["cat\nSeed: 100", "cat, hat\nSeed: 100"],
            image_meta=[
                OutputImageMeta("sample", 702, 7003, True, 1, "cat\nSeed: 100", image=img_a2),
                OutputImageMeta("sample", 702, 7004, False, 1, "cat, hat\nSeed: 100", image=img_b2),
            ],
        )

    monkeypatch.setattr(pm_module, "process_images", fake_process_interrupted_2)
    saved = []
    monkeypatch.setattr(pm_module.images, "save_image", lambda *args, **kwargs: saved.append(args[0]))
    monkeypatch.setitem(shared.opts.data, "grid_save", True)
    processed_int2 = script.run(_make_p("cat | hat"), False, False, "positive", "comma", 0)

    assert saved == []  # an annotated matrix containing an unfinished sample cannot be saved
    # Verify both with interrupted=True and with flags cleared (interrupted=False, skipped=False)
    for flags in ({"interrupted": True, "skipped": False}, {"interrupted": False, "skipped": False}):
        res_int2 = runner._from_processed(processed_int2, **flags)
        assert res_int2.roles == [None]
        assert res_int2.infotexts == ["cat\nSeed: 100"]
        assert res_int2.info == "cat\nSeed: 100"
        assert len(res_int2.images) == 1
        assert res_int2.images[0] is img_a2

    store_int2 = FileStore(tmp_path / "store_int2")
    report_int2 = runner.register_result_outputs(store_int2, "job-pm-int2", "txt2img", res_int2)
    assert len(report_int2.outputs) == 1
    assert report_int2.outputs[0].get("role") is None
    assert report_int2.outputs[0]["infotext"] == "cat\nSeed: 100"
    with Image.open(store_int2.get(report_int2.outputs[0]["id"]).path) as stored_only_a:
        assert stored_only_a.getpixel((0, 0)) == (200, 10, 10)

    # 3. Interrupted 4-combination Prompt Matrix run: A & B complete, C incomplete ->
    #    annotated matrix grid cannot represent 2 of 4 cells, so grid is omitted (not rebuilt as plain grid)
    img_c1 = _pm_img("cat\nSeed: 100", (210, 0, 0))
    img_c2 = _pm_img("cat, hat\nSeed: 100", (0, 210, 0))
    img_c3 = _pm_img("cat, scarf\nSeed: 100", (0, 0, 210))

    def fake_process_interrupted_4(p, *, third_complete=False):
        return Processed(
            p,
            [img_c1, img_c2, img_c3],
            seed=100,
            info="cat\nSeed: 100",
            infotexts=["cat\nSeed: 100", "cat, hat\nSeed: 100", "cat, scarf\nSeed: 100"],
            image_meta=[
                OutputImageMeta("sample", 703, 7005, True, 1, "cat\nSeed: 100", image=img_c1),
                OutputImageMeta("sample", 703, 7006, True, 1, "cat, hat\nSeed: 100", image=img_c2),
                OutputImageMeta("sample", 703, 7007, third_complete, 1, "cat, scarf\nSeed: 100", image=img_c3),
            ],
        )

    monkeypatch.setattr(pm_module, "process_images", fake_process_interrupted_4)
    processed_int4 = script.run(_make_p("cat | hat | scarf"), False, False, "positive", "comma", 0)
    res_int4 = runner._from_processed(processed_int4, interrupted=True)
    assert res_int4.roles == [None, None]
    assert res_int4.infotexts == ["cat\nSeed: 100", "cat, hat\nSeed: 100"]
    assert res_int4.info == "cat\nSeed: 100"
    assert len(res_int4.images) == 2
    assert res_int4.images[0] is img_c1
    assert res_int4.images[1] is img_c2

    # Between batches, all returned images can be complete but only two of the
    # four requested combinations exist. Never label that matrix as complete.
    monkeypatch.setattr(pm_module, "process_images", fake_process_ordinary)
    partial = script.run(_make_p("cat | hat | scarf"), False, False, "positive", "comma", 0)
    assert saved == []
    assert partial.index_of_first_image == 0
    assert [meta.kind for meta in partial.image_meta] == ["sample", "sample"]
    assert runner._from_processed(partial).images == [img_a, img_b]

    # 4. With save_incomplete_images=True, the grid and incomplete sample are kept with aligned roles/texts
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    res_keep = runner._from_processed(processed_int2, interrupted=True)
    assert res_keep.roles == ["grid", None, None]
    assert res_keep.infotexts == ["cat\nSeed: 100", "cat\nSeed: 100", "cat, hat\nSeed: 100"]
    assert res_keep.images[1] is img_a2 and res_keep.images[2] is img_b2

    # 5. With save_incomplete_images=True, a safely annotatable partial 2x2 matrix (3 of 4 cells)
    #    still builds and saves the annotated grid, while an unannotatable 2-of-4 layout is omitted.
    saved.clear()
    # The interrupt occurs between batches. All three returned samples are
    # complete, so only the missing combination makes the matrix incomplete.
    monkeypatch.setattr(pm_module, "process_images", lambda p: fake_process_interrupted_4(p, third_complete=True))
    partial_keep3 = script.run(_make_p("cat | hat | scarf"), False, False, "positive", "comma", 0)
    assert len(saved) == 1
    assert partial_keep3.index_of_first_image == 1
    assert all(meta.complete for meta in partial_keep3.image_meta[1:])
    assert partial_keep3.image_meta[0].kind == "grid" and not partial_keep3.image_meta[0].complete
    res_keep3 = runner._from_processed(partial_keep3, interrupted=True)
    assert res_keep3.roles == ["grid", None, None, None]
    assert res_keep3.images[1:] == [img_c1, img_c2, img_c3]

    saved.clear()
    monkeypatch.setattr(pm_module, "process_images", fake_process_ordinary)
    partial_keep2 = script.run(_make_p("cat | hat | scarf"), False, False, "positive", "comma", 0)
    assert saved == []
    assert partial_keep2.index_of_first_image == 0
    assert runner._from_processed(partial_keep2).images == [img_a, img_b]


def test_prompt_matrix_before_img2img_batch_aggregation(webui, monkeypatch, tmp_path):
    """Prompt Matrix running inside img2img.process_batch aligns metadata before
    multi-input aggregation: input 1's Prompt Matrix grid + samples stay intact
    when input 2 is interrupted, while input 2 drops its incomplete sample and
    omits its stale Prompt Matrix grid."""
    import importlib

    import modules.img2img as img2img
    import modules.processing as processing
    import modules.scripts as scripts_mod
    import modules.shared as shared
    from modules.processing import OutputImageMeta, Processed
    from remi.server.testing import FakeState

    pm_module = importlib.import_module("scripts.prompt_matrix")
    script = pm_module.PromptMatrix()

    state = FakeState()
    state.job_timestamp = "20261229000000"
    monkeypatch.setattr(shared, "state", state)
    monkeypatch.setattr(img2img, "state", state)
    monkeypatch.setattr(processing, "state", state)
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "grid_save", False)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_use_original_name", False)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_show_results_limit", -1)

    def _pm_img(text: str, color: tuple[int, int, int]) -> Image.Image:
        img = Image.new("RGB", (64, 64), color)
        img.info["parameters"] = text
        return img

    a1, b1 = _pm_img("in1_a", (255, 0, 0)), _pm_img("in1_b", (0, 255, 0))
    a2, b2 = _pm_img("in2_a", (0, 0, 255)), _pm_img("in2_b", (255, 255, 0))
    batches = iter(
        [
            (
                [a1, b1],
                ["in1_a", "in1_b"],
                [
                    OutputImageMeta("sample", 801, 8001, True, 1, "in1_a", image=a1),
                    OutputImageMeta("sample", 801, 8002, True, 1, "in1_b", image=b1),
                ],
            ),
            (
                [a2, b2],
                ["in2_a", "in2_b"],
                [
                    OutputImageMeta("sample", 802, 8003, True, 1, "in2_a", image=a2),
                    OutputImageMeta("sample", 802, 8004, False, 1, "in2_b", image=b2),
                ],
            ),
        ]
    )

    def fake_pm_process_images(p):
        imgs, texts, meta = next(batches)
        return Processed(p, imgs, seed=100, info=texts[0], infotexts=list(texts), image_meta=list(meta))

    from copy import copy

    monkeypatch.setattr(pm_module, "process_images", fake_pm_process_images)
    monkeypatch.setattr(
        scripts_mod.scripts_img2img,
        "run",
        lambda p, *_args: script.run(copy(p), False, False, "positive", "comma", 0),
    )

    p = _fake_p("cat | hat", batch_size=1)
    p.outpath_grids = str(tmp_path / "grids")
    p.do_not_save_grid = False

    aggregated = img2img.process_batch(p, [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))], "", "", ())
    assert len(aggregated.images) == 6
    assert len(aggregated.image_meta) == 6
    grid1 = aggregated.images[0]

    res = runner._from_processed(aggregated, interrupted=True)
    assert res.roles == ["grid", None, None, None]
    assert res.infotexts == ["in1_a", "in1_a", "in1_b", "in2_a"]
    assert res.info == "in1_a"
    assert len(res.images) == 4
    assert res.images[0] is grid1
    assert res.images[1] is a1
    assert res.images[2] is b1
    assert res.images[3] is a2


def test_stale_positional_image_meta_after_script_mutation_is_not_trusted(webui, monkeypatch):
    """If a script prepends a grid to processed.images without updating
    image_meta, neither ensure_image_meta nor _from_processed trusts stale
    positional indices."""
    import modules.shared as shared
    from modules.processing import OutputImageMeta, ensure_image_meta

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)

    grid = image_with_infotext("A", (128, 128, 128))
    img_a = image_with_infotext("A", (255, 0, 0))
    img_b = image_with_infotext("B", (0, 255, 0))

    # Case 1: Producer attached image identity; script prepended grid without updating image_meta.
    # Uninterrupted -> roles ['grid', None, None], texts ['A', 'A', 'B']
    unaligned_ok = SimpleNamespace(
        images=[grid, img_a, img_b],
        infotexts=["A", "A", "B"],
        info="A",
        index_of_first_image=1,
        batch_size=1,
        image_meta=[
            OutputImageMeta("sample", 901, 9001, True, 1, "A", image=img_a),
            OutputImageMeta("sample", 901, 9002, True, 1, "B", image=img_b),
        ],
    )
    ensured_ok = ensure_image_meta(unaligned_ok)
    assert [m.kind for m in ensured_ok] == ["grid", "sample", "sample"]
    assert ensured_ok[0].rebuildable is False and ensured_ok[0].grid_group == 901
    assert [m.infotext for m in ensured_ok] == ["A", "A", "B"]

    res_ok = runner._from_processed(unaligned_ok)
    assert res_ok.roles == ["grid", None, None]
    assert res_ok.infotexts == ["A", "A", "B"]
    assert res_ok.images == [grid, img_a, img_b]

    # Case 2: Same unaligned mutation with B incomplete -> drops B and omits stale grid, keeps A
    unaligned_inc = SimpleNamespace(
        images=[grid, img_a, img_b],
        infotexts=["A", "A", "B"],
        info="A",
        index_of_first_image=1,
        batch_size=1,
        image_meta=[
            OutputImageMeta("sample", 902, 9003, True, 1, "A", image=img_a),
            OutputImageMeta("sample", 902, 9004, False, 1, "B", image=img_b),
        ],
    )
    res_inc = runner._from_processed(unaligned_inc)
    assert res_inc.roles == [None]
    assert res_inc.infotexts == ["A"]
    assert len(res_inc.images) == 1 and res_inc.images[0] is img_a

    # Case 3: Stale length mismatch without image refs -> never bind meta[0] to grid or meta[1] to A
    unaligned_no_ref = SimpleNamespace(
        images=[grid, img_a, img_b],
        infotexts=["A", "A", "B"],
        info="A",
        index_of_first_image=1,
        batch_size=1,
        image_meta=[
            OutputImageMeta("sample", 903, 9005, True, 1, "A"),
            OutputImageMeta("sample", 903, 9006, True, 1, "B"),
        ],
    )
    res_no_ref = runner._from_processed(unaligned_no_ref)
    assert res_no_ref.roles == ["grid", None, None]
    assert res_no_ref.infotexts == ["A", "A", "B"]
    assert res_no_ref.images == [grid, img_a, img_b]


def test_filter_incomplete_drops_incomplete_entry_after_transient_skip_flag_cleared(webui, monkeypatch):
    """Since the producer records completion on OutputImageMeta, an incomplete
    entry is still filtered when save_incomplete_images is False even if the
    transient interrupted/skipped flags have already cleared."""
    import modules.shared as shared

    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "grid_only_if_multiple", True)

    grid = image_with_infotext("grid", (128, 128, 128))
    good = image_with_infotext("good\nSeed: 1", (0, 255, 0))
    skipped = image_with_infotext("skipped\nSeed: 2", (255, 0, 0))

    processed = _build_processed(
        [
            (good, "sample", "good\nSeed: 1", True, 101),
            (skipped, "sample", "skipped\nSeed: 2", False, 102),
        ],
        grid=(grid, "grid"),
        batch_size=1,
        grid_group=950,
    )

    # Both interrupted and skipped are False (transient skip flag cleared)
    res = runner._from_processed(processed, interrupted=False, skipped=False)
    assert res.roles == [None]
    assert res.infotexts == ["good\nSeed: 1"]
    assert res.info == "good\nSeed: 1"
    assert len(res.images) == 1 and res.images[0] is good

    # Respects save_incomplete_images=True
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    res_keep = runner._from_processed(processed, interrupted=False, skipped=False)
    assert res_keep.roles == ["grid", None, None]
    assert res_keep.infotexts == ["grid", "good\nSeed: 1", "skipped\nSeed: 2"]
    assert len(res_keep.images) == 3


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


def test_prompt_file_preserves_completion_of_each_line(webui, monkeypatch):
    import scripts.prompts_from_file as prompts
    from modules import processing, shared
    from modules.processing import OutputImageMeta, Processed
    from remi.server.testing import FakeState

    state = FakeState()
    state.job_timestamp = "20261229000000"
    for module in (prompts, shared, processing):
        monkeypatch.setattr(module, "state", state)
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    p = _fake_p(batch_size=1)
    a = image_with_infotext("first", (200, 1, 1))
    b = image_with_infotext("second", (1, 1, 200))
    runs = iter(
        Processed(p, [img], infotexts=[text], image_meta=[OutputImageMeta("sample", i, i, complete=ok, image=img, infotext=text)])
        for i, (img, text, ok) in enumerate([(a, "first", True), (b, "second", False)])
    )
    monkeypatch.setattr(prompts, "process_images", lambda _: next(runs))
    processed = prompts.PromptsFromTexts().run(p, False, False, "start", "first\nsecond")
    result = runner._from_processed(processed)
    assert result.images == [a]
    assert result.infotexts == ["first"]
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    assert runner._from_processed(processed).images == [a, b]


def test_batch_display_limit_cannot_hide_incomplete_grid_members(webui, monkeypatch):
    from modules import img2img, processing, shared
    from remi.server.testing import FakeState

    state = FakeState()
    state.job_timestamp = "20261229000000"
    for module in (shared, img2img, processing):
        monkeypatch.setattr(module, "state", state)
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_show_results_limit", 4)
    monkeypatch.setitem(shared.opts.data, "img2img_batch_use_original_name", False)
    monkeypatch.setattr(img2img.modules.scripts.scripts_img2img, "run", lambda p, *args: None)
    groups = []
    for i in range(2):
        grid, a, b = [image_with_infotext(str(k), (k, i, 0)) for k in range(3)]
        groups.append(_build_processed([(a, "sample", "A", i == 0, 10 * i), (b, "sample", "B", i == 0, 10 * i + 1)], grid=(grid, "grid"), grid_group=i))
    expected = list(groups[0].images)
    it = iter(groups)
    monkeypatch.setattr(img2img, "process_images", lambda p: next(it))
    result = img2img.process_batch(_fake_p(), [Image.new("RGB", (64, 64)) for _ in groups], "", "", ())
    assert len(result.images) == 4
    assert runner._from_processed(result).images == expected


def test_xyz_omits_annotated_grids_using_an_interrupted_cell(webui, monkeypatch):
    import scripts.xyz_grid as xyz
    from modules import processing, shared
    from modules.processing import OutputImageMeta, Processed
    from remi.server.testing import FakeState

    state = FakeState()
    state.job_timestamp = "20261229000000"
    for module in (shared, processing):
        monkeypatch.setattr(module, "state", state)
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", False)
    p = _fake_p(batch_size=1)
    a = image_with_infotext("first", (200, 1, 1))
    b = image_with_infotext("second", (1, 1, 200))

    def cell(x, *_):
        img, text = [(a, "first"), (b, "second")][x]
        return Processed(p, [img], infotexts=[text], image_meta=[OutputImageMeta("sample", x, x, complete=x == 0, image=img, infotext=text)])

    result = xyz.draw_xyz_grid(p, [0, 1], [0], [0], ["first", "second"], [""], [""], cell, False, True, True, "x", "y", 0)
    filtered = runner._from_processed(result)
    assert filtered.images == [a]
    assert filtered.roles == [None]
    assert filtered.infotexts == ["first"]
    monkeypatch.setitem(shared.opts.data, "save_incomplete_images", True)
    kept = runner._from_processed(result)
    assert kept.roles == ["grid", "grid", None, None]
    assert kept.images[2:] == [a, b]


def test_xyz_cell_derives_completion_from_displayed_grid(webui, monkeypatch):
    import scripts.xyz_grid as xyz
    from modules import processing, shared
    from modules.processing import OutputImageMeta, Processed
    from remi.server.testing import FakeState

    state = FakeState()
    state.job_timestamp = "20261229000000"
    for module in (shared, processing):
        monkeypatch.setattr(module, "state", state)
    for key, value in {"save_incomplete_images": False, "return_grid": True, "grid_save": False, "grid_only_if_multiple": True}.items():
        monkeypatch.setitem(shared.opts.data, key, value)

    p = _fake_p(batch_size=1)
    p.all_seeds = [1, 2, 3]
    p.all_prompts = ["s1", "s2", "s3"]
    s1 = image_with_infotext("s1", (200, 10, 10))
    s2 = image_with_infotext("s2", (10, 200, 10))
    s3 = image_with_infotext("s3", (10, 10, 200))
    other = image_with_infotext("other", (150, 150, 10))

    # Cell 0 had 2 completed samples + 1 skipped sample, so _add_output_grid built a completed
    # grid from [s1, s2] and marked the grid complete=True while s3 stays complete=False.
    cell0_images = [s1, s2, s3]
    cell0_texts = ["s1", "s2", "s3"]
    cell0_meta = [
        OutputImageMeta("sample", 950, 9501, True, 1, "s1", image=s1),
        OutputImageMeta("sample", 950, 9502, True, 1, "s2", image=s2),
        OutputImageMeta("sample", 950, 9503, False, 1, "s3", image=s3),
    ]
    offset = processing._add_output_grid(p, cell0_images, cell0_meta, cell0_texts, "s1")
    assert offset == 1 and cell0_meta[0].kind == "grid" and cell0_meta[0].complete

    cell0 = Processed(p, cell0_images, infotexts=cell0_texts, index_of_first_image=offset, image_meta=cell0_meta)
    cell1 = Processed(p, [other], infotexts=["other"], image_meta=[OutputImageMeta("sample", 951, 9504, True, 1, "other", image=other)])

    result = xyz.draw_xyz_grid(p, [0, 1], [0], [0], ["cell0", "cell1"], [""], [""], lambda x, *_: [cell0, cell1][x], False, True, True, "x", "y", 0)
    filtered = runner._from_processed(result)
    assert filtered.roles == ["grid", "grid", None, None]
    assert filtered.images[2:] == [cell0_images[0], other]
    assert filtered.infotexts[2:] == ["s1", "other"]
