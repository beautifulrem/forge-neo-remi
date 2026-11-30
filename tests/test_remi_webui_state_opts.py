"""The WebUI's modules bind ``opts`` at import (``from modules.shared import opts``); ``webui_state`` swaps
``shared.opts`` per test. A module first imported outside a state kept None (or an earlier state's settings)
for the rest of its pytest-xdist worker, and later tests in that worker failed by order alone:
``'NoneType' object has no attribute 'outdir_samples'`` (txt2img, imported by the runner for an upscale
job whose source was gone) and ``... 'samples_filename_pattern'`` (images, imported by
``FileStore.scan_outputs``)."""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from remi.core import JobContext
from remi.jobs import runner
from remi.jobs.store import Job
from remi.testing import webui_state

ROOT = Path(__file__).resolve().parents[1]


def test_a_module_imported_outside_a_state_reads_the_states_options_inside_one(monkeypatch):
    from modules import shared

    module = types.ModuleType("modules._remi_opts_probe")
    module.opts = None  # imported while shared.opts was None
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with webui_state({"samples_filename_pattern": "[seed]-probe"}) as state:
        assert module.opts is shared.opts is state.opts
        assert module.opts.samples_filename_pattern == "[seed]-probe"
        with webui_state({"samples_filename_pattern": "inner"}) as inner:
            assert module.opts is inner.opts
        assert module.opts is state.opts
    assert module.opts is None


@pytest.mark.parametrize("captured", ["none", "an earlier state's"])
def test_txt2img_builds_its_processing_from_the_active_state(monkeypatch, captured):
    with webui_state() as earlier:
        from modules import txt2img
    monkeypatch.setattr(txt2img, "opts", None if captured == "none" else earlier.opts)
    with webui_state({"outdir_samples": "/remi-probe/samples"}):
        p = txt2img.prepare_txt2img({"prompt": "cat"}, {"seed": {"seed": 3}})
    assert p.outpath_samples == "/remi-probe/samples"


def test_images_reads_the_active_states_options(monkeypatch):
    from modules import images

    monkeypatch.setattr(images, "opts", None)
    with webui_state({"samples_filename_pattern": "[seed]-x"}) as state:
        assert images.opts is state.opts and images.opts.samples_filename_pattern == "[seed]-x"
    assert images.opts is None


def test_an_upscale_job_whose_source_went_away_fails_before_loading_txt2img(monkeypatch):
    from remi import ui

    def gone(node, file_id):
        raise ui.ParamError(f"unknown upload {file_id!r}")

    monkeypatch.delitem(sys.modules, "modules.txt2img", raising=False)
    job = Job(id="job-1", seq=1, tab="txt2img", core={}, scripts={}, meta={"upscale_from": "out-1"})
    with pytest.raises(ui.ValidationError):
        runner.run_job(job, JobContext(resolve_upload=gone))
    assert "modules.txt2img" not in sys.modules


@pytest.mark.parametrize(
    "order",
    [
        # the runner imported txt2img outside a state (processing already loaded by an earlier state)
        [
            "tests/test_remi_ui_core.py::test_txt2img_form_has_the_legacy_inputs_and_defaults",  # loads processing, not txt2img
            "tests/test_remi_txt2img_upscale.py::test_a_source_that_went_away_fails_the_job_as_a_validation_error",
            "tests/test_remi_ui_core.py::test_named_txt2img_builds_the_processing_of_the_legacy_defaults",
            "tests/test_remi_txt2img_upscale.py::test_the_processing_object_is_the_first_pass_plus_hires_fix",
        ],
        # FileStore.scan_outputs imported images outside a state
        [
            "tests/test_remi_server_files.py::test_one_output_under_two_spellings_is_one_record",
            "tests/test_remi_server_files.py::test_gallery_save_writes_copies_a_log_and_a_zip",
            "tests/test_remi_server_files.py::test_gallery_save_with_the_folder_cleared_uses_its_default",
        ],
        # the gone-source test first in a fresh process
        ["tests/test_remi_txt2img_upscale.py::test_a_source_that_went_away_fails_the_job_as_a_validation_error"],
    ],
    ids=["txt2img", "images", "alone"],
)
def test_the_orders_that_failed_in_one_worker_pass(order):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist", "-p", "no:randomly", *order], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-4000:]
