"""Wan makes 4n + 1 frames: ``process_images_inner`` cut a request for 8 to 5 without a word.
It says so now, in the log and as a job warning (``p.comment``)."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from remi.ui import Sentence


class _Stop(Exception):
    pass


class _Txt2Img:
    def __init__(self, batch_size):
        self.batch_size = batch_size
        self.comments = {}
        self.do_not_save_grid = False

    def comment(self, text):
        self.comments[text] = 1


def _run_until_after_the_frames(p):
    """``processing.py``'s real ``process_images_inner`` against stubs, stopped right after the
    frame count (PiD's txt2img refusal, the next statement, raises)."""

    path = Path(__file__).parents[1] / "modules" / "processing.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "process_images_inner")
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {
        "shared": SimpleNamespace(sd_model=SimpleNamespace(is_wan=True)),
        "args": SimpleNamespace(dynamic_args=SimpleNamespace(wan=True, pid=True)),
        "StableDiffusionProcessingTxt2Img": _Txt2Img,
        "StableDiffusionProcessing": object,
        "Processed": object,
        "logger": logging.getLogger("processing"),
    }
    exec(compile(module, str(path), "exec"), namespace)
    with pytest.raises(RuntimeError, match="PiD"):
        namespace["process_images_inner"](p)
    return p


@pytest.mark.parametrize(("asked", "made"), [(8, 5), (32, 29), (2, 1)])
def test_a_frame_count_wan_cannot_make_is_said(asked, made, caplog):
    with caplog.at_level(logging.WARNING, logger="processing"):
        p = _run_until_after_the_frames(_Txt2Img(asked))
    assert p.batch_size == made
    (note,) = p.comments
    assert isinstance(note, Sentence) and note.template == "Wan makes 4n + 1 frames: {{asked}} asked, {{made}} made"
    assert note.params == {"asked": str(asked), "made": str(made)}
    assert f"{asked} asked, {made} made" in caplog.text


@pytest.mark.parametrize("asked", [1, 5, 33, 81])
def test_a_4n_plus_1_frame_count_is_kept_quietly(asked):
    p = _run_until_after_the_frames(_Txt2Img(asked))
    assert p.batch_size == asked and not p.comments
