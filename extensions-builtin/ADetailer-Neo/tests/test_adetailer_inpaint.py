"""ADetailer's inner inpaint runs: the scripts they get (ControlNet model choice), the box that goes
with each mask (Merge / Merge and Invert, eroded-away masks) and the outer "Inpaint only masked"
area filter (in the coordinates of the generated crop)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from adetailer_testlib import load_adetailer
from PIL import Image, ImageDraw

from remi.testing import webui_state


@pytest.fixture(scope="module")
def ad():
    with webui_state():
        yield load_adetailer()


# region ControlNet model


class _Script:
    def __init__(self, title):
        self._title = title

    def title(self):
        return self._title


def test_a_controlnet_model_keeps_the_selected_scripts(monkeypatch):
    """The runner ``script_filter`` built (the user's ``ad_script_names``, the outer ControlNet
    among them) keeps its scripts: ADetailer's ControlNet unit replaces only the outer ControlNet."""
    from lib_adetailer import controlnet

    other, outer_cn, global_cn = _Script("Other"), _Script("ControlNet"), _Script("ControlNet")
    other.args_from, other.args_to = 0, 1
    outer_cn.args_from, outer_cn.args_to = 1, 2
    monkeypatch.setattr(controlnet.scripts, "scripts_img2img", SimpleNamespace(scripts=[global_cn], alwayson_scripts=[global_cn]), raising=False)
    outer_alwayson = [other, outer_cn]  # shared with the outer runner when the filter is off
    p = SimpleNamespace(scripts=SimpleNamespace(scripts=[other, outer_cn], alwayson_scripts=outer_alwayson), script_args_value=("other arg", "outer unit"))

    controlnet.ControlNetExt().add_forge_script_to_adetailer_run(p, "ControlNet", ["adetailer unit"])

    alwayson = p.scripts.alwayson_scripts
    assert [script.title() for script in alwayson] == ["Other", "ControlNet"]
    assert alwayson[0] is other and alwayson[1] is not outer_cn
    assert outer_alwayson == [other, outer_cn]
    cn = alwayson[1]
    assert list(p.script_args_value[cn.args_from : cn.args_to]) == ["adetailer unit"]
    assert list(p.script_args_value[other.args_from : other.args_to]) == ["other arg"]


# region Inner runs


def _mask(size, *boxes):
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        draw.rectangle(box, fill=255)
    return mask


def _outer(**extra):
    fields = {"iteration": 0, "batch_size": 1, "batch_index": 0, "all_seeds": [1], "all_subseeds": [1], "seed": 1, "subseed": 1, "extra_generation_params": {}, "image_mask": None}
    return SimpleNamespace(**{**fields, **extra})


def _run_inner(ad, monkeypatch, p, image, pred, **args):
    """Runs ``_postprocess_image_inner`` with the detector, the prompts and ``process_images``
    stubbed; returns ``[(mask the inner run got, box its size / denoise read)]``."""
    script = ad.AfterDetailerScript()
    runs, boxes = [], []
    i2i = SimpleNamespace(init_images=[image], denoising_strength=0.4, width=image.width, height=image.height, close=lambda: None)
    monkeypatch.setattr(script, "get_i2i_p", lambda p, args, image: i2i)
    monkeypatch.setattr(script, "get_prompt", lambda p, args: ([""], [""]))
    monkeypatch.setattr(script, "get_ad_model", lambda name: name)
    monkeypatch.setattr(script, "get_dynamic_denoise_strength", lambda strength, bbox, size: boxes.append(tuple(bbox)) or strength)
    monkeypatch.setattr(ad, "ultralytics_predict", lambda *a, **k: pred)
    state = SimpleNamespace(interrupted=False, skipped=False, job_count=0, assign_current_image=lambda image: None)
    monkeypatch.setattr(ad, "state", state)
    monkeypatch.setattr(ad.shared, "state", state)

    def process_images(p2):
        runs.append(p2.image_mask)
        return SimpleNamespace(images=[image], all_prompts=[""], all_negative_prompts=[""])

    monkeypatch.setattr(ad, "process_images", process_images)
    adargs = ad.ADetailerArgs(**{"ad_model": "face_yolov8n.pt", "ad_dilate_erode": 0, **args})
    script._postprocess_image_inner(p, SimpleNamespace(image=image), adargs)
    return list(zip(runs, boxes, strict=True))


def _pred(ad, size, *boxes):
    return ad.PredictOutput(bboxes=[list(box) for box in boxes], masks=[_mask(size, box) for box in boxes], confidences=[0.9] * len(boxes), preview=Image.new("RGB", size))


FACES = ((10, 10, 20, 20), (40, 30, 50, 44))


def test_merge_uses_the_box_around_every_face(ad, monkeypatch):
    image = Image.new("RGB", (64, 64))
    [(mask, box)] = _run_inner(ad, monkeypatch, _outer(), image, _pred(ad, image.size, *FACES), ad_mask_merge_invert="Merge")
    assert mask.getbbox() == (10, 10, 51, 45)
    assert box == (10, 10, 50, 44)


def test_merge_and_invert_uses_the_inverted_mask_bounds(ad, monkeypatch):
    image = Image.new("RGB", (64, 64))
    [(mask, box)] = _run_inner(ad, monkeypatch, _outer(), image, _pred(ad, image.size, *FACES), ad_mask_merge_invert="Merge and Invert")
    assert box == mask.getbbox() == (0, 0, 64, 64)


def test_a_mask_eroded_away_takes_its_box_with_it(ad, monkeypatch):
    image = Image.new("RGB", (64, 64))
    tiny, face = (5, 5, 6, 6), (20, 20, 50, 50)
    runs = _run_inner(ad, monkeypatch, _outer(), image, _pred(ad, image.size, tiny, face), ad_dilate_erode=-4)
    assert [box for _mask, box in runs] == [face]


def test_unmerged_masks_keep_their_detector_boxes(ad, monkeypatch):
    image = Image.new("RGB", (64, 64))
    runs = _run_inner(ad, monkeypatch, _outer(), image, _pred(ad, image.size, *FACES))
    assert [box for _mask, box in runs] == list(FACES)


def test_only_masked_inpaint_filters_in_the_crop_coordinates(ad, monkeypatch):
    """The outer img2img inpaints only the masked area: ``pp.image`` is its ``paste_to`` crop
    resized to ``p.width`` x ``p.height`` (before the host uncrops it), so the outer mask is
    cropped the same way before the faces are matched against it."""
    source = Image.new("RGB", (200, 100))
    full_mask = _mask(source.size, (120, 0, 199, 99))  # the masked area, padded by 20 px to the left
    p = _outer(image_mask=full_mask, inpaint_full_res=True, inpainting_mask_invert=0, paste_to=(100, 0, 100, 100), init_images=[source], resize_mode=0, width=64, height=64)
    crop = Image.new("RGB", (64, 64))
    outside, inside = (0, 10, 8, 20), (20, 10, 30, 20)  # in the crop: the masked area starts at x=12.8
    runs = _run_inner(ad, monkeypatch, p, crop, _pred(ad, crop.size, outside, inside))
    assert [box for _mask, box in runs] == [inside]
