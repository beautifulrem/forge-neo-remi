"""Soft inpainting's ``params()``: the Gradio panel's contract, the schema, infotext and processing args."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

EXTENSION = Path(__file__).resolve().parents[1]
SCRIPT = EXTENSION / "scripts" / "soft_inpainting.py"


@pytest.fixture(scope="module")
def env(ext_kit):
    from modules import scripts
    from remi.testing import webui_state

    with webui_state():
        module = ext_kit.load_script(SCRIPT, "soft_inpainting_under_test")
        with webui_state(script_classes=[scripts.ScriptClassData(module.Script, str(SCRIPT), str(EXTENSION), module)]):
            yield SimpleNamespace(kit=ext_kit, module=module)


def test_matches_the_legacy_panel(env):
    _script, layout = env.kit.layout_of(env.module.Script, "img2img")
    env.kit.assert_matches_snapshot(layout, env.kit.load_snapshot(SCRIPT, "img2img"))


def test_img2img_only(env):
    script, layout = env.kit.layout_of(env.module.Script, "txt2img")
    assert layout.root is None and not script.show(False)


def test_arguments_follow_the_processing_signature(env):
    _script, layout = env.kit.layout_of(env.module.Script, "img2img")
    for hook in ("process", "on_mask_blend", "post_sample", "postprocess_maskoverlay"):
        names = list(inspect.signature(getattr(env.module.Script, hook)).parameters)
        hook_args = names[3:] if hook != "process" else names[2:]
        assert len(hook_args) == len(layout.names), hook
    args = layout.values_to_args({"enabled": True, "mask_blend_power": 2, "composite_difference_contrast": 99})
    assert args == [True, 2.0, 0.5, 4.0, 0.0, 0.5, 8.0]


def test_infotext_round_trip(env):
    script, layout = env.kit.layout_of(env.module.Script, "img2img")
    p = SimpleNamespace(extra_generation_params={}, mask_round=True, image_mask=object())
    args = layout.values_to_args({"enabled": True, "mask_blend_scale": 1.25})
    script.process(p, *args)
    assert p.mask_round is False
    params = {key: str(value) for key, value in p.extra_generation_params.items()}
    values, problems = layout.paste(params)
    assert not problems
    assert layout.values_to_args(values) == args


def test_schema_export(env):
    from remi.core.tabs import tab_schema
    from remi.ui.schema import dumps

    schema = json.loads(dumps(tab_schema("img2img")))
    entry = next(script for script in schema["scripts"] if script["id"] == "soft_inpainting")
    _script, layout = env.kit.layout_of(env.module.Script, "img2img")
    assert entry["section"] == "inpaint" and entry["args"] == layout.names
    assert entry["layout"]["type"] == "section" and entry["layout"]["enable"]["name"] == "enabled"
    help_group = entry["layout"]["children"][-1]
    assert help_group["type"] == "group" and help_group["title"] == "Help" and help_group["open"] is False
    assert all(script["id"] != "soft_inpainting" for script in tab_schema("txt2img")["scripts"])


def test_localized(env):
    script, layout = env.kit.layout_of(env.module.Script, "img2img")
    env.kit.assert_localized(EXTENSION, env.kit.schema_strings(layout.schema()), extra={script.title()})


def test_standalone(ext_kit):
    ext_kit.assert_standalone(EXTENSION, [SCRIPT])


def test_masks_for_decoded_samples_are_built_per_overlay_image(env):
    """``apply_masks`` (the path for samples a script already decoded) filled an empty list by
    index: IndexError on the first image (upstream bug)."""
    import torch
    from PIL import Image

    settings = env.module.SoftInpaintingSettings(1, 0.5, 4, 1.0, 0.5, 2)
    overlays = [Image.new("RGB", (64, 64), "red"), Image.new("RGB", (64, 64), "blue")]
    masks = env.module.apply_masks(settings=settings, nmask=torch.full((2, 4, 8, 8), 0.5), overlay_images=overlays, width=64, height=64, paste_to=None)
    assert len(masks) == 2 and all(mask.size == (64, 64) for mask in masks)
    assert all(image.mode == "RGBA" for image in overlays)


# region Per-job overlay state


def _job(**extra):
    from PIL import Image

    fields = {"image_mask": object(), "nmask": object(), "init_images": [Image.new("RGB", (8, 8))], "paste_to": None, "resize_mode": 0, "width": 8, "height": 8, "batch_size": 1, "init_latent": None}
    return SimpleNamespace(**{**fields, **extra})


def _overlay_for(script, p, args):
    ppmo = SimpleNamespace(index=0, mask_for_overlay="host mask", overlay_image="host overlay")
    script.postprocess_maskoverlay(p, ppmo, *args)
    return ppmo.mask_for_overlay


@pytest.fixture
def masks(env, monkeypatch):
    """``apply_masks`` returns a mask named after the job's ``tag``."""

    monkeypatch.setattr(env.module, "apply_masks", lambda nmask, **kwargs: [f"mask of {nmask}"])
    script, layout = env.kit.layout_of(env.module.Script, "img2img")
    return script, layout.values_to_args({"enabled": True})


def test_an_empty_only_masked_job_keeps_the_host_overlay(masks):
    """"Only masked" with an empty mask falls back to img2img (``nmask`` None, ``image_mask`` still
    set): post_sample has nothing to blend, so the host's overlay stays, not the previous job's."""
    script, args = masks
    decoded = SimpleNamespace(samples=SimpleNamespace(already_decoded=True))
    script.post_sample(_job(nmask="job 1"), decoded, *args)
    second = _job(nmask=None)
    script.post_sample(second, decoded, *args)
    assert _overlay_for(script, second, args) == "host mask"


def test_a_nested_job_does_not_replace_the_outer_overlay(masks):
    """ADetailer runs Soft inpainting on the same script object in its inner pass (inside the outer
    postprocess_image, before the outer postprocess_maskoverlay)."""
    script, args = masks
    decoded = SimpleNamespace(samples=SimpleNamespace(already_decoded=True))
    outer, inner = _job(nmask="outer"), _job(nmask="inner")
    script.post_sample(outer, decoded, *args)
    script.post_sample(inner, decoded, *args)
    assert _overlay_for(script, inner, args) == "mask of inner"
    assert _overlay_for(script, outer, args) == "mask of outer"
