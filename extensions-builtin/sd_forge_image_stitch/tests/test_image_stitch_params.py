"""ImageStitch's ``params()``: the reference list as an ``image-list`` widget over uploads."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

EXTENSION = Path(__file__).resolve().parents[1]
SCRIPT = EXTENSION / "scripts" / "image_stitch.py"


@pytest.fixture(scope="module")
def env(ext_kit):
    from modules import scripts
    from remi.testing import webui_state

    with webui_state():
        module = ext_kit.load_script(SCRIPT, "image_stitch_under_test")
    data = scripts.ScriptClassData(module.ImageStitch, str(SCRIPT), str(EXTENSION), module)
    with webui_state(script_classes=[data]):
        yield SimpleNamespace(kit=ext_kit, module=module)


@pytest.mark.parametrize("tab", ["txt2img", "img2img"])
def test_matches_the_legacy_panel(env, tab):
    _script, layout = env.kit.layout_of(env.module.ImageStitch, tab)
    # Intended: the interactive gallery (a JSON value of (image, caption) pairs)
    # is an image list of upload ids (resolved to PIL images) shown by the
    # `image-list` widget
    env.kit.assert_matches_snapshot(layout, env.kit.load_snapshot(SCRIPT, tab), {1: {"kind": "image_list"}})


def test_reference_uploads_reach_the_script_as_images(env):
    from remi import ui

    _script, layout = env.kit.layout_of(env.module.ImageStitch, "img2img")
    images = {"up-1": Image.new("RGB", (64, 64), "red"), "up-2": Image.new("RGB", (32, 32), "blue")}
    ctx = ui.Context(resolve_upload=lambda node, upload_id: images[upload_id])
    enable, references = layout.values_to_args({"enable": True, "references": ["up-2", "up-1"]}, ctx)
    assert enable is True
    assert references == [images["up-2"], images["up-1"]]
    with pytest.raises(ui.ValidationError):
        layout.values_to_args({"references": "up-1"})


def test_extract_images_reads_every_reference_form(env):
    image = Image.new("RGB", (8, 8), "green")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    extracted = env.module.ImageStitch.extract_images([image, (image, None), encoded])
    assert extracted[0] is image and extracted[1] is image
    assert extracted[2].size == (8, 8)


def test_schema_export(env):
    from remi.core.tabs import tab_schema
    from remi.ui.schema import dumps

    for tab in ("txt2img", "img2img"):
        schema = json.loads(dumps(tab_schema(tab)))
        entry = next(script for script in schema["scripts"] if script["id"] == "imagestitch_integrated")
        assert entry["args"] == ["enable", "references"] and entry["defaults"]["references"] == []
        references = next(node for node in entry["layout"]["children"] if node.get("name") == "references")
        # An upload type (drafts never restore its ids) with a widget hint
        assert references == {"type": "image_list", "name": "references", "label": "Reference Image(s)", "default": [], "widget": "image-list", "props": {"columns": 3}}


def test_localized(env):
    strings = set()
    for tab in ("txt2img", "img2img"):
        script, layout = env.kit.layout_of(env.module.ImageStitch, tab)
        strings |= env.kit.schema_strings(layout.schema())
    env.kit.assert_localized(EXTENSION, strings, extra={script.title()})


def test_standalone(ext_kit):
    ext_kit.assert_standalone(EXTENSION, [SCRIPT])


@pytest.mark.parametrize("tab, verb", [("txt2img", "**txt2img**"), ("img2img", "**img2img**")])
def test_help_names_the_edit_models(env, tab, verb):
    """Upstream 04772d93: the help block lists the supported models under one
    "Edit Models" entry, now with Qwen-Image-2.1 (a hover title there)."""

    _script, layout = env.kit.layout_of(env.module.ImageStitch, tab)
    (text,) = [string for string in env.kit.schema_strings(layout.schema()) if string.startswith("For **Edit Models**")]
    assert text.startswith(f"For **Edit Models** (Flux.1-Kontext, Flux.2-Klein, Qwen-Image-Edit, Qwen-Image-2.1, Anima Edit, Krea2 Edit, Moss Image Edit): Use in {verb}")
    assert "<" not in text and "paste images straight into the list" in text


def test_references_are_encoded_again_into_a_reloaded_model(env, monkeypatch):
    """An unload or reload (out of memory, Unload, a forced reload) builds a new engine without the
    encoded references but keeps the loading parameters: the same request must encode them again."""
    module = env.module
    encoded = []
    monkeypatch.setattr(module.dynamic_args, "can_reference", lambda: True, raising=False)
    monkeypatch.setattr(module.dynamic_args, "wan", False, raising=False)
    monkeypatch.setattr(module, "images_tensor_to_samples", lambda image, approximation, model: encoded.append(model))
    monkeypatch.setattr(module.ImageStitch, "reset_references", staticmethod(lambda p: None))
    monkeypatch.setattr(module.ImageStitch, "cached_parameters", None)
    monkeypatch.setattr(module.ImageStitch, "cached_model", None)

    class Engine:
        pass

    reference = Image.new("RGB", (32, 32), "red")
    first, reloaded = Engine(), Engine()
    script = module.ImageStitch()
    for model in (first, first, reloaded):
        script.process(SimpleNamespace(sd_model=model, width=64, height=64, batch_size=1), True, [reference])

    assert encoded == [first, reloaded]


def test_toggling_fibo_reference_encodes_the_references_again(env, monkeypatch):
    """Fibo 2.0 reads "[Fibo 2.0] Enable Reference" while it encodes the references (off: plain
    text-to-image): turning it off and on again must not keep what the other setting encoded."""
    module = env.module
    encoded = []
    options = SimpleNamespace(reference_max_side=1024, klein_do_reference=True, qwen21_do_reference=True, anima_do_reference=True, krea2_do_reference=True, moss_do_reference=True, fibo_do_reference=True, img2img_background_color="#ffffff")
    monkeypatch.setattr(module, "opts", options)
    monkeypatch.setattr(module.dynamic_args, "can_reference", lambda: True, raising=False)
    monkeypatch.setattr(module.dynamic_args, "wan", False, raising=False)
    monkeypatch.setattr(module, "images_tensor_to_samples", lambda image, approximation, model: encoded.append(options.fibo_do_reference))
    monkeypatch.setattr(module.ImageStitch, "reset_references", staticmethod(lambda p: None))
    monkeypatch.setattr(module.ImageStitch, "cached_parameters", None)
    monkeypatch.setattr(module.ImageStitch, "cached_model", None)

    class Engine:
        pass

    reference, script = Image.new("RGB", (32, 32), "red"), module.ImageStitch()
    p = SimpleNamespace(sd_model=Engine(), width=64, height=64, batch_size=1)
    for value in (True, True, False, True):
        options.fibo_do_reference = value
        script.process(p, True, [reference])
    assert encoded == [True, False, True]

def test_a_failed_encode_encodes_again_on_the_same_request(env, monkeypatch):
    """An encode that raises (out of memory) has cleared the references and maybe encoded some of
    them: the same request must encode them again, and a run without references clear them."""
    module = env.module
    encoded, resets, failing = [], [], [True]

    def encode(image, approximation, model):
        if failing[0]:
            raise RuntimeError("out of memory")
        encoded.append(model)

    monkeypatch.setattr(module.dynamic_args, "can_reference", lambda: True, raising=False)
    monkeypatch.setattr(module.dynamic_args, "wan", False, raising=False)
    monkeypatch.setattr(module, "images_tensor_to_samples", encode)
    monkeypatch.setattr(module.ImageStitch, "reset_references", staticmethod(resets.append))
    monkeypatch.setattr(module.ImageStitch, "cached_parameters", None)
    monkeypatch.setattr(module.ImageStitch, "cached_model", None)

    class Engine:
        pass

    reference = Image.new("RGB", (32, 32), "red")
    model, script = Engine(), module.ImageStitch()
    p = SimpleNamespace(sd_model=model, width=64, height=64, batch_size=1)
    with pytest.raises(RuntimeError, match="out of memory"):
        script.process(p, True, [reference])
    failing[0] = False
    script.process(p, True, [reference])
    script.process(p, True, [reference])  # now encoded: nothing to do
    assert encoded == [model] and len(resets) == 2

    # without references: cleared once, not the prompt cache cleared on every run
    script.process(p, False, [])
    script.process(p, False, [])
    assert len(resets) == 3

    failing[0] = True
    with pytest.raises(RuntimeError, match="out of memory"):
        script.process(p, True, [reference])
    script.process(p, False, [])  # whatever the failed run left encoded is cleared
    assert len(resets) == 5


def test_toggling_zimage_reference_encodes_the_references_again(env, monkeypatch):
    """Z-Image-Omni / Edit read "[Z-Image] Enable Reference" while they encode the references."""
    module = env.module
    encoded = []
    options = SimpleNamespace(reference_max_side=1024, klein_do_reference=True, qwen21_do_reference=True, anima_do_reference=True, krea2_do_reference=True, moss_do_reference=True, fibo_do_reference=True, zimage_do_reference=True, img2img_background_color="#ffffff")
    monkeypatch.setattr(module, "opts", options)
    monkeypatch.setattr(module.dynamic_args, "can_reference", lambda: True, raising=False)
    monkeypatch.setattr(module.dynamic_args, "wan", False, raising=False)
    monkeypatch.setattr(module, "images_tensor_to_samples", lambda image, approximation, model: encoded.append(options.zimage_do_reference))
    monkeypatch.setattr(module.ImageStitch, "reset_references", staticmethod(lambda p: None))
    monkeypatch.setattr(module.ImageStitch, "cached_parameters", None)
    monkeypatch.setattr(module.ImageStitch, "cached_model", None)

    class Engine:
        pass

    reference, script = Image.new("RGB", (32, 32), "red"), module.ImageStitch()
    p = SimpleNamespace(sd_model=Engine(), width=64, height=64, batch_size=1)
    for value in (True, True, False, True):
        options.zimage_do_reference = value
        script.process(p, True, [reference])
    assert encoded == [True, False, True]


def test_a_recoloured_reference_is_encoded_again(env, monkeypatch):
    """The cache key hashed the luminance: a reference and its desaturated (or hue-shifted, same
    brightness) copy were the same key, and the second run kept the first one's colours."""
    module = env.module
    encoded = []
    monkeypatch.setattr(module.dynamic_args, "can_reference", lambda: True, raising=False)
    monkeypatch.setattr(module.dynamic_args, "wan", False, raising=False)
    monkeypatch.setattr(module, "images_tensor_to_samples", lambda image, approximation, model: encoded.append(tuple(image[0, :, 0, 0].tolist())))
    monkeypatch.setattr(module.ImageStitch, "reset_references", staticmethod(lambda p: None))
    monkeypatch.setattr(module.ImageStitch, "cached_parameters", None)
    monkeypatch.setattr(module.ImageStitch, "cached_model", None)

    class Engine:
        pass

    colour = Image.new("RGB", (32, 32), (200, 40, 160))
    grey = colour.convert("L").convert("RGB")  # the same luminance, no colour
    p, script = SimpleNamespace(sd_model=Engine(), width=64, height=64, batch_size=1), module.ImageStitch()
    for reference in (colour, colour, grey):
        script.process(p, True, [reference])
    assert len(encoded) == 2 and encoded[0] != encoded[1]
    for mode in ("RGBA", "P"):
        a, b = colour.convert(mode), grey.convert(mode)
        assert module.ImageStitch.hash_image(a) != module.ImageStitch.hash_image(b)
