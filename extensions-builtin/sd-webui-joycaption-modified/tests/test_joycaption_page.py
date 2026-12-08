"""The JoyCaption page (remi.pages): layout parity with the former Gradio tab,
schema export, actions and tasks (with a fake engine), and zh_CN coverage."""

import importlib.util
import json
import threading
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

EXT = Path(__file__).resolve().parents[1]
REPO = EXT.parents[1]
SCRIPT = EXT / "scripts" / "joycaption.py"

_spec = importlib.util.spec_from_file_location("remi_page_harness", REPO / "tests" / "remi_page_harness.py")
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)


@pytest.fixture(scope="module")
def webui():
    from remi.testing import webui_state

    with webui_state() as state:
        yield state


@pytest.fixture
def jc(webui, tmp_path, monkeypatch):
    from remi import pages

    pages.clear()
    module = harness.load_page_script(SCRIPT, "joycaption_under_test")
    # user caption types live in a temporary models folder
    monkeypatch.setattr(module.jcp, "_user_types_path", lambda: tmp_path / "user_caption_types.json")
    yield module
    pages.clear()


@pytest.fixture
def page(jc):
    from remi import pages

    return pages.get("joycaption")


class FakeEngine:
    def __init__(self):
        self.loaded_quant = None
        self.unloads = 0
        self.calls = []
        self.gate = threading.Event()
        self.gate.set()

    def is_loaded(self):
        return self.loaded_quant is not None

    def load(self, key):
        self.loaded_quant = key

    def unload(self):
        self.unloads += 1
        self.loaded_quant = None

    def generate(self, image, prompt, system_prompt, max_new_tokens, temperature, top_p, top_k):
        self.gate.wait(5)
        self.calls.append({"size": image.size, "prompt": prompt, "system": system_prompt, "max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p, "top_k": top_k})
        return f"caption {len(self.calls)}"


@pytest.fixture
def engine(jc, monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(jc.jcm, "get_engine", lambda: fake)
    monkeypatch.setattr(jc.jcm, "is_model_downloaded", lambda: True)
    return fake


def _png_with_prompt(text, size=(64, 48)):
    image = Image.new("RGB", size, "blue")
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", text)
    image._pnginfo = info
    return image


# region Layout


# Legacy record index -> param (None: dropped on purpose)
LEGACY_MAP = {
    0: "quant", 1: "keep_loaded", 2: "caption_type", 3: "caption_length", 4: "name_input",
    5: "use_custom", 6: "custom_prompt", 7: "use_system_prompt", 8: "system_prompt",
    9: "max_new_tokens", 10: "temperature", 11: "top_p", 12: "top_k", 13: "extra_options",
    14: "edit_select", 15: "edit_name", 16: "edit_any", 17: "edit_word", 18: "edit_length",
    19: "image", 20: "caption_out", 21: "prompt_out", 22: "combined",
    23: "folder", 24: "recursive", 25: "overwrite", 26: "prefix", 27: "suffix", 28: "save_ext",
    29: None,  # the batch log is an output now (it never was an input)
}

# The official JoyCaption Beta One Space's caption types and extra options, verbatim
OFFICIAL = json.loads((EXT / "tests" / "fixtures" / "official_space_prompts.json").read_text(encoding="utf-8"))
# Official caption types kept under the names this extension always used
LOCAL_NAMES = {"Descriptive": "Descriptive (Formal)", "Booru-like tag list": "Booru-Like Tag List"}


def _local_name(name):
    return LOCAL_NAMES.get(name, name)


def _with_official_styles(legacy):
    """The old tab's caption types with the official ones it lacked: Stable Diffusion Prompt and
    MidJourney after Straightforward, Art Critic, Product Listing and Social Media Post after the
    Booru-like tag list (the Space's order)."""
    types = list(legacy)
    types[types.index("Straightforward") + 1 : types.index("Straightforward") + 1] = ["Stable Diffusion Prompt", "MidJourney"]
    types[types.index("Booru-Like Tag List") + 1 : types.index("Booru-Like Tag List") + 1] = ["Art Critic", "Product Listing", "Social Media Post"]
    return types


def _with_official_quotes(legacy):
    """The old tab's extra options, with the two whose quotes differed from the Space's as the Space writes them."""
    official = set(OFFICIAL["extra_options"])
    fixed = {option.replace("“", '"').replace("”", '"').replace("’", "'"): option for option in official}
    return [option if option in official else fixed.get(option, option) for option in legacy]


def test_every_official_caption_type_and_extra_option_verbatim(jc):
    for name, prompts in OFFICIAL["caption_types"].items():
        assert jc.jcp.CAPTION_TYPE_MAP[_local_name(name)] == prompts, name
    assert len(OFFICIAL["caption_types"]) == 12 and len(OFFICIAL["extra_options"]) == 27
    assert set(OFFICIAL["extra_options"]) <= set(jc.jcp.EXTRA_OPTIONS)


@pytest.mark.parametrize("name", list(OFFICIAL["caption_types"]))
@pytest.mark.parametrize("length, row", [("any", 0), ("40", 1), ("very short", 2), ("long", 2)])
def test_each_official_style_formats_every_length_mode(jc, name, length, row):
    """Each style has its three templates (no length / word count / named length) and fills them
    as the Space's build_prompt does, with and without extra options."""
    template = OFFICIAL["caption_types"][name][row]
    expected = template.format(name="{NAME}", length=length, word_count=length)
    assert jc.jcp.build_prompt(_local_name(name), length, [], "") == expected
    assert "{" not in expected and (row == 0 or length in expected)
    extras = [OFFICIAL["extra_options"][0], OFFICIAL["extra_options"][2]]
    assert jc.jcp.build_prompt(_local_name(name), length, extras, "Alice") == (template + " " + " ".join(extras)).format(name="Alice", length=length, word_count=length)


def test_every_builtin_style_formats_every_length_mode(jc):
    for name, templates in jc.jcp.CAPTION_TYPE_MAP.items():
        assert len(templates) == 3, name
        for length in ("any", "40", "very long"):
            prompt = jc.jcp.build_prompt(name, length, [], "")
            assert "{" not in prompt and "}" not in prompt, (name, length)
            if name != jc.jcp.NONE_CAPTION_TYPE and length != "any":
                assert length in prompt, (name, length)


def _choice_value(choice):
    if isinstance(choice, dict):
        return choice["value"]
    return choice if isinstance(choice, str) else choice[-1]


def test_the_page_lists_the_official_styles_and_options(page, jc):
    nodes = {node["name"]: node for node in _walk(page.schema()["layout"]) if "name" in node}
    choices = [_choice_value(choice) for choice in nodes["caption_type"]["choices"]]
    for name in OFFICIAL["caption_types"]:
        assert _local_name(name) in choices
    options = [_choice_value(choice) for choice in nodes["extra_options"]["choices"]]
    assert set(OFFICIAL["extra_options"]) <= set(options)


# The precisions the old tab offered with bitsandbytes (the snapshot was
# recorded without it: bf16 only)
LEGACY_QUANTS_WITH_BNB = ["bf16 (best quality, ~17 GB VRAM)", "int8 (~10 GB VRAM)", "nf4 (~6 GB VRAM)"]


@pytest.mark.parametrize(("cuda", "bitsandbytes"), [(False, False), (True, False), (False, True), (True, True)])
def test_layout_matches_the_legacy_tab(page, jc, monkeypatch, cuda, bitsandbytes):
    snapshot = harness.load_snapshot(SCRIPT)
    assert snapshot["title"] == page.title == "JoyCaption"
    assert snapshot["inputs"][0]["choices"] == LEGACY_QUANTS_WITH_BNB[:1]
    monkeypatch.setattr(jc, "_has_bitsandbytes", lambda: bitsandbytes)
    monkeypatch.setattr(jc, "_has_cuda", lambda: cuda)  # int8 / nf4 load on CUDA only (README)
    # The official Space's styles the old tab lacked, in the Space's order
    types = _with_official_styles(snapshot["inputs"][2]["choices"])
    harness.assert_page_matches(
        page.layout(),
        snapshot,
        LEGACY_MAP,
        {
            **({0: {"choices": LEGACY_QUANTS_WITH_BNB}} if cuda and bitsandbytes else {}),
            2: {"choices": types},
            13: {"choices": _with_official_quotes(snapshot["inputs"][13]["choices"])},
            14: {"default": "", "choices": ["", *(name for name in types if name != jc.jcp.NONE_CAPTION_TYPE)]},  # "Select a caption type" instead of no selection
        },
    )
    # the recorded inputs keep their order
    names = page.layout().names
    order = [names.index(name) for name in LEGACY_MAP.values() if name]
    assert order == sorted(order)


def test_int8_and_nf4_are_offered_only_on_cuda(page, jc, monkeypatch):
    """README: int8 / nf4 need bitsandbytes, which loads them on an NVIDIA GPU
    only; elsewhere the page offers bf16 and says why."""
    has_cuda = jc._has_cuda
    monkeypatch.setattr(jc, "_has_bitsandbytes", lambda: True)
    for cuda, quants in ((False, LEGACY_QUANTS_WITH_BNB[:1]), (True, LEGACY_QUANTS_WITH_BNB)):
        monkeypatch.setattr(jc, "_has_cuda", lambda cuda=cuda: cuda)
        nodes = {node["name"]: node for node in _walk(page.schema()["layout"]) if "name" in node}
        assert [_choice_value(choice) for choice in nodes["quant"]["choices"]] == quants
        notes = json.dumps(page.schema()["layout"])
        assert ("needs an NVIDIA GPU" in notes) is not cuda
    # the device is the engine's own choice (joycaption_lib.model refuses int8 / nf4 elsewhere)
    monkeypatch.setattr(jc, "_has_cuda", has_cuda)
    monkeypatch.setattr(jc.jcm.JoyCaptionEngine, "_pick_device", staticmethod(lambda: "mps"))
    assert jc._has_cuda() is False and jc._available_quantizations() == LEGACY_QUANTS_WITH_BNB[:1]


def test_schema_export(page):
    data = page.schema()
    json.dumps(data, allow_nan=False)
    assert data["owner"] == "page:joycaption" and data["icon"] == "camera" and data["on_load"] == "status"
    assert data["send_to"] == [{"kind": "image", "param": "image", "label": "JoyCaption"}]
    widgets = {node["name"]: node for node in _walk(data["layout"]) if node.get("type") == "custom"}
    assert {name: node["widget"] for name, node in widgets.items()} == {
        "load": "task-runner", "caption": "task-runner", "batch": "task-runner", "send_append": "send-button", "send_replace": "send-button"
    }
    assert widgets["send_append"]["props"] == {"to": "prompt", "source": "combined", "target": "txt2img", "mode": "append", "label": "→ Append to txt2img Prompt (does not replace)", "variant": "primary"}
    assert widgets["send_replace"]["props"]["mode"] == "replace"
    # buttons and widgets are never submitted nor drafted
    assert all(node.get("submit") is False and node.get("persist") is False for node in widgets.values())
    defaults = data["defaults"]
    assert defaults["caption_type"] == "Descriptive (Formal)" and defaults["caption_length"] == "long" and defaults["max_new_tokens"] == 512


def _walk(node):
    if isinstance(node, dict):
        yield node
        for child in node.get("children", []):
            yield from _walk(child)


def test_no_tab_code_left():
    harness.assert_page_standalone(EXT, [SCRIPT])


# endregion

# region Actions


def test_status_unload_and_system_prompt(page, engine):
    ctx = harness.fake_ctx(page)
    assert harness.run_action(page, "status", ctx)["__outputs__"]["status"] == {"text": "⚪ Weights present, model not loaded"}
    engine.load("bf16")
    assert harness.run_action(page, "status", ctx)["__outputs__"]["status"] == {"text": "✅ Model loaded ({{quant}}): ready", "params": {"quant": "bf16"}}
    harness.run_action(page, "unload", ctx)
    assert not engine.is_loaded()
    assert harness.run_action(page, "reset_system_prompt", ctx)["system_prompt"]["value"].startswith("You are an expert image captioner.")


def test_unload_waits_for_the_running_tasks(page, engine, tmp_path):
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    other = harness.fake_ctx(page, files, user="someone")
    engine.gate.clear()
    harness.run_action(page, "caption", ctx, {"image": files.add_image(Image.new("RGB", (8, 8)))})
    refused = harness.run_action(page, "unload", other)  # the model is shared by every user
    assert page.busy("caption") and refused["__toast__"]["level"] == "warning" and engine.unloads == 0
    engine.gate.set()
    harness.wait_task(page, ctx, "caption")
    engine.load("bf16")
    assert "__toast__" not in harness.run_action(page, "unload", other) and engine.unloads == 1


def test_caption_type_editor(page, jc):
    ctx = harness.fake_ctx(page)
    loaded = harness.run_action(page, "load_type", ctx, {"edit_select": "Straightforward"})
    assert loaded["edit_name"] == {"value": "Straightforward"} and loaded["edit_any"]["value"].startswith("Write a straightforward caption")
    assert harness.run_action(page, "save_type", ctx, {"edit_name": " "})["__outputs__"]["edit_status"] == {"text": "❗ Name is required"}
    saved = harness.run_action(page, "save_type", ctx, {"edit_name": "Mine", "edit_any": "A", "edit_word": "W {word_count}", "edit_length": "L {length}"})
    assert saved["caption_type"]["value"] == "Mine" and {"value": "Mine", "label": "Mine"} in saved["caption_type"]["choices"]
    assert saved["edit_select"]["choices"][0] == {"value": "", "label": "Select a caption type"}
    assert jc.jcp.load_user_caption_types() == {"Mine": ["A", "W {word_count}", "L {length}"]}
    # the new type is offered by the next schema too
    assert any(choice["value"] == "Mine" for choice in _choice(page.schema(), "caption_type"))
    deleted = harness.run_action(page, "delete_type", ctx, {"edit_name": "Mine"})
    assert deleted["__outputs__"]["edit_status"] == {"text": "✅ Deleted user override '{{name}}'", "params": {"name": "Mine"}}
    assert deleted["caption_type"]["value"] == "Descriptive (Formal)" and deleted["edit_select"]["value"] == ""
    builtin = harness.run_action(page, "delete_type", ctx, {"edit_name": "Straightforward"})
    assert builtin["__outputs__"]["edit_status"]["text"] == "❗ '{{name}}' is built-in. Delete only removes user overrides."

    for bad_val in (["bad"], {"a": 1}, 123, None):
        unhash = harness.run_action(page, "load_type", ctx, {"edit_select": bad_val})
        assert unhash == {
            "edit_name": {"value": ""},
            "edit_any": {"value": ""},
            "edit_word": {"value": ""},
            "edit_length": {"value": ""},
        }
        assert harness.run_action(page, "save_type", ctx, {"edit_name": bad_val})["__outputs__"]["edit_status"] == {"text": "❗ Name is required"}
    assert jc.jcp.load_user_caption_types() == {}


def test_caption_rejects_corrupt_image_with_validation_error(page, engine, tmp_path):
    from remi import ui

    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    corrupt_id = files.add_upload_bytes(b"\x89PNG\r\n\x1a\ncorrupt", "corrupt.png").id
    with pytest.raises(ui.ValidationError) as exc_info:
        harness.run_action(page, "caption", ctx, {"image": corrupt_id})
    assert exc_info.value.errors[0].param == "image"


# text UTF-8 cannot write (an unpaired surrogate) raised in the middle of the write: the file was left
# empty and every saved caption type was gone
def test_a_caption_type_that_cannot_be_written_keeps_the_saved_ones(jc):
    jc.jcp.edit_user_caption_types(lambda d: d.update({"Mine": ["A", "W", "L"]}))
    with pytest.raises(UnicodeEncodeError):
        jc.jcp.edit_user_caption_types(lambda d: d.update({"Broken": ["x\udc80", "W", "L"]}))
    assert jc.jcp.load_user_caption_types() == {"Mine": ["A", "W", "L"]}


def test_is_model_downloaded_requires_all_shards_and_configs(jc, tmp_path, monkeypatch):
    model_dir = tmp_path / "joycaption-beta-one"
    model_dir.mkdir()
    monkeypatch.setattr(jc.jcm, "model_local_path", lambda: model_dir)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    # Partial multi-shard download (index + shard 1 only, missing shard 2) must NOT pass.
    (model_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}',
        encoding="utf-8",
    )
    (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    assert jc.jcm.is_model_downloaded() is False
    # Completing shard 2 makes it valid.
    (model_dir / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    assert jc.jcm.is_model_downloaded() is True


def _choice(schema, name):
    return next(node for node in _walk(schema["layout"]) if node.get("name") == name)["choices"]


def test_a_new_image_fills_the_combined_box_with_its_prompt(page, tmp_path):
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    image_id = files.add_image(_png_with_prompt("1girl, smile\nNegative prompt: bad\nSteps: 20, Sampler: Euler"))
    assert harness.run_action(page, "image_changed", ctx, {"image": image_id}) == {"combined": {"value": "1girl, smile"}}
    plain = files.add_image(Image.new("RGB", (8, 8)), "plain.png")
    assert harness.run_action(page, "image_changed", ctx, {"image": plain}) == {"combined": {"value": ""}}
    assert harness.run_action(page, "image_changed", ctx, {"image": None}) == {"combined": {"value": ""}}


def test_caption_task(page, engine, tmp_path):
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    assert harness.run_action(page, "caption", ctx, {})["__toast__"]["level"] == "warning"  # no image
    image_id = files.add_image(_png_with_prompt("1girl,\nSteps: 20, Sampler: Euler", size=(2048, 1024)))
    values = {"image": image_id, "caption_type": "Straightforward", "caption_length": "any", "keep_loaded": False, "temperature": 0.3, "top_k": 5, "use_system_prompt": False}
    started = harness.run_action(page, "caption", ctx, values)
    assert started["__outputs__"]["task:caption"]["state"] in ("queued", "running", "completed")
    done = harness.wait_task(page, ctx, "caption")
    assert done["caption_out"] == {"value": "caption 1"}
    assert done["prompt_out"]["value"].startswith("Write a straightforward caption for this image.")
    assert done["combined"] == {"value": "1girl, caption 1"}  # the image's prompt, then the caption
    call = engine.calls[0]
    assert call["size"][0] * call["size"][1] <= 1024 * 1024 and call["system"] == "" and call["temperature"] == 0.3 and call["top_k"] == 5
    assert not engine.is_loaded()  # keep_loaded off


def test_caption_with_custom_prompt_and_extras(page, engine, tmp_path):
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    image_id = files.add_image(Image.new("RGB", (32, 32)))
    harness.run_action(page, "caption", ctx, {"image": image_id, "use_custom": True, "custom_prompt": "  Describe it.  "})
    done = harness.wait_task(page, ctx, "caption")
    assert done["prompt_out"] == {"value": "Describe it."} and done["combined"] == {"value": "caption 1"}
    assert engine.is_loaded() and engine.calls[0]["system"].startswith("You are an expert image captioner.")


def test_batch_task(page, engine, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    folder.mkdir()
    for name in ("a.png", "b.jpg"):
        Image.new("RGB", (16, 16)).save(folder / name)
    (folder / "b.caption").write_text("old", encoding="utf-8")
    ctx = harness.fake_ctx(page)
    assert harness.run_action(page, "batch", ctx, {"folder": ""})["__toast__"]["level"] == "warning"
    assert harness.run_action(page, "batch", ctx, {"folder": str(tmp_path / "missing")})["__toast__"]["message"]["text"] == "❗ No images found in: {{folder}}"
    harness.run_action(page, "batch", ctx, {"folder": str(folder), "prefix": "p, ", "suffix": " .s", "save_ext": ".caption"})
    done = harness.wait_task(page, ctx, "batch")
    assert (folder / "a.caption").read_text(encoding="utf-8") == "p, caption 1 .s"
    assert (folder / "b.caption").read_text(encoding="utf-8") == "old"  # not overwritten
    assert "Done. Captioned 1, skipped 1, errors 0." in done["__outputs__"]["log"]
    assert done["__toast__"]["message"] == {"text": "Done. Captioned {{done}}, skipped {{skipped}}, errors {{errors}}.", "params": {"done": 1, "skipped": 1, "errors": 0}}


def test_batch_can_be_cancelled_and_is_refused_with_hidden_folders(page, engine, tmp_path, monkeypatch, jc):
    folder = tmp_path / "set"
    folder.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8)).save(folder / f"{index}.png")
    ctx = harness.fake_ctx(page)
    engine.gate.clear()
    harness.run_action(page, "batch", ctx, {"folder": str(folder)})
    harness.run_action(page, "__cancel__", ctx, task="batch")
    engine.gate.set()
    done = harness.wait_task(page, ctx, "batch")
    assert "Cancelled." in done["__outputs__"]["log"] and len(engine.calls) <= 1
    monkeypatch.setattr(jc, "_folders_hidden", lambda: True)
    assert harness.run_action(page, "batch", ctx, {"folder": str(folder)})["__toast__"]["level"] == "error"


def test_keep_loaded_off_unloads_after_a_cancel_or_an_error(page, engine, tmp_path, monkeypatch):
    folder = tmp_path / "set"
    folder.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8)).save(folder / f"{index}.png")
    ctx = harness.fake_ctx(page)
    engine.gate.clear()
    harness.run_action(page, "batch", ctx, {"folder": str(folder), "keep_loaded": False})
    harness.run_action(page, "__cancel__", ctx, task="batch")
    engine.gate.set()
    done = harness.wait_task(page, ctx, "batch")
    assert "Cancelled." in done["__outputs__"]["log"] and not engine.is_loaded()
    assert done["__outputs__"]["status"] == {"text": "⚪ Weights present, model not loaded"}

    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(engine, "generate", fail)
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    harness.run_action(page, "caption", ctx, {"image": files.add_image(Image.new("RGB", (8, 8))), "keep_loaded": False})
    harness.wait_task(page, ctx, "caption")
    assert engine.unloads == 2 and not engine.is_loaded()


def test_the_download_runs_before_the_generation_lock_and_can_be_cancelled(page, engine, jc, monkeypatch):
    """The ~17 GB first download needs no GPU: it runs before the task waits for the generation
    lock (a generation can run meanwhile), it reports its phase, and Cancel stops it."""
    downloaded = {"done": False}
    monkeypatch.setattr(jc.jcm, "is_model_downloaded", lambda: downloaded["done"])
    ctx = harness.fake_ctx(page)
    seen = []

    def download(progress_print, check):
        task = page.task(ctx, "load")
        seen.append((task.text, ctx.generation_lock.locked()))
        downloaded["done"] = True

    monkeypatch.setattr(jc.jcm, "ensure_model_downloaded", download)
    with ctx.generation_lock:  # a generation is running: the download does not wait for it
        harness.run_action(page, "load", ctx, {"quant": "bf16 (best quality, ~17 GB VRAM)"})
        assert _wait(lambda: seen)
        assert seen == [("Downloading the model weights (~17 GB, first use only)…", True)] and engine.loaded_quant is None
    done = harness.wait_task(page, ctx, "load")
    assert engine.loaded_quant == "bf16" and done["__toast__"] == {"level": "success", "message": "JoyCaption model loaded"}

    downloaded["done"] = False
    started = threading.Event()

    def slow_download(progress_print, check):
        started.set()
        while True:  # the child process's polling loop
            check()

    monkeypatch.setattr(jc.jcm, "ensure_model_downloaded", slow_download)
    harness.run_action(page, "load", ctx, {"quant": "bf16 (best quality, ~17 GB VRAM)"})
    assert started.wait(5)
    harness.run_action(page, "__cancel__", ctx, task="load")
    done = harness.wait_task(page, ctx, "load")
    assert done["__toast__"] == {"level": "info", "message": "Cancelled"} and engine.loaded_quant == "bf16"


def _wait(predicate, timeout=5.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_a_cancelled_download_stops_its_child_process(jc, tmp_path, monkeypatch):
    """snapshot_download cannot be interrupted: it runs in a child process that Cancel terminates
    (huggingface_hub resumes the partial files next time)."""
    import time

    monkeypatch.setattr(jc.jcm, "_DOWNLOAD_CODE", "import time\ntime.sleep(60)\n")
    polls = []

    def check():
        polls.append(time.monotonic())
        if len(polls) == 2:
            raise jc.pages.TaskCancelled()

    start = time.monotonic()
    with pytest.raises(jc.pages.TaskCancelled):
        jc.jcm._download_in_child(tmp_path / "model", check, lambda line: None)
    assert time.monotonic() - start < 15

    monkeypatch.setattr(jc.jcm, "_DOWNLOAD_CODE", "import sys\nsys.exit('401 Unauthorized')\n")
    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        jc.jcm._download_in_child(tmp_path / "model", lambda: None, lambda line: None)


# endregion


def test_zh_cn_covers_the_page(page):
    port_spec = importlib.util.spec_from_file_location("remi_port_harness", REPO / "tests" / "remi_port_harness.py")
    port = importlib.util.module_from_spec(port_spec)
    port_spec.loader.exec_module(port)
    port.assert_localized(EXT, [], extra=harness.page_strings(page, SCRIPT))


def test_build_prompt_does_not_evaluate_format_specifiers(jc):
    out = jc.jcp.build_prompt(
        "Straightforward",
        "short",
        ["If there is a person/character in the image you must refer to them as {name}."],
        "{0.__class__} {length}",
    )
    assert "{0.__class__} {length}" in out
