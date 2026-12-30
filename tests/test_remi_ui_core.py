"""remi.core: the generation forms, named-value entry points, infotext
parsing, conflict locks and presets."""

import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from remi import ui
from remi.testing import webui_state

# The legacy Gradio txt2img inputs, in their positional order
LEGACY_ARGS = ("prompt", "negative_prompt", "styles", "batch_count", "batch_size", "cfg_scale", "distilled_cfg_scale", "height", "width", "enable_hr", "denoising_strength", "hr_scale", "hr_upscaler", "hr_second_pass_steps", "hr_resize_x", "hr_resize_y", "hr_checkpoint_name", "hr_additional_modules", "hr_sampler_name", "hr_scheduler", "hr_prompt", "hr_negative_prompt", "hr_cfg", "hr_distilled_cfg", "override_settings")
TXT2IMG_LEGACY_DEFAULTS = {
    "prompt": "",
    "negative_prompt": "",
    "styles": [],
    "batch_count": 1,
    "batch_size": 1,
    "cfg_scale": 6.0,
    "distilled_cfg_scale": 3.0,
    "height": 1024,
    "width": 1024,
    "enable_hr": False,
    "denoising_strength": 0.6,
    "hr_scale": 2.0,
    "hr_upscaler": "Latent",
    "hr_second_pass_steps": 32,  # the default UI preset's ("sd") Hires steps
    "hr_resize_x": 0,
    "hr_resize_y": 0,
    "hr_checkpoint_name": "Use same checkpoint",
    "hr_additional_modules": ["Use same choices"],
    "hr_sampler_name": "Use same sampler",
    "hr_scheduler": "Use same scheduler",
    "hr_prompt": "",
    "hr_negative_prompt": "",
    "hr_cfg": 6.0,
    "hr_distilled_cfg": 3.0,
    "override_settings": [],
}


@pytest.fixture
def anima_checkpoint(monkeypatch):
    from modules import sd_models

    monkeypatch.setattr(sd_models.model_data, "forge_loading_parameters", {"checkpoint_info": SimpleNamespace(filename="anima.safetensors")}, raising=False)


def test_the_test_state_keeps_its_styles_file_out_of_the_data_folder():
    """``save_styles`` writes the file (and a ``.bak``): in the data folder, the
    repository root under pytest."""

    from pathlib import Path

    from modules import shared

    with webui_state():
        styles_file = Path(shared.prompt_styles.default_path)
        assert not styles_file.is_relative_to(Path(shared.data_path).resolve()) and not styles_file.is_relative_to(Path(shared.data_path))
        shared.prompt_styles.save_styles()
        assert styles_file.exists()
    assert not styles_file.exists()  # cleaned up with the state


# region Forms


def test_txt2img_form_has_the_legacy_inputs_and_defaults(webui):
    from remi.core.tabs import core_layout

    layout = core_layout("txt2img")
    assert set(layout.names) == {*LEGACY_ARGS, "script"}
    defaults = layout.defaults()
    assert {name: defaults[name] for name in LEGACY_ARGS} == TXT2IMG_LEGACY_DEFAULTS
    assert defaults["script"] == "None"


def test_img2img_and_extras_forms(webui):
    from remi.core.tabs import core_layout

    img2img = core_layout("img2img")
    defaults = img2img.defaults()
    assert defaults["mode"] == "img2img" and defaults["resize_mode"] == "Crop and Resize" and defaults["inpaint_full_res"] == "Only masked"
    args = dict(zip(img2img.names, img2img.values_to_args({"mode": "Inpaint upload", "resize_tab": "Resize by", "inpainting_fill": "latent noise"}), strict=True))
    assert (args["mode"], args["resize_tab"], args["inpainting_fill"], args["resize_mode"], args["inpaint_full_res"]) == (4, 1, 2, 1, 1)
    assert core_layout("extras").defaults() == {"mode": "Single Image", "image": None, "image_batch": [], "input_dir": "", "output_dir": "", "show_extras_results": True, "video_input": ""}


def test_size_bounds_follow_upstream(webui):
    """Upstream's ui.py (be6fa5d4): the txt2img Width / Height go up to
    4096, img2img's stay at 2048; the core actions' layouts agree."""

    from remi.core import forms
    from remi.core.tabs import core_layout

    for tab, maximum in (("txt2img", 4096), ("img2img", 2048)):
        for layout in (core_layout(tab), forms.dimensions_layout(tab)):
            for name in ("width", "height"):
                node = layout.by_name[name]
                assert (node.minimum, node.maximum, node.default) == (64, maximum, 1024), (tab, name)
        assert forms.dimensions_layout(tab).coerce({"width": 8192, "height": 3072}) == {"width": maximum, "height": min(3072, maximum)}
    hires = forms.hires_resolution_layout()
    assert hires.by_name["width"].maximum == hires.by_name["height"].maximum == 4096


@pytest.mark.parametrize("tab", ["txt2img", "img2img", "extras"])
def test_tab_schema_is_strict_json(webui, tab):
    from remi.core.tabs import tab_schema

    schema = tab_schema(tab)
    text = json.dumps(schema, allow_nan=False)
    assert schema["tab"] == tab and schema["core"]["owner"] == "core"
    slots = {node["section"] for node in _walk(schema["core"]["layout"]) if node["type"] == "slot"}
    assert "scripts" in slots
    if tab != "extras":
        assert {"seed", "sampler", "accordions", "cfg"} <= slots
        assert {entry["section"] for entry in schema["scripts"]} - {None} <= slots
        assert "sampler.sampler_name" in schema["conflict_params"]
    assert "NaN" not in text


@pytest.mark.parametrize("tab", ["txt2img", "img2img"])
def test_size_and_accordion_blocks_stack(webui, tab):
    """Width/height (and the swap button) share a row, the batch sliders get
    their own, and the accordions (Hires. fix, script panels) stack."""
    from remi.core.tabs import tab_schema

    blocks = tab_schema(tab)["core"]["layout"]["children"]

    def holding(names):
        return next(block for block in blocks if names <= {node.get("name") for node in _walk(block)})

    def row_of(block, name):
        return next(node for node in _walk(block) if node["type"] == "row" and name in {child.get("name") for child in node["children"]})

    size = holding({"width", "batch_count"})
    assert size["type"] == "column"
    assert row_of(size, "width") is row_of(size, "height") is not row_of(size, "batch_count")
    assert row_of(size, "batch_count") is row_of(size, "batch_size")
    accordions = next(block for block in blocks if any(node.get("section") == "accordions" for node in _walk(block) if node["type"] == "slot"))
    assert accordions["type"] == "column"


def test_categories_follow_the_user_order(webui):
    from remi.core.forms import txt2img_form

    webui.opts.data["ui_reorder_list"] = ["seed", "prompt"]
    try:
        first = list(txt2img_form().items)
        assert first[0].type == "slot" and first[0].section == "seed"
    finally:
        webui.opts.data["ui_reorder_list"] = []


def test_prompt_slots_place_scripts_around_the_prompts():
    """Section "prompt" scripts render below the prompts; a script whose
    ``slot`` is "prompt_before" renders above the main prompt, its arguments
    staying in the prompt category."""
    from modules import scripts
    from remi.core.tabs import tab_schema

    class Above(scripts.Script):
        section, slot = "prompt", "prompt_before"

        def title(self):
            return "Above"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def params(self, is_img2img):
            return ui.Text("text", "", label="Above")

    class Below(Above):
        slot = None

        def title(self):
            return "Below"

    with webui_state(script_classes=[Above, Below]) as state:
        for tab in ("txt2img", "img2img"):
            schema = tab_schema(tab)
            entries = {entry["id"]: entry["section"] for entry in schema["scripts"]}
            assert entries["above"] == "prompt_before" and entries["below"] == "prompt"
            group = next(block for block in schema["core"]["layout"]["children"] if any(node.get("name") == "prompt" for node in _walk(block)))
            order = [node.get("section") or node.get("name") for node in group["children"]]
            assert order == ["prompt_before", "prompt", "negative_prompt", "styles", "prompt"]
        # Both are in the prompt category: their arguments come first, in sorting order
        assert [script.title() for script in state.txt2img.slot_order()[:2]] == ["Above", "Below"]

    with webui_state():
        group = next(block for block in tab_schema("txt2img")["core"]["layout"]["children"] if any(node.get("name") == "prompt" for node in _walk(block)))
        assert [node["type"] for node in group["children"]] == ["text", "text", "multichoice"]  # no empty slots


def _walk(node):
    yield node
    for child in node.get("children", []):
        yield from _walk(child)
    if "enable" in node:
        yield node["enable"]


# endregion

# region Entry points


def test_named_txt2img_builds_the_processing_of_the_legacy_defaults(webui):
    from modules import txt2img

    p = txt2img.prepare_txt2img({"prompt": "cat", "enable_hr": True, "hr_scale": 1.5, "hr_sampler_name": "Use same sampler"}, {"seed": {"seed": 3}})
    legacy_values = {**TXT2IMG_LEGACY_DEFAULTS, "prompt": "cat", "enable_hr": True, "hr_scale": 1.5}
    q = txt2img.txt2img_processing(legacy_values, p.script_args)
    for key in vars(p):
        if not key.startswith("_"):
            assert repr(getattr(p, key)) == repr(getattr(q, key)) or key == "script_args_value", key
    # Assigning script_args runs the scripts' setup (the Seed script sets p.seed)
    assert p.hr_sampler_name is None and p.enable_hr and p.seed == 3
    assert p.script_args[webui.txt2img.by_id["seed"].args_from] == 3


def test_entry_points_reject_bad_values_with_every_error(webui):
    from modules import txt2img

    with pytest.raises(ui.ValidationError) as caught:
        txt2img.prepare_txt2img({"width": "wide", "cfg_scale": float("inf"), "script": "Ghost"}, {"seed": {"seed": None}})
    assert {(error["owner"], error["param"]) for error in caught.value.to_json()["errors"]} == {("core", "width"), ("core", "cfg_scale"), ("core", "script"), ("seed", "seed")}


@pytest.mark.parametrize("tab", ["txt2img", "img2img"])
def test_override_settings_are_setting_value_pairs(webui, tab):
    """An item without "key: value" (an API client's ``override_settings_texts``, an imported
    job) passed and failed the job when it ran (``create_override_settings_dict`` splits on
    the colon): it is refused with the other values."""
    from remi.core.tabs import core_layout

    layout = core_layout(tab)
    assert layout.coerce({"override_settings": ["Clip skip: 2", "VAE/TE: []"]})["override_settings"] == ["Clip skip: 2", "VAE/TE: []"]
    for bad in ("Clip skip 2", ": 2"):
        with pytest.raises(ui.ValidationError) as caught:
            layout.coerce({"override_settings": ["Clip skip: 2", bad]})
        (error,) = caught.value.to_json()["errors"]
        assert error["param"] == "override_settings" and error["template"] == '{{value}} is not a "setting: value" pair' and error["params"] == {"value": repr(bad)}


def test_selected_script_is_checked_when_core_values_fail(webui):
    from modules import scripts
    from remi.core.tabs import processing_args

    class Picky(scripts.Script):
        def title(self):
            return "Picky"

        def params(self, is_img2img):
            return ui.Slider("loops", 1, 8, 2, 1)

    with webui_state(script_classes=[Picky]):
        with pytest.raises(ui.ValidationError) as caught:
            processing_args("txt2img", {"width": "wide", "script": "Picky"}, {"picky": {"loops": "many"}})
        assert {(error["owner"], error["param"]) for error in caught.value.to_json()["errors"]} == {("core", "width"), ("picky", "loops")}


def test_a_job_keeps_only_the_values_it_carries(tmp_path):
    """``submit=False`` params and tool inputs are for actions: the SPA never
    sends them with a job, and the server drops them when an API client does
    (after checking them), so a reused job does not bring them back."""

    from modules import scripts
    from remi.server.testing import server_app

    class Noted(scripts.Script):
        def title(self):
            return "Noted"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def params(self, is_img2img):
            return ui.Group(ui.Toggle("on", True), ui.Text("notes", "", submit=False), ui.Text("draft", "", arg=False))

    with webui_state(script_classes=[Noted]), server_app(tmp_path) as server:
        client = server.client
        assert client.post("/api/v2/queue/pause").status_code == 200
        sent = {"tab": "txt2img", "core": {"prompt": "fox"}, "scripts": {"noted": {"on": False, "notes": "x", "draft": "y"}}}
        created = client.post("/api/v2/jobs", json=sent)
        assert created.status_code == 201, created.text
        job_id = created.json()["job_id"]
        assert client.get(f"/api/v2/jobs/{job_id}").json()["scripts"] == {"noted": {"on": False}}
        edited = client.put(f"/api/v2/jobs/{job_id}/params", json={"core": {"prompt": "fox"}, "scripts": {"noted": {"notes": "z"}}})
        assert edited.status_code == 200 and edited.json()["scripts"] == {"noted": {}}
        refused = client.post("/api/v2/jobs", json={**sent, "scripts": {"noted": {"notes": ["x"]}}})
        assert refused.status_code == 422 and refused.json()["errors"][0]["param"] == "notes"
        assert client.delete(f"/api/v2/jobs/{job_id}").status_code == 204  # not left in /internal/pending-tasks


@pytest.mark.parametrize("tab", ["txt2img", "img2img", "extras"])
def test_badly_shaped_request_bodies_are_validation_errors(webui, tab):
    from remi.core.tabs import processing_args

    for core, scripts in (("abc", None), ([1], {}), ({}, "abc"), ({}, {"seed": "x"}), ({1: 2}, None)):
        with pytest.raises(ui.ValidationError):
            processing_args(tab, core, scripts)


def test_an_upload_the_mode_does_not_read_is_left_alone(webui):
    """A canvas layer of another mode (the sketch while inpainting with a painted
    mask, say) may hold an id whose upload is gone: it is not read, so it must
    not fail the job. The layers the mode reads are still checked."""

    from remi.core.tabs import processing_args

    def resolve(node, upload_id):
        if upload_id == "stale":
            raise ui.ParamError(ui.Sentence("unknown upload {{id}}", id=repr(upload_id)))
        return upload_id

    ctx = ui.Context(resolve_upload=resolve)
    core, _ = processing_args("img2img", {"mode": "Inpaint", "init_img": "img", "mask": "mask", "sketch": "stale", "mask_upload": "stale", "batch_upload": ["stale"]}, {}, ctx)
    assert (core["init_img"], core["mask"], core["sketch"], core["mask_upload"], core["batch_upload"]) == ("img", "mask", None, None, [])
    core, _ = processing_args("img2img", {"mode": "Batch", "batch_source": "upload", "init_img": "stale", "batch_upload": ["img"]}, {}, ctx)
    assert core["init_img"] is None and core["batch_upload"] == ["img"]
    core, _ = processing_args("extras", {"mode": "Batch Process", "image": "stale", "image_batch": ["img"]}, {}, ctx)
    assert core["image"] is None and core["image_batch"] == ["img"]
    for tab, values, param in (
        ("img2img", {"mode": "Sketch", "init_img": "img", "sketch": "stale"}, "sketch"),
        ("img2img", {"mode": "Inpaint upload", "init_img": "img", "mask_upload": "stale"}, "mask_upload"),
        ("extras", {"mode": "Single Image", "image": "stale"}, "image"),
    ):
        with pytest.raises(ui.ValidationError) as caught:
            processing_args(tab, values, {}, ctx)
        assert [error["param"] for error in caught.value.to_json()["errors"]] == [param]


def test_named_img2img_resolves_uploads_and_mode(webui, anima_checkpoint):
    from modules import img2img
    from remi.core import JobContext

    image = Image.new("RGBA", (64, 64), (10, 20, 30, 255))
    mask = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    mask.paste((255, 255, 255, 255), (0, 0, 32, 64))
    uploads = {"img": image, "mask": mask}
    job = JobContext(user="me", resolve_upload=lambda node, upload_id: uploads[upload_id], extra={"remi_job": 1})
    p, batch = img2img.prepare_img2img({"mode": "Inpaint", "init_img": "img", "mask": "mask", "width": 512}, {}, job)
    assert not batch["is_batch"] and p.user == "me" and p.remi_job == 1 and p.width == 512
    assert p.init_images[0].size == (64, 64)
    assert p.image_mask.getpixel((0, 0))[0] == 255 and p.image_mask.getpixel((63, 0))[0] == 0
    with pytest.raises(ui.ValidationError):
        img2img.prepare_img2img({"mode": "Painting"}, {}, job)


def test_img2img_masks_and_required_images(webui, anima_checkpoint):
    from modules import img2img
    from remi.core import JobContext

    image = Image.new("RGB", (64, 64), (10, 20, 30))
    # An uploaded white-on-black L mask: read by luminance though the form opens it as RGBA
    plain = Image.new("L", (64, 64), 0)
    plain.paste(255, (32, 0, 64, 64))
    uploads = {"img": image, "plain": plain}
    job = JobContext(resolve_upload=lambda node, upload_id: uploads[upload_id])
    p, _batch = img2img.prepare_img2img({"mode": "Inpaint upload", "init_img": "img", "mask_upload": "plain"}, {}, job)
    assert p.image_mask.getpixel((40, 10))[0] == 255 and p.image_mask.getpixel((10, 10))[0] == 0

    def errors(core):
        with pytest.raises(ui.ValidationError) as caught:
            img2img.prepare_img2img(core, {}, job)
        return {(error["param"], error["message"]) for error in caught.value.to_json()["errors"]}

    assert errors({"mode": "Inpaint", "init_img": "img"}) == {("mask", "paint a mask over the image")}
    assert errors({"mode": "Inpaint upload", "init_img": "img", "mask": "plain"}) == {("mask_upload", "a mask image is required")}
    assert errors({"mode": "Inpaint sketch"}) == {("init_img", "an image is required"), ("sketch", "paint the area to inpaint")}
    assert errors({"mode": "img2img"}) == {("init_img", "an image is required")}
    assert errors({"mode": "Batch"}) == {("batch_upload", "upload the images to process")}


def test_inputs_that_read_server_paths_are_refused_with_hidden_dirs(webui, monkeypatch, tmp_path):
    """--hide-ui-dir-config hides the directory and video inputs; a request that still names a
    path on the server (the API, a replayed job) is refused before it runs. The upstream runners
    assert this for directories, but Extras opened any video path."""

    from modules import shared
    from remi.core import forms
    from remi.core.tabs import processing_args

    def errors(tab, values):
        return {(problem.param, problem.message) for problem in forms.check_core(tab, values)}

    refused = "paths on the server are disabled (--hide-ui-dir-config)"
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", True)
    assert errors("extras", {"mode": "Single Video", "video_input": "/private/clip.mp4"}) == {("video_input", refused)}
    assert errors("extras", {"mode": "Batch from Directory", "input_dir": "/srv/images"}) == {("input_dir", refused)}
    assert errors("extras", {"mode": "Batch from Directory", "input_dir": ""}) == {("input_dir", refused)}  # not also "required"
    assert errors("img2img", {"mode": "Batch", "batch_source": "from dir", "batch_input_dir": "/srv/images"}) == {("batch_input_dir", refused)}
    assert errors("img2img", {"mode": "Batch", "batch_source": "from dir", "batch_input_dir": ""}) == {("batch_input_dir", refused)}  # not also "required"
    assert errors("img2img", {"mode": "Batch", "batch_source": "upload", "batch_upload": ["id"]}) == set()
    assert errors("extras", {"mode": "Single Image", "image": "id"}) == set()
    with pytest.raises(ui.ValidationError) as caught:
        processing_args("extras", {"mode": "Single Video", "video_input": "/private/clip.mp4"}, {})
    assert {(error["param"], error["message"]) for error in caught.value.to_json()["errors"]} == {("video_input", refused)}
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", False)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    assert errors("extras", {"mode": "Single Video", "video_input": str(clip)}) == set()


def test_the_extras_video_clip_must_be_a_file_on_the_server(webui, monkeypatch, tmp_path):
    """The clip goes to ``av.open`` and ``ffmpeg -i``, which read a URL or a protocol prefix
    (``http:``, ``concat:``, ``subfile,``...) as one: the server would fetch from its own
    network. Only an existing regular file is taken (a Windows drive letter is a path)."""

    import os

    from modules import shared
    from remi.core import forms
    from remi.core.tabs import processing_args

    def errors(value):
        return [(problem.param, problem.message, getattr(problem.message, "template", None)) for problem in forms.check_core("extras", {"mode": "Single Video", "video_input": value})]

    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", False)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    (tmp_path / "link.mp4").symlink_to(clip)
    for value in (str(clip), str(tmp_path / "link.mp4"), str(tmp_path / "sub" / ".." / "clip.mp4")):
        (tmp_path / "sub").mkdir(exist_ok=True)
        assert errors(value) == [], value
    not_a_path = forms.VIDEO_CLIP_NOT_A_PATH
    urls = ("http://169.254.169.254/latest/meta-data", "https://example.com/a.mp4", "file:" + str(clip), "concat:" + str(clip) + "|" + str(clip), "subfile,,start,0,end,1,,:" + str(clip), "rtmp://cam", "clip12:30.mp4", ":clip.mp4", "data:video/mp4;base64,AAAA")
    for value in urls:
        assert errors(value) == [("video_input", not_a_path, None)], value
    special = [str(tmp_path / "pipe")] if hasattr(os, "mkfifo") else []  # no FIFOs on Windows
    if special:
        os.mkfifo(special[0])
    for value in (str(tmp_path / "missing.mp4"), str(tmp_path), "/dev/zero", *special, "C:\\videos\\clip.mp4", "x\0y"):
        assert errors(value) == [("video_input", f"{value} is not a file on the server", "{{path}} is not a file on the server")], value
    assert errors("") == [("video_input", "a video file is required", None)]
    if sys.platform != "win32":  # on Windows "a:b.mp4" names a stream of the file "a", not a file
        assert errors(str(tmp_path / "a:b.mp4")) != [("video_input", not_a_path, None)]  # an absolute path is never a protocol
    with pytest.raises(ui.ValidationError) as caught:
        processing_args("extras", {"mode": "Single Video", "video_input": "http://127.0.0.1:8080/"}, {})
    assert [(error["param"], error["message"]) for error in caught.value.to_json()["errors"]] == [("video_input", not_a_path)]


def test_extras_tabs_say_why_their_path_inputs_are_gone_with_hidden_dirs(webui, monkeypatch):
    """The tabs stay (the mode is an index), so without a note Single Video was an empty tab."""

    from modules import shared
    from remi.core.tabs import tab_schema

    def notes(schema):
        def walk(node):
            if node.get("type") == "tab":
                yield node["value"], [child.get("text") for child in node.get("children", []) if child.get("type") == "markdown"]
            for child in node.get("children", []):
                yield from walk(child)

        return dict(walk(schema["core"]["layout"]))

    note = "Disabled when launched with --hide-ui-dir-config."
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", True)
    hidden = notes(tab_schema("extras"))
    assert note in hidden["Batch from Directory"] and note in hidden["Single Video"]
    assert note not in hidden["Single Image"]
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", False)
    assert all(note not in texts for texts in notes(tab_schema("extras")).values())


def test_the_client_check_gives_the_reason_a_hidden_path_input_is_refused(webui, monkeypatch):
    """The client checks ``core.required`` before submitting: with --hide-ui-dir-config the
    Extras directory and video inputs are hidden, so "an input directory is required" asked for
    a field the user cannot see. The check says why instead."""

    from modules import shared
    from remi.core import forms

    def messages():
        return {entry["param"]: entry["message"] for entry in forms.required_inputs("extras")}

    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", True)
    assert messages()["input_dir"] == messages()["video_input"] == forms.SERVER_PATHS_REFUSED
    assert messages()["image"] == "an image is required"
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", False)
    assert messages()["input_dir"] == "an input directory is required"


def test_the_tab_schema_lists_the_required_inputs(webui):
    """``core.required``: what the client checks before submitting, the same
    rules the server applies (an empty required input never reaches POST /jobs)."""

    from remi.core import forms
    from remi.core.tabs import tab_schema

    for tab in ("img2img", "extras"):
        schema = tab_schema(tab)
        required = schema["core"]["required"]
        assert required == forms.required_inputs(tab) and required
        names = set(forms.core_layout(tab).by_name)
        for entry in required:
            assert entry["param"] in names and ui.conditions.references(entry["when"]) <= names
    assert tab_schema("txt2img")["core"]["required"] == []
    img2img = {entry["param"]: entry for entry in tab_schema("img2img")["core"]["required"]}
    assert ui.evaluate(img2img["init_img"]["when"], {"mode": "Inpaint"}) and not ui.evaluate(img2img["init_img"]["when"], {"mode": "Batch"})
    # blank strings and empty lists are empty, as the client sees them
    assert {problem.param for problem in forms.check_core("extras", {"mode": "Batch from Directory", "input_dir": "  "})} == {"input_dir"}
    assert forms.check_core("extras", {"mode": "Single Image", "image": "abc"}) == []
    # a batch from a directory needs the directory (an empty one ran and "completed" with no image)
    from_dir = {"mode": "Batch", "batch_source": "from dir", "batch_input_dir": " "}
    assert {problem.param for problem in forms.check_core("img2img", from_dir)} == {"batch_input_dir"}
    assert forms.check_core("img2img", {**from_dir, "batch_input_dir": "/srv/in"}) == []
    assert forms.check_core("img2img", {**from_dir, "batch_source": "upload", "batch_upload": ["id"]}) == []


def test_compose_inputs_matches_each_legacy_mode():
    from modules.img2img import compose_inputs

    base = Image.new("RGBA", (100, 100), (0, 0, 255, 255))
    sketch = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    sketch.paste((255, 0, 0, 255), (40, 40, 60, 60))
    drawn = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    drawn.paste((255, 255, 255, 200), (0, 0, 50, 100))
    uploaded = Image.new("RGBA", (100, 100), (0, 0, 0, 255))
    uploaded.paste((255, 255, 255, 255), (50, 0, 100, 100))

    image, mask = compose_inputs(0, base, sketch, drawn)
    assert image.getpixel((50, 50)) == (0, 0, 255, 255) and mask is None
    image, mask = compose_inputs(1, base, sketch, None)
    assert image.getpixel((50, 50)) == (255, 0, 0, 255) and mask is None
    image, mask = compose_inputs(2, base, None, drawn)
    assert mask.getpixel((10, 10))[0] == 255 and mask.getpixel((90, 10))[0] == 0
    image, mask = compose_inputs(3, base, sketch, None)
    assert image.getpixel((50, 50))[:3] == (255, 0, 0)
    assert mask.getpixel((50, 50))[0] == 255 and mask.getpixel((39, 50))[0] == 255 and mask.getpixel((10, 10))[0] == 0  # dilated
    image, mask = compose_inputs(4, base, None, uploaded)
    assert mask.getpixel((75, 50))[0] == 255 and mask.getpixel((25, 50))[0] == 0
    assert compose_inputs(5, None, None, None) == (None, None)


def test_core_actions(webui):
    from remi.core.actions import core_actions

    ctx = ui.ActionContext(tab="txt2img")
    assert ui.call_action(core_actions, "swap_dimensions", ctx, {"width": 832, "height": 1216}) == {"width": {"value": 1216}, "height": {"value": 832}}
    patch = ui.call_action(core_actions, "hr_resolution", ctx, {"enable_hr": True, "width": 832, "height": 1216, "hr_scale": 1.5})
    # Structured, translatable text (no HTML): the SPA fills the catalog's placeholders
    assert patch["__outputs__"]["hr_final_resolution"] == {"text": "from {{from}} to {{to}}", "params": {"from": "832×1216", "to": "1280×1856"}}
    assert ui.call_action(core_actions, "hr_resolution", ctx, {"enable_hr": False})["__outputs__"]["hr_final_resolution"] == ""
    # Missing values are the form's defaults; bad ones are rejected
    assert ui.call_action(core_actions, "swap_dimensions", ctx, {"width": 512}) == {"width": {"value": 1024}, "height": {"value": 512}}
    for action, values in (("swap_dimensions", {"width": None}), ("hr_resolution", {"hr_scale": "big"})):
        with pytest.raises(ui.ValidationError):
            ui.call_action(core_actions, action, ctx, values)
    with pytest.raises(ui.ValidationError):
        ui.call_action(core_actions, "__preset__", ctx, {})
    # an unknown Anima preset is refused, not replaced by the safe default
    with pytest.raises(ui.ValidationError) as caught:
        ui.call_action(core_actions, "__preset__", ui.ActionContext(tab="txt2img", extra={"label": "No such preset"}), {})
    [error] = caught.value.to_json()["errors"]
    assert (error["owner"], error["param"], error["template"]) == ("core", "label", "unknown Anima preset {{label}}")
    from modules.anima_presets import SAFE_BASE_AESTHETIC_LABEL

    assert ui.call_action(core_actions, "__preset__", ui.ActionContext(tab="txt2img", extra={"label": SAFE_BASE_AESTHETIC_LABEL}), {})

    # Amendment 3: __advice__ and __conflicts__ stay non-GPU and non-timed
    specs = ui.actions_of(core_actions)
    assert specs["__advice__"].gpu is False and specs["__advice__"].timeout is None
    assert specs["__conflicts__"].gpu is False and specs["__conflicts__"].timeout is None

    # tab_schema exposes advice and advice_params on txt2img / img2img
    from remi.core.tabs import tab_schema

    t2i = tab_schema("txt2img")
    assert isinstance(t2i["advice"], list)
    assert {"core.prompt", "core.cfg_scale", "sampler.steps"} <= set(t2i["advice_params"])


# endregion

# region Infotext


def _write_infotext(prompt, negative, params):
    """An infotext as processing.create_infotext writes one."""

    from modules.infotext_utils import quote

    return f"{prompt}\nNegative prompt: {negative}\n" + ", ".join(f"{key}: {quote(value)}" for key, value in params.items())


def test_infotext_round_trip(webui):
    from remi.core.infotext import parse_infotext

    text = _write_infotext(
        "a cat, (sitting:1.2)",
        "blurry",
        {
            "Steps": 30,
            "Sampler": "Euler",
            "Schedule type": "Simple",
            "CFG scale": 4.5,
            "Seed": 1234,
            "Size": "832x1216",
            "Denoising strength": 0.35,
            "Hires upscale": 1.5,
            "Hires upscaler": "Latent",
            "Hires steps": 12,
            "Variation seed": 99,
            "Variation seed strength": 0.25,
            "Refiner switch at": 0.8,
            "Clip skip": 2,
            "Emphasis": "No norm",
        },
    )
    result = parse_infotext(text, "txt2img")
    json.dumps(result, allow_nan=False)
    core, scripts = result["core"], result["scripts"]
    assert core["prompt"] == "a cat, (sitting:1.2)" and core["negative_prompt"] == "blurry"
    assert (core["width"], core["height"], core["cfg_scale"]) == (832, 1216, 4.5)
    assert core["enable_hr"] is True and core["hr_scale"] == 1.5 and core["hr_second_pass_steps"] == 12 and core["denoising_strength"] == 0.35
    assert scripts["seed"] == {"seed": 1234, "subseed_show": True, "subseed": 99, "subseed_strength": 0.25}
    assert scripts["sampler"] == {"steps": 30, "sampler_name": "Euler", "scheduler": "Simple"}
    assert scripts["refiner"]["switch_at"] == 0.8 and scripts["refiner"]["enable"] is False
    # Settings no param reads become override settings (Clip skip is never pasted)
    assert core["override_settings"] == ["Emphasis: No norm"]
    assert result["params"]["Steps"] == "30" and result["problems"] == []

    # The parsed values validate and produce the same infotext keys again
    from remi.core.tabs import processing_args

    core_args, script_args = processing_args("txt2img", dict(core), scripts)
    assert core_args["width"] == 832 and script_args[webui.txt2img.by_id["seed"].args_from] == 1234


def test_infotext_for_img2img_and_both_tabs(webui):
    from remi.core.infotext import parse_infotext

    text = _write_infotext("dog", "", {"Steps": 20, "Sampler": "Euler", "Mask blur": 8, "Mask mode": "Inpaint not masked", "Masked content": "fill", "Inpaint area": "Only masked", "Masked area padding": 64, "Denoising strength": 0.5})
    result = parse_infotext(text, "img2img")
    assert {key: result["core"][key] for key in ("mask_blur", "inpainting_mask_invert", "inpainting_fill", "inpaint_full_res", "inpaint_full_res_padding", "denoising_strength")} == {"mask_blur": 8, "inpainting_mask_invert": "Inpaint not masked", "inpainting_fill": "fill", "inpaint_full_res": "Only masked", "inpaint_full_res_padding": 64, "denoising_strength": 0.5}
    # Without a tab, the img2img-only keys select img2img
    detected = parse_infotext(text)
    assert detected["tab"] == "img2img" and detected["core"]["mask_blur"] == 8 and detected["scripts"]["sampler"]["steps"] == 20
    hires = _write_infotext("dog", "", {"Steps": 20, "Denoising strength": 0.5, "Hires upscale": 2})
    assert parse_infotext(hires)["tab"] == "txt2img" and parse_infotext(hires)["core"]["enable_hr"] is True
    assert parse_infotext(_write_infotext("dog", "", {"Steps": 20, "Sampler": "Euler", "Denoising strength": 0.5}))["tab"] == "img2img"
    assert parse_infotext("cat\nSteps: 20")["tab"] == "txt2img"


def test_infotext_pasted_callbacks_run(webui, monkeypatch):
    from modules import script_callbacks
    from remi.core.infotext import parse_infotext

    def rewrite(text, params):
        params["Seed"] = "77"

    monkeypatch.setattr(script_callbacks, "infotext_pasted_callback", lambda text, params: rewrite(text, params))
    assert parse_infotext("x\nSteps: 20, Sampler: Euler, Seed: 1", "txt2img")["scripts"]["seed"]["seed"] == 77


# endregion

# region Conflicts


def test_resolve_conflict_locks_mirrors_the_panels():
    from modules import anima_feature_conflicts as conflicts

    locks = conflicts.resolve_conflict_locks(
        {
            conflicts.ROLE_SAMPLER: "Anima Flow Euler",
            conflicts.ROLE_SCHEDULER: "Beta",
            conflicts.ROLE_DYNAMIC_SHIFT: True,
            conflicts.ROLE_GUIDANCE_MODE: "APG",
            conflicts.ROLE_MOMENTUM: True,
            conflicts.ROLE_DCW: False,
        },
        selected=conflicts.ROLE_MOMENTUM,
    )
    assert locks.values[conflicts.ROLE_GUIDANCE_MODE] == conflicts.STANDARD_GUIDANCE and locks.values[conflicts.ROLE_MOMENTUM] is True
    assert locks.choices[conflicts.ROLE_GUIDANCE_MODE] == (conflicts.STANDARD_GUIDANCE,)
    assert locks.values[conflicts.ROLE_DYNAMIC_SHIFT] is False and locks.enabled[conflicts.ROLE_SCHEDULER] is False
    assert any("Dynamic Shift disabled" in message for message in locks.messages)

    # Without the guidance roles only the present rules apply
    locks = conflicts.resolve_conflict_locks({conflicts.ROLE_SAMPLER: "Euler", conflicts.ROLE_SCHEDULER: "Karras", conflicts.ROLE_DYNAMIC_SHIFT: True}, selected=conflicts.ROLE_SCHEDULER)
    assert locks.values == {conflicts.ROLE_SCHEDULER: "Karras", conflicts.ROLE_DYNAMIC_SHIFT: False}

    locks = conflicts.resolve_conflict_locks({conflicts.ROLE_FREEFUSE: True, conflicts.ROLE_REFINER: True, conflicts.ROLE_REFINER_CHECKPOINT: "low.safetensors"}, selected=conflicts.ROLE_REFINER)
    assert locks.values == {conflicts.ROLE_FREEFUSE: False, conflicts.ROLE_REFINER: True, conflicts.ROLE_REFINER_CHECKPOINT: "low.safetensors"}
    assert locks.enabled[conflicts.ROLE_FREEFUSE] is False
    assert conflicts.resolve_conflict_locks({}) == conflicts.ConflictLocks()
    assert conflicts.exclusive_group_order(conflicts.SPATIAL_GROUP, ["artist", "custom", "freefuse"]) == ("freefuse", "artist", "custom")


def _anima_layouts():
    """Layouts of ported Anima panels as they declare their params."""

    from modules.anima_feature_conflicts import SPATIAL_GROUP

    return {
        "anima_guidance": ui.ScriptLayout(
            ui.Group(
                ui.Choice("mode", ["Standard / preserve existing", "APG", "FDG (experimental)"], preset="guidance.mode"),
                ui.Toggle("momentum", preset="guidance.momentum_enabled"),
                ui.Toggle("dcw", preset="guidance.dcw_enabled"),
            ),
            owner="anima_guidance",
        ),
        "anima_freefuse": ui.ScriptLayout(ui.Section("FreeFuse", enable=ui.Toggle("enable", preset="freefuse.enabled"), exclusive=(SPATIAL_GROUP, "freefuse")), owner="anima_freefuse"),
        "anima_regional": ui.ScriptLayout(ui.Section("Regional", enable=ui.Toggle("enable", preset="regional.enabled"), exclusive=(SPATIAL_GROUP, "regional")), owner="anima_regional"),
        "artist_mixer": ui.ScriptLayout(ui.Group(ui.Toggle("enable", preset="artist.enabled", exclusive=(SPATIAL_GROUP, "artist")), ui.Choice("optimization", ["平衡", "Quality"], preset=("artist.optimization", "平衡"))), owner="artist_mixer"),
    }


def _tab_layouts(webui):
    from remi.core.tabs import core_layout

    layouts = {"core": core_layout("txt2img")}
    layouts.update({script.script_id: script.layout for script in webui.txt2img.scripts})
    layouts.update(_anima_layouts())
    return layouts


def test_conflict_patch(webui):
    from remi.core.conflicts import conflict_patch

    layouts = _tab_layouts(webui)
    values = {
        "sampler": {"sampler_name": "Euler"},
        "anima_guidance": {"mode": "APG", "momentum": True},
        "anima_freefuse": {"enable": True},
        "anima_regional": {"enable": True},
        "refiner": {"enable": True, "checkpoint": "None"},
    }
    patch = conflict_patch("txt2img", values, "anima_regional.enable", layouts=layouts)
    assert patch["anima_regional.enable"] == {"value": True, "enabled": True}
    assert patch["anima_freefuse.enable"] == {"value": False, "enabled": False}
    assert patch["artist_mixer.enable"] == {"value": False, "enabled": False}
    # The newest switch wins: Momentum was not the last change, so APG stays
    assert patch["anima_guidance.momentum"]["value"] is False
    assert patch["anima_guidance.mode"]["value"] == "APG"
    # a catalog message: its prefix translates, the notes (the runtime's rule texts) are its parameter
    assert patch["__toast__"]["message"]["text"] == "Compatibility: {{notes}}"
    assert "Momentum disabled" in patch["__toast__"]["message"]["params"]["notes"]
    # Regional won the group, so FreeFuse (now off) no longer clears the Refiner
    assert patch["refiner.enable"] == {"value": True, "enabled": True}
    assert patch["refiner.checkpoint"] == {"value": "None", "enabled": True}
    assert "Refiner cleared" not in patch["__toast__"]["message"]["params"]["notes"]

    patch = conflict_patch("txt2img", {**values, "anima_regional": {"enable": False}}, "anima_guidance.momentum", layouts=layouts)
    assert patch["anima_guidance.mode"]["value"] == "Standard / preserve existing" and patch["anima_guidance.momentum"]["value"] is True
    assert patch["anima_freefuse.enable"] == {"value": True, "enabled": True} and patch["anima_regional.enable"]["enabled"] is False
    # FreeFuse (on) wins over a Refiner switched on without a checkpoint, and locks it
    assert patch["refiner.enable"] == {"value": False, "enabled": False}
    assert patch["refiner.checkpoint"] == {"value": "None", "enabled": False}
    assert "Refiner cleared" in patch["__toast__"]["message"]["params"]["notes"]


def test_applying_a_recipe_patches_its_own_values_and_what_the_conflicts_change(webui, monkeypatch):
    """The apply response's ``patch`` is what the form must write: the recipe's
    values and the controls the conflict rules actually change, never the
    rules' whole state (each entry the SPA writes counts as applied and
    overwrites what the user changed meanwhile)."""

    from modules.anima_feature_conflicts import PID_HIRES_GROUP
    from remi.core import conflicts
    from remi.recipes import Recipe, apply_recipe

    layouts = _tab_layouts(webui)
    layouts["pid"] = ui.ScriptLayout(ui.Section("PiD", enable=ui.Toggle("enable", False, preset="pid.enabled", exclusive=(PID_HIRES_GROUP, "pid"))), owner="pid")
    monkeypatch.setattr(conflicts, "_layouts", lambda tab: layouts)
    form_core = {"prompt": "x", "enable_hr": False, "hr_scale": 2.0}
    form_scripts = {
        "pid": {"enable": True},
        "sampler": {"sampler_name": "Euler", "steps": 20},
        "anima_guidance": {"mode": "APG", "momentum": False, "dcw": False},
        "anima_freefuse": {"enable": False},
        "refiner": {"enable": False, "checkpoint": "None"},
    }

    unrelated = Recipe(id="r1", name="scale", tab="txt2img", core_patch={"hr_scale": 1.5})
    applied = apply_recipe(unrelated, tab="txt2img", core=form_core, scripts=form_scripts, active_capabilities=[])
    assert {key for key in applied["patch"] if not key.startswith("__")} == {"core.hr_scale"}
    assert applied["core"]["hr_scale"] == 1.5 and applied["scripts"]["pid"] == {"enable": True}

    hires = Recipe(id="r2", name="hires", tab="txt2img", core_patch={"enable_hr": True})
    applied = apply_recipe(hires, tab="txt2img", core=form_core, scripts=form_scripts, active_capabilities=[])
    patch = {key: entry for key, entry in applied["patch"].items() if not key.startswith("__")}
    assert all("." in key for key in patch)  # core targets carry their owner
    assert patch["core.enable_hr"] == {"value": True}
    assert set(patch) <= {"core.enable_hr", "pid.enable"}
    assert applied["core"]["enable_hr"] is True

    # a draft value in another spelling ("true" for True) is the value the rules read: no change
    drafted = {**form_scripts, "pid": {"enable": "true"}}
    applied = apply_recipe(unrelated, tab="txt2img", core=form_core, scripts=drafted, active_capabilities=[])
    assert {key for key in applied["patch"] if not key.startswith("__")} == {"core.hr_scale"}
    assert applied["scripts"]["pid"] == {"enable": "true"}
    # one the rules really change still joins the patch (PiD and Hires. fix exclude each other)
    pid = Recipe(id="r3", name="pid", tab="txt2img", scripts_patch={"pid": {"enable": True}})
    applied = apply_recipe(pid, tab="txt2img", core={**form_core, "enable_hr": "true"}, scripts={**form_scripts, "pid": {"enable": False}}, active_capabilities=[])
    assert applied["patch"]["pid.enable"] == {"value": True} and applied["patch"]["core.enable_hr"] == {"value": False}


def test_role_rules_and_exclusive_groups_agree(webui, monkeypatch):
    """A role rule that switches a group member off frees its group: one entry
    per control, values in order, ``enabled`` from every lock."""

    from modules import shared
    from remi.core.conflicts import conflict_patch

    monkeypatch.setattr(shared, "list_checkpoint_tiles", lambda use_short=False: ["X"])
    layouts = _tab_layouts(webui)
    values = {"anima_freefuse": {"enable": True}, "refiner": {"enable": True, "checkpoint": "X"}}
    patch = conflict_patch("txt2img", values, "refiner.checkpoint", layouts=layouts)
    assert patch["anima_freefuse.enable"] == {"value": False, "enabled": False}
    assert patch["refiner.enable"] == {"value": True, "enabled": True} and patch["refiner.checkpoint"] == {"value": "X", "enabled": True}
    # FreeFuse is off now: the spatial group is free again
    assert patch["anima_regional.enable"] == {"value": False, "enabled": True} and patch["artist_mixer.enable"] == {"value": False, "enabled": True}
    assert "FreeFuse disabled" in patch["__toast__"]["message"]["params"]["notes"]

    # The next member in line takes over when the Refiner pushes FreeFuse out
    values["anima_regional"] = {"enable": True}
    patch = conflict_patch("txt2img", values, "refiner.checkpoint", layouts=layouts)
    assert patch["anima_freefuse.enable"] == {"value": False, "enabled": False}
    assert patch["anima_regional.enable"] == {"value": True, "enabled": True} and patch["artist_mixer.enable"] == {"value": False, "enabled": False}

    # Turning FreeFuse on wins over the Refiner, which is cleared and locked
    patch = conflict_patch("txt2img", {**values, "anima_regional": {"enable": False}}, "anima_freefuse.enable", layouts=layouts)
    assert patch["anima_freefuse.enable"] == {"value": True, "enabled": True}
    assert patch["refiner.enable"] == {"value": False, "enabled": False} and patch["refiner.checkpoint"] == {"value": "None", "enabled": False}


def test_conflicts_action_reads_the_other_scripts_values(webui, monkeypatch):
    from remi.core import conflicts
    from remi.core.actions import core_actions

    seen = {}
    monkeypatch.setattr(conflicts, "conflict_patch", lambda tab, values, selected: seen.update(tab=tab, values=values, selected=selected) or {})
    ctx = ui.ActionContext(tab="img2img", owner="core", scripts={"sampler": {"sampler_name": "Euler"}}, extra={"selected": "sampler.sampler_name"})
    ui.call_action(core_actions, "__conflicts__", ctx, {"width": 512})
    assert seen == {"tab": "img2img", "values": {"sampler": {"sampler_name": "Euler"}, "core": {"width": 512}}, "selected": "sampler.sampler_name"}
    with pytest.raises(ui.ValidationError):
        ui.call_action(core_actions, "__conflicts__", ui.ActionContext(tab="extras"), {})
    with pytest.raises(ui.ValidationError):
        ui.call_action(core_actions, "__conflicts__", ctx, ["not", "named"])


# endregion

# region Presets


def test_anima_preset_patch(webui):
    from modules.anima_presets import TURBO_NAG_LABEL, preset_named_values
    from remi.core.presets import anima_preset_patch

    patch = anima_preset_patch("txt2img", TURBO_NAG_LABEL, layouts=_tab_layouts(webui))
    assert patch["sampler.sampler_name"] == {"value": "Euler", "enabled": True}
    assert patch["sampler.steps"] == {"value": 10} and patch["cfg_scale"] == {"value": 1.0}
    assert patch["enable_hr"] == {"value": False, "enabled": True} and patch["refiner.enable"] == {"value": False, "enabled": True}
    assert patch["anima_guidance.momentum"] == {"value": False, "enabled": True}
    # A localized own value is kept, the table's value otherwise
    assert patch["artist_mixer.optimization"] == {"value": "平衡"}
    assert patch["__toast__"]["level"] == "success"
    # a catalog message, not an English sentence put together on the server
    assert patch["__toast__"]["message"] == {"text": "Applied: {{label}} ({{count}} controls)", "params": {"label": TURBO_NAG_LABEL, "count": patch["__toast__"]["message"]["params"]["count"]}}
    with pytest.raises(KeyError):
        preset_named_values(TURBO_NAG_LABEL, [("prompt.positive", "core", "prompt", None)])


def test_forge_preset_patch():
    from remi.core.presets import forge_preset_patch, forge_preset_settings

    opts = SimpleNamespace(
        anima_t2i_step=30,
        anima_t2i_hr_step=0,
        anima_t2i_sampler="ER SDE",
        anima_t2i_scheduler="Beta",
        anima_t2i_width=832,
        anima_t2i_height=-1,
        anima_t2i_cfg=4.5,
        anima_t2i_hr_cfg=4.0,
        anima_t2i_dcfg=3.0,
        anima_t2i_hr_dcfg=3.0,
        anima_t2i_batch_size=2,
        forge_checkpoint_anima="anima.safetensors",
        forge_additional_modules_anima=["/models/vae/anima_vae.safetensors"],
        forge_unet_storage_dtype_anima="Automatic",
        sd_modules_dropdown_use_short=True,
        sd_model_checkpoint="other.safetensors",
    )
    patch = forge_preset_patch("txt2img", "anima", opts)
    assert patch["sampler.steps"] == {"value": 30} and "hr_second_pass_steps" not in patch
    assert patch["sampler.sampler_name"] == {"value": "ER SDE"} and patch["width"] == {"value": 832} and "height" not in patch
    assert patch["batch_size"] == {"minimum": 1, "maximum": 8, "step": 1, "label": "Batch Size", "hint": "How many images to generate in a single batch (in parallel)", "value": 2}
    assert patch["distilled_cfg_scale"]["value"] == 3.0 and "visible" in patch["distilled_cfg_scale"]
    assert not any(key.startswith("__") for key in patch)
    assert forge_preset_settings("anima", opts) == {"forge_preset": "anima", "sd_model_checkpoint": "anima.safetensors", "forge_additional_modules": ["anima_vae.safetensors"], "forge_unet_storage_dtype": "Automatic"}
    img2img = forge_preset_patch("img2img", "wan", SimpleNamespace(wan_i2i_batch_size=17))
    assert img2img["batch_size"]["label"] == "Frames" and img2img["batch_size"]["step"] > 1 and "hr_cfg" not in img2img
    assert img2img["batch_size"]["hint"] == "How many frames to generate for the video"  # the tooltip follows the label


def test_moss_ui_preset_defaults_reach_the_forms():
    """Upstream's Moss-Image UI preset (be6fa5d4): its registered option
    defaults (Euler / Simple / 50 steps / CFG 3 / Shift 5) patch both forms,
    with the Shift slider shown under its own label."""

    from modules_forge import presets
    from remi.core.presets import check_preset, forge_preset_patch

    templates: dict = {}
    presets.register(templates)
    opts = SimpleNamespace(**{name: info.default for name, info in templates.items() if name.startswith("moss_")})
    assert check_preset("moss") == "moss" and presets.use_shift("moss") and not presets.use_distill("moss")

    for tab in ("txt2img", "img2img"):
        patch = forge_preset_patch(tab, "moss", opts)
        assert patch["sampler.sampler_name"] == {"value": "Euler"} and patch["sampler.scheduler"] == {"value": "Simple"}
        assert patch["sampler.steps"] == {"value": 50} and patch["cfg_scale"] == {"value": 3.0}
        assert patch["distilled_cfg_scale"] == {"value": 5.0, "visible": True, "label": "Shift"}
        assert "width" not in patch and "height" not in patch  # 0: the preset leaves the size alone
    assert patch["batch_size"]["label"] == "Batch Size"
    txt2img = forge_preset_patch("txt2img", "moss", opts)
    assert txt2img["hr_second_pass_steps"] == {"value": 50} and txt2img["hr_cfg"] == {"value": 3.0}
    assert txt2img["hr_distilled_cfg"] == {"value": 5.0, "visible": True, "label": "Shift"}


def _find(node, name):
    return next(item for item in _walk(node) if item.get("name") == name)


def test_tab_schema_and_validation_follow_the_ui_preset(webui):
    from remi.core.tabs import processing_args, tab_schema

    saved = dict(webui.opts.data)
    try:
        webui.opts.data.update(forge_preset="anima", anima_t2i_width=832, anima_t2i_height=1216)
        schema = tab_schema("txt2img")
        core = schema["core"]["defaults"]
        assert (core["width"], core["height"], core["cfg_scale"], core["hr_second_pass_steps"]) == (832, 1216, 4.5, 36)
        distilled = _find(schema["core"]["layout"], "distilled_cfg_scale")
        assert distilled["label"] == "Shift" and "visible_if" not in distilled
        sampler = next(entry for entry in schema["scripts"] if entry["id"] == "sampler")
        assert sampler["defaults"]["steps"] == 36 and sampler["defaults"]["scheduler"] == "Automatic"
        # Missing names take the same defaults
        core_args, script_args = processing_args("txt2img", {}, {})
        assert core_args["width"] == 832 and script_args[webui.txt2img.by_id["sampler"].args_from] == 36

        webui.opts.data.update(forge_preset="wan")
        batch = _find(tab_schema("img2img")["core"]["layout"], "batch_size")
        assert (batch["label"], batch["maximum"], batch["step"], batch["hint"]) == ("Frames", 241, 16, "How many frames to generate for the video")
        assert processing_args("img2img", {"batch_size": 33, "init_img": Image.new("RGB", (8, 8))}, {})[0]["batch_size"] == 33

        webui.opts.data.update(forge_preset="sd")
        assert _find(tab_schema("txt2img")["core"]["layout"], "distilled_cfg_scale")["visible_if"] is False
    finally:
        webui.opts.data.clear()
        webui.opts.data.update(saved)


def test_frames_past_the_preset_bound_are_refused_not_clamped(webui):
    """A Wan job asking 33 frames under an image UI preset ran 8 (the slider clamped to the
    preset's bound), which Wan cut to 5 (4n + 1), with no error or warning: it is refused, the
    message naming the preset and the video one."""
    from remi.core.tabs import processing_args

    saved = dict(webui.opts.data)
    try:
        webui.opts.data.update(forge_preset="sd")
        assert processing_args("txt2img", {"batch_size": 8}, {})[0]["batch_size"] == 8
        with pytest.raises(ui.ValidationError) as caught:
            processing_args("txt2img", {"batch_size": 33}, {})
        (error,) = caught.value.to_json()["errors"]
        assert (error["owner"], error["param"]) == ("core", "batch_size")
        assert "at most 8 under the UI preset sd, got 33" in error["message"] and "(wan)" in error["message"]
        with pytest.raises(ui.ValidationError):
            processing_args("txt2img", {"batch_size": 0}, {})

        # an infotext of a 33-frame video pasted under an image preset: that value is a paste
        # problem named for the field, the rest is read
        from modules import infotext_utils
        from remi.core.tabs import core_layout

        params = infotext_utils.parse_generation_parameters("a car\nSteps: 20, Sampler: Euler, CFG scale: 6, Seed: 1, Size: 832x480, Batch size: 33")
        values, problems = core_layout("txt2img").paste(params)
        assert "batch_size" not in values and values["width"] == 832
        assert [problem.param for problem in problems] == ["batch_size"]

        webui.opts.data.update(forge_preset="wan")
        assert processing_args("txt2img", {"batch_size": 81}, {})[0]["batch_size"] == 81
        with pytest.raises(ui.ValidationError) as caught:
            processing_args("txt2img", {"batch_size": 300}, {})
        assert "must be at most 241, got 300" in caught.value.to_json()["errors"][0]["message"]
        assert core_layout("txt2img").paste(params)[0]["batch_size"] == 33
    finally:
        webui.opts.data.clear()
        webui.opts.data.update(saved)


def test_forge_preset_action_switches_the_model_on_the_server(webui, monkeypatch):
    import sys

    from modules import shared
    from remi.core.actions import core_actions

    calls = []
    fake = SimpleNamespace(
        module_map={},
        dtype_change=lambda dtype, preset, save, refresh: calls.append(("dtype", dtype, save, refresh)) or True,
        modules_change=lambda modules, preset, save, refresh: calls.append(("modules", modules, save, refresh)) or False,
        checkpoint_change=lambda name, preset, save, refresh: calls.append(("checkpoint", name, save, refresh)) or True,
        refresh_model_loading_parameters=lambda: calls.append(("refresh",)),
    )
    monkeypatch.setitem(sys.modules, "modules_forge.main_entry", fake)
    monkeypatch.setattr("modules_forge.main_entry", fake, raising=False)
    monkeypatch.setattr(webui.opts, "save", lambda filename: calls.append(("save",)))
    saved = dict(webui.opts.data)
    try:
        webui.opts.data.update(forge_checkpoint_anima="anima.safetensors", forge_unet_storage_dtype_anima="Automatic")
        patch = ui.call_action(core_actions, "__forge_preset__", ui.ActionContext(tab="txt2img", extra={"preset": "anima"}), {})
        assert calls == [("dtype", "Automatic", False, False), ("modules", [], False, False), ("checkpoint", "anima.safetensors", False, False), ("save",), ("refresh",)]
        assert patch["__settings__"]["forge_preset"] == "anima" and webui.opts.forge_preset == "anima"
        assert patch["cfg_scale"] == {"value": 4.5} and "sampler.steps" in patch
        assert isinstance(patch["__advice__"], list) and isinstance(patch["__capabilities__"], dict)
        for extra in ({}, {"preset": "nope"}):
            with pytest.raises(ui.ValidationError):
                ui.call_action(core_actions, "__forge_preset__", ui.ActionContext(tab="txt2img", extra=extra), {})
        # A tab the action does not run on is refused before anything is switched or saved
        calls.clear()
        with pytest.raises(ui.ValidationError, match="core actions run on txt2img or img2img"):
            ui.call_action(core_actions, "__forge_preset__", ui.ActionContext(tab="extras", extra={"preset": "sd"}), {})
        assert calls == [] and webui.opts.forge_preset == "anima"

        # frozen settings: refused with the reason (the setter asserted: a 500), nothing changed
        calls.clear()
        for flag, value, reason in (("freeze_settings", True, "changing settings is disabled (--freeze-settings)"), ("freeze_specific_settings", "sd_model_checkpoint", "this setting is frozen")):
            with monkeypatch.context() as frozen:
                frozen.setattr(shared.cmd_opts, flag, value, raising=False)
                with pytest.raises(ui.ValidationError) as refused:
                    ui.call_action(core_actions, "__forge_preset__", ui.ActionContext(tab="txt2img", extra={"preset": "sd"}), {})
            [error] = refused.value.errors
            assert (error.message, error.owner, error.param) == (reason, "settings", "forge_preset")
        assert webui.opts.data["forge_preset"] == "anima" and calls == []
    finally:
        webui.opts.data.clear()
        webui.opts.data.update(saved)


# endregion

# region Declarative Anima helpers


def test_table_params_binds_infotext_and_presets_in_table_order():
    from modules.anima_support import PasteKey, table_params

    root = ui.Section("DAVE", enable=ui.Toggle("enabled"), children=[ui.Row(ui.Slider("tau", 0, 1, 0.1, 0.01), ui.Slider("strength", 0, 1, 0.3, 0.05)), ui.Text("blocks", "8-18")])
    key = PasteKey("DAVE blocks", lambda params: params.get("DAVE blocks", "").upper())
    order = table_params([("enabled", "DAVE", "dave.enabled"), ("strength", "DAVE strength", "dave.strength"), ("tau", "DAVE tau", "dave.tau"), ("blocks", key, "dave.blocks")], root)
    layout = ui.ScriptLayout(root, order=order)
    assert layout.names == ["enabled", "strength", "tau", "blocks"]
    assert layout.infotext == {"DAVE": "enabled", "DAVE strength": "strength", "DAVE tau": "tau", "DAVE blocks": "blocks"}
    assert set(layout.presets) == {"dave.enabled", "dave.strength", "dave.tau", "dave.blocks"}
    assert layout.paste({"DAVE blocks": "a-b"})[0] == {"blocks": "A-B"}
    with pytest.raises(KeyError):
        table_params([("enabled", None, None)], root)
    with pytest.raises(KeyError):
        table_params([("enabled", None, "dave.nope"), ("strength", None, None), ("tau", None, None), ("blocks", None, None)], ui.Section("X", enable=ui.Toggle("enabled"), children=[ui.Toggle("strength"), ui.Toggle("tau"), ui.Toggle("blocks")]))


def test_anima_patch_panel_params():
    from modules import scripts
    from modules.anima_support import AnimaPatchPanel

    class Panel(AnimaPatchPanel, scripts.Script):
        INFOTEXT_KEYS = ("XB", "XB strength")
        PRESET_FIELDS = ("xattn_boost.enabled", "xattn_boost.strength")

        def title(self):
            return "Boost"

        def params(self, is_img2img):
            return self.panel_params(ui.Section("Boost", ui.Slider("strength", 0, 4, 2, 0.1), enable=ui.Toggle("enabled")))

    panel = Panel()
    root = panel.params(False)
    layout = ui.ScriptLayout(root, order=panel.param_order)
    assert Panel.panel_param_names() == ("enabled", "strength") and layout.names == ["enabled", "strength"]
    assert layout.infotext == {"XB": "enabled", "XB strength": "strength"}


# endregion


# region Jobs


@pytest.fixture
def job_runtime(monkeypatch):
    """A fresh ``shared.state`` and the progress bookkeeping the entry points use."""

    from modules import shared, shared_state

    monkeypatch.setattr(shared, "state", shared_state.State())
    monkeypatch.setattr(shared, "total_tqdm", SimpleNamespace(clear=lambda: None))
    return shared.state


def test_entry_points_set_up_the_job_state(webui, job_runtime, monkeypatch):
    from modules import processing, progress, txt2img
    from remi.core import JobContext

    seen = {}

    def fake_process(p):
        seen.update(interrupted=job_runtime.interrupted, job=job_runtime.job, task=progress.current_task)
        job_runtime.interrupted = True  # interrupted while it runs
        return SimpleNamespace(js=lambda: "{}")

    monkeypatch.setattr(processing, "process_images", fake_process)
    job_runtime.interrupted = job_runtime.skipped = True  # left over from an earlier job
    job = JobContext(id_task="task(remi-1)")
    txt2img.run_txt2img({"prompt": "cat"}, {}, job)
    assert seen == {"interrupted": False, "job": "task(remi-1)", "task": "task(remi-1)"}
    assert not job_runtime.interrupted and not job_runtime.skipped and progress.current_task is None
    # the interrupt is cleared from the state but kept for the queue, which records the job as interrupted
    # (/sdapi/v1/interrupt flips the state only)
    assert job.interrupted
    assert "task(remi-1)" in progress.finished_tasks


def _extras_operations():
    from modules import scripts_postprocessing

    class Scale(scripts_postprocessing.ScriptPostprocessing):
        name, order = "Scale", 1

        def params(self):
            return ui.Row(ui.Slider("factor", 1, 4, 2, 1, label="Factor"), ui.Choice("method", ["nearest", "bilinear"], "bilinear", type="index", label="Method"))

        def process(self, pp, factor, method):
            pp.image = pp.image.resize((pp.image.width * factor, pp.image.height * factor))
            pp.info["Scale"] = f"{factor}x method {method}"

    class Tint(scripts_postprocessing.ScriptPostprocessing):
        name, order = "Tint", 2

        def params(self):
            return ui.Section("Tint", enable=ui.Toggle("enable", False), children=[ui.Color("color", "#ff0000")])

        def process(self, pp, enable, color):
            if enable:
                pp.info["Tint"] = color

    class Legacy(scripts_postprocessing.ScriptPostprocessing):
        """An A1111 operation: Gradio controls in ui(), no params()."""

        name, order = "Legacy", 3

        def ui(self):
            raise AssertionError("ui() is never called")

    class Broken(scripts_postprocessing.ScriptPostprocessing):
        name, order = "Broken", 4

        def params(self):
            return [][1]  # noqa: PLE0643 - the failure under test

    return [Scale, Tint, Legacy, Broken]


def test_extras_with_operations(job_runtime, monkeypatch):
    from remi.core.tabs import tab_schema

    with webui_state({"use_original_name_batch": True}, postprocessing=_extras_operations()) as state:
        from modules import images, postprocessing  # after the state: it imports the WebUI in its order

        schema = tab_schema("extras")
        entries = {entry["id"]: entry for entry in schema["scripts"]}
        # The operations that cannot be read are dropped, with the reason; the others keep working
        assert list(entries) == ["scale", "tint"] and [script.name for script in state.postproc.scripts] == ["Scale", "Tint"]
        assert [(script.name, reason.split(":")[0]) for script, reason in state.postproc.disabled_scripts] == [("Legacy", "declares ui() instead of params()"), ("Broken", "params() failed")]
        assert entries["scale"]["args"] == ["factor", "method"] and entries["scale"]["defaults"] == {"factor": 2, "method": "bilinear"}
        assert entries["tint"]["args"] == ["enable", "color"] and "legacy" not in entries["tint"]

        image = Image.new("RGB", (8, 8))
        outputs, info = postprocessing.run_extras_named({"image": image}, {"scale": {"factor": 3, "method": "nearest"}, "tint": {"enable": True}}, save_output=False)
        assert outputs[0].size == (24, 24) and "3x method 0" in info and "#ff0000" in info

        saved = []
        monkeypatch.setattr(images, "save_image", lambda image, **kwargs: saved.append(kwargs["forced_filename"]) or ("", None))
        named, unnamed = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
        named.filename = "/uploads/holiday.png"
        postprocessing.run_extras_named({"mode": "Batch Process", "image_batch": [named, unnamed]}, {})
        assert saved == ["holiday", None]

        with pytest.raises(ui.ValidationError) as caught:
            postprocessing.run_extras_named({"mode": "Single Image"}, {"scale": {"method": "cubic"}, "ghost": {}})
        assert {(error["owner"], error["param"]) for error in caught.value.to_json()["errors"]} == {("core", "image"), ("scale", "method"), ("ghost", None)}


def test_reading_the_extras_layout_leaves_the_slots_of_a_run_alone(job_runtime):
    """The schema, the layout fingerprint, the action owner lookup and a submission's
    check run on request threads while an Extras job may be between building its
    arguments and running: they must not move the operations' argument slots (which
    follow the operation-order setting)."""

    import contextlib

    from remi.core.tabs import processing_args, tab_schema
    from remi.jobs.queue import layout_hash, validate_values
    from remi.server.routes.core import _action_target

    with webui_state(postprocessing=_extras_operations()) as state:
        from modules import shared

        with contextlib.suppress(ui.ValidationError):
            processing_args("extras", {"mode": "Single Image"}, {})  # the run's: assigns the slots
        scale, tint = state.postproc.scripts
        slots = [(scale.args_from, scale.args_to), (tint.args_from, tint.args_to)]
        assert slots == [(0, 2), (2, 4)]

        shared.opts.data["postprocessing_operation_order"] = ["Tint", "Scale"]
        assert [entry["id"] for entry in tab_schema("extras")["scripts"]] == ["tint", "scale"]
        layout_hash("extras")
        assert _action_target("tint", "extras") is tint
        with contextlib.suppress(ui.ValidationError):
            validate_values(SimpleNamespace(check_upload=lambda *_args: None))("extras", {"mode": "Single Image"}, {"tint": {"enable": True}})
        assert [(scale.args_from, scale.args_to), (tint.args_from, tint.args_to)] == slots

        with contextlib.suppress(ui.ValidationError):
            processing_args("extras", {"mode": "Single Image"}, {})
        assert (tint.args_from, scale.args_from) == (0, 2)  # the next run follows the new order


# endregion
