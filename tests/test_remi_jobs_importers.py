"""The queue importers (remi/jobs/importers.py) piece by piece: the restricted unpickler, value
descriptions and images, the argument mappers (Gradio handler names, A1111 API fields, script
slots), the source readers and the import failures. Whole imports through the API are tested in
test_remi_server_queue_tools.py."""

import base64
import collections
import io
import json
import os
import pickle
import sqlite3
import sys
import zlib

import numpy as np
import pytest
from PIL import Image, ImageFile, PngImagePlugin

from remi.jobs import importers
from remi.jobs.importers import ImportFailed, ImportItem, ImportReport, Mapper, note
from remi.server.testing import server_app
from remi.testing import note_text, webui_state


def mapper(tab="txt2img"):
    stored = []

    def store(image):
        stored.append(image)
        return f"upload-{len(stored)}"

    instance = Mapper(tab, store)
    instance.stored = stored
    return instance


def png_data_url(size=(3, 2)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (9, 9, 9)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def texts(notes):
    return [note_text(entry) for entry in notes]


# region notes and reports


def test_notes_render_as_english_text():
    assert note_text("already text") == "already text"
    assert note_text(note("Only the first of {{count}} source images was kept.", count=3)) == "Only the first of 3 source images was kept."
    assert note_text({"message": "no values"}) == "no values"


def test_the_report_counts_everything_but_lists_a_bounded_number_of_items(monkeypatch):
    monkeypatch.setattr(importers, "MAX_REPORT_ITEMS", 3)
    report = ImportReport("prompt-queue", "/q.json")
    for index in range(5):
        report.add(ImportItem(str(index), "t", "queued"))
    report.add(ImportItem("s", "t", "skipped"))
    report.add(ImportItem("e", "t", "error"))
    assert (report.queued, report.skipped, report.errors) == (5, 1, 1)
    assert [item.source_id for item in report.items] == ["0", "1", "2"]
    assert report.json()["items"][0] == {"source_id": "0", "title": "t", "outcome": "queued", "job_id": None, "notes": []}


# endregion

# region unpickling and stored script arguments


def test_the_unpickler_accepts_plain_containers_and_numpy_data():
    value = [{1, 2}, frozenset({3}), complex(1, 2), bytearray(b"x"), collections.OrderedDict(a=1), np.arange(6, dtype=np.uint8).reshape(2, 3), np.float32(1.5)]
    loaded = importers.safe_loads(pickle.dumps(value))
    assert loaded[:5] == value[:5] and loaded[5].tolist() == [[0, 1, 2], [3, 4, 5]] and loaded[6] == 1.5


@pytest.mark.parametrize("value", [print, collections.Counter("ab"), Image.Resampling.LANCZOS])
def test_the_unpickler_refuses_other_globals(value):
    with pytest.raises(pickle.UnpicklingError, match="refused global"):
        importers.safe_loads(pickle.dumps(value))


@pytest.fixture
def allocations(monkeypatch):
    """The sizes Pillow is asked to allocate image memory for; anything past a
    million pixels raises MemoryError instead of allocating."""

    sizes = []

    def spy(real):
        def allocate(mode, size, *args):
            sizes.append(tuple(size))
            if size[0] * size[1] > 1_000_000:
                raise MemoryError(f"{size[0]}x{size[1]}")
            return real(mode, size, *args)

        return allocate

    monkeypatch.setattr(Image.core, "new", spy(Image.core.new))
    monkeypatch.setattr(Image.core, "fill", spy(Image.core.fill))
    return sizes


class _ForgedImage:
    """Pickles like a PIL image of ``cls`` whose state declares ``size``."""

    def __init__(self, cls, size, data=b""):
        self.cls, self.size, self.data = cls, size, data

    def __reduce__(self):
        import copyreg

        state = [{}, "RGB", self.size, None, self.data] + ([None] if issubclass(self.cls, ImageFile.ImageFile) else [])
        return copyreg._reconstructor, (self.cls, object, None), state


def test_pickled_images_past_the_pixel_cap_are_refused_before_any_allocation(allocations, monkeypatch):
    """PIL's ``__setstate__`` allocates the declared size before it reads the data: a pickle
    declaring 100000x100000 asked for 30 GB. The restricted loader checks the size first."""

    from remi import files

    for cls in (Image.Image, PngImagePlugin.PngImageFile):
        for size in ((100_000, 100_000), (-1, 5), ("a", 1), (1, 2, 3)):
            with pytest.raises(pickle.UnpicklingError):
                importers.safe_loads(pickle.dumps(_ForgedImage(cls, size)))
    assert allocations == []
    monkeypatch.setattr(files, "MAX_UPLOAD_PIXELS", 64 * 64)
    with pytest.raises(pickle.UnpicklingError, match="too large"):
        importers.safe_loads(pickle.dumps(Image.new("RGB", (65, 64))))
    image = importers.safe_loads(pickle.dumps(Image.new("RGB", (64, 64), (1, 2, 3))))
    assert type(image) is Image.Image and image.size == (64, 64) and image.getpixel((0, 0)) == (1, 2, 3)
    png = io.BytesIO()
    Image.new("L", (3, 2), 7).save(png, format="PNG")
    opened = importers.safe_loads(pickle.dumps(Image.open(png)))
    assert type(opened) is PngImagePlugin.PngImageFile and opened.getpixel((0, 0)) == 7


def test_a_pickled_image_built_twice_is_checked_both_times(allocations):
    """BUILD leaves the image on the stack: a second state for the same image, declaring a
    huge size after a checked 1x1, must not reach PIL's own ``__setstate__`` unchecked."""

    import pickletools

    image = pickle.dumps(Image.new("RGB", (1, 1)), protocol=3)[:-1]  # without its STOP
    state = pickletools.optimize(pickle.dumps([{}, "RGB", (100_000, 100_000), None, b""], protocol=3))[2:-1]
    with pytest.raises(pickle.UnpicklingError, match="too large"):
        importers.safe_loads(image + state + pickle.BUILD + pickle.STOP)
    assert all(width * height <= 1 for width, height in allocations)


def test_the_unpickler_never_constructs_an_image(tmp_path):
    """A pickle could call an allowed image class: ``PngImageFile(path)`` opened any file on
    the server, and its header (not the pickle) decided the size."""

    import copyreg

    class Construct:
        def __init__(self, cls, *args):
            self.cls, self.args = cls, args

        def __reduce__(self):
            return self.cls, self.args

    path = tmp_path / "server.png"
    Image.new("RGB", (4, 4)).save(path)
    for value in (Construct(PngImagePlugin.PngImageFile, str(path)), Construct(Image.Image), Construct(copyreg._reconstructor, Image.Image, Image.Image, ())):
        with pytest.raises(pickle.UnpicklingError):
            importers.safe_loads(pickle.dumps(value))


class _Call:
    """Pickles as ``function(*args)`` and, with ``state``, a BUILD of it."""

    def __init__(self, function, *args, state=None):
        self.function, self.args, self.state = function, args, state

    def __reduce__(self):
        return (self.function, self.args) if self.state is None else (self.function, self.args, self.state)


def test_the_unpickler_keeps_numpy_arrays_and_scalars_of_every_plain_kind():
    import datetime

    values = [
        np.asfortranarray(np.arange(12, dtype="<f8").reshape(3, 4)),
        np.array([True, False]),
        np.array(["ab", "c"], dtype="<U3"),
        np.array([datetime.datetime(2026, 1, 2)], dtype="datetime64[s]"),
        np.zeros(2, dtype=[("x", "<i4"), ("y", "u1", (2,))]),
        np.zeros((0, 3), dtype=">i2"),
    ]
    for value in values:
        data = pickle.dumps(value, protocol=4)
        loaded, plain = importers.safe_loads(data), pickle.loads(data)  # as numpy itself loads it
        assert isinstance(loaded, np.ndarray) and loaded.dtype == plain.dtype and loaded.shape == plain.shape and loaded.tobytes() == plain.tobytes()
        assert loaded.flags.f_contiguous == plain.flags.f_contiguous
    assert importers.safe_loads(pickle.dumps(np.int64(-3), protocol=4)) == -3


def test_pickled_arrays_are_never_allocated_by_a_declared_shape():
    """numpy pickles an array as an empty ``_reconstruct(ndarray, (0,), b"b")`` filled from its
    state, whose data must fit the shape. But a pickle could call ``_reconstruct`` with any
    shape, the ndarray class itself, or ``scalar`` with a huge void type and no data: each
    allocated what it declared (10 GB for 100000x100000 uint8)."""

    import tracemalloc

    reconstruct, scalar = np._core.multiarray._reconstruct, np._core.multiarray.scalar
    huge = (100_000, 100_000)
    values = [
        _Call(reconstruct, np.ndarray, huge, b"b"),
        _Call(np.ndarray, huge, np.dtype("u1")),
        _Call(reconstruct, np.ndarray, (0,), b"b", state=(1, huge, np.dtype("u1"), False, b"")),
        _Call(scalar, np.dtype(("V", 200_000_000))),
        _Call(scalar, np.dtype(("V", 200_000_000)), b""),
    ]
    tracemalloc.start()
    try:
        for value in values:
            with pytest.raises(pickle.UnpicklingError):
                importers.safe_loads(pickle.dumps(value, protocol=4))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 * 1024 * 1024


def test_pickled_object_arrays_and_forged_dtypes_are_refused_without_crashing():
    """An object array's state is a list: one shorter than its shape made numpy read past the
    list (the process crashed), and a dtype's state can claim the type holds objects, so raw
    bytes became object pointers. Run in a child process, so a crash is a failure here."""

    import subprocess
    import sys
    from pathlib import Path

    code = """
import pickle
import numpy as np
from numpy._core.multiarray import _reconstruct
from remi.jobs import importers

class Call:
    def __init__(self, function, *args, state=None):
        self.function, self.args, self.state = function, args, state

    def __reduce__(self):
        return self.function, self.args, self.state

state = list(np.dtype("V8").__reduce__()[2])
state[-1] |= 0x01 | 0x08 | 0x10  # NPY_ITEM_HASOBJECT and the reference-counting flags
forged = Call(np.dtype, "V8", False, True, state=tuple(state))
for value in (
    Call(_reconstruct, np.ndarray, (0,), b"b", state=(1, (3,), np.dtype("O"), False, [1])),
    Call(_reconstruct, np.ndarray, (0,), b"b", state=(1, (1,), forged, False, b"A" * 8)),
    Call(np._core.multiarray.scalar, forged, b"A" * 8),
):
    try:
        loaded = importers.safe_loads(pickle.dumps(value, protocol=4))
    except pickle.UnpicklingError:
        print("refused")
    else:
        print("object" if loaded.dtype.hasobject else "plain")
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.split() == ["refused", "plain", "plain"]


def test_script_arguments_that_are_empty_or_not_a_list():
    assert importers.read_script_params(None, None) == ([], [])
    assert importers.read_script_params(b"", b"k" * 32) == ([], [])
    values, notes = importers.read_script_params(zlib.compress(pickle.dumps({"a": 1})), None)
    assert values is None
    assert texts(notes) == ["The script arguments were saved unsigned; they were read with a restricted loader.", "The script arguments are not a list."]
    values, notes = importers.read_script_params(b"not zlib", None)
    assert values is None and "could not be read" in texts(notes)[-1]


# endregion

# region values


def test_opaque_values_are_described_briefly():
    assert importers.describe(Image.new("RGB", (4, 3))) == "<image 4×3>"
    assert importers.describe({"cls": "ndarray", "data": "..."}) == "<ndarray>"
    assert importers.describe({str(i): i for i in range(8)}) == "{0, 1, 2, 3, 4, 5, …}"
    assert importers.describe({"a": 1}) == "{a}"
    assert importers.describe((1, 2, 3)) == "[3 items]"
    assert importers.describe("x" * 100) == "'" + "x" * 76 + "…"
    assert importers._jsonable({"ok": [1, 2]}) == {"ok": [1, 2]}
    assert importers._jsonable(float("nan")) == "nan"
    assert importers._jsonable({1, 2}) == "{1, 2}"


def test_stored_images_of_every_kind_become_pil_images():
    image = Image.new("RGB", (2, 2))
    assert importers.deserialize_image(image) is image
    array = np.full((2, 3, 3), 200, dtype=np.uint8)
    as_dict = {"cls": "ndarray", "dtype": "uint8", "shape": [2, 3, 3], "data": base64.b64encode(zlib.compress(array.tobytes())).decode()}
    restored = importers.deserialize_image(as_dict)
    assert restored.size == (3, 2) and restored.getpixel((0, 0)) == (200, 200, 200)
    assert importers.deserialize_image(png_data_url()).size == (3, 2)
    assert importers.deserialize_image(np.zeros((4, 5), dtype=np.float32)).size == (5, 4)
    # anything else is returned as it is
    for value in ("a path.png", 7, None, np.zeros(3), {"cls": "Tensor"}):
        assert importers.deserialize_image(value) is value


def test_stored_images_past_the_pixel_cap_are_refused_before_decoding(allocations, monkeypatch):
    """An Agent Scheduler image dict names its size (``frombytes`` allocated it before
    finding the data short); a data URL's header does (``load`` decoded it), and the X/Y/Z
    plot turns Pillow's own limit off for the process."""

    from remi import files

    empty = base64.b64encode(zlib.compress(b"")).decode()
    for size in ([100_000, 100_000], [-1, 5], ["a", 1], [1, 2, 3]):
        with pytest.raises(ValueError):
            importers.deserialize_image({"cls": "Image", "mode": "RGB", "size": size, "data": empty})
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)

    def chunk(kind, data):
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")

    # a PNG header only: 100000x100000, 8-bit grey
    huge = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", (100_000).to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])) + chunk(b"IEND", b"")
    with pytest.raises(ValueError, match="too large"):
        importers.deserialize_image("data:image/png;base64," + base64.b64encode(huge).decode())
    assert allocations == []
    monkeypatch.setattr(files, "MAX_UPLOAD_PIXELS", 3 * 2)
    assert importers.deserialize_image(png_data_url((3, 2))).size == (3, 2)
    with pytest.raises(ValueError, match="too large"):
        importers.deserialize_image(png_data_url((3, 3)))
    data = base64.b64encode(zlib.compress(b"\0" * 27)).decode()
    with pytest.raises(ValueError, match="too large"):
        importers.deserialize_image({"cls": "Image", "mode": "RGB", "size": [3, 3], "data": data})


# endregion

# region mapping a task's arguments


def test_core_values_that_do_not_fit_are_kept_for_validation_to_report(webui):
    m = mapper("img2img")
    assert m.core_value("batch_upload", ["a.png"]) == []
    assert m.core_value("init_img", None) is None
    assert m.core_value("init_img", "upload-id") == "upload-id"
    assert m.core_value("init_img", png_data_url()) == "upload-1" and m.stored[0].size == (3, 2)
    width = m.layout.by_name["width"]
    original = width.coerce

    def refuse(value, ctx):
        raise ValueError("no")

    try:
        width.coerce = refuse
        assert m.core_value("width", {"weird": float("inf")}) == "{weird}"
    finally:
        width.coerce = original


def test_gradio_img2img_arguments_take_each_modes_layers(webui):
    sketch = {"image": png_data_url((5, 5)), "mask": png_data_url((5, 5))}
    core = mapper("img2img").legacy_core({"mode": 2, "init_img_with_mask": sketch, "prompt": "inpaint", "n_iter": 3})
    assert core["init_img"] == "upload-1" and core["mask"] == "upload-2" and core["mask_upload"] is None and core["batch_count"] == 3

    m = mapper("img2img")
    core = m.legacy_core({"mode": 4, "init_img_inpaint": png_data_url(), "init_mask_inpaint": png_data_url(), "mask_alpha": 0.5})
    assert (core["init_img"], core["mask"], core["mask_upload"]) == ("upload-1", None, "upload-2")
    # an unknown mode index reads no images; a mode that is not an index is the first mode
    assert mapper("img2img").legacy_core({"mode": 9, "init_img": png_data_url()})["init_img"] is None
    assert mapper("img2img").legacy_core({"mode": "sketch?", "init_img": png_data_url()})["init_img"] == "upload-1"


def test_api_fields_map_to_core_params_scripts_and_setting_overrides(webui):
    m = mapper("img2img")
    args = {
        "prompt": "api",
        "init_images": [png_data_url(), png_data_url()],
        "mask": png_data_url(),
        "override_settings": {"CLIP_stop_at_last_layers": 2, "no_such_setting": 1},
        "sampler_index": "Euler",
        "sampler_name": "DPM++ 2M",
        "scheduler": None,
        "unknown_zero": 0,
        "unknown_set": "x",
    }
    core, paste = m.api_core(args)
    assert core["prompt"] == "api" and core["init_img"] == "upload-1" and core["mask_upload"] == "upload-2"
    assert core["mode"] == "Inpaint upload" and core["override_settings"] == ["Clip skip: 2"]
    assert paste == {"Sampler": "DPM++ 2M"}
    assert texts(m.notes) == [
        "Setting overrides without an infotext name were dropped: no_such_setting.",
        "Only the first of 2 source images was kept.",
        "Not mapped (no such parameter now): unknown_set.",
    ]
    _core, paste = mapper().api_core({"sampler_index": "Euler", "steps": None})
    assert paste == {"Sampler": "Euler"}


def test_the_mode_index_falls_back_to_the_first_mode(webui):
    m = mapper("img2img")
    assert m._mode_index("Inpaint upload") == 4
    assert m._mode_index("no such mode") == 0
    assert mapper("txt2img")._mode_index("img2img") == 0


def test_script_slots_short_long_and_forms_without_scripts(webui):
    m = mapper()
    slots = m.runner.ensure_arg_slots()
    selected, scripts = m.script_values([0])
    assert selected == "None" and "seed" in scripts
    assert texts(m.notes) == [f"Script arguments were missing; their defaults are used: {slots - 1}."]
    # trailing values that are all None are not opaque
    m = mapper()
    m.script_values([0] * slots + [None, None])
    assert m.opaque == [] and m.notes == []
    # serialized images in the slots are uploaded
    assert m._upload(Image.new("RGB", (1, 1))) == "upload-1"
    assert mapper("extras").script_values([1, 2]) == (None, {})
    assert mapper("extras").api_script_values({}, {}) == (None, {})


def test_api_scripts_by_name_with_named_or_positional_arguments(webui):
    m = mapper()
    seed_layout = m.runner.layout_for(m.runner.by_id["seed"])
    count = len(seed_layout.names)
    args = {
        "alwayson_scripts": {"Sampler": {"args": {"steps": 12, "not_a_param": 1}}, "Agent Scheduler": {"args": []}},
        "script_name": "seed",
        "script_args": [77, *([None] * (count - 1)), "extra 1", "extra 2"],
    }
    selected, values = m.api_script_values(args, {"Seed": 5})
    assert selected == "Seed"
    assert values["sampler"]["steps"] == 12 and "not_a_param" not in values["sampler"]
    assert values["seed"]["seed"] == 77
    assert m.opaque == ["extra 1", "extra 2"]
    assert texts(m.notes) == ["Seed: arguments past its parameters could not be mapped: 2."]
    # positional args as a bare list, and a selected script that is not installed
    m = mapper()
    _selected, values = m.api_script_values({"alwayson_scripts": {"sampler": [None, None, None]}, "script_name": "X/Y/Z plot"}, {})
    assert "sampler" in values and texts(m.notes) == ["The script “X/Y/Z plot” is not installed; its arguments were dropped."]


# endregion

# region sources on disk


def test_source_paths_and_counts(webui, tmp_path, monkeypatch):
    from modules import shared

    monkeypatch.setattr(shared.cmd_opts, "agent_scheduler_sqlite_file", "custom/tasks.sqlite3", raising=False)
    paths = importers.agent_scheduler_paths()
    assert paths[0].endswith(os.path.join("custom", "tasks.sqlite3")) and len(paths) == len(set(paths))
    monkeypatch.setattr(shared.cmd_opts, "agent_scheduler_sqlite_file", str(tmp_path / "abs.sqlite3"), raising=False)
    assert importers.agent_scheduler_paths()[0] == str(tmp_path / "abs.sqlite3")
    assert importers.find_source("elsewhere") is None

    broken = tmp_path / "broken.sqlite3"
    broken.write_bytes(b"not a database")
    assert importers.count_agent_scheduler(str(broken)) == 0
    queue = tmp_path / "queue.json"
    for content in ("{", "[]", json.dumps({"items": [{"status": "pending"}, {"status": "done"}, "junk", {"status": "running"}]})):
        queue.write_text(content, encoding="utf-8")
        assert importers.count_prompt_queue(str(queue)) == (2 if content.startswith('{"') else 0)
    assert importers.count_prompt_queue(str(tmp_path / "missing.json")) == 0


def test_a_database_in_a_folder_with_uri_characters_is_counted(tmp_path):
    """The database opens read-only through a file: URI; %, ? and # in its path are escaped."""

    folder = tmp_path / ("a%25b#c" if sys.platform == "win32" else "a%25b?#c")  # no ? in a Windows file name
    folder.mkdir()
    db = sqlite3.connect(folder / "tasks.sqlite3")
    db.execute("CREATE TABLE task (id TEXT)")
    db.executemany("INSERT INTO task VALUES (?)", [("1",), ("2",), ("3",)])
    db.commit()
    db.close()
    assert importers.count_agent_scheduler(str(folder / "tasks.sqlite3")) == 3


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), (1700000000, 1700000000.0), (1.5, 1.5), ("2026-01-02T03:04:05Z", 1767323045.0), ("2026-01-02 03:04:05", 1767323045.0), ("2026-01-02T05:04:05+02:00", 1767323045.0), ("yesterday", None)],
)
def test_timestamps_of_every_stored_form(value, expected):
    assert importers._timestamp(value) == expected


def test_the_signing_key_and_image_paths(webui, tmp_path, monkeypatch):
    db = tmp_path / "task_scheduler.sqlite3"
    assert importers._signing_key(str(db)) is None
    (tmp_path / "agent_scheduler_signing.key").write_bytes(b"short")
    assert importers._signing_key(str(db)) is None

    from modules import paths_internal

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    image = outputs / "a.png"
    Image.new("RGB", (2, 2)).save(image)
    roots = [os.path.realpath(outputs)]
    monkeypatch.setattr(paths_internal, "data_path", str(tmp_path))
    assert importers._resolve_image_path("outputs/a.png", roots) == os.path.realpath(image)
    for bad in (None, "", 5, "outputs/a.png\x00x", "outputs/missing.png", str(tmp_path / "outputs")):
        assert importers._resolve_image_path(bad, roots) is None
    assert importers._is_image(str(image)) and not importers._is_image(str(tmp_path / "missing.png"))


def test_an_image_path_spelling_the_output_folder_in_another_case_is_imported(tmp_path):
    """macOS keeps the case a path is given: a task saved under ``.../out`` while the
    setting names ``.../Out`` was refused by an exact prefix test."""

    (tmp_path / "Out").mkdir()
    image = tmp_path / "Out" / "x.png"
    Image.new("RGB", (2, 2)).save(image)
    if not (tmp_path / "out").exists():
        pytest.skip("this volume tells letter case apart")
    roots = [os.path.realpath(tmp_path / "Out")]
    # Windows answers with the folder's own spelling, macOS keeps the one given: the same file
    assert os.path.normcase(importers._resolve_image_path(str(tmp_path / "out" / "x.png"), roots)) == os.path.normcase(str(tmp_path / "out" / "x.png"))
    assert importers._resolve_image_path(str(tmp_path / "Outer.png"), roots) is None


# endregion

# region import failures and edge cases


def agent_database(path, rows, schema=None):
    db = sqlite3.connect(path)
    db.executescript(schema or "CREATE TABLE task (id TEXT PRIMARY KEY, name TEXT, type TEXT, params TEXT, script_params BLOB, priority INTEGER, status TEXT, result TEXT, bookmarked BOOLEAN, created_at TEXT, updated_at TEXT);")
    for row in rows:
        db.execute(f"INSERT INTO task ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
    db.commit()
    db.close()
    return str(path)


def api_task(task_id, status, args=None, result=None, **params):
    return {"id": task_id, "type": "txt2img", "params": json.dumps({"args": args or {"prompt": task_id}, "is_ui": False, **params}), "script_params": b"", "priority": 0, "status": status, "result": result}


def test_a_database_without_the_task_table_or_unreadable_is_refused(server, tmp_path):
    importer = importers.Importer(server.services.queue)
    with pytest.raises(ImportFailed) as missing:
        importer.agent_scheduler(str(tmp_path / "none.sqlite3"))
    assert missing.value.status == 404
    other = agent_database(tmp_path / "other.sqlite3", [], schema="CREATE TABLE task (id TEXT, name TEXT);")
    with pytest.raises(ImportFailed, match="no Agent Scheduler task table") as wrong:
        importer.agent_scheduler(other)
    assert wrong.value.status == 422
    corrupt = tmp_path / "corrupt.sqlite3"
    corrupt.write_bytes(b"SQLite format 3\x00" + b"\xff" * 200)
    with pytest.raises(ImportFailed, match="cannot read the database"):
        importer.agent_scheduler(str(corrupt))


def test_task_by_task_outcomes(server, webui, tmp_path, monkeypatch):
    outputs = tmp_path / "out"
    outputs.mkdir()
    monkeypatch.setattr(importers, "output_roots", lambda: [os.path.realpath(outputs)])
    rows = [
        {"id": "broken", "type": "txt2img", "params": "{not json", "script_params": b"", "priority": 0, "status": "pending"},
        api_task("vae", "done", result=json.dumps({"images": [str(outputs / "gone.png")]}), checkpoint="System", vae="kl-f8.safetensors"),
        api_task("not-json-result", "done", result="saved somewhere"),
        api_task("bad-size", "pending", args={"prompt": "too wide", "width": "very"}),
        api_task("interrupted", "interrupted", result="Interrupted by the user"),
    ]
    path = agent_database(tmp_path / "tasks.sqlite3", rows)
    report = importers.Importer(server.services.queue).agent_scheduler(path)
    items = {item.source_id: item for item in report.items}
    assert items["broken"].outcome == "error" and "JSONDecodeError" in texts(items["broken"].notes)[0]
    assert (report.errors, report.history, report.invalid) == (1, 3, 1)

    vae = server.services.store.get(items["vae"].job_id)
    assert vae.core["override_settings"] == ["VAE: kl-f8.safetensors"]
    assert "The images of this task are no longer on disk." in texts(items["vae"].notes)
    assert server.services.store.get(items["not-json-result"].job_id).outputs == []
    bad = server.services.store.get(items["bad-size"].job_id)
    assert bad.status == "cancelled" and bad.errors and items["bad-size"].outcome == "invalid"
    assert "Some values do not fit the current parameters; edit the job to queue it." in texts(items["bad-size"].notes)
    assert server.services.store.get(items["interrupted"].job_id).error == "Interrupted by the user"


def test_imported_jobs_keep_only_the_values_a_job_carries(tmp_path):
    """An old queue stored every argument, the ones its form held for its own
    buttons too (``submit=False``): they are dropped, as for an API client's
    job, from queued and finished tasks alike, and a bad one fails nothing."""

    from modules import scripts
    from remi import ui

    class Noted(scripts.Script):
        def title(self):
            return "Noted"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def params(self, is_img2img):
            return ui.Group(ui.Toggle("on", True), ui.Text("notes", "", submit=False))

    with webui_state(script_classes=[Noted]), server_app(tmp_path) as server:
        rows = [
            api_task("queued", "pending", args={"prompt": "fox", "alwayson_scripts": {"Noted": {"args": {"on": False, "notes": "x"}}}}),
            api_task("done", "done", args={"prompt": "owl", "alwayson_scripts": {"Noted": {"args": {"on": False, "notes": ["not text"]}}}}),
        ]
        report = importers.Importer(server.services.queue).agent_scheduler(agent_database(tmp_path / "tasks.sqlite3", rows))
        items = {item.source_id: item for item in report.items}
        assert items["queued"].outcome == "queued"
        for source_id in ("queued", "done"):
            assert server.services.store.get(items[source_id].job_id).scripts["noted"] == {"on": False}
        assert server.services.queue.wait_idle()  # it ran: not left in /internal/pending-tasks


def test_outputs_that_cannot_be_registered_are_left_out(server, tmp_path, monkeypatch):
    outputs = tmp_path / "out"
    outputs.mkdir()
    Image.new("RGB", (2, 2)).save(outputs / "a.png")
    monkeypatch.setattr(importers, "output_roots", lambda: [os.path.realpath(outputs)])
    importer = importers.Importer(server.services.queue)

    def fail(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(importer.files, "register_output", fail)
    result = json.dumps({"images": [str(outputs / "a.png")], "geninfo": {"infotexts": ["a\nSteps: 1", 5]}})
    assert importer._agent_outputs(result, "txt2img") == ([], "a\nSteps: 1")
    assert importer._agent_outputs(json.dumps(["a list"]), "txt2img") == ([], None)


def test_prompt_queue_files_that_are_missing_or_unreadable(server, tmp_path, monkeypatch):
    importer = importers.Importer(server.services.queue)
    monkeypatch.setattr(importers, "prompt_queue_paths", lambda: [str(tmp_path / "none.json")])
    with pytest.raises(ImportFailed, match="no Prompt Queue file") as missing:
        importer.prompt_queue()
    assert missing.value.status == 404
    bad = tmp_path / "queue.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ImportFailed, match="cannot read the queue file") as unreadable:
        importer.prompt_queue(str(bad))
    assert unreadable.value.status == 422
    # an item without an id gets a stable one; an anchor with an odd separator falls back to ", "
    bad.write_text(json.dumps({"items": [{"prompt": "cat", "status": "pending", "anchor": "best", "anchor_enabled": True, "anchor_separator": 3}]}), encoding="utf-8")
    first = importer.prompt_queue(str(bad))
    assert first.queued == 1 and server.services.store.get(first.items[0].job_id).core["prompt"] == "best, cat"
    assert importer.prompt_queue(str(bad)).skipped == 1


def test_import_errors_do_not_show_server_paths(server, tmp_path, monkeypatch):
    """--hide-ui-dir-config hides the source's path; an OSError's text would name it again."""

    importer = importers.Importer(server.services.queue)
    path = tmp_path / "secret-folder" / "queue.json"
    path.parent.mkdir()
    path.write_text("{}", encoding="utf-8")

    def refuse(file, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(file))

    monkeypatch.setattr(importers, "open", refuse, raising=False)
    with pytest.raises(ImportFailed) as unreadable:
        importer.prompt_queue(str(path))
    assert unreadable.value.status == 422 and "Permission denied" in str(unreadable.value) and "secret-folder" not in str(unreadable.value)
    monkeypatch.undo()

    def fail(row, key):
        raise FileNotFoundError(2, "No such file or directory", str(tmp_path / "secret-folder" / "image.png"))

    monkeypatch.setattr(importer, "_agent_task", fail)
    report = importer.agent_scheduler(agent_database(tmp_path / "tasks.sqlite3", [api_task("t", "pending")]))
    [item] = report.items
    assert item.outcome == "error" and "No such file or directory" in texts(item.notes)[0] and "secret-folder" not in texts(item.notes)[0]


def test_an_unknown_source_leaves_the_queue_running(server):
    queue = server.services.queue
    queue.set_paused(False)
    with pytest.raises(ImportFailed, match="unknown source") as unknown:
        importers.Importer(queue).run("comfy")
    assert unknown.value.status == 422 and not queue.paused


def test_a_failed_import_resumes_the_queue_it_paused(server, tmp_path, monkeypatch):
    queue = server.services.queue
    queue.set_paused(False)
    monkeypatch.setattr(importers, "agent_scheduler_paths", lambda: [str(tmp_path / "none.sqlite3")])
    with pytest.raises(ImportFailed):
        importers.Importer(queue).run(importers.AGENT_SCHEDULER)
    assert not queue.paused
    # an import that queued nothing does not leave the queue paused either
    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"items": [{"id": "x", "prompt": "old", "status": "done"}]}), encoding="utf-8")
    monkeypatch.setattr(importers, "prompt_queue_paths", lambda: [str(path)])
    report = importers.Importer(queue).run(importers.PROMPT_QUEUE)
    assert report.skipped == 1 and report.paused is False and not queue.paused


def test_imports_run_one_at_a_time(server, tmp_path, monkeypatch):
    import threading

    path = tmp_path / "queue.json"
    path.write_text(json.dumps({"items": [{"id": f"x{index}", "prompt": f"p{index}", "status": "pending"} for index in range(20)]}), encoding="utf-8")
    monkeypatch.setattr(importers, "prompt_queue_paths", lambda: [str(path)])
    queue = server.services.queue
    queue.set_paused(True)
    barrier = threading.Barrier(2)
    reports = []

    def run():
        barrier.wait()
        reports.append(importers.Importer(queue).run(importers.PROMPT_QUEUE))

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert sorted(report.queued for report in reports) == [0, 20]
    assert server.services.store.count() == 20


# endregion


def test_images_are_indexed_only_from_the_configured_output_folders_and_jobs_survive_a_layout_hash_failure(server, monkeypatch):
    roots = importers.output_roots()
    assert roots and all(root == os.path.realpath(root) for root in roots)
    importer = importers.Importer(server.services.queue)

    def fail(tab):
        raise RuntimeError("schema not built")

    monkeypatch.setattr(server.services.queue, "hash_layout", fail)
    assert importer._layout_hash("txt2img") == ""


def test_an_imported_job_and_its_import_record_are_stored_together(server):
    """A job stored without its import record would be imported again (a duplicate) next time."""

    from remi.jobs.store import Job

    store = server.services.store
    before = store._scalar("SELECT COUNT(*) FROM jobs")
    store._exec("DROP TABLE imports")  # under the store's lock: the queue thread reads on this connection too
    job = Job(id="", seq=0, tab="txt2img", core={"prompt": "old"}, scripts={}, status="completed")
    with pytest.raises(sqlite3.OperationalError):
        server.services.queue.add_imported(job, source="prompt-queue", source_id="x")
    assert store._scalar("SELECT COUNT(*) FROM jobs") == before and not store._db.in_transaction


def test_safe_unpickler_blocks_bytearray_range_reconstructor_oom_and_zlib_truncation():
    import copyreg

    class _BytearrayBomb:
        def __reduce__(self):
            return (bytearray, (10_000_000_000,))

    class _SetRangeBomb:
        def __reduce__(self):
            return (set, (range(10**9),))

    class _ReconstructorBomb:
        def __reduce__(self):
            return (copyreg._reconstructor, (bytearray, bytearray, 10_000_000_000))

    for payload in (_BytearrayBomb(), _SetRangeBomb(), _ReconstructorBomb()):
        with pytest.raises(pickle.UnpicklingError):
            importers.safe_loads(pickle.dumps(payload, protocol=4))

    # Legitimate bytearrays and small ranges still unpickle cleanly.
    assert importers.safe_loads(pickle.dumps(bytearray(b"ok"), protocol=4)) == bytearray(b"ok")
    assert importers.safe_loads(pickle.dumps(range(5), protocol=4)) == range(5)

    # Oversized zlib streams raise instead of silently truncating.
    big = zlib.compress(b"A" * 2048)
    with pytest.raises(ValueError, match="exceeds"):
        importers._decompress_limited(big, limit=512)


def test_importer_hardening_cmyk_image_non_image_core_and_prompt_queue_item_errors(server, tmp_path):
    importer = importers.Importer(server.services.queue)

    # CMYK image saves cleanly to PNG via encode_image_bytes.
    cmyk = Image.new("CMYK", (8, 8), (0, 255, 0, 0))
    upload_id = importer.store_image(cmyk)
    assert upload_id

    # Non-image core value for an ImageNode does not crash core_value().
    mapper = importers.Mapper("img2img", importer.store_image)
    assert mapper.core_value("init_img", 7) == 7

    # Prompt Queue isolates per-item exceptions (e.g. lone surrogates rejected by SQLite UTF-8)
    # without aborting valid items in the same import batch.
    pq_path = tmp_path / "pq.json"
    pq_path.write_text(
        json.dumps({"items": [{"prompt": "bad \ud800", "status": "pending"}, {"prompt": "good prompt", "status": "pending"}]}),
        encoding="utf-8",
    )
    report = importer.prompt_queue(str(pq_path))
    assert report.errors == 1 and report.queued == 1

