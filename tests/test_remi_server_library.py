"""The gallery (filters, sort, stars, zip, delete, reveal) and PNG Info."""

import io
import os
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import piexif
import piexif.helper
import pytest
from PIL import Image, PngImagePlugin

from remi.library import GalleryIndex, GalleryQuery, category_of, model_of
from remi.server.routes import library as routes
from remi.testing import webui_state


@pytest.fixture(scope="module")
def webui(tmp_path_factory):
    root = tmp_path_factory.mktemp("outputs")
    options = {
        "outdir_samples": "",
        "outdir_txt2img_samples": str(root / "txt2img"),
        "outdir_img2img_samples": str(root / "img2img"),
        "outdir_extras_samples": str(root / "extras"),
        "outdir_grids": "",
        "outdir_txt2img_grids": str(root / "grids"),
        "outdir_save": str(root / "saved"),
    }
    with webui_state(options) as state:
        state.root = root
        yield state


def write_png(path, size=(64, 32), text=None, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    if text:
        info.add_text("parameters", text)
    for key, value in (extra or {}).items():
        info.add_itxt(key, value)
    Image.new("RGB", size, (30, 60, 90)).save(path, pnginfo=info)
    return str(path)


def infotext(prompt, model, seed=1):
    return f"{prompt}\nNegative prompt: ugly\nSteps: 20, Sampler: Euler, Seed: {seed}, Size: 64x32, Model: {model}"


@pytest.fixture
def library(server, webui, tmp_path):
    files = server.services.files
    base = time.time() - 1000
    made = {}
    for index, (name, folder, tab, text, size) in enumerate(
        [
            ("fox.png", "txt2img", "txt2img", infotext("a red fox", "anima-v1"), (64, 32)),
            ("whale.png", "txt2img", "txt2img", infotext("a blue whale", "sdxl"), (32, 64)),
            ("grid.png", "grids", "txt2img", infotext("a red fox grid", "anima-v1"), (128, 64)),
            ("old.png", "img2img", None, infotext("repainted fox", "anima-v1"), (40, 40)),
            ("upscaled.png", "extras", "extras", None, (256, 128)),
        ]
    ):
        path = write_png(webui.root / folder / f"{tmp_path.name}-{name}", size, text)
        record = files.register_output(path, tab=tab, infotext=text, created=base + index * 100)
        made[name] = record.id
    return made


def ids(response):
    return [item["id"] for item in response.json()["items"]]


def test_categories_and_models_are_derived(library, server):
    items = {item["name"].split("-", 1)[1]: item for item in server.client.get("/api/v2/gallery").json()["items"]}
    assert {name: item["category"] for name, item in items.items()} == {"fox.png": "txt2img", "whale.png": "txt2img", "grid.png": "grids", "old.png": "img2img", "upscaled.png": "extras"}
    assert items["fox.png"]["model"] == "anima-v1" and items["upscaled.png"]["model"] is None
    assert (items["whale.png"]["width"], items["whale.png"]["height"]) == (32, 64) and items["fox.png"]["size"] > 0


def test_filters_combine(library, server):
    get = lambda **params: ids(server.client.get("/api/v2/gallery", params=params))  # noqa: E731
    assert get(model="anima-v1") == [library["old.png"], library["grid.png"], library["fox.png"]]
    assert get(category="grids") == [library["grid.png"]]
    assert get(q="red fox") == [library["grid.png"], library["fox.png"]]
    assert get(q="anima repainted") == [library["old.png"]]
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 950)) + time.strftime("%z")
    since = since[:-2] + ":" + since[-2:]
    assert library["fox.png"] not in get(since=since) and library["whale.png"] in get(since=since)
    assert server.client.get("/api/v2/gallery", params={"since": "yesterday"}).status_code == 422


def test_sorting_and_paging(library, server):
    newest = ids(server.client.get("/api/v2/gallery"))
    assert newest == [library[name] for name in ("upscaled.png", "old.png", "grid.png", "whale.png", "fox.png")]
    assert ids(server.client.get("/api/v2/gallery", params={"sort": "oldest"})) == newest[::-1]
    names = [item["name"] for item in server.client.get("/api/v2/gallery", params={"sort": "name"}).json()["items"]]
    assert names == sorted(names)
    assert ids(server.client.get("/api/v2/gallery", params={"sort": "largest"}))[0] == library["upscaled.png"]

    for sort in ("newest", "oldest", "name", "largest"):
        seen, cursor = [], None
        while True:
            page = server.client.get("/api/v2/gallery", params={"sort": sort, "limit": 2, **({"cursor": cursor} if cursor else {})}).json()
            assert page["total"] == (5 if cursor is None else None)  # counted for the first page only
            seen += [item["id"] for item in page["items"]]
            cursor = page["next_cursor"]
            if not cursor:
                break
        assert sorted(seen) == sorted(newest) and len(seen) == 5, sort


def test_facets(library, server):
    facets = server.client.get("/api/v2/gallery/facets").json()
    assert facets["total"] == 5 and facets["starred"] == 0
    assert facets["models"][0] == {"name": "anima-v1", "count": 3}
    categories = {entry["name"]: entry["count"] for entry in facets["categories"]}
    assert categories == {"txt2img": 2, "img2img": 1, "extras": 1, "grids": 1, "saved": 0, "other": 0}
    assert sum(entry["count"] for entry in facets["folders"]) == 5
    assert facets["oldest"] < facets["newest"]


def test_folders_are_named_below_the_output_folders_and_filter(library, server, webui):
    # every output folder of the fixture is below webui.root: named relative to it, "/"-separated
    facets = server.client.get("/api/v2/gallery/facets").json()
    folders = {entry["name"]: entry["count"] for entry in facets["folders"]}
    assert folders == {"txt2img": 2, "grids": 1, "img2img": 1, "extras": 1}
    assert [entry["name"] for entry in facets["folders"]] == sorted(folders)
    assert not any(str(webui.root) in name for name in folders)  # never an absolute path

    get = lambda **params: ids(server.client.get("/api/v2/gallery", params=params))  # noqa: E731
    assert get(folder="txt2img") == [library["whale.png"], library["fox.png"]]
    assert get(folder="grids", model="anima-v1") == [library["grid.png"]]
    assert get(folder="nowhere") == []
    # a name, never a path: an absolute folder or one climbing out matches nothing
    assert get(folder=str(webui.root / "txt2img")) == [] and get(folder="../txt2img") == []
    items = {item["id"]: item for item in server.client.get("/api/v2/gallery").json()["items"]}
    assert items[library["fox.png"]]["folder"] == "txt2img"
    assert server.client.get(f"/api/v2/gallery/{library['grid.png']}").json()["folder"] == "grids"


def test_a_folder_filter_keeps_out_its_subfolders(library, server, webui, tmp_path):
    files = server.services.files
    nested = write_png(webui.root / "txt2img" / "2026-11-29" / f"{tmp_path.name}-dated.png")
    record = files.register_output(nested, tab="txt2img", infotext=infotext("a dated fox", "anima-v1"))
    get = lambda **params: ids(server.client.get("/api/v2/gallery", params=params))  # noqa: E731
    assert get(folder="txt2img/2026-11-29") == [record.id]
    assert record.id not in get(folder="txt2img")
    folders = {entry["name"]: entry["count"] for entry in server.client.get("/api/v2/gallery/facets").json()["folders"]}
    assert folders["txt2img/2026-11-29"] == 1 and folders["txt2img"] == 2


def test_folder_names(tmp_path):
    from remi.library import folder_name, folder_roots

    output = tmp_path / "output"
    roots = folder_roots([str(output / "txt2img-images"), str(output / "txt2img-images" / "hires"), str(output / "images"), str(tmp_path / "d" / "images")])
    # the outermost output folders, named by their last part, or more where two share it
    assert dict(roots) == {str(output / "images"): "output/images", str(output / "txt2img-images"): "txt2img-images", str(tmp_path / "d" / "images"): "d/images"}
    assert folder_name(str(output / "txt2img-images" / "2026-11-29"), roots) == "txt2img-images/2026-11-29"
    assert folder_name(str(output / "txt2img-images" / "hires"), roots) == "txt2img-images/hires"
    assert folder_name(str(output / "txt2img-images"), roots) == "txt2img-images"
    assert folder_name(str(tmp_path / "d" / "images"), roots) == "d/images"
    # outside the output folders: the last two parts, never the absolute path
    assert folder_name(str(tmp_path / "elsewhere" / "deep" / "renders"), roots) == "…/deep/renders"
    assert folder_name(str(tmp_path / "elsewhere"), ()).startswith("…/")


def test_stars(library, server):
    assert server.client.post("/api/v2/gallery/star", json={"ids": [library["fox.png"], library["whale.png"]]}).json() == {"count": 2}
    assert ids(server.client.get("/api/v2/gallery", params={"starred": True})) == [library["whale.png"], library["fox.png"]]
    server.client.post("/api/v2/gallery/star", json={"ids": [library["whale.png"]], "starred": False})
    assert server.client.get(f"/api/v2/gallery/{library['fox.png']}").json()["starred"] is True
    assert server.client.get("/api/v2/gallery/facets").json()["starred"] == 1


def test_delete_keeps_or_removes_the_file(library, server):
    files = server.services.files
    kept, removed = files.get(library["fox.png"]).path, files.get(library["whale.png"]).path
    assert server.client.post("/api/v2/gallery/delete", json={"ids": [library["fox.png"]]}).json() == {"count": 1}
    assert os.path.exists(kept) and library["fox.png"] not in ids(server.client.get("/api/v2/gallery"))
    assert server.client.post("/api/v2/gallery/delete", json={"ids": [library["whale.png"], "unknownid12345"], "delete_files": True}).json() == {"count": 1}
    assert not os.path.exists(removed)
    assert server.client.get("/api/v2/gallery/facets").json()["total"] == 3


def test_files_gone_from_disk_drop_out(library, server):
    os.remove(server.services.files.get(library["old.png"]).path)
    page = server.client.get("/api/v2/gallery").json()
    assert library["old.png"] not in [item["id"] for item in page["items"]] and page["total"] == 4
    assert server.client.get(f"/api/v2/gallery/{library['old.png']}").status_code == 404


def test_an_unmounted_drive_hides_its_images_until_it_is_back(library, server, webui, tmp_path):
    files = server.services.files
    folder = webui.root / "drive" / tmp_path.name
    path = write_png(folder / "away.png", text=infotext("far away", "anima-v1"))
    record = files.register_output(path, tab="txt2img", infotext=infotext("far away", "anima-v1"))
    server.client.post("/api/v2/gallery/star", json={"ids": [record.id]})
    files.thumbnail(record, 128)
    unmounted = folder.with_name(folder.name + "-unmounted")
    os.rename(folder, unmounted)  # the whole folder is gone, like a drive that is not mounted

    page = server.client.get("/api/v2/gallery").json()
    assert record.id not in [item["id"] for item in page["items"]] and len(page["items"]) == 5
    # the counts match what can be shown: no "Images: 6" over five tiles
    assert page["total"] == 5 and server.client.get("/api/v2/gallery/facets").json()["total"] == 5
    assert server.client.get(f"/api/v2/gallery/{record.id}").status_code == 404
    assert not files.is_removed(path) and list(files.thumbs_dir.glob(f"{record.id}-*.webp"))

    os.rename(unmounted, folder)
    server.services.files.register_output(write_png(tmp_path / "touch.png"))  # any index change looks again at once
    back = server.client.get("/api/v2/gallery", params={"starred": True}).json()
    assert [item["id"] for item in back["items"]] == [record.id] and back["items"][0]["starred"] is True and back["total"] == 1
    assert files.scan_outputs([str(folder)]) == 0  # still indexed: nothing to add


def test_a_deleted_file_leaves_the_index_but_is_found_again_if_it_comes_back(library, server, webui):
    files = server.services.files
    path = files.get(library["old.png"]).path
    data = Path(path).read_bytes()
    os.remove(path)
    assert library["old.png"] not in ids(server.client.get("/api/v2/gallery"))
    assert not files.is_removed(path)
    with open(path, "wb") as file:
        file.write(data)
    assert files.scan_outputs([os.path.dirname(path)]) >= 1  # the shared folder also holds other tests' images
    assert any(item["name"] == os.path.basename(path) for item in server.client.get("/api/v2/gallery").json()["items"])


def test_a_page_reads_past_missing_files(server, webui, tmp_path):
    files = server.services.files
    folder = webui.root / "many" / tmp_path.name
    made = [files.register_output(write_png(folder / f"{index:02}.png"), created=1000.0 + index).id for index in range(6)]
    unmounted = str(tmp_path / "not-mounted")
    for record_id in made[1:5]:  # on a drive that is not there: kept in the index, left out of pages
        files._db.execute("UPDATE files SET path = ? || '/' || name WHERE id = ?", (unmounted, record_id))
    seen, cursor, pages = [], None, 0
    while True:
        page = server.client.get("/api/v2/gallery", params={"sort": "oldest", "limit": 1, **({"cursor": cursor} if cursor else {})}).json()
        pages += 1
        seen += [item["id"] for item in page["items"] if item["id"] in made]
        cursor = page["next_cursor"]
        if not cursor or pages > 20:
            break
    assert seen == [made[0], made[5]]
    assert files._db.execute(f"SELECT COUNT(*) FROM files WHERE id IN ({','.join('?' * 4)})", made[1:5]).fetchone()[0] == 4


def test_the_index_syncs_only_after_the_file_index_changed(server, tmp_path):
    calls = []
    index = GalleryIndex(server.services.files, folders=lambda: calls.append(1) or [])
    index.list()
    index.list()
    index.facets()
    assert len(calls) == 1
    server.services.files.register_output(write_png(tmp_path / "new.png"))
    assert index.list()[2] == 1 and len(calls) == 2
    index.close()


def test_zip_packs_the_originals(library, server):
    response = server.client.post("/api/v2/gallery/zip", json={"ids": [library["fox.png"], library["grid.png"], "unknownid12345"]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["count"] == 2 and result["name"].endswith(".zip")
    download = server.client.get(f"/api/v2/files/{result['id']}", params={"download": 1})
    assert download.status_code == 200 and "attachment" in download.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        names = archive.namelist()
        assert len(names) == 2 and all(name.endswith(".png") for name in names)
        assert archive.read(names[0])[:8] == b"\x89PNG\r\n\x1a\n"
    assert server.client.post("/api/v2/gallery/zip", json={"ids": ["unknownid12345"]}).status_code == 404


def test_zip_skips_files_deleted_meanwhile_and_leaves_no_temp_file(library, server, monkeypatch):
    files = server.services.files
    index = GalleryIndex(files)
    records = {file_id: files.get(file_id) for file_id in (library["fox.png"], library["whale.png"])}
    monkeypatch.setattr(files, "get", lambda file_id: records.get(file_id))  # looked up before the file went
    os.remove(records[library["whale.png"]].path)
    path, count = index.export_zip([library["fox.png"], library["whale.png"]])
    with zipfile.ZipFile(path) as archive:
        assert count == 1 and len(archive.namelist()) == 1
    os.remove(records[library["fox.png"]].path)
    with pytest.raises(ValueError):
        index.export_zip([library["fox.png"]])
    assert list(path.parent.glob("*.tmp")) == []
    index.close()


def test_old_exports_are_pruned_with_their_index_rows(library, server):
    response = server.client.post("/api/v2/gallery/zip", json={"ids": [library["fox.png"]]}).json()
    files = server.services.files
    record = files.get(response["id"])
    index = GalleryIndex(files)
    assert index.prune_exports() == 0 and files.get(response["id"]) is not None
    old = time.time() - 7200
    os.utime(record.path, (old, old))
    files._db.execute("UPDATE files SET created = ? WHERE id = ?", (old, record.id))
    assert index.prune_exports() == 1
    assert not os.path.exists(record.path)
    assert files._db.execute("SELECT COUNT(*) FROM files WHERE kind = 'export'").fetchone()[0] == 0
    index.close()


def test_pruning_exports_keeps_a_zip_saved_outside_the_exports_folder(library, server, tmp_path):
    files = server.services.files
    saved = tmp_path / "save-folder" / "kept.zip"
    saved.parent.mkdir()
    saved.write_bytes(b"PK\x05\x06" + b"\0" * 18)
    record = files.register_path(saved, kind="export")
    old = time.time() - 7200
    os.utime(saved, (old, old))
    files._db.execute("UPDATE files SET created = ? WHERE id = ?", (old, record.id))
    index = GalleryIndex(files)
    index.prune_exports()
    assert saved.exists() and files.get(record.id) is None  # the download link expires, the user's zip stays
    index.close()


def test_reveal_is_guarded(library, server, monkeypatch):
    from modules import shared
    from remi import library as library_module

    opened = []
    monkeypatch.setattr(library_module, "reveal", opened.append)
    assert server.client.post(f"/api/v2/gallery/{library['fox.png']}/reveal").status_code == 200
    assert opened == [server.services.files.get(library["fox.png"]).path]
    assert server.client.post("/api/v2/gallery/unknownid12345/reveal").status_code == 404

    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", True)
    assert server.client.post(f"/api/v2/gallery/{library['fox.png']}/reveal").status_code == 403
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", False)
    monkeypatch.setattr(routes, "_local", lambda request: False)
    response = server.client.post(f"/api/v2/gallery/{library['fox.png']}/reveal")
    assert response.status_code == 403 and "WebUI machine" in response.json()["detail"]
    assert len(opened) == 1


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="time.tzset is POSIX only")
def test_a_since_or_until_without_an_offset_is_utc(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    time.tzset()
    try:
        assert routes._instant("2026-01-01T00:00", "since") == routes._instant("2026-01-01T00:00:00Z", "since") == 1767225600
        assert routes._instant("2026-01-01T08:00+08:00", "until") == 1767225600
    finally:
        monkeypatch.undo()
        time.tzset()


def test_local_clients_are_loopback_only():
    request = lambda host: SimpleNamespace(client=SimpleNamespace(host=host))  # noqa: E731
    assert routes._local(request("127.0.0.1")) and routes._local(request("::1"))
    assert not routes._local(request("192.168.1.20")) and not routes._local(SimpleNamespace(client=None))
    proxied = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={"x-forwarded-for": "203.0.113.9"})
    assert not routes._local(proxied)


def test_model_and_category_helpers(tmp_path):
    assert model_of('x\nSteps: 1, Model: "a, b", Seed: 2') == "a, b"
    assert model_of("x\nSteps: 1") is None and model_of(None) is None
    folders = [("grids", str(tmp_path / "g")), ("txt2img", str(tmp_path / "t"))]
    assert category_of(str(tmp_path / "g" / "a.png"), "txt2img", folders) == "grids"
    assert category_of(str(tmp_path / "t" / "a.png"), None, folders) == "txt2img"
    assert category_of(str(tmp_path / "x.png"), "extras", folders) == "extras"
    assert category_of(str(tmp_path / "x.png"), None, folders) == "other"


def test_the_first_sync_resolves_each_folder_once(tmp_path, monkeypatch):
    from remi import library
    from remi.files import FileStore

    saved, other = tmp_path / "saved", tmp_path / "other"
    saved.mkdir()
    other.mkdir()
    files = FileStore(tmp_path / "data")
    for number in range(25):
        for folder in (saved, other):
            path = write_png(folder / f"{number}.png")
            files.register_output(path, tab="txt2img")
    folders = [("saved", os.path.realpath(saved))]
    index = GalleryIndex(files, folders=lambda: folders)
    resolved = []
    real = os.path.realpath
    monkeypatch.setattr(library.os.path, "realpath", lambda path, *args, **kwargs: resolved.append(path) or real(path, *args, **kwargs))
    try:
        assert index.sync() == 50
        monkeypatch.undo()
        categories = {item.record.path: item.category for item in index.list(GalleryQuery(), limit=100)[0]}
        assert categories == {os.path.realpath(path): "saved" if path.parent == saved else "txt2img" for path in [*saved.iterdir(), *other.iterdir()]}
        assert len(resolved) <= 2 + len(folders), resolved
    finally:
        index.close()
        files.close()


def test_the_index_follows_outputs_registered_later(server, webui, tmp_path):
    index = GalleryIndex(server.services.files, folders=list)
    assert index.list()[2] == 0
    path = write_png(tmp_path / "later.png", text=infotext("late", "m1"))
    server.services.files.register_output(path, tab="img2img", infotext=infotext("late", "m1"))
    items, _cursor, total = index.list()
    assert total == 1 and items[0].model == "m1" and items[0].category == "img2img"
    index.close()


# region PNG Info


def upload(server, data, name="image.png"):
    response = server.client.post("/api/v2/uploads", files={"file": (name, data, "application/octet-stream")})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_png_info_lists_parameters_text_chunks_and_chunks(server, tmp_path):
    path = write_png(tmp_path / "info.png", text=infotext("a cat", "anima-v1", seed=42), extra={"workflow": '{"nodes": []}'})
    file_id = upload(server, Path(path).read_bytes())
    response = server.client.post("/api/v2/pnginfo", json={"file_id": file_id})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["format"] == "PNG" and (data["width"], data["height"]) == (64, 32) and data["infotext"].startswith("a cat")
    assert data["params"]["Seed"] == "42" and data["params"]["Model"] == "anima-v1" and data["params"]["Prompt"] == "a cat"
    entries = {(entry["group"], entry["key"]): entry["value"] for entry in data["entries"]}
    assert entries[("Image", "Mode")] == "RGB" and entries[("Metadata", "workflow")] == '{"nodes": []}'
    types = [chunk["type"] for chunk in data["chunks"]]
    assert types[0] == "IHDR" and types[-1] == "IEND" and "IDAT" in types
    assert {chunk.get("key") for chunk in data["chunks"] if chunk["type"] in ("tEXt", "iTXt")} == {"parameters", "workflow"}


def test_png_info_reads_jpeg_exif(server):
    exif = piexif.dump({"0th": {piexif.ImageIFD.Make: b"Remi"}, "Exif": {piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump("a dog\nSteps: 5, Seed: 3", encoding="unicode")}})
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (1, 2, 3)).save(buffer, format="JPEG", exif=exif)
    data = server.client.post("/api/v2/pnginfo", json={"file_id": upload(server, buffer.getvalue(), "a.jpg")}).json()
    assert data["format"] == "JPEG" and data["infotext"].startswith("a dog") and data["chunks"] == []
    entries = {(entry["group"], entry["key"]): entry["value"] for entry in data["entries"]}
    assert entries[("EXIF", "Make")] == "Remi" and entries[("EXIF Exif", "UserComment")].startswith("a dog")


def test_png_info_of_an_image_without_metadata(server):
    buffer = io.BytesIO()
    Image.new("L", (5, 5)).save(buffer, format="PNG")
    data = server.client.post("/api/v2/pnginfo", json={"file_id": upload(server, buffer.getvalue())}).json()
    assert data["infotext"] is None and data["params"] == {} and data["mode"] == "L"
    assert server.client.post("/api/v2/pnginfo", json={"file_id": "unknownid12345"}).status_code == 404


def test_png_info_refuses_a_decompression_bomb(server, monkeypatch):
    buffer = io.BytesIO()
    Image.new("L", (64, 64)).save(buffer, format="PNG")
    file_id = upload(server, buffer.getvalue())
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # 64×64 is over twice the limit: an error, not a warning
    response = server.client.post("/api/v2/pnginfo", json={"file_id": file_id})
    assert response.status_code == 415


def test_png_info_bounds_the_text_entries(server, tmp_path):
    from remi import image_meta

    path = write_png(tmp_path / "many.png", extra={f"key{index}": "x" * 30_000 for index in range(260)})
    data = image_meta.read_metadata(path)
    metadata = [entry for entry in data["entries"] if entry["group"] == "Metadata"]
    assert len(metadata) <= image_meta.MAX_INFO_ENTRIES
    assert sum(len(entry["value"]) for entry in metadata) <= image_meta.MAX_TOTAL_CHARS


# endregion


def test_totals_leave_out_a_whole_missing_output_folder(server, webui, tmp_path):
    """Thousands of index rows under a folder that is gone (moved, unmounted):
    the first page says 0 images, not a count of tiles that never load."""

    files = server.services.files
    folder = webui.root / "gone" / tmp_path.name / "2026-10-01"
    made = [files.register_output(write_png(folder / f"{index}.png")).id for index in range(3)]
    kept = files.register_output(write_png(webui.root / "kept" / tmp_path.name / "here.png")).id
    before = server.client.get("/api/v2/gallery").json()["total"]
    for path in sorted(folder.parent.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    folder.parent.rmdir()
    page = server.client.get("/api/v2/gallery", params={"limit": 200}).json()
    assert page["total"] == before - 3 == len(page["items"]) and kept in ids_of(page)
    assert not set(made) & set(ids_of(page))
    assert files._db.execute(f"SELECT COUNT(*) FROM files WHERE id IN ({','.join('?' * 3)})", made).fetchone()[0] == 3  # kept for when it is back


def ids_of(page):
    return [item["id"] for item in page["items"]]


def _plans(index, query):
    """``(page plan, count plan)`` of ``index.list(query)``: the statements it runs, explained."""

    statements: list[str] = []
    index._db.set_trace_callback(statements.append)
    try:
        index.list(query)
    finally:
        index._db.set_trace_callback(None)

    def explain(sql):
        return " | ".join(row[3] for row in index._db.execute("EXPLAIN QUERY PLAN " + sql))

    page = next(sql for sql in statements if sql.startswith("SELECT") and " ORDER BY " in sql and "LEFT JOIN" not in sql)
    count = next(sql for sql in statements if sql.startswith("SELECT COUNT(*)") and "JOIN gallery_meta" in sql)
    return explain(page), explain(count)


def test_the_gallery_sorts_and_the_star_filter_are_served_by_indexes(tmp_path):
    """With 100k outputs, sorting by name or size and showing the starred ones read and
    sorted every output (65-138 ms a page): only the newest-first order had an index."""
    from remi.files import FileStore
    from remi.library import GalleryQuery

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        for width in (8, 12, 10):
            files.save_output_image(Image.new("RGB", (width, 8)), f"a {width}")
        page, count = _plans(index, GalleryQuery(sort="name"))
        assert "files_kind_name" in page and "TEMP B-TREE FOR ORDER BY" not in page
        assert "COVERING INDEX files_kind_created_id" in count  # the total reads no table rows of files
        page, _count = _plans(index, GalleryQuery(sort="largest"))
        assert "files_kind_area" in page and "TEMP B-TREE FOR ORDER BY" not in page
        page, count = _plans(index, GalleryQuery(starred=True))
        assert "gallery_meta_starred" in page and "gallery_meta_starred" in count
        page, count = _plans(index, GalleryQuery(starred=False))  # most outputs: read in the page's order
        assert "gallery_meta_starred" not in page and "files_kind_created_id" in page
    finally:
        index.close()
        files.close()


def test_an_existing_gallery_database_gets_the_indexes(tmp_path):
    import sqlite3
    from contextlib import closing

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    GalleryIndex(files, folders=list).close()
    files.close()
    with closing(sqlite3.connect(tmp_path / "files" / "files.db")) as db, db:  # as an older version left it
        for name in ("files_kind_created_id", "files_kind_name", "files_kind_area", "gallery_meta_starred"):
            db.execute(f"DROP INDEX {name}")
        db.execute("CREATE INDEX files_kind_created ON files(kind, created DESC)")
    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        names = {name for (name,) in index._db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert {"files_kind_created_id", "files_kind_name", "files_kind_area", "gallery_meta_starred"} <= names
        assert "files_kind_created" not in names  # replaced by the covering one
    finally:
        index.close()
        files.close()


def test_the_facets_are_kept_until_the_outputs_change(tmp_path):
    """The facets are three passes over every output (228 ms with 100k): the gallery asks
    for them on every visit. They are counted again only once the outputs changed (a new
    output, a star, a removal) or a folder went missing."""
    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        first = files.save_output_image(Image.new("RGB", (8, 8)), "a\nSteps: 20, Model: anima")
        facets = index.facets()
        assert facets["total"] == 1 and facets["models"] == [{"name": "anima", "count": 1}]
        statements: list[str] = []
        index._db.set_trace_callback(statements.append)
        try:
            again = index.facets()
        finally:
            index._db.set_trace_callback(None)
        assert again == facets and not [sql for sql in statements if "GROUP BY" in sql or "MIN(" in sql]
        again["models"].clear()  # a caller's copy
        assert index.facets()["models"] == [{"name": "anima", "count": 1}]
        index.set_starred([first.id], True)  # this connection's write
        assert index.facets()["starred"] == 1
        files.save_output_image(Image.new("RGB", (8, 8)), "b\nSteps: 20, Model: flux")  # the file store's connection
        assert index.facets()["total"] == 2
        index.delete([first.id], delete_files=True)
        assert index.facets()["total"] == 1 and index.facets()["starred"] == 0
    finally:
        index.close()
        files.close()


# region Append-incremental index maintenance


def _fresh_facets(files, folders) -> dict:
    """The facets a brand-new index computes: the ground truth caches compare to."""

    other = GalleryIndex(files, folders=folders)
    try:
        return other.facets()
    finally:
        other.close()


def test_append_pure_writes_take_the_incremental_path(tmp_path):
    """After a plain output insert the index follows it reading only the new
    rows: no full path scan, no aggregate pass, and every rowid-ranged query
    plans as an INTEGER PRIMARY KEY search rather than a files scan."""

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        files.save_output_image(Image.new("RGB", (8, 8)), "a\nSteps: 20, Model: m1")
        index.facets()  # cache the first state
        files.save_output_image(Image.new("RGB", (8, 8)), "b\nSteps: 20, Model: m2")
        statements: list[str] = []
        index._db.set_trace_callback(statements.append)
        try:
            assert index.facets()["total"] == 2
            _items, _cursor, total = index.list(limit=10)
            assert total == 2
        finally:
            index._db.set_trace_callback(None)
        assert not [sql for sql in statements if "GROUP BY" in sql]
        assert not [sql for sql in statements if "LEFT JOIN" in sql and "f.rowid >" not in sql]
        assert not [sql for sql in statements if "SELECT path FROM files WHERE kind = 'output'" in sql]
        # all four append queries (confirm count, bounded scan, dirs, facet rows);
        # the trace callback hands back the statements with bound values inlined
        rowid_queries = [sql for sql in statements if sql.startswith("SELECT") and "rowid >" in sql]
        assert len(rowid_queries) == 4
        for sql in rowid_queries:
            plan = " | ".join(row[3] for row in index._db.execute("EXPLAIN QUERY PLAN " + sql))
            assert "USING INTEGER PRIMARY KEY" in plan and "SCAN" not in plan, plan
    finally:
        index.close()
        files.close()


def test_append_a_write_after_the_stamp_leaves_no_facet_baseline(tmp_path):
    """A write landing after the version stamp but inside a facets() call makes
    the computed snapshot ambiguous: no ``_facet_mark`` baseline is recorded and
    the next call sees every row."""

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        first = files.save_output_image(Image.new("RGB", (8, 8)), "a\nSteps: 20, Model: m")
        index.facets()
        index.set_starred([first.id], True)  # meta-only change: the next facets() rebuilds
        injected: dict[str, bool] = {}
        real_mark = index._files_mark

        def mark_with_write(head):
            if not injected:
                injected["done"] = True
                files.save_output_image(Image.new("RGB", (8, 8)), "b\nSteps: 20, Model: m2")
            return real_mark(head)

        index._files_mark = mark_with_write
        try:
            facets = index.facets()
        finally:
            index._files_mark = real_mark
        assert facets["starred"] == 1 and index._facet_mark is None
        # the newcomer gets its meta on the next sync and both rows count
        assert index.facets() == _fresh_facets(files, list)
        assert index.facets()["total"] == 2
    finally:
        index.close()
        files.close()


def test_append_then_any_change_matches_a_fresh_rebuild(tmp_path):
    """Appends, stars, boards, deletions, missing/restore, force and rowid reuse
    all leave the index identical to an independent rebuild on the same store."""

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    folders = list
    index = GalleryIndex(files, folders=folders)
    try:
        base = time.time() - 1000

        def check() -> int:
            _items, _cursor, total = index.list(limit=500)
            mine = index.facets()
            assert mine == _fresh_facets(files, folders)
            return total

        def add(name, *, model="m1", created=None, tab="txt2img", directory=None):
            path = write_png((directory or files.outputs_dir) / name)
            return files.register_output(path, tab=tab, infotext=infotext(name, model), created=created)

        first = add("one.png", created=base + 50)
        assert check() == 1
        second = add("two.png", model="m2", created=base + 10)  # created out of rowid order
        assert check() == 2
        third = add("three.png", directory=tmp_path / "other-dir")  # a new directory
        assert check() == 3
        index.set_starred([first.id], True)
        assert check() == 3
        board = index.create_board("b")
        index.add_to_board(board["id"], [first.id])
        assert check() == 3
        # gone from disk: marked missing on the next visit, back on restore
        os.unlink(second.path)
        index.list(limit=50)
        assert index.facets() == _fresh_facets(files, folders)
        write_png(Path(second.path))
        index._restore_returned(force=True)
        assert check() == 3
        index.delete([third.id], delete_files=True)
        assert check() == 2
        index.sync(force=True)
        assert check() == 2
        # a deleted newest rowid reused by the next insert: no longer provably append-only
        last = add("four.png")
        assert check() == 3
        files.delete(last.id, delete_file=True)
        assert check() == 2
        add("five.png")
        assert check() == 3
    finally:
        index.close()
        files.close()


def test_late_insert_after_the_sync_bound_is_picked_up_next_call(tmp_path):
    """An output committed after the sync's rowid bound is not recorded as
    synced: the next ordinary sync/list/facets sees it."""

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        index.sync()
        planted = {"done": False}
        real = index._restore_returned

        def plant(*, force: bool = False) -> None:  # runs after the last sync query
            if not planted["done"]:
                planted["done"] = True
                files.save_output_image(Image.new("RGB", (8, 8)), "late\nSteps: 20, Model: m")
            real(force=force)

        index._restore_returned = plant
        try:
            files.save_output_image(Image.new("RGB", (8, 8)), "early\nSteps: 20, Model: m")
            assert index.sync() == 1  # the planted insert landed after the bound
        finally:
            index._restore_returned = real
        assert index.list()[2] == 2 and index.facets()["total"] == 2
    finally:
        index.close()
        files.close()


def test_late_insert_from_a_second_connection_is_picked_up(tmp_path):
    """Writes through another FileStore connection move ``data_version``, not the
    local counters: the full (still rowid-bounded) rescan picks them up."""

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    other = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        index.sync()
        other.save_output_image(Image.new("RGB", (8, 8)), "other\nSteps: 20, Model: m")
        assert index.list()[2] == 1
        files.save_output_image(Image.new("RGB", (8, 8)), "own\nSteps: 20, Model: m")
        assert index.facets()["total"] == 2
    finally:
        index.close()
        other.close()
        files.close()


def test_bounded_batches_stop_at_the_starting_high_water(tmp_path):
    """A sync drains to the state it started from: inserts landing meanwhile
    finish it rather than extending it (they are the next sync's work)."""

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        with pytest.raises(ValueError):
            index.sync(batch=0)
        for i in range(12):
            files.save_output_image(Image.new("RGB", (8, 8)), f"p{i}\nSteps: 20, Model: m")
        planted = {"done": False}
        real = index._restore_returned

        def plant(*, force: bool = False) -> None:
            if not planted["done"]:
                planted["done"] = True
                files.save_output_image(Image.new("RGB", (8, 8)), "late\nSteps: 20, Model: m")
            real(force=force)

        index._restore_returned = plant
        try:
            assert index.sync(batch=5) == 12
        finally:
            index._restore_returned = real
        assert index.sync() == 1  # the late row is next-round work, not this round's
    finally:
        index.close()
        files.close()


# endregion


def test_force_sync_repicks_a_row_written_past_the_counters(tmp_path):
    """A row inserted on the shared connection after a rolled-back transaction —
    like an out-of-band repair — never moved the store's counters, stays
    invisible to a normal sync, but a force refresh bounds at a fresh max rowid
    and indexes it alongside the untouched first record."""

    import pytest

    from remi.files import FileStore

    files = FileStore(tmp_path / "files")
    index = GalleryIndex(files, folders=list)
    try:
        first = files.save_output_image(Image.new("RGB", (8, 8)), "a\nSteps: 20, Model: m")
        index.sync()
        row = files.get(first.id)
        rolled_path = str(Path(files.outputs_dir) / "rolled-back.png")  # never committed — no file needed
        with pytest.raises(RuntimeError, match="abort"), index._tx() as db:
            db.execute(
                "INSERT INTO files (id, kind, path, name, mime, size, width, height, created, job_id, tab, infotext, sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("rolled-back-1", row.kind, rolled_path, "rolled-back.png", row.mime, row.size, row.width, row.height, row.created, row.job_id, row.tab, row.infotext, None),
            )
            raise RuntimeError("abort")  # the transaction rolls back entirely
        repaired_path = write_png(Path(files.outputs_dir) / "repaired-2.png")
        with index._tx() as db:
            db.execute(
                "INSERT INTO files (id, kind, path, name, mime, size, width, height, created, job_id, tab, infotext, sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("repaired-2", row.kind, repaired_path, "repaired-2.png", row.mime, row.size, row.width, row.height, row.created, row.job_id, row.tab, row.infotext, None),
            )
            assert db.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 2  # first row was never deleted
            max_rowid = db.execute("SELECT MAX(rowid) FROM files").fetchone()[0]
            first_rowid = db.execute("SELECT rowid FROM files WHERE id = ?", (first.id,)).fetchone()[0]
        assert max_rowid > first_rowid  # MAX advanced past the stale high-water
        assert index.sync() == 0  # the counters never moved: nothing to notice
        assert index.sync(force=True) == 1  # the new rowid is past the stale bound
        assert index.facets()["total"] == 2 and index.list()[2] == 2  # both records indexed
    finally:
        index.close()
        files.close()
