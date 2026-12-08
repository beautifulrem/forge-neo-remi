"""The Prompt Workshop page (remi.pages): layout parity with the former Gradio
tab, schema export, actions (no network: requests are faked, and none is
made unless a grab / download action runs), credentials and zh_CN coverage."""

import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

EXT = Path(__file__).resolve().parents[1]
REPO = EXT.parents[1]
SCRIPT = EXT / "scripts" / "prompt_workshop.py"

_spec = importlib.util.spec_from_file_location("remi_page_harness", REPO / "tests" / "remi_page_harness.py")
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)


@pytest.fixture(scope="module")
def webui():
    from remi.testing import webui_state

    with webui_state() as state:
        yield state


@pytest.fixture
def pw(webui, tmp_path, monkeypatch):
    from remi import pages

    pages.clear()
    module = harness.load_page_script(SCRIPT, "prompt_workshop_under_test")
    monkeypatch.setattr(module, "_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(module, "_LEGACY_CONFIG_PATH", str(tmp_path / "legacy.json"))
    monkeypatch.setattr(module, "_STATE_DIR", str(tmp_path))

    def no_network(*args, **kwargs):
        raise AssertionError("unexpected outbound request")

    monkeypatch.setattr(module.requests, "get", no_network)
    yield module
    pages.clear()


@pytest.fixture
def page(pw):
    from remi import pages

    return pages.get("prompt-workshop")


# region Layout

CORE = ["quality", "subject", "character", "series", "artist", "general"]
EXTRA = ["composition", "pose", "clothing", "setting", "lighting", "features", "style", "content"]
LEGACY_MAP = {
    0: "consolidated",
    **{1 + i: name for i, name in enumerate(CORE)},
    **{7 + i: name for i, name in enumerate(EXTRA)},
    15: "gel_api_key", 16: "gel_user_id", 17: "r34_api_key", 18: "r34_user_id",
    19: "source", 20: "rating", 21: "search_tag", 22: "blacklist_tags", 23: "blacklist_cats",
    24: "count_filter_enabled", 25: "count_filter_op", 26: "count_filter_threshold", 27: "count_filter_threshold_high",
    28: "hunt_mode", 29: "count_filter_targets", 30: "post_url", 31: "preview_image", 32: "grabbed_info",
    33: "grabbed", 34: "post_id",
    **{35 + i: f"grab_{name}" for i, name in enumerate(CORE)},
    41: "preview_url",
}


def test_layout_matches_the_legacy_tab(page):
    snapshot = harness.load_snapshot(SCRIPT)
    assert snapshot["title"] == page.title == "Prompt Workshop"
    # api_key fields are masked inputs now (write-only: a saved key is never sent back);
    # the credential fields read "API key" / "User ID" (translatable) instead of the raw API parameter names
    secret = {"kind": "custom", "label": "API key"}
    user = {"label": "User ID"}
    # "Source" alone is the SPA's own word for a source image ("源图")
    # Hunt mode works on every source now (Gelbooru/Rule34 scan pages client-side)
    harness.assert_page_matches(page.layout(), snapshot, LEGACY_MAP, {15: secret, 16: user, 17: secret, 18: user, 19: {"label": "Booru source"}, 28: {"label": "Hunt mode"}})
    names = page.layout().names
    order = [names.index(name) for name in LEGACY_MAP.values()]
    assert order == sorted(order)


def test_schema_export(page):
    data = page.schema()
    json.dumps(data, allow_nan=False)
    assert data["owner"] == "page:prompt-workshop" and data["on_load"] == "refresh" and "send_to" not in data
    widgets = {node["name"]: node for node in _walk(data["layout"]) if node.get("type") == "custom"}
    assert widgets["send_consolidated"]["props"] == {"label": "Send to txt2img Prompt", "to": "prompt", "source": "consolidated", "mode": "append"}
    assert widgets["replace_consolidated"]["props"]["mode"] == "replace"
    assert [widgets[f"send_{name}"]["props"]["navigate"] for name in CORE] == [False] * 6
    assert widgets["send_image"]["props"] == {"label": "📷 Send Image to JoyCaption", "to": "page", "page": "joycaption", "param": "image", "source": "preview_image", "action": "download", "variant": "outline"}
    assert widgets["open_post"]["props"]["to"] == "url" and widgets["gel_api_key"]["widget"] == "secret-text"
    # secrets and buttons never reach drafts or jobs
    assert widgets["gel_api_key"]["persist"] is False and widgets["gel_api_key"]["submit"] is False
    text = {node["name"]: node for node in _walk(data["layout"]) if node.get("type") == "text"}
    assert all(text[name]["prompt"] for name in ["consolidated", *CORE, *EXTRA, "grabbed"])  # tag completion


def test_one_filled_button(page):
    """A screen has one filled button: Build Prompt. The credential sections' Save was primary too
    (twice), so the page showed three."""
    filled = [node["label"] for node in _walk(page.schema()["layout"]) if node.get("type") == "button" and node.get("variant") == "primary"]
    assert filled == ["Build Prompt"]


def _walk(node):
    if isinstance(node, dict):
        yield node
        for child in node.get("children", []):
            yield from _walk(child)


def test_no_tab_code_left():
    harness.assert_page_standalone(EXT, [SCRIPT])


# endregion

# region Actions


def test_build_and_clear(page, pw):
    ctx = harness.fake_ctx(page)
    values = {"quality": "masterpiece, best_quality", "subject": "1girl", "artist": "nnn yryr, @foo", "general": "smile, 1girl", "pose": "sitting"}
    built = harness.run_action(page, "build", ctx, values)
    expected = pw.build_prompt(*(values.get(name, "") for name in CORE + EXTRA))
    assert built == {"consolidated": {"value": expected}}
    assert expected == "masterpiece, best quality, 1girl, @nnn yryr, @foo, smile, sitting"
    cleared = harness.run_action(page, "clear_all", ctx, values)
    assert cleared["source"] == {"value": "Danbooru"} and cleared["count_filter_threshold"] == {"value": 50} and cleared["grab_general"] == {"value": ""}
    assert "gel_user_id" not in cleared and "preview_image" not in cleared  # credentials and the preview stay


def test_grab_maps_the_grabber_result(page, pw, monkeypatch):
    calls = []
    result = ("q, s, c", "q", "s", "c", "ser", "@a", "g", "Post: #1\nImage: https://img3.gelbooru.com/y.png", "https://x/posts/1")

    def fake_random(*args):
        calls.append(args)
        return result

    monkeypatch.setattr(pw, "grab_random", fake_random)
    monkeypatch.setattr(pw, "grab_by_id", lambda *args: calls.append(args) or result)
    ctx = harness.fake_ctx(page)
    values = {"source": "Gelbooru", "rating": "Explicit", "search_tag": "long hair", "blacklist_cats": ["Artist"], "count_filter_enabled": True, "count_filter_op": "between", "count_filter_threshold": 10, "count_filter_threshold_high": 5, "hunt_mode": True}
    started = harness.run_action(page, "grab", ctx, values)
    assert started["__outputs__"]["task:grab"]["state"] in ("queued", "running", "completed")  # a task: progress and Cancel
    patch = harness.wait_task(page, ctx, "grab")
    assert calls[0] == ("Gelbooru", "Explicit", "long hair", "", ["Artist"], True, "between", 10, 5, [], True)
    assert patch["grabbed"] == {"value": "q, s, c"} and patch["grab_artist"] == {"value": "@a"} and patch["post_url"] == {"value": "https://x/posts/1"}
    assert pw._last_grab(None) == ("Gelbooru", "https://img3.gelbooru.com/y.png", "1")  # kept on the server
    harness.run_action(page, "grab_by_id", ctx, {"post_id": "123"})
    harness.wait_task(page, ctx, "grab_by_id")
    assert calls[1][:2] == ("Danbooru", "123") and len(calls[1]) == 9
    sent = harness.run_action(page, "send_grabbed", ctx, {f"grab_{name}": name.upper() for name in CORE})
    assert sent == {name: {"value": name.upper()} for name in CORE}
    harness.run_action(page, "clear_all", ctx)
    assert pw._last_grab(None) is None


def test_a_grab_can_be_cancelled_between_requests(page, pw, monkeypatch):
    import threading

    gate, requested = threading.Event(), []

    def slow_get(*args, **kwargs):
        requested.append(args)
        gate.wait(5)
        raise pw.requests.ConnectionError("down")

    def hunting(*args):
        for _ in range(50):  # like hunt mode: many requests, each failure swallowed
            try:
                pw._http_get("https://danbooru.donmai.us/tags.json")
            except Exception:
                pass
        return ("never",) * 9

    monkeypatch.setattr(pw.requests, "get", slow_get)
    monkeypatch.setattr(pw, "grab_random", hunting)
    ctx = harness.fake_ctx(page)
    harness.run_action(page, "grab", ctx, {"hunt_mode": True})
    harness.run_action(page, "__cancel__", ctx, task="grab")
    gate.set()
    done = harness.wait_task(page, ctx, "grab")
    assert done["__outputs__"]["task:grab"]["state"] == "cancelled" and "grabbed" not in done
    assert len(requested) <= 1


def test_the_pasted_credentials_line_is_split(page, pw):
    """Gelbooru's and Rule34's account pages show ``&api_key=...&user_id=...``:
    pasted whole into the key box, the key and the user id are taken out of it."""
    ctx = harness.fake_ctx(page)
    harness.run_action(page, "save_rule34", ctx, {"r34_api_key": " &api_key=abc123&user_id=77 ", "r34_user_id": ""})
    assert pw._get_credentials("rule34") == ("abc123", "77")
    harness.run_action(page, "save_gelbooru", ctx, {"gel_api_key": "&api_key=def456&user_id=88", "gel_user_id": "88"})
    assert pw._get_credentials("gelbooru") == ("def456", "88")
    # a config saved before the fix is read the same way
    pw.edit_json_object(pw._CONFIG_PATH, lambda d: d.update({"rule34_api_key": "&api_key=old999&user_id=5", "rule34_user_id": "5"}), mode=0o600)
    assert pw._get_credentials("rule34") == ("old999", "5")
    assert pw._split_pasted_credentials("plainkey", "user_id=9") == ("plainkey", "9")


def test_credentials_are_write_only(page, pw):
    ctx = harness.fake_ctx(page)
    status = harness.run_action(page, "refresh", ctx)["__outputs__"]
    assert status["gel_status"] == {"text": "⚠ Not set — {{source}} grabs return 401.", "params": {"source": "Gelbooru"}}
    saved = harness.run_action(page, "save_gelbooru", ctx, {"gel_api_key": " KEY ", "gel_user_id": "42"})
    assert saved["gel_api_key"] == {"value": ""} and saved["__outputs__"]["gel_status"]["text"] == "✓ {{source}} credentials set."
    assert pw._get_credentials("gelbooru") == ("KEY", "42")
    # an empty key field keeps the saved key; the user id is shown (not secret)
    harness.run_action(page, "save_gelbooru", ctx, {"gel_api_key": "", "gel_user_id": "43"})
    assert pw._get_credentials("gelbooru") == ("KEY", "43")
    schema = page.schema()
    defaults = schema["defaults"]
    assert defaults["gel_api_key"] == "" and defaults["gel_user_id"] == "43"
    assert "KEY" not in json.dumps(schema)
    gel = next(node for node in _walk(schema["layout"]) if node.get("title") == "Gelbooru API credentials")
    assert gel["open"] is False  # set credentials fold away
    cleared = harness.run_action(page, "clear_rule34", ctx)
    assert pw._get_credentials("rule34") == ("", "") and cleared["r34_user_id"] == {"value": ""}
    harness.run_action(page, "clear_gelbooru", ctx)
    assert pw._get_credentials("gelbooru") == ("", "")


class FakeResponse:
    def __init__(self, data, headers=None, status=200):
        self.data, self.headers, self.status_code = data, headers or {}, status

    @property
    def is_redirect(self):
        return "Location" in self.headers and self.status_code in (301, 302, 303, 307, 308)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start : start + chunk_size]


def _png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (20, 10), "red").save(buffer, "PNG")
    return buffer.getvalue()


PUBLIC = {"cdn.donmai.us": "104.18.0.1", "img3.gelbooru.com": "104.18.0.2", "inside.donmai.us": "10.0.0.5", "mapped.donmai.us": "::ffff:127.0.0.1"}


@pytest.fixture
def dns(pw, monkeypatch):
    import ipaddress

    monkeypatch.setattr(pw, "_resolve_host", lambda host: {ipaddress.ip_address(PUBLIC[host])} if host in PUBLIC else (_ for _ in ()).throw(OSError("unknown host")))


def test_download_fills_the_preview_once(page, pw, tmp_path, monkeypatch, dns):
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    requested = []

    def fake_get(url, headers, timeout, stream, allow_redirects):
        assert allow_redirects is False
        requested.append((url, headers.get("Referer")))
        return FakeResponse(_png_bytes())

    monkeypatch.setattr(pw.requests, "get", fake_get)
    missing = harness.run_action(page, "download", ctx, {"grabbed_info": "Image: https://cdn.donmai.us/data/abc.png"})
    # the page's text is never trusted: without a grab there is nothing to download
    assert missing["__outputs__"]["handoff_status"]["text"].startswith("❗ No image URL") and missing["__toast__"]["level"] == "warning"
    pw._remember_grab(None, "Danbooru", "Danbooru post #77\nImage: https://cdn.donmai.us/data/abc.png")
    patch = harness.run_action(page, "download", ctx, {"grabbed_info": "Image: https://169.254.169.254/latest"})
    image_id = patch["preview_image"]["value"]
    assert files.get(image_id).name == "abc.png" and patch["preview_url"] == {"value": "https://cdn.donmai.us/data/abc.png"}
    assert requested == [("https://cdn.donmai.us/data/abc.png", "https://cdn.donmai.us/")]
    again = harness.run_action(page, "download", ctx, {"preview_url": patch["preview_url"]["value"], "preview_image": image_id})
    assert "preview_image" not in again and len(requested) == 1  # reused, not fetched again
    # grabs are kept per user
    assert harness.run_action(page, "download", harness.fake_ctx(page, files, user="other"))["__toast__"]["level"] == "warning"


def test_download_rejects_non_images_and_clears_the_preview(page, pw, tmp_path, monkeypatch, dns):
    files = harness.FakeFiles(tmp_path)
    ctx = harness.fake_ctx(page, files)
    pw._remember_grab(None, "Danbooru", "Image: https://cdn.donmai.us/a.png")
    monkeypatch.setattr(pw.requests, "get", lambda *a, **k: FakeResponse(b"<html>secret internal page</html>"))
    patch = harness.run_action(page, "download", ctx, {"preview_image": "old-preview", "preview_url": "https://cdn.donmai.us/old.png"})
    error = patch["__outputs__"]["handoff_status"]["params"]["error"]
    assert patch["__toast__"]["level"] == "error" and "non-image content" in error and "secret" not in error  # the body is never echoed
    # a failed download leaves nothing stale to send to JoyCaption
    assert patch["preview_image"] == {"value": None} and patch["preview_url"] == {"value": ""}
    monkeypatch.setattr(pw.requests, "get", lambda *a, **k: FakeResponse(b"x" * 10, {"Content-Length": str(pw.MAX_IMAGE_DOWNLOAD_BYTES + 1)}))
    pw._remember_grab(None, "Danbooru", "Image: https://cdn.donmai.us/b.png")
    assert "larger than" in harness.run_action(page, "download", ctx)["__outputs__"]["handoff_status"]["params"]["error"]
    assert files.records == {}


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("file:///etc/passwd", "not an https URL"),
        ("http://cdn.donmai.us/a.png", "not an https URL"),
        ("https://127.0.0.1/a.png", "not an image host"),
        ("https://evil.example/a.png", "not an image host"),
        ("https://cdn.donmai.us.evil.example/a.png", "not an image host"),
        ("https://cdn.donmai.us:8080/a.png", "port"),
        ("https://user@cdn.donmai.us/a.png", "credentials"),
        ("https://inside.donmai.us/a.png", "non-public address"),
        ("https://mapped.donmai.us/a.png", "non-public address"),
        ("https://gone.donmai.us/a.png", "cannot resolve"),
    ],
)
def test_downloads_stay_on_the_boorus_public_image_hosts(pw, monkeypatch, dns, url, reason):
    monkeypatch.setattr(pw.requests, "get", lambda *a, **k: pytest.fail("fetched a refused URL"))
    data, _name, error = pw._download_image(url, "", pw._BOORU_SOURCES["Danbooru"]["image_hosts"])
    assert data is None and error.startswith("Download refused") and reason in error


def test_every_redirect_hop_is_checked(pw, monkeypatch, dns):
    hosts = pw._BOORU_SOURCES["Danbooru"]["image_hosts"]
    hops = {
        "https://cdn.donmai.us/a.png": FakeResponse(b"", {"Location": "/b.png"}, 302),
        "https://cdn.donmai.us/b.png": FakeResponse(_png_bytes()),
        "https://cdn.donmai.us/to-inside.png": FakeResponse(b"", {"Location": "https://inside.donmai.us/x"}, 301),
        "https://cdn.donmai.us/to-metadata.png": FakeResponse(b"", {"Location": "http://169.254.169.254/latest/meta-data"}, 307),
        "https://cdn.donmai.us/loop.png": FakeResponse(b"", {"Location": "/loop.png"}, 302),
    }
    fetched = []
    monkeypatch.setattr(pw.requests, "get", lambda url, **kwargs: fetched.append(url) or hops[url])
    data, _name, error = pw._download_image("https://cdn.donmai.us/a.png", "", hosts)
    assert error is None and data == _png_bytes() and fetched == ["https://cdn.donmai.us/a.png", "https://cdn.donmai.us/b.png"]
    assert "non-public address" in pw._download_image("https://cdn.donmai.us/to-inside.png", "", hosts)[2]
    assert "not an https URL" in pw._download_image("https://cdn.donmai.us/to-metadata.png", "", hosts)[2]
    assert "too many redirects" in pw._download_image("https://cdn.donmai.us/loop.png", "", hosts)[2]
    assert "inside.donmai.us/x" not in fetched and not any("169.254" in url for url in fetched)


def test_grab_results_are_shown_read_only(page):
    texts = {node["name"]: node for node in _walk(page.schema()["layout"]) if node.get("type") == "text"}
    assert texts["grabbed_info"]["enabled_if"] is False and texts["post_url"]["enabled_if"] is False


# endregion


def test_zh_cn_covers_the_page(page):
    port_spec = importlib.util.spec_from_file_location("remi_port_harness", REPO / "tests" / "remi_port_harness.py")
    port = importlib.util.module_from_spec(port_spec)
    port_spec.loader.exec_module(port)
    strings = harness.page_strings(page, SCRIPT)
    strings |= {"Quality/Meta/Safety", "Subject", "Character", "Series", "Artist", "General"}  # checkbox choices
    port.assert_localized(EXT, [], extra=strings)


# region Gelbooru / Rule34 hunt mode (faked dapi answers in each site's shapes)


class _Resp:
    def __init__(self, text, status_code=200):
        self.content, self.status_code = text.encode("utf-8"), status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Dapi:
    """Fake ``requests.get`` for a dapi site: answers by ``s`` / ``limit`` / ``pid``
    and records every request."""

    def __init__(self, *, probe, pages, tags=None, tag_error=None):
        self.probe, self.pages, self.tags, self.tag_error = probe, pages, tags or {}, tag_error
        self.calls = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        params = dict(params or {})
        self.calls.append((url, params, headers, timeout))
        if params.get("s") == "tag":
            if self.tag_error:
                return _Resp("", self.tag_error)
            names = params["names"].split()
            found = [{"id": i, "name": n, "count": self.tags[n][1], "type": self.tags[n][0], "ambiguous": 0} for i, n in enumerate(names) if n in self.tags]
            return _Resp(json.dumps({"@attributes": {"limit": 100, "offset": 0, "count": len(found)}, "tag": found}))
        if params.get("limit") == "1":
            return _Resp(self.probe)
        return _Resp(self.pages.get(int(params["pid"]), ""))

    def posts(self):
        return [params for _, params, _, _ in self.calls if params.get("s") == "post"]


def _gel_page(*posts, count=1234):
    return json.dumps({"@attributes": {"limit": 50, "offset": 0, "count": count}, "post": [{"id": pid, "tags": tags, "rating": rating, "score": 3, "file_url": f"https://img3.gelbooru.com/images/{pid}.png"} for pid, tags, rating in posts]})


def _r34_post(pid, *tags, rating="explicit", counts=True):
    info = [{"tag": name, "type": kind, **({"count": count} if counts else {})} for name, kind, count in tags]
    return {"id": pid, "tags": " " + " ".join(t[0] for t in tags) + " ", "rating": rating, "score": 7, "file_url": f"https://api-cdn.rule34.xxx/images/{pid}.jpeg", "tag_info": info}


@pytest.fixture
def no_randomness(monkeypatch):
    """Random pages are the highest ones; post order and hit choice are fixed."""
    import random

    monkeypatch.setattr(random, "sample", lambda population, k: sorted(population, reverse=True)[:k])
    monkeypatch.setattr(random, "shuffle", lambda seq: None)
    monkeypatch.setattr(random, "choice", lambda seq: seq[0])


def _hunt(pw, source, targets=("Artist",), op="≤", low=100, high=0, **kwargs):
    return pw.grab_random(source, kwargs.get("rating", "All ratings"), kwargs.get("search", ""), kwargs.get("blacklist", ""), kwargs.get("blacklist_cats", []), kwargs.get("filter_on", True), op, low, high, list(targets), True)


GEL_TAGS = {"1girl": (0, 9_000_000), "solo": (0, 7_000_000), "long_hair": (0, 4_000_000), "big_artist": (1, 5000), "small_artist": (1, 30), "some_series": (3, 800)}


def test_gelbooru_hunt_scans_random_pages_and_returns_the_first_hit(pw, monkeypatch, no_randomness):
    pw.save_credentials("gelbooru", "KEY", "42")
    site = _Dapi(probe=_gel_page((1, "1girl", "general")), pages={20: _gel_page((1, "1girl solo big_artist", "general"), (2, "long_hair small_artist some_series", "sensitive"))}, tags=GEL_TAGS)
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Gelbooru", search="long hair", rating="Sensitive")
    consolidated, quality, _, _, series, artist, general, info, post_url = out
    assert info.startswith("🎯 Hunt hit on tag 'small_artist' → Gelbooru post #2 → https://gelbooru.com/index.php?page=post&s=view&id=2")
    assert "Image: https://img3.gelbooru.com/images/2.png" in info and post_url.endswith("id=2")
    assert (quality, artist, series, general) == ("sensitive", "@small artist", "some series", "long hair")
    assert consolidated == "sensitive, some series, @small artist, long hair"
    posts = site.posts()
    # one probe, then pid is a PAGE index: 1234 posts / 50 = pages 0..24, of which
    # Gelbooru serves 0..20 (offsets up to 1000); the first page hit, so no second page
    assert [(p["limit"], p.get("pid")) for p in posts] == [("1", None), ("50", "20")]
    for _, params, headers, timeout in site.calls:
        assert params["api_key"] == "KEY" and params["user_id"] == "42" and params["json"] == "1" and "fields" not in params
        assert headers == {"User-Agent": pw.USER_AGENT} and timeout == 20
    assert posts[1]["tags"] == "long_hair rating:sensitive"


@pytest.mark.parametrize(("source", "deepest"), [("Gelbooru", 1000), ("Rule34", 20000)])
def test_dapi_paging_stays_inside_each_sources_offset_wall(pw, monkeypatch, source, deepest):
    """Gelbooru answers "Too deep! Pull it back some." past offset 1000
    (pid * limit), Rule34 serves up to 20000: neither the hunt pages nor the
    random grab's pid may go past them, however large the reported total."""
    import random

    pw.save_credentials(source.lower(), "KEY", "42")
    huge = 14_000_000
    if source == "Gelbooru":
        probe, page = _gel_page((1, "1girl", "general"), count=huge), _gel_page((1, "1girl", "general"), count=huge)
    else:
        probe, page = f'<?xml version="1.0" encoding="UTF-8"?><posts count="{huge}" offset="0"></posts>', json.dumps([_r34_post(1, ("1girl", "tag", 9_000_000))])

    class _Site(_Dapi):
        def __call__(self, url, params=None, headers=None, timeout=None):
            params = dict(params or {})
            if "pid" in params:
                assert int(params["pid"]) * int(params["limit"]) <= deepest, params
            return super().__call__(url, params, headers, timeout)

    site = _Site(probe=probe, pages=dict.fromkeys(range(deepest // 50 + 1), page), tags=GEL_TAGS)
    monkeypatch.setattr(pw.requests, "get", site)
    sampled = []
    monkeypatch.setattr(random, "sample", lambda population, k: sampled.append(max(population)) or sorted(population, reverse=True)[:k])
    _hunt(pw, source)
    assert sampled == [deepest // pw._HUNT_PAGE_SIZE]  # the deepest page offered is the last one served
    if source == "Gelbooru":  # Rule34's random grab walks only its first RULE34_BLIND_CAP posts
        monkeypatch.setattr(random, "randint", lambda lo, hi: hi)
        pw.grab_random(source, "All ratings", "", "", [], False, "≥", 0, 0, [], False)
        assert [int(p["pid"]) for p in site.posts() if p.get("limit") == "1" and "pid" in p] == [deepest]


def test_gelbooru_hunt_moves_on_skips_empty_pages_and_reports_a_miss(pw, monkeypatch, no_randomness):
    pw.save_credentials("gelbooru", "KEY", "42")
    empty = json.dumps({"@attributes": {"limit": 50, "offset": 1200, "count": 120}})
    site = _Dapi(probe=_gel_page((1, "1girl", "general"), count=120), pages={2: empty, 1: _gel_page((5, "1girl big_artist", "general")), 0: _gel_page((6, "solo big_artist", "general"))}, tags=GEL_TAGS)
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Gelbooru")
    assert out[0] == "[hunt: scanned 2 Gelbooru posts (page(s) 1, 0), none had a tag in ['Artist'] matching ≤ 100. Try widening the comparator range, removing the search tag, or retrying for different pages.]"
    assert out[1:] == ("",) * 8
    assert [p.get("pid") for p in site.posts()] == [None, "2", "1", "0"]  # 120 posts = pages 0..2, at most 3 pages
    looked_up = [params["names"] for _, params, _, _ in site.calls if params.get("s") == "tag"]
    assert looked_up == ["1girl big_artist", "solo"]  # each tag looked up once


def test_gelbooru_hunt_stops_at_the_request_budget(pw, monkeypatch, no_randomness):
    pw.save_credentials("gelbooru", "KEY", "42")
    many = " ".join(f"tag_{i}" for i in range(400))  # 10 lookups of 40 per post
    site = _Dapi(probe=_gel_page((1, "a", "general")), pages={20: _gel_page((1, many, "general"), (2, many.replace("tag_", "other_"), "general"), (3, many.replace("tag_", "third_"), "general"))})
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Gelbooru")
    assert "scanned 2 Gelbooru posts" in out[0] and "Stopped early: request budget used up." in out[0]
    assert len(site.calls) <= pw._HUNT_MAX_REQUESTS


def test_gelbooru_hunt_fills_each_tag_lookup_on_a_realistic_page(pw, monkeypatch, no_randomness):
    """50 posts of 30 partly shared tags: lookups carry 40 names each (across
    posts), so the budget covers whole pages instead of ~20 posts."""
    pw.save_credentials("gelbooru", "KEY", "42")
    vocab = [f"tag_{i}" for i in range(300)]
    tags = {name: (0, 1000 + i) for i, name in enumerate(vocab)}
    page = _gel_page(*[(k, " ".join(vocab[(k * 7 + j) % 300] for j in range(30)), "general") for k in range(50)])
    site = _Dapi(probe=_gel_page((1, "a", "general"), count=5000), pages=dict.fromkeys(range(100), page), tags=tags)
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Gelbooru")  # no artist tags at all: a miss after the budget
    lookups = [len(params["names"].split()) for _, params, _, _ in site.calls if params.get("s") == "tag"]
    assert len(site.calls) <= pw._HUNT_MAX_REQUESTS and all(n <= 40 for n in lookups)
    assert sum(lookups) == 300 and lookups.count(40) == 7  # each of the 300 tags looked up once, in full chunks
    assert out[0].startswith("[hunt: scanned 150 Gelbooru posts (page(s) 20, 19, 18)")  # 5000 posts, but offsets past 1000 are refused


def test_rule34_tags_ending_in_a_comma_print_once_without_doubled_commas(pw, monkeypatch):
    """Rule34 has tags such as ``cute_face,`` and ``pillows,`` next to
    ``pillows``: each prints once, with no ",," in the prompt."""
    pw.save_credentials("rule34", "R34KEY", "7")
    post = _r34_post(78, ("cute_face,", "tag", 900), ("pillows", "tag", 5000), ("pillows,", "tag", 40), ("human,", "tag", 3), ("1girl", "tag", 4_000_000), rating="questionable")
    monkeypatch.setattr(pw.requests, "get", lambda url, params=None, headers=None, timeout=None: _Resp(json.dumps([post])))
    out = pw.grab_by_id("Rule34", "78", "", [], False, "≥", 0, 0, [])
    assert ",," not in out[0] and ", ," not in out[0]
    assert out[6].split(", ") == ["cute face", "pillows", "human"]
    assert out[0].split(", ").count("pillows") == 1


def test_rule34_by_id_uses_inline_tag_info(pw, monkeypatch):
    pw.save_credentials("rule34", "R34KEY", "7")
    post = _r34_post(77, ("1girl", "tag", 4_000_000), ("small_artist", "artist", 25), ("big_artist", "artist", 5000), ("some_char", "character", 40), ("highres", "metadata", 3_000_000), rating="questionable")
    calls = []

    def get(url, params=None, headers=None, timeout=None):
        calls.append((url, dict(params or {})))
        return _Resp(json.dumps([post]))

    monkeypatch.setattr(pw.requests, "get", get)
    out = pw.grab_by_id("Rule34", "77", "", [], True, "≤", 100, 0, ["Artist"])
    assert out[1:7] == ("nsfw, highres", "1girl", "some char", "", "@small artist", "")  # big_artist fails ≤ 100
    assert [(url, params["fields"], params["id"]) for url, params in calls] == [("https://api.rule34.xxx/index.php", "tag_info", "77")]  # no HTML scrape


def test_gelbooru_hunt_never_hits_on_tags_it_could_not_look_up(pw, monkeypatch, no_randomness):
    pw.save_credentials("gelbooru", "KEY", "42")
    site = _Dapi(probe=_gel_page((1, "a", "general")), pages={20: _gel_page((1, "1girl big_artist", "general"))}, tag_error=503)
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Gelbooru", op="≤", low=10)  # unknown tags would read as count 0 and pass "≤ 10"
    assert out[0].startswith("[hunt: Gelbooru tag lookups failed (HTTP 503)")


def test_gelbooru_hunt_skips_blacklisted_tags_and_uses_the_subject_bucket(pw, monkeypatch, no_randomness):
    pw.save_credentials("gelbooru", "KEY", "42")
    site = _Dapi(probe=_gel_page((1, "a", "general")), pages={20: _gel_page((1, "small_artist long_hair", "general"), (2, "1girl long_hair", "general"))}, tags=GEL_TAGS)
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Gelbooru", targets=("Artist", "Subject"), op="≥", low=20, blacklist="small artist")
    assert out[7].startswith("🎯 Hunt hit on tag '1girl' → Gelbooru post #2") and out[2] == "1girl"
    out = _hunt(pw, "Gelbooru", targets=("General",), op="≥", low=8_000_000)  # 1girl is Subject, not General
    assert out[0].startswith("[hunt: scanned 2 Gelbooru posts")


def test_gelbooru_hunt_with_no_matching_posts(pw, monkeypatch, no_randomness):
    pw.save_credentials("gelbooru", "KEY", "42")
    site = _Dapi(probe=json.dumps({"@attributes": {"limit": 1, "offset": 0, "count": 0}}), pages={})
    monkeypatch.setattr(pw.requests, "get", site)
    assert _hunt(pw, "Gelbooru")[0] == "[hunt: no Gelbooru posts matched the rating/search filter]"
    assert len(site.calls) == 1


R34_XML_TOTAL = '<?xml version="1.0" encoding="UTF-8"?><posts count="120" offset="0"><post height="900" score="7" file_url="https://api-cdn.rule34.xxx/images/1.jpeg" id="1" tags=" 1girl solo " rating="e"/></posts>'


def test_rule34_hunt_reads_the_total_from_xml_and_tag_info_inline(pw, monkeypatch, no_randomness):
    pw.save_credentials("rule34", "R34KEY", "7")
    hit = _r34_post(11, ("1girl", "tag", 4_000_000), ("small_artist", "artist", 25), ("some_series", "copyright", 900), ("highres", "metadata", 3_000_000))
    miss = _r34_post(10, ("solo", "tag", 3_000_000), ("big_artist", "artist", 5000))
    site = _Dapi(probe=R34_XML_TOTAL, pages={2: json.dumps([miss, hit])})
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Rule34", targets=("Artist", "Quality/Meta/Safety"), op="between", low=100, high=10, rating="Explicit")
    _, quality, subject, _, series, artist, _, info, _ = out
    assert info.startswith("🎯 Hunt hit on tag 'small_artist' → Rule34 post #11 → https://rule34.xxx/index.php?page=post&s=view&id=11")
    assert (quality, subject, series, artist) == ("explicit", "1girl", "some series", "@small artist")  # highres fails 10..100
    probe, page = site.posts()
    assert "json" not in probe and "fields" not in probe and probe["limit"] == "1"  # XML: the only shape with a total
    assert page["json"] == "1" and page["fields"] == "tag_info" and page["pid"] == "2" and page["limit"] == "50"  # 120 posts -> pages 0..2
    assert all(params["api_key"] == "R34KEY" and params["user_id"] == "7" and params["tags"] == "rating:explicit" for params in site.posts())
    assert all(url == "https://api.rule34.xxx/index.php" for url, *_ in site.calls)  # no s=tag lookups, no HTML scrape


def test_rule34_hunt_without_a_total_scans_the_front_pages(pw, monkeypatch, no_randomness):
    pw.save_credentials("rule34", "R34KEY", "7")
    hit = _r34_post(3, ("small_artist", "artist", 25))
    site = _Dapi(probe=json.dumps([_r34_post(1, ("a", "tag", 1))]), pages={3: "", 2: "[]", 0: json.dumps([hit])})  # bare list: no total
    monkeypatch.setattr(pw.requests, "get", site)
    out = _hunt(pw, "Rule34")
    assert out[7].startswith("🎯 Hunt hit on tag 'small_artist' → Rule34 post #3")
    assert [p.get("pid") for p in site.posts()] == [None, "0"]  # page 0 is always tried first when the total is unknown
    site = _Dapi(probe=json.dumps([_r34_post(1, ("a", "tag", 1))]), pages={0: json.dumps([_r34_post(4, ("big_artist", "artist", 900))]), 3: "", 2: "[]"})
    monkeypatch.setattr(pw.requests, "get", site)
    assert _hunt(pw, "Rule34")[0].startswith("[hunt: scanned 1 Rule34 posts (page(s) 0),")
    assert [p.get("pid") for p in site.posts()] == [None, "0", "3", "2"]


def test_rule34_hunt_says_so_when_tag_info_has_no_counts(pw, monkeypatch, no_randomness):
    pw.save_credentials("rule34", "R34KEY", "7")
    site = _Dapi(probe=R34_XML_TOTAL, pages={2: json.dumps([_r34_post(3, ("small_artist", "artist", 0), counts=False)])})
    monkeypatch.setattr(pw.requests, "get", site)
    assert "without tag post counts" in _hunt(pw, "Rule34")[0]


@pytest.mark.parametrize("body", ['"Missing authentication. Go to api.rule34.xxx for more information"', '<?xml version="1.0" encoding="UTF-8"?><error>Missing authentication. Go to api.rule34.xxx for more information</error>'])
def test_rule34_auth_errors_sent_with_http_200_are_explained(pw, monkeypatch, body):
    pw.save_credentials("rule34", "wrong", "7")
    monkeypatch.setattr(pw.requests, "get", lambda *a, **k: _Resp(body))
    out = _hunt(pw, "Rule34")
    assert out[0].startswith("[hunt: Rule34 count query failed: Rule34 refused the request (Missing authentication.")
    assert "'Rule34 API credentials' section" in out[0] and "https://rule34.xxx/index.php?page=account&s=options" in out[0]
    plain = pw.grab_random("Rule34", "All ratings", "", "", [], False, "≥", 0, 0, [], False)
    assert "Rule34 refused the request" in plain[0]


def test_dapi_answer_shapes(pw, monkeypatch):
    def answer(text, status=200, s="post"):
        monkeypatch.setattr(pw.requests, "get", lambda *a, **k: _Resp(text, status))
        return pw._gelbooru_request("https://api.rule34.xxx/index.php", {"s": s}, source="Rule34")

    assert answer("") == {"post": [], "@attributes": {"count": 0, "synthetic": True}}  # Rule34: empty body = no results
    assert answer('[{"id": 1}]') == {"post": [{"id": 1}], "@attributes": {"count": 1, "synthetic": True}}
    assert answer('<posts count="0" offset="0"></posts>') == {"@attributes": {"count": "0", "offset": "0"}, "post": []}
    # Gelbooru's XML puts fields in child elements, Rule34's in attributes
    gel = answer('<posts limit="1" offset="0" count="9"><post><id>5</id><tags>a b</tags><rating>general</rating></post></posts>')
    assert gel["post"] == [{"id": "5", "tags": "a b", "rating": "general"}] and gel["@attributes"]["count"] == "9"
    tags = answer('<tags type="array"><tag type="1" count="25" name="small_artist" ambiguous="false" id="3"/></tags>', s="tag")
    assert tags["tag"] == [{"type": "1", "count": "25", "name": "small_artist", "ambiguous": "false", "id": "3"}]
    with pytest.raises(RuntimeError, match="search down"):
        answer('{"success": false, "message": "search down"}')
    with pytest.raises(RuntimeError, match="search down"):
        answer('<response success="false" reason="search down"/>')
    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        answer("", 401)
    with pytest.raises(RuntimeError, match="DOCTYPE"):
        answer('<!DOCTYPE x [<!ENTITY a "b">]><posts/>')


def test_hunt_preconditions_match_the_danbooru_path(pw, monkeypatch):
    pw.save_credentials("gelbooru", "KEY", "42")
    pw.save_credentials("rule34", "KEY", "42")
    for source in ("Danbooru", "Gelbooru", "Rule34"):
        assert _hunt(pw, source, filter_on=False)[0].startswith("[Hunt mode requires the post-count filter to be enabled")
        assert _hunt(pw, source, targets=())[0].startswith("[Hunt mode needs at least one target category")
    pw.save_credentials("gelbooru", "", "")
    assert _hunt(pw, "Gelbooru")[0].startswith("[Gelbooru API credentials not set")  # no request made (no_network)


def test_grab_session_closes_pooled_session_and_clears_thread_local(pw, monkeypatch):
    from lib_prompt_workshop import booru

    closed = []

    class _FakeSession:
        def get(self, *args, **kwargs):
            return _Resp('{"id": 1}', 200)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(booru.requests, "Session", _FakeSession)
    with booru.grab_session() as sess:
        assert getattr(booru._grab_thread, "session", None) is sess
        with booru.grab_session() as nested:
            assert nested is sess
        assert closed == []
    assert closed == [sess]
    assert getattr(booru._grab_thread, "session", None) is None


# endregion
