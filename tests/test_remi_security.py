"""Security fixes of the audit (docs/remi-webui/security.md): login
throttling for Basic credentials, the /sdapi and docs logins, fetch-metadata
checks for reads, security headers and CSP, upload pixel caps, local-only
folder actions, extension-install validation, secret redaction and the
/sdapi URL fetcher."""

import base64
import contextlib
import hashlib
import io
import re
import subprocess
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from remi.server.auth import API_AUTH_THROTTLE, MAX_FAILURES_PER_MINUTE, Auth, SecurityMiddleware
from remi.server.testing import server_app


@pytest.fixture
def options(webui, monkeypatch):
    """Sets ``cmd_opts`` attributes for one test."""

    from modules import shared

    def set_options(**values):
        for key, value in values.items():
            monkeypatch.setattr(shared.cmd_opts, key, value, raising=False)

    set_options(listen=False, server_name=None, ngrok=None, share=False, nowebui=False, api_auth=None, auth=None, auth_file=None, api_no_auth_on_localhost=False, cors_allow_origins=None, cors_allow_origins_regex=None, forwarded_allow_ips=None)
    return set_options


def basic(user, password):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


def png(size=(32, 32)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (1, 2, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


# region Logins


def test_basic_credentials_are_throttled_like_the_login_form(webui, tmp_path):
    with server_app(tmp_path, auth=Auth({"ann": "s3cret"}, b"k" * 32)) as server:
        for _ in range(MAX_FAILURES_PER_MINUTE):
            assert server.client.get("/api/v2/queue", headers=basic("ann", "guess")).status_code == 401
        # guessing on: refused before the password is even checked, right or wrong
        assert server.client.get("/api/v2/queue", headers=basic("ann", "s3cret")).status_code == 429
        # the throttle is shared with the login form
        assert server.client.post("/api/v2/auth/login", json={"username": "ann", "password": "s3cret"}).status_code == 429


def test_overlong_credentials_are_refused_unchecked(webui, tmp_path):
    with server_app(tmp_path, auth=Auth({"ann": "s3cret"}, b"k" * 32)) as server:
        assert server.client.post("/api/v2/auth/login", json={"username": "ann", "password": "x" * 5000}).status_code == 422
        assert not server.app.state.auth.check_password("ann", "x" * 5000)


def sdapi_app(auth=None):
    app = FastAPI()
    app.post("/sdapi/v1/interrupt")(lambda: {"ok": True})
    app.get("/sdapi/v1/loras")(lambda: ["an extension route"])
    app.get("/docs/oauth2-redirect")(lambda: "docs")
    app.get("/openapi.json")(lambda: {"openapi": "3"})
    app.add_middleware(SecurityMiddleware, auth=auth or Auth())
    return TestClient(app, base_url="http://127.0.0.1:7860")


def test_api_auth_guards_every_sdapi_route_and_is_throttled(options):
    options(api_auth="api:key")
    client = sdapi_app()
    assert client.get("/sdapi/v1/loras").status_code == 401  # extension routes too
    assert client.get("/sdapi/v1/loras", headers=basic("api", "key")).json() == ["an extension route"]
    assert client.post("/sdapi/v1/interrupt", headers=basic("api", "key")).json() == {"ok": True}
    for _ in range(MAX_FAILURES_PER_MINUTE):
        assert client.post("/sdapi/v1/interrupt", headers=basic("api", "nope")).status_code == 401
    assert client.post("/sdapi/v1/interrupt", headers=basic("api", "key")).status_code == 429
    API_AUTH_THROTTLE._failures.clear()


def test_api_server_stop_mounts_the_server_routes_on_its_own(options, tmp_path, monkeypatch):
    """usage.md: --api-server-stop enables /sdapi/v1/server-kill|restart|stop,
    also without --api / --nowebui (only those three: the rest of /sdapi stays
    off), behind the /sdapi logins (the WebUI login, or --api-auth)."""
    import threading

    from modules import restart
    from remi.jobs import run_inline
    from remi.server import Services, create_app
    from remi.server.testing import BASE_URL, FakeState, StubExecutor

    killed = []
    monkeypatch.setattr(restart, "stop_program", lambda: killed.append(True))

    def client_for(auth, **flags):
        state = FakeState()
        services = Services.create(tmp_path / f"data{len(opened)}", realtime=False, housekeeping=False, executor=StubExecutor(state), dispatch=run_inline, lock=threading.Lock(), state=lambda: state)
        opened.append(services)
        return TestClient(create_app(services=services, auth=auth, sdapi=False, spa_dir=tmp_path / "no-dist", **flags), base_url=BASE_URL)

    opened = []
    try:
        options(api_server_stop=False)
        assert client_for(Auth()).post("/sdapi/v1/server-kill").status_code == 404
        options(api_server_stop=True)
        client = client_for(Auth())
        assert client.post("/sdapi/v1/server-kill").status_code == 200 and killed == [True]
        assert client.post("/sdapi/v1/txt2img", json={}).status_code == 404  # --api still mounts the rest
        assert client.get("/sdapi/v1/server-kill").status_code in (404, 405)
        locked = client_for(Auth({"ann": "1"}, b"k" * 32))
        assert locked.post("/sdapi/v1/server-kill").status_code == 401
        assert locked.post("/sdapi/v1/server-kill", headers=basic("ann", "1")).status_code == 200 and killed == [True, True]
        options(api_auth="api:key")
        keyed = client_for(Auth())
        assert keyed.post("/sdapi/v1/server-kill").status_code == 401
        assert keyed.post("/sdapi/v1/server-kill", headers=basic("api", "key")).status_code == 200 and len(killed) == 3
        API_AUTH_THROTTLE._failures.clear()
    finally:
        for services in opened:
            services.close()


def test_sdapi_needs_the_webui_login_without_api_auth(options):
    locked = Auth({"ann": "1"}, b"k" * 32)
    # on any bind: a loopback-only server is still reached through a reverse
    # proxy or tunnel on this machine
    for bind in ({}, {"listen": True}, {"server_name": "127.0.0.1"}):
        options(**bind)
        client = sdapi_app(locked)
        assert client.post("/sdapi/v1/interrupt").status_code == 401, bind
        assert client.get("/sdapi/v1/loras").status_code == 401
        assert client.post("/sdapi/v1/interrupt", headers=basic("ann", "1")).json() == {"ok": True}
    assert sdapi_app().post("/sdapi/v1/interrupt").status_code == 200  # no --auth: nothing to log in with


def test_api_no_auth_on_localhost_lets_local_api_clients_in(options):
    locked = Auth({"ann": "1"}, b"k" * 32)
    options(api_no_auth_on_localhost=True)
    client = sdapi_app(locked)  # the test client is a loopback peer
    assert client.post("/sdapi/v1/interrupt").json() == {"ok": True}
    assert client.get("/sdapi/v1/loras").json() == ["an extension route"]
    # a reverse proxy on this machine is not a local client
    for header in ("X-Forwarded-For", "X-Real-IP", "Forwarded", "X-Forwarded-Host"):
        assert client.post("/sdapi/v1/interrupt", headers={header: "203.0.113.9"}).status_code == 401, header
    # the browser checks still apply, and the WebUI pages keep their login
    assert client.post("/sdapi/v1/interrupt", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/openapi.json").status_code == 401
    # --api-auth always applies
    options(api_auth="api:key")
    assert sdapi_app(locked).post("/sdapi/v1/interrupt").status_code == 401
    API_AUTH_THROTTLE._failures.clear()


def test_api_no_auth_on_localhost_ignores_remote_peers(options):
    from fastapi.testclient import TestClient

    options(api_no_auth_on_localhost=True, listen=True)
    app = sdapi_app(Auth({"ann": "1"}, b"k" * 32)).app
    remote = TestClient(app, base_url="http://192.168.1.5:7860", client=("192.168.1.7", 50000))
    assert remote.post("/sdapi/v1/interrupt").status_code == 401
    assert remote.post("/sdapi/v1/interrupt", headers=basic("ann", "1")).json() == {"ok": True}


def test_the_docs_need_a_login_including_their_subpages(options):
    locked = sdapi_app(Auth({"ann": "1"}, b"k" * 32))
    assert locked.get("/docs/oauth2-redirect").status_code == 401
    assert locked.get("/openapi.json", headers=basic("ann", "1")).status_code == 200
    options(api_auth="api:key")  # no WebUI login: --api-auth guards the docs
    client = sdapi_app()
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/openapi.json", headers=basic("api", "key")).status_code == 200


# endregion

# region Browser checks


def test_cross_site_subresource_reads_are_refused(webui, tmp_path):
    with server_app(tmp_path) as server:
        file_id = server.client.post("/api/v2/uploads", files={"file": ("a.png", png(), "image/png")}).json()["id"]
        url = f"/api/v2/files/{file_id}"
        image_tag = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image"}
        assert server.client.get(url, headers=image_tag).status_code == 403
        # a blind GET that makes the server fetch a URL the page names
        assert server.client.get("/api/v2/extensions/index?url=http://192.168.1.1/", headers={**image_tag, "Sec-Fetch-Site": "same-site"}).status_code == 403
        assert server.client.get(url, headers={"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image"}).status_code == 200
        assert server.client.get(url, headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}).status_code == 200
        assert server.client.get(url).status_code == 200  # API clients


def test_every_response_has_nosniff_and_a_same_origin_referrer_policy(webui, tmp_path):
    with server_app(tmp_path) as server:
        for response in (server.client.get("/api/v2/queue"), server.client.get("/api/v2/nothing-here"), server.client.post("/api/v2/queue/pause", headers={"Origin": "https://evil.example"})):
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["referrer-policy"] == "same-origin"


def test_a_cors_preflight_answer_has_the_base_headers_too(options, tmp_path):
    # CORSMiddleware sits outside the security checks and answers a preflight itself
    options(cors_allow_origins="https://dash.example")
    with server_app(tmp_path) as server:
        response = server.client.options("/api/v2/queue", headers={"Origin": "https://dash.example", "Access-Control-Request-Method": "POST"})
        assert response.status_code == 200 and response.headers["access-control-allow-origin"] == "https://dash.example"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "same-origin"
        assert response.headers["x-robots-tag"] == "noindex, nofollow"


def test_no_response_asks_to_be_indexed(webui, tmp_path):
    """A WebUI exposed with --listen / --ngrok is a private tool, not a site:
    every response (the UI, the API, the docs, errors) tells crawlers so."""

    with server_app(tmp_path) as server:
        for response in (server.client.get("/"), server.client.get("/api/v2/queue"), server.client.get("/api/v2/nothing-here"), server.client.get("/docs")):
            assert response.headers.get("x-robots-tag") == "noindex, nofollow", response.request.url


def test_an_unhandled_server_error_also_has_nosniff_and_the_referrer_policy(webui, tmp_path):
    from fastapi.testclient import TestClient

    with server_app(tmp_path) as server:

        @server.app.get("/api/v2/test-boom")
        def boom():
            raise RuntimeError("boom")

        response = TestClient(server.app, base_url=str(server.client.base_url), raise_server_exceptions=False).get("/api/v2/test-boom")
        assert response.status_code == 500
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "same-origin"


def script_hashes(csp):
    script_src = next(part for part in csp.split(";") if part.strip().startswith("script-src"))
    return set(re.findall(r"'sha256-([^']+)'", script_src))


def sha(text):
    return base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def test_the_spa_shell_gets_a_csp_that_allows_only_its_own_inline_scripts(options, tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    theme = "document.documentElement.dataset.x = 1"
    (dist / "index.html").write_text(f'<!doctype html><html><head><script>{theme}</script><script type="module" src="/assets/app.js"></script></head><body></body></html>')
    options(cors_allow_origins="https://dash.example")
    with server_app(tmp_path / "data", spa_dir=dist) as server:
        response = server.client.get("/")
        csp = response.headers["content-security-policy"]
        root_script = re.search(r"<script>(window\.__REMI_ROOT__[^<]*)</script>", response.text).group(1)
        assert script_hashes(csp) == {sha(theme), sha(root_script)}
        assert "'unsafe-inline'" not in csp.split("style-src")[0] and "'unsafe-eval'" not in csp
        assert "object-src 'none'" in csp and "frame-ancestors 'self' https://dash.example" in csp


def test_the_sign_in_shell_has_the_shells_csp(webui, tmp_path):
    # without a login a page load gets the SPA shell (the SPA renders the
    # sign-in form): same CSP as the shell, never cached
    from remi.server.auth import html_headers

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text('<!doctype html><html><head><script type="module" src="/assets/app.js"></script></head><body></body></html>')
    with server_app(tmp_path / "data", auth=Auth({"ann": "1"}, b"k" * 32), spa_dir=dist) as server:
        response = server.client.get("/", headers={"Accept": "text/html"})
        assert response.status_code == 401 and response.headers["cache-control"] == "no-store"
        assert "<form" not in response.text and "<label" not in response.text  # no server-rendered UI
        root_script = re.search(r"<script>(window\.__REMI_ROOT__[^<]*)</script>", response.text).group(1)
        assert script_hashes(response.headers["content-security-policy"]) == {sha(root_script)}
    assert script_hashes(html_headers(b"<p>no scripts</p>")["Content-Security-Policy"]) == set()


def csp_directive(csp, name):
    return next(part.split()[1:] for part in csp.split(";") if part.split() and part.split()[0] == name)


def test_the_csp_keeps_requests_and_images_on_the_server(webui, monkeypatch):
    # an injected script could not send data to another host, nor injected
    # markup load tracking pixels: requests go to the server (and the license
    # texts' host), images come from the server or hosts the user allowed
    from remi.server.auth import LICENSE_TEXT_ORIGIN, html_headers, image_hosts

    csp = html_headers(b"<p>page</p>")["Content-Security-Policy"]
    assert csp_directive(csp, "connect-src") == ["'self'", LICENSE_TEXT_ORIGIN]
    assert csp_directive(csp, "img-src") == ["'self'", "data:", "blob:"]
    assert csp_directive(csp, "default-src") == ["'self'"]
    monkeypatch.setattr(webui.opts, "remi_image_hosts", "https://cdn.example, https://*.imgs.example:8443/ ; script-src * 'unsafe-inline' javascript:x", raising=False)
    csp = html_headers(b"<p>page</p>")["Content-Security-Policy"]
    assert csp_directive(csp, "img-src") == ["'self'", "data:", "blob:", "https://cdn.example", "https://*.imgs.example:8443"]
    assert csp.count("script-src") == 1 and "unsafe-inline" not in csp.split("style-src")[0]
    assert image_hosts("http://a.example https://b.example:99 * https: 'self' https://x.example;y") == ["http://a.example", "https://b.example:99"]


def test_server_errors_do_not_reach_the_client(webui, tmp_path, caplog):
    # an unhandled exception (here: a response that fails its model, which
    # carries the whole response body) answers a generic message and an id;
    # the details are logged under that id
    from pydantic import BaseModel

    class Small(BaseModel):
        n: int

    with server_app(tmp_path) as server:
        server.app.get("/api/v2/test-boom", response_model=Small)(lambda: {"n": "secret /data/dir path"})
        server.app.get("/api/v2/test-raise")(lambda: (_ for _ in ()).throw(RuntimeError("internal /private/path")))
        client = TestClient(server.app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860")
        for path, secret in (("/api/v2/test-boom", "/data/dir"), ("/api/v2/test-raise", "/private/path")):
            with caplog.at_level("ERROR"):
                response = client.get(path)
            body = response.json()
            assert response.status_code == 500 and secret not in response.text, path
            assert set(body) == {"error", "detail", "id"} and body["id"] in body["detail"]
            assert body["id"] in caplog.text


def test_assets_never_fall_back_to_the_shell(webui, tmp_path):
    # /assets/ is public (the shell shows the sign-in form): only existing build files
    # are served there, never index.html for a missing one
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text('<!doctype html><html><head><script type="module" src="/assets/app.js"></script></head><body></body></html>')
    (dist / "assets" / "app.js").write_text("console.log(1)")
    with server_app(tmp_path / "data", auth=Auth({"ann": "1"}, b"k" * 32), spa_dir=dist) as server:
        assert server.client.get("/").status_code == 401
        assert server.client.get("/assets/app.js").status_code == 200
        for path in ("/assets/", "/assets", "/assets/foo", "/assets/x.html", "/assets/sub/", "/assets/index.html"):
            response = server.client.get(path)
            assert response.status_code in (401, 404) and "__REMI_ROOT__" not in response.text, path
        logged_in = server.client.get("/assets/foo", headers=basic("ann", "1"))
        assert logged_in.status_code == 404 and "__REMI_ROOT__" not in logged_in.text
        # other build files are not reachable through the public prefix, and odd paths are a plain 404
        (dist / "other.json").write_text("{}")
        for path in ("/assets/%2e%2e/other.json", "/assets/%2E%2E/index.html", "/assets/%00.js", "/assets/..%5Cother.json"):
            response = server.client.get(path)
            assert response.status_code in (401, 404) and "__REMI_ROOT__" not in response.text, path


@contextlib.contextmanager
def sdapi_server(root):
    """The full app (/api/v2, /internal and /sdapi) on fresh services; the
    prompt tools its routes open (as dependencies, also for invalid bodies)
    are closed with it."""

    from remi import prompt_tools
    from remi.jobs import run_inline
    from remi.server import Services, create_app

    services = Services.create(root, dispatch=run_inline, realtime=False, housekeeping=False)
    try:
        yield create_app(services=services, auth=Auth(), sdapi=True, start_services=False)
    finally:
        prompt_tools.forget(services)
        services.close()


def body_routes(app):
    from fastapi.routing import APIRoute

    for route in app.routes:
        if isinstance(route, APIRoute) and route.body_field is not None:
            for method in sorted(route.methods & {"POST", "PUT", "PATCH"}):
                yield method, re.sub(r"\{([^}:]+)(:[^}]+)?\}", r"\1", route.path)


NON_FINITE_BODIES = (b"1e999", b"-1e999", b"NaN", b"[1e999]", b'{"username": 1e999, "password": NaN, "tab": Infinity}')


def test_non_finite_numbers_are_client_errors_without_a_traceback(webui, tmp_path, caplog):
    # JSON numbers like 1e999 parse to inf: a validation error echoing them
    # could not be encoded (500 and a logged traceback per request, also
    # from the public login form)
    with server_app(tmp_path, auth=Auth({"ann": "1"}, b"k" * 32)) as server:
        client = TestClient(server.app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860")
        with caplog.at_level("ERROR"):
            for body in NON_FINITE_BODIES:
                response = client.post("/api/v2/auth/login", content=body, headers={"Content-Type": "application/json"})
                assert response.status_code == 422 and response.json()["detail"], body
        assert caplog.records == []
        login = client.post("/api/v2/auth/login", content=b'{"username": 1e999}', headers={"Content-Type": "application/json"}).json()
        assert {"inf"} <= {str(error.get("input")) for error in login["detail"]}
    # nor does a float field of an /api/v2 model take one (api.md: no NaN or Infinity)
    from pydantic import ValidationError

    from remi.server import models as m

    class Weighted(m.Model):
        weight: float

    for value in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValidationError):
            Weighted(weight=value)
    assert Weighted(weight=1.5).weight == 1.5


def test_request_models_reject_non_finite_floats_iteratively(webui, tmp_path):
    from pydantic import ValidationError

    from remi.server import models as m
    from remi.server.network_models import UserMetadataPatch
    from remi.server.routes.prompt_tools import PromptUpsampleRequest
    from remi.server.routes.queue_tools import JobParams

    with pytest.raises(ValueError, match=r"root\.items\[1\]\.x must not contain NaN or Infinity"):
        m.reject_non_finite({"items": [1.0, {"x": float("nan")}, 2.0]}, "root")

    deep: object = float("inf")
    for _ in range(900):
        deep = [deep]
    with pytest.raises(ValidationError):
        m.ActionRequest(tab="txt2img", values={"nested": deep})

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            m.ActionRequest(tab="txt2img", values={"cfg_scale": bad})
        with pytest.raises(ValidationError):
            m.ActionRequest(tab="txt2img", values={}, extra_param=bad)
        with pytest.raises(ValidationError):
            m.ActionRequest(tab="txt2img", values={}, core={"nested": [1.0, bad]})
        with pytest.raises(ValidationError):
            m.ActionRequest(tab="txt2img", values={}, scripts={"sampler": {"eta": bad}})
        with pytest.raises(ValidationError):
            m.RulesRequest(tab="txt2img", core={"cfg_scale": bad})
        with pytest.raises(ValidationError):
            m.JobRequest(tab="txt2img", core={"nested": {"v": bad}})
        with pytest.raises(ValidationError):
            JobParams(core={"nested": [bad]})
        with pytest.raises(ValidationError):
            PromptUpsampleRequest(prompt="cat", bbox_draft=[{"x": bad}])
        with pytest.raises(ValidationError):
            UserMetadataPatch(user_metadata={"custom": [bad]})

    with server_app(tmp_path) as server:
        client = TestClient(server.app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860")
        headers = {"Content-Type": "application/json"}
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            for endpoint, payload in (
                ("/api/v2/actions/core/__advice__", f'{{"tab":"txt2img","values":{{"cfg_scale":{token}}}}}'),
                ("/api/v2/actions/core/__advice__", f'{{"tab":"txt2img","values":{{}},"extra_arg":{token}}}'),
                ("/api/v2/actions/core/__conflicts__", f'{{"tab":"txt2img","values":{{"cfg_scale":{token}}}}}'),
                ("/api/v2/actions/core/swap_dimensions", f'{{"tab":"txt2img","values":{{"prompt":{token}}}}}'),
                ("/api/v2/rules/derive", f'{{"tab":"txt2img","core":{{"cfg_scale":{token}}},"scripts":{{}}}}'),
            ):
                resp = client.post(endpoint, content=payload.encode(), headers=headers)
                assert resp.status_code == 422, (endpoint, token, resp.status_code, resp.text)


def test_deep_non_finite_request_validation_error_returns_422_without_recursion_error(webui, tmp_path):
    from remi.server.app import json_safe

    deep_obj: object = (float("inf"), 1.0)
    for _ in range(1100):
        deep_obj = {"a": [deep_obj]}
    safe = json_safe(deep_obj)
    cur = safe
    for _ in range(1100):
        cur = cur["a"][0]
    assert cur == ["inf", 1.0]

    bad_1100 = "1e999"
    ok_1100 = "1.0"
    for _ in range(1100):
        bad_1100 = f'{{"a":{bad_1100}}}'
        ok_1100 = f'{{"a":{ok_1100}}}'

    with server_app(tmp_path) as server:
        client = TestClient(server.app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860")
        headers = {"Content-Type": "application/json"}
        bad_resp = client.post("/api/v2/actions/core/__advice__", content=f'{{"tab":"txt2img","values":{bad_1100}}}'.encode(), headers=headers)
        assert bad_resp.status_code == 422, (bad_resp.status_code, bad_resp.text)
        assert bad_resp.json()["detail"]
        ok_resp = client.post("/api/v2/actions/core/__advice__", content=f'{{"tab":"txt2img","values":{ok_1100}}}'.encode(), headers=headers)
        assert ok_resp.status_code == 200, (ok_resp.status_code, ok_resp.text)


def test_no_route_answers_a_non_finite_body_with_a_server_error(webui, tmp_path, caplog):
    # every body route of /api/v2, /internal and /sdapi: bodies that are not
    # objects never validate, so nothing runs; each must be a 4xx
    with sdapi_server(tmp_path) as app:
        routes = list(body_routes(app))
        assert ("POST", "/sdapi/v1/txt2img") in routes and ("POST", "/api/v2/jobs") in routes and len(routes) > 40
        with TestClient(app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860") as client, caplog.at_level("ERROR"):
            failed = [(method, path, body, response.status_code) for method, path in routes for body in NON_FINITE_BODIES[:4] if (response := client.request(method, path, content=body, headers={"Content-Type": "application/json"})).status_code >= 500]
        assert failed == [] and caplog.records == []


def test_sdapi_options_refuse_unknown_settings_without_setting_any(webui, tmp_path):
    from modules import shared

    with sdapi_server(tmp_path) as app, TestClient(app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860") as client:
        before = shared.opts.data.get("samples_format")
        response = client.post("/sdapi/v1/options", json={"samples_format": "jpg" if before != "jpg" else "png", "no_such_setting": 1})
        assert response.status_code == 422 and "no_such_setting" in response.json()["detail"]
        assert shared.opts.data.get("samples_format") == before


# endregion

# region Request bodies


def test_a_json_body_without_a_content_type_is_read_as_json(webui, tmp_path):
    """A1111 API clients that post JSON without a Content-Type (``requests.post(url,
    data=json.dumps(payload))``) keep working, as on Forge Neo: FastAPI 0.132 stopped reading
    such a body (``strict_content_type``), which the app turns off. A page on another site can
    send one too (a ``Blob`` body); the cross-site check refuses it by its Origin (a foreign
    one, or ``null`` from a sandboxed frame), or by Sec-Fetch-Site when no Origin came,
    whatever its content type."""

    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, "PNG")
    body = ('{"image": "' + base64.b64encode(image.getvalue()).decode() + '"}').encode()
    with sdapi_server(tmp_path) as app, TestClient(app, raise_server_exceptions=False, base_url="http://127.0.0.1:7860") as client:
        sdapi = client.post("/sdapi/v1/png-info", content=body)
        assert "content-type" not in sdapi.request.headers
        assert sdapi.status_code == 200 and sdapi.json()["info"] == "", sdapi.text
        parsed = client.post("/api/v2/infotext/parse", content=b'{"text": "a cat\\nSteps: 7", "tab": "txt2img"}')
        assert parsed.status_code == 200, parsed.text
        cross_site = (
            {"Origin": "https://elsewhere.example", "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
            {"Origin": "https://elsewhere.example"},  # a browser without fetch metadata
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
        )
        for path, data in (("/sdapi/v1/png-info", body), ("/api/v2/infotext/parse", b'{"text": "a cat"}')):
            for headers in cross_site:
                refused = client.post(path, content=data, headers=headers)
                assert refused.status_code == 403, (path, headers, refused.text)


def test_request_bodies_are_capped_while_they_stream(webui, tmp_path, monkeypatch):
    from remi.server import limits

    assert limits.body_limit(64 * 1024 * 1024) == 128 * 1024 * 1024 and limits.body_limit(1) == limits.MIN_BODY_LIMIT
    monkeypatch.setattr(limits, "MIN_BODY_LIMIT", 0)
    with server_app(tmp_path) as server:
        server.services.files.max_upload_bytes = 1000  # cap: 2000 bytes
        big = b'{"tab": "txt2img", "core": {"prompt": "' + b"x" * 5000 + b'"}}'

        def chunked():
            for start in range(0, len(big), 512):
                yield big[start : start + 512]

        # announced by Content-Length, or chunked (no length): refused at 2000 bytes
        sized = server.client.post("/api/v2/jobs", content=big, headers={"Content-Type": "application/json"})
        assert sized.status_code == 413 and "larger than" in sized.json()["detail"]
        streamed = server.client.post("/api/v2/jobs", content=chunked(), headers={"Content-Type": "application/json"})
        assert streamed.status_code == 413
        # within the cap: served as usual
        small = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "x" * 100}})
        assert small.status_code in (200, 201, 202), small.text


def test_paths_open_without_a_login_take_only_a_small_body(webui, tmp_path):
    # the login form and the ping answer anyone: a caller nobody vouched for
    # must not make the server buffer (and scan) megabytes
    from remi.server import limits

    big = b'{"username": "ann", "password": "' + b"x" * (limits.PUBLIC_BODY_LIMIT + 1) + b'"}'

    def chunked():
        for start in range(0, len(big), 4096):
            yield big[start : start + 4096]

    with server_app(tmp_path, auth=Auth({"ann": "s3cret"}, b"k" * 32)) as server:
        client = server.client
        json_body = {"Content-Type": "application/json"}
        for method, path in (("POST", "/api/v2/auth/login"), ("GET", "/api/v2/auth/status"), ("GET", "/internal/ping")):
            sized = client.request(method, path, content=big, headers=json_body)
            assert sized.status_code == 413 and sized.json() == {"detail": "the request body is larger than 64 KB"}, (path, sized.text)
            if path.startswith("/api/v2"):  # (the ping never reads its body)
                assert client.request(method, path, content=chunked(), headers=json_body).status_code == 413, path
        assert client.post("/api/v2/auth/login", json={"username": "ann", "password": "s3cret"}).status_code == 204
        # a logged-in caller's routes keep the full cap
        prompt = client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "x" * (limits.PUBLIC_BODY_LIMIT * 2)}})
        assert prompt.status_code in (200, 201, 202), prompt.text


# endregion

# region Files


def test_uploads_are_pixel_capped_even_when_pillows_limit_is_off(webui, tmp_path, monkeypatch):
    from remi import files

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)  # as the X/Y/Z plot leaves it
    monkeypatch.setattr(files, "MAX_UPLOAD_PIXELS", 32 * 32)
    with server_app(tmp_path) as server:
        assert server.client.post("/api/v2/uploads", files={"file": ("ok.png", png((32, 32)), "image/png")}).status_code == 201
        response = server.client.post("/api/v2/uploads", files={"file": ("bomb.png", png((33, 32)), "image/png")})
        assert response.status_code == 413 and "too large" in response.json()["detail"]


def test_upload_errors_name_no_server_path(webui, tmp_path):
    # Pillow's message for an unreadable image names the incoming file
    with server_app(tmp_path) as server:
        response = server.client.post("/api/v2/uploads", files={"file": ("x.gif", b"GIF89a" + b"\x00" * 64, "image/gif")})
        assert response.status_code == 415 and response.json() == {"detail": "not a readable image"}
        assert str(tmp_path) not in response.text and "incoming" not in response.text


def test_folder_actions_are_for_a_browser_on_the_webui_machine(webui, tmp_path, monkeypatch):
    from modules import shared
    from remi.server import gallery

    opened = []
    monkeypatch.setattr(gallery, "open_folder", opened.append)
    monkeypatch.setattr(shared.cmd_opts, "hide_ui_dir_config", False)
    monkeypatch.setattr(shared.opts, "outdir_txt2img_samples", str(tmp_path), raising=False)
    with server_app(tmp_path / "data") as server:
        proxied = server.client.post("/api/v2/outputs/open-folder", json={"folder": "txt2img"}, headers={"X-Forwarded-For": "203.0.113.9"})
        assert proxied.status_code == 403 and "WebUI machine" in proxied.json()["detail"]
        assert opened == []


def test_macos_bundles_are_revealed_not_launched(monkeypatch, tmp_path):
    from remi import desktop
    from remi.server import gallery

    bundle = tmp_path / "Calculator.app"
    bundle.mkdir()
    calls = []
    monkeypatch.setattr(desktop.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop.subprocess, "Popen", calls.append)
    gallery.open_folder(str(bundle))
    gallery.open_folder(str(tmp_path))
    assert calls == [["open", "-R", str(bundle)], ["open", str(tmp_path)]]


# endregion

# region Extension installs


def test_git_urls_branches_and_folder_names_are_validated():
    from remi import extensions_admin as admin

    for url in ("https://github.com/a/b", "https://github.com/a/b.git", "ssh://git@host/a/b", "git@github.com:a/b.git", "git://host/a/b"):
        assert admin.valid_git_url(url), url
    for url in ("ssh://-oProxyCommand=calc/x", "git@-oProxyCommand=calc:x", "ext::sh -c calc", "file:///etc", "https://host/a\nb", "https://host:99999/a", "--upload-pack=x", "https://"):
        assert not admin.valid_git_url(url), url
    for name in ("sd-demo", "a.b_c"):
        assert admin.valid_dirname(name)
    for name in ("..", ".hidden", "a/b", "CON", "nul.txt", "x.", ""):
        assert not admin.valid_dirname(name), name
    for branch in ("main", "release/1.2", "v1.0"):
        assert admin.valid_branch(branch)
    for branch in ("-c", "--upload-pack=x", "a..b", "a//b", "x.lock", "/main", "main/"):
        assert not admin.valid_branch(branch), branch


def test_installs_clone_with_network_transports_only(webui, monkeypatch, tmp_path):
    from remi import extensions_admin as admin

    seen = {}

    class Done(Exception):
        pass

    def fake_popen(args, env, **kwargs):
        seen.update(args=args, env=env)
        raise Done

    monkeypatch.setattr(admin, "check_access", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr("modules.extensions.extensions_dir", str(tmp_path / "extensions"), raising=False)
    monkeypatch.setattr("modules.paths.data_path", str(tmp_path), raising=False)
    with pytest.raises(Done):
        admin.install("https://example.com/user/sd-demo")
    assert seen["env"]["GIT_ALLOW_PROTOCOL"] == "https:http:ssh:git"
    assert seen["args"][-3:-1] == ["--", "https://example.com/user/sd-demo"]
    with pytest.raises(admin.AdminError):
        admin.install("ssh://-oProxyCommand=touch%20/tmp/x/y")


# endregion

# region Secrets


def test_secrets_are_hidden_from_logged_arguments():
    from modules import redact

    hidden = redact.HIDDEN
    assert redact.argv(["--auth", "ann:pw", "--listen"]) == ["--auth", hidden, "--listen"]
    assert redact.argv(["--api-auth=a:b", "--ngrok", "tok", "--auth-file", "f.txt"]) == [f"--api-auth={hidden}", "--ngrok", hidden, "--auth-file", "f.txt"]
    assert redact.argv(["--api-a", "a:b"]) == ["--api-a", hidden]  # argparse abbreviations
    assert redact.argv(["--api", "--port", "7860"]) == ["--api", "--port", "7860"]  # exact flag, not an abbreviation of --api-auth
    assert redact.argv(["--ckpt", "https://u:tok@host/m"]) == ["--ckpt", f"https://{hidden}@host/m"]
    assert redact.command_line("--listen --auth 'a:b c'") == f"--listen --auth '{hidden}'"
    assert redact.mapping({"deepl_api_key": "k", "civitai_token": "t", "outdir": "x", "steps": 3, "index": "https://a:b@h/"}) == {
        "deepl_api_key": hidden,
        "civitai_token": hidden,
        "outdir": "x",
        "steps": 3,
        "index": f"https://{hidden}@h/",
    }


def test_sysinfo_and_cmd_flags_hide_logins(options, monkeypatch):
    import sys

    from modules import sysinfo
    from modules.api.api import Api

    options(auth="ann:pw", api_auth="api:key", ngrok="tok")
    monkeypatch.setattr(sys, "argv", ["launch.py", "--auth=ann:pw", "--api-auth", "api:key"])
    monkeypatch.setenv("COMMANDLINE_ARGS", "--ngrok tok --listen")
    text = str(sysinfo.get_argv()) + str(sysinfo.get_environment())
    assert "ann:pw" not in text and "api:key" not in text and "tok" not in text
    flags = Api.get_cmd_flags(SimpleNamespace())
    assert flags["auth"] == flags["api_auth"] == flags["ngrok"] == "<hidden>"


def test_cmd_flags_validate_against_their_model(options):
    # /sdapi/v1/cmd-flags answered 500 (ResponseValidationError) because
    # --port is an int whose default is None
    from modules import shared
    from modules.api.api import Api
    from modules.api.models import FlagsModel

    parsed = shared.parser.parse_args(["--port", "7881", "--auth", "ann:pw", "--api", "--styles-file", "a.csv", "--data-dir", "/tmp/x"])
    for name, value in vars(parsed).items():
        options(**{name: value})
    flags = FlagsModel.model_validate(Api.get_cmd_flags(SimpleNamespace()))
    assert flags.port == 7881 and flags.auth == "<hidden>" and flags.styles_file == ["a.csv"]


# endregion

# region /sdapi


def test_sdapi_options_cannot_change_restricted_settings(webui, monkeypatch):
    from modules import sysinfo
    from modules.api.api import Api

    calls = []
    monkeypatch.setattr(sysinfo, "set_config", lambda req, **kwargs: calls.append(kwargs))
    Api.set_config(SimpleNamespace(), {"api_forbid_local_requests": False})
    assert calls == [{"is_api": True}]


class FakeResponse:
    def __init__(self, status=200, location=None, body=b""):
        self.status_code, self.body = status, body
        self.headers = {"location": location} if location else {}
        self.is_redirect = location is not None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start : start + chunk_size]


def test_sdapi_url_images_check_every_redirect_and_their_size(webui, monkeypatch):
    from modules.api import api

    addresses = {"public.example": "93.184.216.34", "internal.example": "10.0.0.5", "v6.example": "::1"}
    monkeypatch.setattr("socket.getaddrinfo", lambda host, *args, **kwargs: [(0, 0, 0, "", (addresses[host], 0))])
    monkeypatch.setattr(api.opts, "api_forbid_local_requests", True, raising=False)
    monkeypatch.setattr(api.opts, "api_useragent", "", raising=False)
    assert api.verify_url("https://public.example/a.png") and not api.verify_url("https://v6.example/a.png")
    assert not api.verify_url("https://user@internal.example:8080/a.png")

    replies = {"https://public.example/r": FakeResponse(302, "http://internal.example/admin"), "https://public.example/a.png": FakeResponse(body=png())}
    monkeypatch.setattr(api.requests, "get", lambda url, **kwargs: replies[url])
    with pytest.raises(api.HTTPException) as refused:
        api.fetch_url_image_bytes("https://public.example/r")
    assert "local resource" in refused.value.detail
    assert api.fetch_url_image_bytes("https://public.example/a.png") == png()
    monkeypatch.setattr(api, "MAX_URL_IMAGE_BYTES", 10)
    with pytest.raises(api.HTTPException) as too_large:
        api.fetch_url_image_bytes("https://public.example/a.png")
    assert too_large.value.status_code == 413


def test_sdapi_base64_images_are_pixel_capped(webui, monkeypatch):
    from modules.api import api
    from remi import files

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)
    monkeypatch.setattr(files, "MAX_UPLOAD_PIXELS", 16 * 16)
    assert api.decode_base64_to_image(base64.b64encode(png((16, 16))).decode()).size == (16, 16)
    with pytest.raises(api.HTTPException) as refused:
        api.decode_base64_to_image(base64.b64encode(png((17, 16))).decode())
    assert refused.value.status_code == 413


# endregion


def test_risky_launch_flags_are_warned_about(options):
    from modules import shared
    from remi.server.launch import exposure_warnings

    assert exposure_warnings(shared.cmd_opts) == []
    options(listen=True)
    assert any("without a login" in warning for warning in exposure_warnings(shared.cmd_opts))
    options(auth="a:b")
    assert any("unencrypted" in warning for warning in exposure_warnings(shared.cmd_opts))
    options(cors_allow_origins="*")
    wildcard = [warning for warning in exposure_warnings(shared.cmd_opts) if "every web site" in warning]
    assert len(wildcard) == 1 and "never with your login" in wildcard[0]
    options(cors_allow_origins="https://tools.example", cors_allow_origins_regex=".*")  # a regex that admits every origin
    assert any("every web site" in warning for warning in exposure_warnings(shared.cmd_opts))
    options(cors_allow_origins_regex=r"https://[a-z]+\.tools\.example")
    assert not any("every web site" in warning for warning in exposure_warnings(shared.cmd_opts))
    options(api_no_auth_on_localhost=True)
    assert any("--api-no-auth-on-localhost" in warning for warning in exposure_warnings(shared.cmd_opts))
    options(api_auth="api:key")  # --api-auth always applies, so the opt-out does nothing
    assert not any("--api-no-auth-on-localhost" in warning for warning in exposure_warnings(shared.cmd_opts))


def test_api_auth_credentials_do_not_lock_the_webui_login(options):
    # both logins set: /sdapi clients send --api-auth credentials, which are
    # wrong for the WebUI; they must not count as failed WebUI logins
    options(api_auth="api:key", listen=True)
    locked = Auth({"ann": "1"}, b"k" * 32)
    client = sdapi_app(locked)
    for _ in range(MAX_FAILURES_PER_MINUTE + 2):
        assert client.post("/sdapi/v1/interrupt", headers=basic("api", "key")).json() == {"ok": True}
    assert not locked.throttle.throttled("testclient")


def test_wrong_webui_basic_credentials_count_once_per_request(options):
    options(listen=True)
    locked = Auth({"ann": "1"}, b"k" * 32)
    client = sdapi_app(locked)
    client.post("/sdapi/v1/interrupt", headers=basic("ann", "wrong"))
    assert len(locked.throttle._failures["testclient"]) == 1


def test_an_images_exif_chunk_is_never_opened_as_a_file_name(webui, tmp_path):
    # piexif.load opens any bytes without an EXIF/TIFF/JPEG header as a path:
    # an uploaded WebP's EXIF chunk naming a server file must not be read,
    # and malformed EXIF reads as no comment instead of a 500.
    import piexif
    import piexif.helper
    from PIL import Image

    from modules.images import read_info_from_image

    secret = tmp_path / "secret.tif"
    secret.write_bytes(piexif.dump({"Exif": {piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump("secret")}})[6:])  # a TIFF file
    for exif in (str(secret).encode(), b"abc\x00def", b"II*\x00garbage"):
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buffer, "WEBP", exif=exif)
        with Image.open(io.BytesIO(buffer.getvalue())) as image:
            assert image.info.get("exif") == exif
            geninfo, _ = read_info_from_image(image)
        assert geninfo != "secret"


def test_read_info_from_image_handles_non_bytes_exif_user_comment(webui):
    """non-bytes EXIF UserComment (e.g., TIFF LONG/SHORT) and invalid bytes
    never raise TypeError or UnicodeDecodeError in read_info_from_image."""
    import struct

    from PIL import Image

    from modules.images import read_info_from_image

    # TIFF type LONG (4), count 1, value 12345 on EXIF tag 0x9286 (UserComment)
    tiff_long = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x8769, 4, 1, 26)
        + struct.pack("<I", 0)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x9286, 4, 1, 12345)
        + struct.pack("<I", 0)
    )
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(buf, format="JPEG", exif=b"Exif\x00\x00" + tiff_long)
    with Image.open(io.BytesIO(buf.getvalue())) as image:
        geninfo, items = read_info_from_image(image)
    assert geninfo is None
    assert isinstance(items, dict)

    # Non-UTF-8 bytes in UserComment without piexif encoding prefix falls back cleanly
    tiff_bad_bytes = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x8769, 4, 1, 26)
        + struct.pack("<I", 0)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x9286, 7, 4, 0x01FEFF00)
        + struct.pack("<I", 0)
    )
    buf2 = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(buf2, format="JPEG", exif=b"Exif\x00\x00" + tiff_bad_bytes)
    with Image.open(io.BytesIO(buf2.getvalue())) as image2:
        geninfo2, _ = read_info_from_image(image2)
    assert isinstance(geninfo2, (str, type(None)))


def test_the_docs_name_every_header_value_sent():
    """architecture.md said ``X-Robots-Tag: noindex``; every response carries ``noindex, nofollow``."""

    from pathlib import Path

    from remi.server.auth import BASE_HEADERS

    docs = Path(__file__).resolve().parents[1] / "docs" / "remi-webui"
    for name in ("architecture.md", "security.md"):
        text = " ".join((docs / name).read_text(encoding="utf-8").split()).lower()
        for header, value in BASE_HEADERS:
            assert f"`{header.decode()}: {value.decode()}`" in text, (name, header, value)


# region Security and proxy trust regressions


def test_forged_forwarded_headers_cannot_bypass_wildcard_cors_write_guard(options, tmp_path):
    """X-Forwarded-Host / Forwarded / X-Forwarded-Port are ignored unless
    the direct peer is in --forwarded-allow-ips."""
    from modules import extension_route_guard as guard

    options(cors_allow_origins="*", forwarded_allow_ips=None)
    forged_req = SimpleNamespace(
        method="POST",
        headers={"origin": "https://evil.com", "host": "127.0.0.1:7860", "x-forwarded-host": "evil.com"},
        client=SimpleNamespace(host="127.0.0.1"),
    )
    assert guard.is_cross_site(forged_req) is True
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers={"origin": "https://evil.com", "host": "127.0.0.1:7860", "forwarded": 'for=1.2.3.4;host="evil.com"'}, client=SimpleNamespace(host="127.0.0.1"))) is True
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers={"origin": "https://127.0.0.1", "host": "127.0.0.1:7860", "x-forwarded-port": "443"}, client=SimpleNamespace(host="127.0.0.1"))) is True

    with server_app(tmp_path) as server:
        before = guard.snapshot_routes(server.app)
        server.app.post("/ext/mutate")(lambda: {"ok": True})
        guard.guard_new_routes(server.app, before)

        preflight = server.client.options(
            "/api/v2/queue/pause",
            headers={"Origin": "https://evil.com", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-forwarded-host"},
        )
        assert preflight.status_code == 200
        for headers in (
            {"Origin": "https://evil.com", "X-Forwarded-Host": "evil.com"},
            {"Origin": "https://evil.com", "Forwarded": "host=evil.com"},
            {"Origin": "https://127.0.0.1", "X-Forwarded-Port": "443"},
        ):
            assert server.client.post("/api/v2/queue/pause", headers=headers).status_code == 403, headers
            assert server.client.post("/ext/mutate", headers=headers).status_code == 403, headers


def test_forwarded_headers_trusted_only_from_configured_proxy_ips(options):
    """trusted proxy IPs/CIDRs honor forwarded host/port; untrusted peers do not."""
    from modules import extension_route_guard as guard

    options(forwarded_allow_ips="127.0.0.1, 10.0.0.0/8")
    headers = {"origin": "https://ui.example:8443", "host": "backend:7860", "x-forwarded-host": "ui.example", "x-forwarded-port": "8443"}
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="127.0.0.1"))) is False
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="10.2.3.4"))) is False
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="203.0.113.5"))) is True
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers)) is True  # missing client

    # Dual-stack IPv4-mapped IPv6 peers match IPv4 trusted proxy entries/CIDRs (and reject untrusted ones)
    options(forwarded_allow_ips="127.0.0.1, 10.20.0.0/16")
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="::ffff:10.20.0.5"))) is False
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="::ffff:127.0.0.1"))) is False
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="::ffff:203.0.113.5"))) is True
    options(forwarded_allow_ips="::ffff:10.20.0.0/112")
    assert guard.is_cross_site(SimpleNamespace(method="POST", headers=headers, client=SimpleNamespace(host="::ffff:10.20.0.5"))) is False


def test_sdapi_init_parses_api_auth_with_colons_and_empty_entries(options):
    """Api.__init__ uses partition(':') and skips blank entries."""
    from threading import Lock

    from fastapi.security import HTTPBasicCredentials

    from modules.api.api import Api

    options(api_auth="alice:p@ss:123, , bob:sec:ret:pw,")
    api_obj = Api(FastAPI(), Lock())
    assert api_obj.credentials == {"alice": "p@ss:123", "bob": "sec:ret:pw"}
    assert api_obj.auth(HTTPBasicCredentials(username="alice", password="p@ss:123")) is True
    assert api_obj.auth(HTTPBasicCredentials(username="bob", password="sec:ret:pw")) is True
    with pytest.raises(Api.auth.__globals__["HTTPException"]):
        api_obj.auth(HTTPBasicCredentials(username="alice", password="wrong"))


def test_extension_route_guard_separates_api_auth_throttle_and_returns_429(options):
    """--api-auth failures do not increment WebUI Auth.throttle, and throttled routes return 429."""
    from modules import extension_route_guard as guard

    API_AUTH_THROTTLE._failures.clear()
    try:
        options(listen=True, auth="web:web", api_auth="api:api")
        auth = Auth({"web": "web"}, b"k" * 32)
        app = FastAPI()
        app.auth_dependency = auth.user_for
        before = guard.snapshot_routes(app)
        app.post("/ext/action")(lambda: {"ok": True})
        guard.guard_new_routes(app, before)
        client = TestClient(app, base_url="http://127.0.0.1:7860")

        for _ in range(MAX_FAILURES_PER_MINUTE):
            assert client.post("/ext/action", headers=basic("api", "wrong")).status_code == 401
        assert auth.throttled("testclient") is False
        assert client.post("/ext/action", headers=basic("api", "api")).status_code == 429
        assert client.post("/ext/action", headers=basic("web", "web")).status_code == 200

        # Without --api-auth, WebUI Basic failures throttle and return 429 on extension routes
        options(api_auth=None)
        for _ in range(MAX_FAILURES_PER_MINUTE):
            assert client.post("/ext/action", headers=basic("web", "wrong")).status_code == 401
        assert auth.throttled("testclient") is True
        assert client.post("/ext/action", headers=basic("web", "web")).status_code == 429
    finally:
        API_AUTH_THROTTLE._failures.clear()


def test_sdapi_extensions_redacts_remote_credentials(monkeypatch):
    """/sdapi/v1/extensions redacts credentials from ext.remote."""
    from modules import extensions
    from modules.api.api import Api

    fake_exts = [
        SimpleNamespace(name="https-ext", remote="https://user:ghp_secret@github.com/org/repo.git", branch="main", commit_hash="abc", commit_date=1, version="1", enabled=True, read_info_from_repo=lambda: None),
        SimpleNamespace(name="ssh-ext", remote="git:tok@github.com:org/priv.git", branch="main", commit_hash="def", commit_date=2, version="1", enabled=True, read_info_from_repo=lambda: None),
        SimpleNamespace(name="public-ext", remote="https://github.com/org/pub.git", branch="main", commit_hash="ghi", commit_date=3, version="1", enabled=False, read_info_from_repo=lambda: None),
    ]
    monkeypatch.setattr(extensions, "list_extensions", lambda: None)
    monkeypatch.setattr(extensions, "extensions", fake_exts)

    result = Api.get_extensions_list(SimpleNamespace())
    assert result[0]["remote"] == "https://<hidden>@github.com/org/repo.git"
    assert result[1]["remote"] == "git:<hidden>@github.com:org/priv.git"
    assert result[2]["remote"] == "https://github.com/org/pub.git"
    assert "ghp_secret" not in str(result) and "tok" not in str(result)


def test_redact_mapping_is_recursive_and_catches_camelcase_keys():
    """redact.mapping recurses into nested dicts/lists and catches camelCase secret keys."""
    from modules import redact

    payload = {
        "apiKey": "sk-1",
        "openaiKey": "sk-2",
        "authToken": "tok-1",
        "clientSecret": "sec-1",
        "APIKey": "sk-3",
        "apiKey2": "sk-4",
        "hotkey": "ctrl+s",
        "keyboard": "us",
        "author": "alice",
        "nested": {
            "token": "abc",
            "deepList": [{"accessToken": "xyz", "url": "https://u:p@h/x"}, "https://user:pw@example.com/a"],
        },
    }
    redacted = redact.mapping(payload)
    for key in ("apiKey", "openaiKey", "authToken", "clientSecret", "APIKey", "apiKey2"):
        assert redacted[key] == redact.HIDDEN, key
    assert redacted["hotkey"] == "ctrl+s"
    assert redacted["keyboard"] == "us"
    assert redacted["author"] == "alice"
    assert redacted["nested"]["token"] == redact.HIDDEN
    assert redacted["nested"]["deepList"] == [
        {"accessToken": redact.HIDDEN, "url": f"https://{redact.HIDDEN}@h/x"},
        f"https://{redact.HIDDEN}@example.com/a",
    ]


def test_uploads_accept_case_insensitive_multipart_content_type(webui, tmp_path):
    """POST /api/v2/uploads accepts mixed-case Multipart/Form-Data and padded Content-Length."""
    boundary = "remicaseboundary"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\nContent-Type: image/png\r\n\r\n'.encode()
        + png()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    with server_app(tmp_path) as server:
        ok = server.client.post(
            "/api/v2/uploads",
            content=body,
            headers={"Content-Type": f"Multipart/Form-Data; boundary={boundary}", "Content-Length": f" {len(body)} "},
        )
        assert ok.status_code == 201
        bad = server.client.post("/api/v2/uploads", content=body, headers={"Content-Type": f"multipart/form-data-fake; boundary={boundary}"})
        assert bad.status_code == 422


def test_sdapi_url_fetcher_pins_resolved_public_ip_against_dns_rebinding(webui, monkeypatch):
    """fetch_url_image_bytes pins the validated public IP on socket.connect
    and does not re-resolve DNS during requests.get."""
    import socket

    from modules.api import api

    calls = []

    def fake_getaddrinfo(host, port, *args, **kwargs):
        calls.append((host, port))
        ip = "93.184.216.34" if len(calls) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    connected_to = []
    payload = png()
    raw_http = (
        b"HTTP/1.1 200 OK\r\n"
        + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
        + payload
    )

    class FakeSocket:
        def __init__(self, family, type_, proto=0):
            self._buf = io.BytesIO(raw_http)

        def setsockopt(self, *args):
            pass

        def settimeout(self, timeout):
            pass

        def connect(self, address):
            connected_to.append(address)

        def sendall(self, data):
            pass

        def recv(self, size):
            return self._buf.read(size)

        def makefile(self, mode="rb", buffering=-1):
            return io.BytesIO(raw_http)

        def close(self):
            pass

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr("socket.socket", FakeSocket)
    monkeypatch.setattr(api.opts, "api_forbid_local_requests", True, raising=False)
    monkeypatch.setattr(api.opts, "api_useragent", "", raising=False)

    assert api.fetch_url_image_bytes("http://rebind.example/a.png") == payload
    assert len(calls) == 1
    assert connected_to == [("93.184.216.34", 80)]

    # IPv4-mapped IPv6 loopback is refused before connecting
    monkeypatch.setattr("socket.getaddrinfo", lambda host, *a, **kw: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:127.0.0.1", 0, 0, 0))])
    with pytest.raises(api.HTTPException) as refused:
        api.fetch_url_image_bytes("http://mapped.example/a.png")
    assert "local resource" in refused.value.detail


def test_remi_net_edge_cases(monkeypatch):
    """Cover remi.net edge paths: IDNA errors, empty/failing connects, pin_dns passthrough, HTTPS opener."""
    import socket
    import urllib.request

    from remi import net

    assert net.host_variants("bad..idna") == frozenset({"bad..idna"})
    assert net.verify_public_url("http://[::1") is False

    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **kw: (_ for _ in ()).throw(OSError("dns down")))
    assert net.resolve_public_ips("example.com") is None

    # _connect_candidates: fallback after OSError, source_address bind, and empty candidates
    events: list[tuple] = []

    class _Sock:
        def __init__(self, *args):
            self.closed = False

        def settimeout(self, t):
            events.append(("timeout", t))

        def bind(self, addr):
            events.append(("bind", addr))

        def connect(self, addr):
            events.append(("connect", addr))
            if addr == ("93.184.216.34", 80):
                raise OSError("refused")

        def close(self):
            self.closed = True
            events.append(("close",))

    monkeypatch.setattr("socket.socket", _Sock)
    s = net._connect_candidates(
        [
            (socket.AF_INET, socket.SOCK_STREAM, 0, ("93.184.216.34", 80)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, ("93.184.216.35", 80)),
        ],
        timeout=5.0,
        default_timeout=None,
        source_address=("0.0.0.0", 0),
    )
    assert isinstance(s, _Sock) and ("bind", ("0.0.0.0", 0)) in events and ("close",) in events
    with pytest.raises(OSError, match="refused"):
        net._connect_candidates([(socket.AF_INET, socket.SOCK_STREAM, 0, ("93.184.216.34", 80))], timeout=None, default_timeout=None)
    with pytest.raises(OSError, match="empty list"):
        net._connect_candidates([], timeout=None, default_timeout=None)

    # pin_dns(None) is a no-op; unpinned host falls through to original urllib3 create_connection
    with net.pin_dns(None):
        pass
    seen_orig: list[tuple] = []
    net._ensure_dns_pin_hook()
    monkeypatch.setattr(net, "_ORIG_CREATE_CONNECTION", lambda addr, **kw: seen_orig.append((addr, kw)) or "orig")
    assert net._pinned_create_connection(("other.example", 443)) == "orig"
    assert seen_orig and seen_orig[0][0] == ("other.example", 443)

    # allowed_gai_family skips non-matching family inside pinned connection
    from urllib3.util import connection as urllib3_connection

    monkeypatch.setattr(urllib3_connection, "allowed_gai_family", lambda: socket.AF_INET)
    with net.pin_dns((frozenset({"dual.example"}), ("2606:2800:220:1:248:1893:25c8:1946", "93.184.216.35"))):
        sock = net._pinned_create_connection(("dual.example", 80))
        assert isinstance(sock, _Sock)

    # create_public_connection with unparseable IP raises default ValueError
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("not-an-ip", 80))])
    with pytest.raises(ValueError, match="non-public"):
        net.create_public_connection(("bad.example", 80))

    # open_public_url exercises HTTPS handler wiring
    called_https: list[tuple] = []

    fake_resp = SimpleNamespace(code=200, msg="OK", info=dict)

    def fake_do_open(self, http_class, req, **kw):
        conn = http_class("example.com")
        called_https.append((http_class.__name__, conn._create_connection))
        return fake_resp

    monkeypatch.setattr(urllib.request.HTTPSHandler, "do_open", fake_do_open)
    assert net.open_public_url(urllib.request.Request("https://example.com/x"), 5, redirect_handler=urllib.request.HTTPRedirectHandler) is fake_resp
    assert called_https == [("_HTTPS", net.create_public_connection)]


def test_session_tokens_have_per_session_nonce_and_independent_revocation(tmp_path):
    """same-second logins yield distinct tokens; revoking one does not revoke the other;
    legacy 3-part tokens remain verifiable and revocation files reload cleanly."""
    import time

    revoked_path = tmp_path / "revoked.json"
    auth_a = Auth({"ann": "pw"}, b"k" * 32, revoked_path=revoked_path)
    auth_b = Auth({"ann": "pw"}, b"k" * 32, revoked_path=revoked_path)

    base = float(int(time.time()))
    t1 = auth_a.issue("ann", now=base + 0.1)
    t2 = auth_a.issue("ann", now=base + 0.9)
    assert t1 != t2 and t1.count(".") == 3 and t2.count(".") == 3
    assert auth_a.verify(t1, now=base + 1.0) == "ann" and auth_a.verify(t2, now=base + 1.0) == "ann"

    # Prime auth_b cache before auth_a revokes t1
    assert auth_b.verify(t1, now=base + 1.0) == "ann"
    auth_a.revoke(t1)
    assert auth_a.verify(t1, now=base + 1.0) is None
    assert auth_a.verify(t2, now=base + 1.0) == "ann"
    assert auth_b.verify(t1, now=base + 1.0) is None
    assert auth_b.verify(t2, now=base + 1.0) == "ann"

    # Backward-compatible 3-part legacy token verification and revocation
    expiry = int(base + 30 * 24 * 3600)
    user_b64 = base64.urlsafe_b64encode(b"ann").decode().rstrip("=")
    legacy = f"{user_b64}.{expiry}.{auth_a._signature('ann', expiry)}"
    assert auth_a.verify(legacy, now=base + 1.0) == "ann"
    auth_a.revoke(legacy)
    assert auth_a.verify(legacy, now=base + 1.0) is None


def test_sdapi_data_uri_without_base64_and_restart_webui_shutdown(webui, monkeypatch):
    """decode_base64_to_image handles data:image/ without ;base64 safely and
    restart_webui drains queue/services before restarting."""
    from urllib.parse import quote_from_bytes

    from modules import restart
    from modules.api import api

    img_bytes = png((8, 8))
    b64 = base64.b64encode(img_bytes).decode()
    assert api.decode_base64_to_image(f"data:image/png;charset=utf-8;base64,{b64}").size == (8, 8)
    assert api.decode_base64_to_image(f"data:image/png,{b64}").size == (8, 8)
    assert api.decode_base64_to_image(f"data:image/png,{quote_from_bytes(img_bytes)}").size == (8, 8)
    for bad in ("data:image/png,AAAA", "data:image/png"):
        with pytest.raises(api.HTTPException) as err:
            api.decode_base64_to_image(bad)
        assert err.value.status_code == 500 and err.value.detail == "Invalid encoded image"

    events = []

    class FakeQueue:
        def stop(self, timeout=5, interrupt=False):
            events.append(("queue.stop", timeout, interrupt))

    class FakeWorkers:
        def shutdown(self):
            events.append(("workers.shutdown",))

    class FakeServices:
        queue = FakeQueue()
        workers = FakeWorkers()

        def stop(self):
            events.append(("services.stop",))

        def close(self):
            self.stop()
            self.workers.shutdown()
            events.append(("services.close",))

    fake_api = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(services=FakeServices())))
    monkeypatch.setattr(restart, "is_restartable", lambda: False)
    assert api.Api.restart_webui(fake_api).status_code == 501
    assert events == []

    monkeypatch.setattr(restart, "is_restartable", lambda: True)
    monkeypatch.setattr(restart, "restart_program", lambda: events.append(("restart_program",)))
    api.Api.restart_webui(fake_api)
    assert events == [
        ("queue.stop", 30, True),
        ("services.stop",),
        ("workers.shutdown",),
        ("services.close",),
        ("restart_program",),
    ]


def test_save_image_enforces_restricted_opts_and_prunes_override_settings(webui, options, tmp_path, monkeypatch):
    """--hide-ui-dir-config blocks restricted saving overrides, prunes rejected keys
    from override_settings, and keeps save_image outputs inside allowed_outdir."""
    from pathlib import Path

    from modules import images as images_mod
    from modules import shared, shared_options
    from modules.sysinfo import set_config

    assert {"save_images_add_number", "save_images_replace_action", "grid_zip_filename_pattern"} <= shared_options.restricted_opts
    assert {"save_images_add_number", "save_images_replace_action", "grid_zip_filename_pattern"} <= shared.opts.restricted_opts

    allowed_outdir = tmp_path / "allowed"
    escape_dir = tmp_path / "escape"
    allowed_outdir.mkdir()

    monkeypatch.setitem(shared.opts.data, "samples_filename_pattern", "")
    monkeypatch.setitem(shared.opts.data, "save_images_add_number", True)
    monkeypatch.setitem(shared.opts.data, "save_images_replace_action", "Override")
    monkeypatch.setitem(shared.opts.data, "save_txt", False)
    monkeypatch.setitem(shared.opts.data, "save_to_dirs", False)

    options(hide_ui_dir_config=True)
    img = Image.new("RGB", (8, 8), (10, 20, 30))

    for bad_pattern in (str(escape_dir / "forge-pattern-canary"), "../escape/forge-pattern-canary"):
        p = SimpleNamespace(
            override_settings={
                "save_images_add_number": False,
                "save_images_replace_action": "Number Suffix",
                "save_txt": True,
                "samples_filename_pattern": bad_pattern,
            }
        )
        set_config(p.override_settings, is_api=True, run_callbacks=False, save_config=False)
        assert "samples_filename_pattern" not in p.override_settings
        assert "save_images_add_number" not in p.override_settings
        assert "save_images_replace_action" not in p.override_settings
        assert p.override_settings.get("save_txt") is True
        assert shared.opts.samples_filename_pattern == ""
        assert shared.opts.save_images_add_number is True
        assert shared.opts.save_images_replace_action == "Override"

        fullfn, txt_fullfn = images_mod.save_image(
            img,
            path=str(allowed_outdir),
            basename="",
            seed=12345,
            prompt="canary",
            extension="png",
            info="canary-sidecar-text",
            p=p,
        )
        assert Path(fullfn).resolve().is_relative_to(allowed_outdir.resolve())
        assert txt_fullfn is not None and Path(txt_fullfn).resolve().is_relative_to(allowed_outdir.resolve())
        assert not escape_dir.exists()

    # When --hide-ui-dir-config is off, saving options remain configurable and an
    # explicit empty samples_filename_pattern override ("") is preserved.
    options(hide_ui_dir_config=False)
    monkeypatch.setitem(shared.opts.data, "samples_filename_pattern", "[seed]-custom")
    allowed_overrides = {
        "save_images_add_number": False,
        "save_images_replace_action": "Number Suffix",
        "samples_filename_pattern": "",
    }
    set_config(allowed_overrides, is_api=True, run_callbacks=False, save_config=False)
    assert shared.opts.save_images_add_number is False
    assert shared.opts.save_images_replace_action == "Number Suffix"
    assert shared.opts.samples_filename_pattern == ""
    assert allowed_overrides == {
        "save_images_add_number": False,
        "save_images_replace_action": "Number Suffix",
        "samples_filename_pattern": "",
    }
    empty_override_dir = tmp_path / "empty_override"
    empty_override_dir.mkdir()
    p_empty = SimpleNamespace(override_settings=dict(allowed_overrides))
    fullfn_empty, _ = images_mod.save_image(
        img,
        path=str(empty_override_dir),
        basename="",
        seed=12345,
        prompt="canary",
        extension="png",
        info="empty-override-info",
        p=p_empty,
    )
    assert Path(fullfn_empty).name == "00000.png"


def test_save_image_and_resolve_output_path_enforce_folder_containment(webui, options, tmp_path, monkeypatch):
    """_resolve_output_path and save_image reject absolute paths, .. traversal, and
    symlinks escaping folder while allowing valid relative subdirectories."""
    from pathlib import Path

    from modules import images as images_mod
    from modules import shared

    allowed_outdir = tmp_path / "allowed"
    escape_dir = tmp_path / "escape"
    allowed_outdir.mkdir()
    escape_dir.mkdir()
    link_out = allowed_outdir / "out_link"
    link_out.symlink_to(escape_dir, target_is_directory=True)

    options(hide_ui_dir_config=False)
    monkeypatch.setitem(shared.opts.data, "save_txt", True)
    monkeypatch.setitem(shared.opts.data, "save_to_dirs", False)
    monkeypatch.setitem(shared.opts.data, "save_images_add_number", False)

    img = Image.new("RGB", (8, 8), (40, 50, 60))

    for bad_decoration in (str(escape_dir / "abs_canary"), "../escape/rel_canary", "out_link/sym_canary"):
        with pytest.raises(ValueError, match="escapes target directory"):
            images_mod._resolve_output_path(str(allowed_outdir), "", bad_decoration, "png", add_number=False)
        with pytest.raises(ValueError, match="escapes target directory"):
            images_mod.save_image(img, path=str(allowed_outdir), basename="", seed=1, prompt="p", forced_filename=bad_decoration, info="sidecar")

    # Traversal with add_number=True is also rejected before writing.
    with pytest.raises(ValueError, match="escapes target directory"):
        images_mod._resolve_output_path(str(allowed_outdir), "", "-/../../escape/num_canary", "png", add_number=True)

    # A pre-existing symlink at the derived .txt sidecar path escaping the output directory
    # must be rejected before writing either the image or the sidecar.
    victim_txt = escape_dir / "victim.txt"
    victim_txt.write_text("original", encoding="utf8")
    (allowed_outdir / "sidecar_escape.txt").symlink_to(victim_txt)
    with pytest.raises(ValueError, match="escapes target directory"):
        images_mod.save_image(
            img,
            path=str(allowed_outdir),
            basename="",
            seed=1,
            prompt="p",
            forced_filename="sidecar_escape",
            info="overwritten",
        )
    assert not (allowed_outdir / "sidecar_escape.png").exists()
    assert victim_txt.read_text(encoding="utf8") == "original"

    # Numbered collisions must validate the sidecar of the final image, not the first candidate.
    monkeypatch.setitem(shared.opts.data, "save_images_replace_action", "Number Suffix")
    (allowed_outdir / "sidecar_escape.png").write_bytes(b"existing")
    image_name, text_name = images_mod.save_image(img, str(allowed_outdir), "", forced_filename="sidecar_escape", info="numbered")
    assert Path(image_name).name == "sidecar_escape-1.png"
    assert Path(text_name).name == "sidecar_escape-1.txt"
    assert Path(text_name).read_text(encoding="utf8") == "numbered\n"
    (allowed_outdir / "sidecar_escape-2.txt").symlink_to(victim_txt)
    with pytest.raises(ValueError, match="escapes target directory"):
        images_mod.save_image(img, str(allowed_outdir), "", forced_filename="sidecar_escape", info="rejected")
    assert not (allowed_outdir / "sidecar_escape-2.png").exists()
    assert not list(allowed_outdir.glob("*.tmp"))
    assert victim_txt.read_text(encoding="utf8") == "original"
    victim_txt.unlink()

    assert list(escape_dir.iterdir()) == []

    # Valid relative subdirectory inside folder continues to work when --hide-ui-dir-config is off.
    subdir = allowed_outdir / "nested"
    subdir.mkdir()
    monkeypatch.setitem(shared.opts.data, "samples_filename_pattern", "nested/[seed]")
    fullfn, txt_fullfn = images_mod.save_image(img, path=str(allowed_outdir), basename="", seed=42, prompt="ok", extension="png", info="ok-sidecar")
    assert Path(fullfn).resolve() == (subdir / "42.png").resolve()
    assert txt_fullfn is not None and Path(txt_fullfn).resolve() == (subdir / "42.txt").resolve()


def test_prompts_from_file_blocks_outpath_overrides_when_restricted(webui, options, tmp_path, monkeypatch):
    """PromptsFromTexts and cmdargs block --outpath_samples and --outpath_grids under
    CLI hardening flags or API mode, while permitting unrestricted local runs."""
    import importlib.util
    import shlex
    import sys
    from pathlib import Path

    from remi import ui

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prompts_from_file.py"
    spec = importlib.util.spec_from_file_location("prompts_from_file_security_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    script = mod.PromptsFromTexts()
    layout = ui.ScriptLayout(script.params(False), owner="script", order=script.param_order)

    allowed_samples = tmp_path / "allowed_samples"
    allowed_grids = tmp_path / "allowed_grids"
    canary_samples = tmp_path / "canary_samples"
    canary_grids = tmp_path / "canary_grids"
    allowed_samples.mkdir()
    allowed_grids.mkdir()

    seen = []

    def fake_process_images(copy_p):
        seen.append((copy_p.outpath_samples, copy_p.outpath_grids, copy_p.prompt))
        return mod.Processed(copy_p, [], copy_p.seed, "", subseed=copy_p.subseed, all_prompts=[copy_p.prompt], all_negative_prompts=[""], all_seeds=[copy_p.seed], all_subseeds=[copy_p.subseed], infotexts=[""])

    from modules import processing as processing_mod
    from modules.processing import StableDiffusionProcessingTxt2Img

    fake_state = SimpleNamespace(job_count=0, job_no=0, job="", job_timestamp="0", interrupted=False, stopping_generation=False)
    monkeypatch.setattr(mod, "process_images", fake_process_images)
    monkeypatch.setattr(mod, "state", fake_state)
    monkeypatch.setattr(processing_mod, "state", fake_state)

    def make_p(*, is_api=False):
        p = StableDiffusionProcessingTxt2Img(
            outpath_samples=str(allowed_samples),
            outpath_grids=str(allowed_grids),
            prompt="",
            negative_prompt="",
            seed=123,
            subseed=0,
            batch_size=1,
            n_iter=1,
            do_not_save_samples=False,
            do_not_save_grid=False,
            override_settings={},
        )
        p.is_api = is_api
        return p

    payload_line = (
        f"--prompt canary --outpath_samples {shlex.quote(str(canary_samples))} "
        f"--outpath_grids {shlex.quote(str(canary_grids))} --do_not_save_samples false --do_not_save_grid false"
    )
    script_args = layout.values_to_args({"prompt_txt": payload_line})

    # Base unrestricted CLI flags
    base_flags = {
        "hide_ui_dir_config": False,
        "freeze_settings": False,
        "freeze_settings_in_sections": None,
        "freeze_specific_settings": None,
    }

    assert "outdir_extras_samples" not in mod._OUTPATH_OPTION_KEYS["outpath_samples"]
    assert "outdir_videos" not in mod._OUTPATH_OPTION_KEYS["outpath_samples"]

    for extra_flags in (
        {"hide_ui_dir_config": True},
        {"freeze_settings": True},
        {"freeze_settings_in_sections": "saving-paths"},
        {"freeze_specific_settings": "outdir_samples"},
        {"freeze_specific_settings": "outdir_grids"},
    ):
        options(**{**base_flags, **extra_flags})
        with pytest.raises(mod.OutpathOverrideRestricted, match="restricted"):
            mod.cmdargs(payload_line)

        seen.clear()
        p = make_p(is_api=False)
        script.run(p, *script_args)
        assert seen == []
        assert not canary_samples.exists() and not canary_grids.exists()

    # A restricted line is skipped while a subsequent valid line still runs normally.
    options(**{**base_flags, "hide_ui_dir_config": True})
    seen.clear()
    mixed_args = layout.values_to_args({"prompt_txt": f"{payload_line}\nsafe prompt"})
    script.run(make_p(is_api=False), *mixed_args)
    assert seen == [(str(allowed_samples), str(allowed_grids), "safe prompt")]

    # API mode blocks overrides even without CLI hardening flags.
    options(**base_flags)
    p_api = make_p(is_api=True)
    with pytest.raises(mod.OutpathOverrideRestricted, match="restricted"):
        mod.cmdargs(payload_line, p=p_api)
    seen.clear()
    script.run(p_api, *script_args)
    assert seen == []
    assert not canary_samples.exists() and not canary_grids.exists()

    # Unrestricted local run continues to allow --outpath_samples and --outpath_grids.
    options(**base_flags)
    parsed = mod.cmdargs(payload_line)
    assert parsed["outpath_samples"] == str(canary_samples)
    assert parsed["outpath_grids"] == str(canary_grids)
    win_sample_path = r"C:\Users\runner\tmp\canary_samples"
    assert mod.cmdargs(f"--outpath_samples {shlex.quote(win_sample_path)}")["outpath_samples"] == win_sample_path
    seen.clear()
    p_local = make_p(is_api=False)
    script.run(p_local, *script_args)
    assert len(seen) == 1
    assert seen[0][0] == str(canary_samples)
    assert seen[0][1] == str(canary_grids)


# endregion
