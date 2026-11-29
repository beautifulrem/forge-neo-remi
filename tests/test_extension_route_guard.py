from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.extension_route_guard import guard_routes


def _login(app):
    """The WebUI login (remi.server.auth): the user of a valid session cookie."""

    app.auth_dependency = lambda request: "user" if request.cookies.get("session") == "good" else None


def _client(login=False):
    app = FastAPI()
    if login:
        _login(app)

    @app.get("/ext/read")
    def read():
        return "ok"

    @app.post("/ext/write")
    def write():
        return "written"

    @app.get("/other")
    def other():
        return "other"

    assert guard_routes(app, ("/ext/",)) == 2
    assert guard_routes(app, ("/ext/",)) == 0
    return TestClient(app, base_url="http://127.0.0.1:7860")


def test_cross_site_writes_are_refused():
    client = _client()
    assert client.post("/ext/write", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/ext/write", headers={"origin": "http://127.0.0.1:7860"}).json() == "written"
    assert client.get("/ext/read", headers={"origin": "https://evil.example"}).json() == "ok"


def test_webui_login_is_required_when_configured():
    client = _client(login=True)
    assert client.get("/ext/read").status_code == 401
    assert client.get("/other").json() == "other"  # not guarded
    client.cookies.set("session", "good")
    assert client.get("/ext/read").json() == "ok"


def test_new_extension_routes_refuse_cross_site_writes_only():
    from modules.extension_route_guard import guard_new_routes, snapshot_routes

    app = FastAPI()
    _login(app)

    @app.post("/core")
    def core():
        return "core"

    before = snapshot_routes(app)

    @app.post("/ext/api")
    def ext():
        return "ext"

    assert guard_new_routes(app, before) == 1
    client = TestClient(app, base_url="http://127.0.0.1:7860")
    assert client.post("/ext/api", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/ext/api").json() == "ext"  # API clients: no Origin, no login needed
    assert client.post("/core", headers={"origin": "https://evil.example"}).json() == "core"


def test_websocket_handshakes_get_the_same_checks(monkeypatch):
    import sys
    from types import SimpleNamespace

    import pytest
    from starlette.websockets import WebSocket, WebSocketDisconnect

    # The test client's handshake always says "Host: testserver", which a
    # loopback-only server would refuse as a rebound name: act as --listen.
    options = SimpleNamespace(listen=True, server_name=None, cors_allow_origins=None, cors_allow_origins_regex=None)
    monkeypatch.setitem(sys.modules, "modules.shared_cmd_options", SimpleNamespace(cmd_opts=options))

    app = FastAPI()
    _login(app)

    @app.websocket("/ext/ws")
    async def socket(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()

    assert guard_routes(app, ("/ext/",)) == 1
    client = TestClient(app, base_url="http://127.0.0.1:7860")
    with pytest.raises(WebSocketDisconnect) as refused:
        with client.websocket_connect("/ext/ws"):
            pass
    assert refused.value.code == 1008  # no login

    client.cookies.set("session", "good")
    with pytest.raises(WebSocketDisconnect) as refused:
        with client.websocket_connect("/ext/ws", headers={"origin": "https://evil.example"}):
            pass
    assert refused.value.code == 1008  # cross-site

    with client.websocket_connect("/ext/ws", headers={"origin": "http://testserver"}) as websocket:
        assert websocket.receive_text() == "hello"


def test_proxies_and_cors_allow_list(monkeypatch):
    import sys
    from types import SimpleNamespace

    from modules.extension_route_guard import is_cross_site

    def request(origin, host, client=None, **headers):
        return SimpleNamespace(method="POST", headers={"origin": origin, "host": host, **headers}, client=client)

    trusted = SimpleNamespace(host="127.0.0.1")
    untrusted = SimpleNamespace(host="198.51.100.1")

    # nginx "Host: $host" drops the port; "$host:$server_port" keeps 443.
    assert not is_cross_site(request("https://example.com", "example.com"))
    assert not is_cross_site(request("https://example.com", "example.com:443"))
    assert is_cross_site(request("http://localhost:3000", "localhost"))  # another local port
    assert is_cross_site(request("http://localhost:3000", "localhost:7860"))

    # Without --forwarded-allow-ips, forwarding headers from any peer are ignored.
    _guard_options(monkeypatch, forwarded_allow_ips=None)
    assert is_cross_site(request("https://example.com:8443", "example.com", client=trusted, **{"x-forwarded-port": "8443"}))
    assert is_cross_site(request("https://a.com", "backend:7860", client=trusted, **{"x-forwarded-host": "a.com, a.com"}))
    assert is_cross_site(request("https://a.com", "backend:7860", client=trusted, forwarded='for=1.2.3.4;host="a.com"'))

    # With --forwarded-allow-ips, only trusted proxy peers may supply X-Forwarded-* / Forwarded.
    _guard_options(monkeypatch, forwarded_allow_ips="127.0.0.1")
    assert not is_cross_site(request("https://example.com:8443", "example.com", client=trusted, **{"x-forwarded-port": "8443"}))
    assert not is_cross_site(request("https://a.com", "backend:7860", client=trusted, **{"x-forwarded-host": "a.com, a.com"}))
    assert not is_cross_site(request("https://a.com", "backend:7860", client=trusted, forwarded='for=1.2.3.4;host="a.com"'))
    assert is_cross_site(request("https://example.com:8443", "example.com", client=untrusted, **{"x-forwarded-port": "8443"}))
    assert is_cross_site(request("https://a.com", "backend:7860", client=untrusted, **{"x-forwarded-host": "a.com, a.com"}))
    assert is_cross_site(request("https://a.com", "backend:7860", client=untrusted, forwarded='for=1.2.3.4;host="a.com"'))

    fake = SimpleNamespace(cmd_opts=SimpleNamespace(cors_allow_origins="http://localhost:3000", cors_allow_origins_regex=None, forwarded_allow_ips=None))
    saved = sys.modules.get("modules.shared_cmd_options")
    sys.modules["modules.shared_cmd_options"] = fake
    try:
        assert not is_cross_site(request("http://localhost:3000", "localhost:7860"))
    finally:
        if saved is None:
            del sys.modules["modules.shared_cmd_options"]
        else:
            sys.modules["modules.shared_cmd_options"] = saved


def test_loopback_only_server_refuses_rebound_host_names(monkeypatch):
    import sys
    from types import SimpleNamespace

    from modules.extension_route_guard import is_cross_site, refusal

    def request(host, origin=None, method="GET"):
        headers = {"host": host} | ({"origin": origin} if origin else {})
        return SimpleNamespace(method=method, headers=headers, cookies={})

    options = SimpleNamespace(listen=False, server_name=None, share=False, ngrok=None, cors_allow_origins="https://ui.example", cors_allow_origins_regex=None)
    monkeypatch.setitem(sys.modules, "modules.shared_cmd_options", SimpleNamespace(cmd_opts=options))
    app = SimpleNamespace()

    # DNS rebinding: same-origin to the browser, but a foreign Host name
    assert refusal(app, request("evil.example:7860", "http://evil.example:7860", "POST")) == (403, "Unknown host refused")
    assert refusal(app, request("evil.example:7860")) == (403, "Unknown host refused")  # reads too
    # A name --cors-allow-origins allows, on any port (the origin fallback matches it only without one)
    for host in ("127.0.0.1:7860", "localhost:7860", "[::1]:7860", "app.localhost:7860", "ui.example", "ui.example:7860"):
        assert refusal(app, request(host)) is None
    options.listen = True  # reachable under any name: nothing to tell apart
    assert refusal(app, request("evil.example:7860")) is None

    # Malformed ports are refused, not a server error
    assert is_cross_site(SimpleNamespace(method="POST", headers={"origin": "http://a.com:99999", "host": "a.com"}))
    assert is_cross_site(SimpleNamespace(method="POST", headers={"origin": "http://a.com", "host": "a.com:x"}))


def _guard_options(monkeypatch, **overrides):
    import sys
    from types import SimpleNamespace

    values = dict(listen=False, server_name=None, share=False, ngrok=None, nowebui=False, cors_allow_origins=None, cors_allow_origins_regex=None)
    options = SimpleNamespace(**(values | overrides))
    monkeypatch.setitem(sys.modules, "modules.shared_cmd_options", SimpleNamespace(cmd_opts=options))
    return options


def _get(host):
    from types import SimpleNamespace

    return SimpleNamespace(method="GET", headers={"host": host}, cookies={})


def test_loopback_server_name_keeps_dns_rebinding_protection(monkeypatch):
    from modules.extension_route_guard import is_rebound_host

    for server_name in ("127.0.0.1", "localhost", "[::1]", "::1"):
        _guard_options(monkeypatch, server_name=server_name)
        assert is_rebound_host(_get("evil.example:7860")), server_name
        assert not is_rebound_host(_get("127.0.0.1:7860"))
    for server_name in ("0.0.0.0", "192.168.1.5", "my-box.lan"):
        _guard_options(monkeypatch, server_name=server_name)
        assert not is_rebound_host(_get("my-box.lan:7860")), server_name


def test_share_keeps_dns_rebinding_protection(monkeypatch):
    """--share opens no tunnel (usage.md: it logs a warning only): the server
    still listens on loopback only, so foreign Host names stay refused."""
    from modules.extension_route_guard import _is_loopback_only, is_rebound_host

    options = _guard_options(monkeypatch, share=True)
    assert _is_loopback_only(options)
    assert is_rebound_host(_get("evil.example:7860"))
    assert not is_rebound_host(_get("127.0.0.1:7860"))


def test_share_does_not_make_the_server_non_local():
    """--share leaves extension installs and the "Local" browser auto-open as
    they are without it; --listen still counts as non-local."""
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    code = "import sys; sys.argv = ['launch.py', *sys.argv[1:]]; from modules import shared_cmd_options as s; print(s.cmd_opts.webui_is_non_local, s.cmd_opts.disable_extension_access)"
    root = Path(__file__).resolve().parents[1]

    def flags(*args):
        env = {key: value for key, value in os.environ.items() if key != "COMMANDLINE_ARGS"}
        with tempfile.TemporaryDirectory() as data_dir:
            result = subprocess.run([sys.executable, "-c", code, "--data-dir", data_dir, *args], cwd=root, env=env, capture_output=True, text=True, timeout=120, check=True)
        return result.stdout.strip().splitlines()[-1]

    assert flags("--share") == "False False"
    assert flags("--listen") == "True True"


def test_bind_address_follows_the_server(monkeypatch):
    from modules.extension_route_guard import is_rebound_host

    _guard_options(monkeypatch)
    assert is_rebound_host(_get("192.168.1.5:7860"))  # loopback by default
    _guard_options(monkeypatch, listen=True)
    assert not is_rebound_host(_get("192.168.1.5:7860"))

    # --nowebui binds loopback too (remi.server.launch.bind_host): rebinding is refused
    _guard_options(monkeypatch, nowebui=True)
    assert is_rebound_host(_get("evil.example:7861"))
    _guard_options(monkeypatch, nowebui=True, listen=True)
    assert not is_rebound_host(_get("192.168.1.5:7861"))
    _guard_options(monkeypatch, ngrok="token")
    assert not is_rebound_host(_get("abc.ngrok.app"))


def test_rebound_host_check_honours_the_cors_regex(monkeypatch):
    from modules.extension_route_guard import is_rebound_host

    _guard_options(monkeypatch, cors_allow_origins_regex=r"https://[a-z]+\.ui\.example")
    assert not is_rebound_host(_get("studio.ui.example"))
    assert is_rebound_host(_get("studio.ui.example:7860"))  # the regex names no port
    assert is_rebound_host(_get("evil.example"))
    _guard_options(monkeypatch, cors_allow_origins_regex=r"http://studio\.lan:\d+")
    assert not is_rebound_host(_get("studio.lan:7860"))


def test_a_wildcard_cors_origin_never_authorises_a_write(monkeypatch):
    """``*``, or a regex that admits a made-up origin, is every site: it may read (CORS sends
    those answers without credentials), never write, and names no host of a loopback-only
    server. Origins listed exactly next to it keep their writes."""

    from modules.extension_route_guard import cors_allows_every_origin, is_rebound_host

    cross_site_read = {"origin": "https://evil.example", "sec-fetch-site": "cross-site", "sec-fetch-mode": "cors"}
    for origins, regex in (("*", None), (None, ".*"), (None, "https?://.+"), ("http://localhost:3000,*", None)):
        options = _guard_options(monkeypatch, cors_allow_origins=origins, cors_allow_origins_regex=regex)
        assert cors_allows_every_origin(options)
        client = _client()
        assert client.post("/ext/write", headers={"origin": "https://evil.example"}).status_code == 403, (origins, regex)
        assert client.get("/ext/read", headers=cross_site_read).json() == "ok"
        assert is_rebound_host(_get("evil.example:7860"))
        listed = client.post("/ext/write", headers={"origin": "http://localhost:3000"})
        assert listed.status_code == (200 if origins and "localhost:3000" in origins else 403)
    for regex in (r"https://[a-z]+\.ui\.example", r"http://localhost:\d+", "("):  # "(": not a regex
        assert not cors_allows_every_origin(_guard_options(monkeypatch, cors_allow_origins_regex=regex))
    assert not cors_allows_every_origin(_guard_options(monkeypatch, cors_allow_origins="https://ui.example"))
    assert not cors_allows_every_origin(None)


def _exposed_app(monkeypatch, **overrides):
    """An app whose extension route was added after the snapshot, as webui.py does."""
    from modules.extension_route_guard import guard_new_routes, snapshot_routes

    _guard_options(monkeypatch, **(dict(auth="user:pw", auth_file=None, api_auth=None) | overrides))
    app = FastAPI()
    _login(app)
    before = snapshot_routes(app)

    @app.post("/ext/api")
    def ext():
        return "ext"

    assert guard_new_routes(app, before) == 1
    return TestClient(app, base_url="http://127.0.0.1:7860")


def _basic(user, password):
    import base64

    return {"authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


def test_exposed_servers_require_the_webui_login_for_extension_routes(monkeypatch):
    for tunnel in (dict(ngrok="token"),):
        client = _exposed_app(monkeypatch, **tunnel)
        assert client.post("/ext/api").status_code == 401
        client.cookies.set("session", "good")
        assert client.post("/ext/api").json() == "ext"


def test_lan_bound_servers_require_the_webui_login_for_extension_routes(monkeypatch):
    # --listen / a non-loopback --server-name: reachable from the network, like a tunnel
    for bind in (dict(listen=True), dict(server_name="0.0.0.0"), dict(server_name="192.168.1.5")):
        client = _exposed_app(monkeypatch, **bind)
        assert client.post("/ext/api").status_code == 401, bind
        client.cookies.set("session", "good")
        assert client.post("/ext/api").json() == "ext"
    client = _exposed_app(monkeypatch, listen=True, api_auth="bot:secret")
    assert client.post("/ext/api", headers=_basic("bot", "secret")).json() == "ext"


def test_loopback_servers_with_a_login_require_it_for_extension_routes(monkeypatch):
    # a reverse proxy or tunnel on this machine also connects from loopback
    for bind in (dict(share=False, ngrok=None), dict(server_name="127.0.0.1")):
        client = _exposed_app(monkeypatch, **bind)
        assert client.post("/ext/api").status_code == 401, bind
        client.cookies.set("session", "good")
        assert client.post("/ext/api").json() == "ext"


def test_api_no_auth_on_localhost_opens_extension_api_routes_to_local_clients(monkeypatch):
    client = _exposed_app(monkeypatch, api_no_auth_on_localhost=True)  # the test client is a loopback peer
    assert client.post("/ext/api").json() == "ext"
    assert client.post("/ext/api", headers={"x-forwarded-for": "203.0.113.9"}).status_code == 401  # through a proxy
    assert client.post("/ext/api", headers={"origin": "https://evil.example"}).status_code == 403
    # --api-auth always applies
    assert _exposed_app(monkeypatch, api_no_auth_on_localhost=True, api_auth="bot:secret").post("/ext/api").status_code == 401


def test_exposed_servers_accept_api_auth_credentials(monkeypatch):
    client = _exposed_app(monkeypatch, ngrok="token", api_auth="bot:secret,other:pw2")
    assert client.post("/ext/api", headers=_basic("bot", "secret")).json() == "ext"
    assert client.post("/ext/api", headers=_basic("other", "pw2")).json() == "ext"
    assert client.post("/ext/api", headers=_basic("bot", "wrong")).status_code == 401
    assert client.post("/ext/api", headers={"authorization": "Basic !!notbase64"}).status_code == 401
    assert client.post("/ext/api").status_code == 401


def test_refusals_answer_json_and_offer_basic_on_401(monkeypatch):
    # like the WebUI's own refusals (remi.server.auth.refuse): API clients may log in with Basic
    client = _exposed_app(monkeypatch, ngrok="token", api_auth="bot:secret")
    missing = client.post("/ext/api")
    assert missing.status_code == 401 and missing.json() == {"detail": "Not authenticated"}
    assert missing.headers["content-type"] == "application/json"
    assert missing.headers["www-authenticate"] == 'Basic realm="Remi"'
    cross = client.post("/ext/api", headers={"origin": "https://evil.example"})
    assert cross.status_code == 403 and cross.json() == {"detail": "Cross-site request refused"}
    assert "www-authenticate" not in cross.headers


def test_api_auth_credentials_do_not_count_without_api_auth(monkeypatch):
    client = _exposed_app(monkeypatch, ngrok="token")
    assert client.post("/ext/api", headers=_basic("user", "pw")).status_code == 401


def test_login_free_servers_keep_extension_apis_open(monkeypatch):
    # without --auth there is nothing to log in with
    for options in (dict(share=False, ngrok=None, auth=None), dict(ngrok="token", auth=None), dict(listen=True, auth=None)):
        assert _exposed_app(monkeypatch, **options).post("/ext/api").json() == "ext"
    assert _exposed_app(monkeypatch, ngrok="token", auth=None, auth_file="auth.txt").post("/ext/api").status_code == 401


def _api_only_app(monkeypatch, **overrides):
    """--nowebui: a plain FastAPI app, no WebUI login."""
    from modules.extension_route_guard import guard_new_routes, snapshot_routes

    _guard_options(monkeypatch, **(dict(nowebui=True, auth=None, auth_file=None, api_auth=None) | overrides))
    app = FastAPI()
    before = snapshot_routes(app)

    @app.post("/ext/api")
    def ext():
        return "ext"

    assert guard_new_routes(app, before) == 1
    return TestClient(app, base_url="http://127.0.0.1:7861")


def test_api_only_servers_require_api_auth_for_extension_routes(monkeypatch):
    from remi.server.auth import API_AUTH_THROTTLE

    # --nowebui: /sdapi needs --api-auth whenever it is set, on any bind (every
    # interface by default, --listen, or a loopback --server-name), so do extension routes
    loopback = (dict(server_name="127.0.0.1"), dict(server_name="localhost"), dict(server_name="[::1]"))
    for options in (dict(), dict(listen=True, auth="u:p"), *loopback):
        API_AUTH_THROTTLE._failures.clear()  # this test is about which credentials count
        client = _api_only_app(monkeypatch, api_auth="api:secret", **options)
        assert client.post("/ext/api").status_code == 401, options
        assert client.post("/ext/api", headers=_basic("api", "wrong")).status_code == 401
        assert client.post("/ext/api", headers=_basic("u", "p")).status_code == 401  # no WebUI login here
        assert client.post("/ext/api", headers=_basic("api", "secret")).json() == "ext"


def test_api_only_servers_without_api_auth_stay_open(monkeypatch):
    # like /sdapi: no --api-auth, nothing to log in with (--auth has no UI to guard)
    assert _api_only_app(monkeypatch, listen=True).post("/ext/api").json() == "ext"
    assert _api_only_app(monkeypatch, listen=True, auth="u:p").post("/ext/api").json() == "ext"
    assert _api_only_app(monkeypatch, server_name="127.0.0.1").post("/ext/api").json() == "ext"


def test_api_only_servers_require_api_auth_for_routes_extensions_guard_themselves(monkeypatch):
    # guard_routes marks its routes guarded, so guard_new_routes skips them:
    # they must need the same --api-auth login as the unmarked ones
    from modules.extension_route_guard import guard_new_routes, snapshot_routes

    _guard_options(monkeypatch, nowebui=True, auth=None, auth_file=None, api_auth="api:secret")
    app = FastAPI()
    before = snapshot_routes(app)

    @app.post("/queue/add")
    def marked():
        return "marked"

    @app.post("/ext/api")
    def unmarked():
        return "ext"

    assert guard_routes(app, ("/queue/",)) == 1
    assert guard_new_routes(app, before) == 1
    client = TestClient(app, base_url="http://127.0.0.1:7861")
    for path, body in (("/queue/add", "marked"), ("/ext/api", "ext")):
        assert client.post(path).status_code == 401, path
        assert client.post(path, headers=_basic("api", "wrong")).status_code == 401, path
        assert client.post(path, headers=_basic("api", "secret")).json() == body


def test_ui_servers_do_not_take_api_auth_for_routes_extensions_guard_themselves(monkeypatch):
    # With the UI, guard_routes routes stay UI-only: no WebUI login, no login
    _guard_options(monkeypatch, auth=None, auth_file=None, api_auth="api:secret")
    client = _client()
    assert client.post("/ext/write").json() == "written"
    client = _client(login=True)
    assert client.post("/ext/write", headers=_basic("api", "secret")).status_code == 401


def test_refusal_uses_api_auth_when_the_app_has_no_webui_login(monkeypatch):
    from types import SimpleNamespace

    from modules.extension_route_guard import refusal

    _guard_options(monkeypatch, nowebui=True, listen=True, api_auth="api:secret")
    app = SimpleNamespace()  # no auth_dependency

    def request(**headers):
        return SimpleNamespace(method="POST", headers={"host": "127.0.0.1:7861", **headers}, cookies={})

    assert refusal(app, request(), accept_api_auth=True) == (401, "Not authenticated")
    assert refusal(app, request(**_basic("api", "secret")), accept_api_auth=True) is None
    # UI-only guards (no API credentials accepted) keep their behaviour
    assert refusal(app, request()) is None


def test_opaque_null_origins_are_cross_site_even_when_allow_listed(monkeypatch):
    from types import SimpleNamespace

    from modules.extension_route_guard import is_cross_site

    # Sandboxed iframes, file:// pages and some redirects send "Origin: null".
    _guard_options(monkeypatch, cors_allow_origins="null,http://localhost:3000", cors_allow_origins_regex=".*")
    assert is_cross_site(SimpleNamespace(method="POST", headers={"origin": "null", "host": "127.0.0.1:7860"}))
    client = _client()
    assert client.post("/ext/write", headers={"origin": "null"}).status_code == 403


def test_fetch_metadata_refuses_cross_site_writes_without_an_origin():
    client = _client()
    assert client.post("/ext/write", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    for site in ("same-origin", "same-site", "none"):
        assert client.post("/ext/write", headers={"sec-fetch-site": site}).json() == "written", site
    # cross-site subresource reads (<img src>, no-cors fetch) are refused; navigations pass
    assert client.get("/ext/read", headers={"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors", "sec-fetch-dest": "image"}).status_code == 403
    assert client.get("/ext/read", headers={"sec-fetch-site": "same-site", "sec-fetch-mode": "cors"}).status_code == 403
    navigate = {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}
    assert client.get("/ext/read", headers=navigate).json() == "ok"
    assert client.get("/ext/read", headers={**navigate, "sec-fetch-dest": "iframe"}).status_code == 403
    assert client.get("/ext/read", headers={"sec-fetch-site": "same-origin"}).json() == "ok"
    assert client.get("/ext/read").json() == "ok"  # API clients send no fetch metadata
    # An Origin, when present, decides
    assert client.post("/ext/write", headers={"sec-fetch-site": "cross-site", "origin": "http://127.0.0.1:7860"}).json() == "written"


def test_only_the_first_forwarded_host_hop_names_the_site(monkeypatch):
    from types import SimpleNamespace

    from modules.extension_route_guard import is_cross_site

    _guard_options(monkeypatch, forwarded_allow_ips="10.0.0.0/8")
    trusted = SimpleNamespace(host="10.1.2.3")
    untrusted = SimpleNamespace(host="192.0.2.5")

    def request(origin, forwarded_hosts, client=trusted):
        return SimpleNamespace(method="POST", headers={"origin": origin, "host": "backend:7860", "x-forwarded-host": forwarded_hosts}, client=client)

    assert not is_cross_site(request("https://a.com", "a.com, proxy.internal"))
    assert not is_cross_site(request("https://a.com", " a.com "))
    # untrusted peers cannot spoof X-Forwarded-Host even when the first hop matches
    assert is_cross_site(request("https://a.com", "a.com, proxy.internal", client=untrusted))
    # a later hop (appended by a proxy, or spoofed by the client) is not the site
    assert is_cross_site(request("https://evil.example", "a.com, evil.example"))
    assert is_cross_site(request("https://proxy.internal", "a.com,proxy.internal"))


def test_malformed_basic_credentials_are_refused(monkeypatch):
    import base64

    client = _exposed_app(monkeypatch, ngrok="token", api_auth="bot:secret")

    def encoded(raw: bytes):
        return {"authorization": "Basic " + base64.b64encode(raw).decode()}

    for headers in (
        encoded(b"botsecret"),  # no colon
        encoded(b"bot:secret\xff"),  # not UTF-8
        encoded(b":"),
        encoded(b"bot:"),
        {"authorization": "Basic"},
        {"authorization": "Basic "},
        {"authorization": "Basic Ym90OnNlY3JldA"},  # missing padding
        {"authorization": "Bearer " + base64.b64encode(b"bot:secret").decode()},
        {"authorization": base64.b64encode(b"bot:secret").decode()},
    ):
        assert client.post("/ext/api", headers=headers).status_code == 401, headers
    assert client.post("/ext/api", headers={"authorization": "basic " + base64.b64encode(b"bot:secret").decode()}).json() == "ext"


def test_failed_api_auth_logins_are_throttled(monkeypatch):
    from remi.server.auth import API_AUTH_THROTTLE, MAX_FAILURES_PER_MINUTE

    client = _api_only_app(monkeypatch, api_auth="api:secret")
    for _ in range(MAX_FAILURES_PER_MINUTE):
        assert client.post("/ext/api", headers=_basic("api", "guess")).status_code == 401
    # throttled: even the right password is refused for a minute
    assert client.post("/ext/api", headers=_basic("api", "secret")).status_code == 429
    API_AUTH_THROTTLE._failures.clear()
    assert client.post("/ext/api", headers=_basic("api", "secret")).json() == "ext"


def test_api_auth_credentials_on_extension_routes_are_not_failed_webui_logins(monkeypatch):
    from remi.server.auth import Auth

    _guard_options(monkeypatch, listen=True, auth="ann:1", api_auth="api:secret")
    from modules.extension_route_guard import guard_new_routes, snapshot_routes

    auth = Auth({"ann": "1"}, b"k" * 32)
    app = FastAPI()
    app.auth_dependency = auth.user_for
    before = snapshot_routes(app)
    app.post("/ext/write")(lambda: "written")
    assert guard_new_routes(app, before) == 1
    client = TestClient(app, base_url="http://127.0.0.1:7860")
    for _ in range(12):
        assert client.post("/ext/write", headers=_basic("api", "secret")).json() == "written"
    assert not auth.throttle.throttled("testclient")
    assert client.post("/ext/write", headers=_basic("ann", "1")).json() == "written"
    assert client.post("/ext/write").status_code == 401


# An Origin urlparse cannot read ("http://[") raised out of the check: a 500 instead of a refusal.
def test_unreadable_origins_are_cross_site():
    client = _client()
    for origin in ("http://[", "http://[::1", "https://[x]:1"):
        assert client.post("/ext/write", headers={"origin": origin}).status_code == 403, origin
        read = client.get("/ext/read", headers={"origin": origin, "sec-fetch-site": "cross-site", "sec-fetch-mode": "cors"})
        assert read.status_code == 403, origin


def test_an_unreadable_allowed_origin_does_not_break_the_host_check(monkeypatch):
    from modules.extension_route_guard import is_rebound_host

    _guard_options(monkeypatch, cors_allow_origins="http://[,https://ui.example")
    assert is_rebound_host(_get("evil.example:7860"))
    assert not is_rebound_host(_get("ui.example:7860"))


def test_rebound_host_fails_closed_on_empty_or_malformed_host(monkeypatch):
    from modules.extension_route_guard import is_rebound_host

    _guard_options(monkeypatch)
    assert is_rebound_host(_get("")) is True
    assert is_rebound_host(_get("[::1")) is True
    assert is_rebound_host(_get("127.0.0.1:7860")) is False


def test_same_origin_splits_multi_hop_forwarded_port(monkeypatch):
    from types import SimpleNamespace

    from modules.extension_route_guard import _same_origin

    _guard_options(monkeypatch, listen=True, forwarded_allow_ips="127.0.0.1")
    req = SimpleNamespace(
        method="POST",
        headers={
            "host": "backend:7860",
            "x-forwarded-host": "app.example, proxy1",
            "x-forwarded-port": "8443, 80",
        },
        client=SimpleNamespace(host="127.0.0.1"),
    )
    assert _same_origin("https://app.example:8443", req) is True
    assert _same_origin("https://app.example:9443", req) is False
