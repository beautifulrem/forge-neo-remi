"""Login and cross-site checks for routes extensions add to the app.

Routes added with ``app.get`` / ``app.post`` in an app_started callback live
outside the WebUI's own routers, so without a guard anyone reaching the server
could call them; and CORS only hides responses, so any web page could make a
user's browser send them state-changing requests. :func:`guard_routes` wraps
such routes.

Routes extensions add without opting in (:func:`guard_new_routes`) always get
the cross-site checks. Under ``--nowebui`` (no WebUI) they require
``--api-auth`` HTTP Basic credentials whenever it is set, on any bind, exactly
like ``/sdapi``. With the WebUI they require a login whenever ``--auth`` /
``--auth-file`` is set, on any bind (a reverse proxy on this machine also
connects from loopback): the WebUI login (``app.auth_dependency``), API
clients (no session cookie) authenticating with HTTP Basic WebUI or
``--api-auth`` credentials. ``--api-no-auth-on-localhost`` (without
``--api-auth``) lets clients on this machine in without one, like ``/sdapi``
(:func:`local_api_client_exempt`).
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import re
import sys
from collections.abc import Iterable
from hmac import compare_digest
from urllib.parse import urlparse


def _cmd_opts():
    # Only if the WebUI loaded it: importing it parses the command line.
    return getattr(sys.modules.get("modules.shared_cmd_options"), "cmd_opts", None)


def _cors_origins(cmd_opts) -> list[str]:
    return [value.strip() for value in (getattr(cmd_opts, "cors_allow_origins", None) or "").split(",")]


_MADE_UP_ORIGINS = ("https://any-site.invalid", "http://any-site.invalid")
"""Origins no one would allow (``.invalid`` is reserved): a regex that admits
them admits every site."""


def _regex_admits(pattern: str | None, origin: str) -> bool:
    try:
        return bool(pattern) and re.fullmatch(pattern, origin) is not None
    except re.error:
        return False


def _regex_admits_every_site(pattern: str | None) -> bool:
    return any(_regex_admits(pattern, origin) for origin in _MADE_UP_ORIGINS)


def cors_allows_every_origin(cmd_opts) -> bool:
    """``--cors-allow-origins=*``, or a ``--cors-allow-origins-regex`` that
    admits made-up origins (``.*``): every web site. Such a wildcard lets
    sites read the answers that need no login, never with the user's cookie
    (the CORS middleware then sends no ``Allow-Credentials``,
    ``remi.server.app``), and authorises no cross-site write and no ``Host``
    name: only origins listed exactly (or matched by a narrower regex) do."""
    if cmd_opts is None:
        return False
    return "*" in _cors_origins(cmd_opts) or _regex_admits_every_site(getattr(cmd_opts, "cors_allow_origins_regex", None))


def _allowed_by_cors(origin: str, *, wildcard: bool = False) -> bool:
    """Origins the admin allowed with --cors-allow-origins(-regex). A wildcard
    (:func:`cors_allows_every_origin`) counts only with ``wildcard`` (reads)."""
    cmd_opts = _cmd_opts()
    if cmd_opts is None:
        return False
    if wildcard and cors_allows_every_origin(cmd_opts):
        return True
    if origin != "*" and origin in _cors_origins(cmd_opts):
        return True
    pattern = getattr(cmd_opts, "cors_allow_origins_regex", None)
    return not _regex_admits_every_site(pattern) and _regex_admits(pattern, origin)


def _hostname(value: str) -> str | None:
    try:
        return urlparse("//" + value).hostname
    except ValueError:
        return None


def _netloc(url: str) -> str:
    try:
        return urlparse(url).netloc or ""
    except ValueError:  # "http://[" in --cors-allow-origins
        return ""


def _is_loopback_name(hostname: str) -> bool:
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _bind_host(cmd_opts) -> str:
    """The address the server listens on (the server's own choice, with or
    without --nowebui)."""
    from remi.server.launch import bind_host

    return bind_host(cmd_opts)


def _is_loopback_only(cmd_opts) -> bool:
    # (--share opens no tunnel: it only logs a warning, so it leaves the bind loopback-only)
    if getattr(cmd_opts, "ngrok", None):
        return False  # also reached through the tunnel's host name
    host = _bind_host(cmd_opts)
    return bool(host) and _is_loopback_name(host.strip("[]").lower())


def is_rebound_host(request) -> bool:
    """A request to a loopback-only server under a foreign ``Host`` name.

    DNS rebinding re-points a site's name at 127.0.0.1, so its requests look
    same-origin to the browser. A server that only listens on loopback (by
    default, or with a loopback --server-name; no --ngrok) is only
    reached as localhost, or under a name allowed with
    --cors-allow-origins(-regex) (listed: a wildcard names no host)."""

    cmd_opts = _cmd_opts()
    if cmd_opts is None or not _is_loopback_only(cmd_opts):
        return False
    host = request.headers.get("host") or ""
    hostname = _hostname(host)
    if not hostname:
        return True
    if _is_loopback_name(hostname):
        return False
    allowed = {_hostname(_netloc(origin)) for origin in _cors_origins(cmd_opts)}
    if hostname in allowed:
        return False
    # A page from an allowed origin served under this Host would send it as Origin
    return not any(_allowed_by_cors(f"{scheme}://{host}") for scheme in ("http", "https"))


_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}


def _trusted_proxy(request, cmd_opts) -> bool:
    """Whether ``request.client.host`` is an explicitly configured trusted
    reverse proxy (``--forwarded-allow-ips``). Default None/empty: never
    trust client-supplied ``X-Forwarded-*`` / ``Forwarded`` headers."""

    raw = getattr(cmd_opts, "forwarded_allow_ips", None) if cmd_opts is not None else None
    if not raw:
        return False
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) if client is not None else None
    if not host:
        return False
    entries = [item.strip() for item in str(raw).split(",") if item.strip()]
    if not entries:
        return False
    if "*" in entries:
        return True
    try:
        raw_peer = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return host in entries
    mapped_peer = getattr(raw_peer, "ipv4_mapped", None)
    peers = (mapped_peer, raw_peer) if mapped_peer is not None else (raw_peer,)
    for entry in entries:
        try:
            if "/" in entry:
                network = ipaddress.ip_network(entry, strict=False)
                if any(peer in network for peer in peers):
                    return True
            else:
                addr = ipaddress.ip_address(entry)
                if any(peer == addr for peer in peers):
                    return True
        except ValueError:
            continue
    return False


def _same_origin(origin: str, request) -> bool:
    try:
        target = urlparse(origin)
        default_port = _DEFAULT_PORTS.get(target.scheme)
        origin_port = target.port or default_port
    except ValueError:  # an unreadable Origin ("http://["), an out-of-range or non-numeric port
        return False
    trust_proxy = _trusted_proxy(request, _cmd_opts())
    forwarded_port = request.headers.get("x-forwarded-port") if trust_proxy else None
    first_forwarded_port = (forwarded_port or "").split(",", 1)[0].strip()
    candidates = [request.headers.get("host") or ""]
    if trust_proxy:
        # Proxies: X-Forwarded-Host may list several hops (first is the client's),
        # and Forwarded carries host=...
        candidates += [value.strip() for value in (request.headers.get("x-forwarded-host") or "").split(",")[:1]]
        for part in (request.headers.get("forwarded") or "").split(",")[:1]:
            for pair in part.split(";"):
                key, _, value = pair.strip().partition("=")
                if key.lower() == "host":
                    candidates.append(value.strip('"'))
    for host in filter(None, candidates):
        try:
            parsed = urlparse("//" + host)
            port = parsed.port
        except ValueError:
            continue
        if parsed.hostname is None or parsed.hostname != target.hostname:
            continue
        if port is not None:
            if port == origin_port:  # "a.com:443" is https://a.com
                return True
        # A proxy's "$host" has no port: only the scheme's default port (or
        # the one the proxy reports) is this site, not other local ports.
        elif origin_port == default_port or first_forwarded_port == str(origin_port):
            return True
    return False


def _cross_site_read(request) -> bool:
    """A GET/HEAD a page of another site (or another port of this one) made
    the browser send as a subresource (``<img>``, ``fetch``...): fetch
    metadata says so. Their responses are hidden by CORS, but the request
    itself still runs (blind SSRF/CSRF through GETs that fetch or compute).
    Top-level navigations (links, bookmarks) and allowed CORS origins pass,
    a wildcard's too (its answers carry no credentials); clients without
    fetch metadata (API clients, old browsers) too."""
    headers = request.headers
    if headers.get("sec-fetch-site") not in ("cross-site", "same-site"):
        return False
    if headers.get("sec-fetch-mode") == "navigate" and headers.get("sec-fetch-dest") in (None, "document"):
        return False
    origin = headers.get("origin")
    return not (origin and origin != "null" and (_allowed_by_cors(origin, wildcard=True) or _same_origin(origin, request)))


def is_cross_site(request) -> bool:
    """A state-changing request, or a WebSocket handshake (browsers send those
    with cookies and no CORS check), that a browser sent from another site;
    or a cross-site subresource read (:func:`_cross_site_read`)."""
    method = getattr(request, "method", None)
    if method == "OPTIONS":
        return False
    if method in ("GET", "HEAD"):
        return _cross_site_read(request)
    origin = request.headers.get("origin")
    if origin and origin != "null" and _allowed_by_cors(origin):
        return False
    if origin:
        return origin == "null" or not _same_origin(origin, request)
    return request.headers.get("sec-fetch-site") == "cross-site"


def local_api_client_exempt(request) -> bool:
    """``--api-no-auth-on-localhost`` (and no ``--api-auth``, which always
    applies): an API client on this machine (a loopback peer that came
    through no proxy, ``remi.server.deps.is_local_client``) needs no login
    for ``/sdapi`` and extension API routes, as with the old WebUI. Without
    the flag every API request needs the login the server has."""
    cmd_opts = _cmd_opts()
    if not getattr(cmd_opts, "api_no_auth_on_localhost", False) or getattr(cmd_opts, "api_auth", None):
        return False
    from remi.server.deps import is_local_client

    return is_local_client(request)


def _has_api_credentials(request) -> bool:
    """Valid ``--api-auth`` HTTP Basic credentials (how /sdapi clients log in)."""
    api_auth = getattr(_cmd_opts(), "api_auth", None)
    scheme, _, encoded = (request.headers.get("authorization") or "").partition(" ")
    if not api_auth or scheme.lower() != "basic":
        return False
    try:
        user, sep, password = base64.b64decode(encoded.strip(), validate=True).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return False
    if not sep:
        return False
    matches = False
    for credential in api_auth.split(","):
        known_user, _, known_password = credential.partition(":")
        matches |= compare_digest(known_user.encode(), user.encode()) and compare_digest(known_password.encode(), password.encode())
    return matches


def _auth_owner(app, auth_dependency):
    owner = getattr(auth_dependency, "__self__", None)
    if owner is not None and hasattr(owner, "throttled"):
        return owner
    return getattr(getattr(app, "state", None), "auth", None)


def refusal(app, request, require_login: bool = True, accept_api_auth: bool = False, api_route: bool = False) -> tuple[int, str] | None:
    """(status, reason) when ``request`` must be refused, else None.
    ``accept_api_auth``: valid --api-auth credentials stand in for the login.
    ``api_route``: an extension API route, which --api-no-auth-on-localhost
    opens to clients on this machine (:func:`local_api_client_exempt`)."""
    if is_rebound_host(request):
        return 403, "Unknown host refused"
    if is_cross_site(request):
        return 403, "Cross-site request refused"
    if not require_login or (api_route and local_api_client_exempt(request)):
        return None
    auth_dependency = getattr(app, "auth_dependency", None)
    api_auth = accept_api_auth and getattr(_cmd_opts(), "api_auth", None)
    if api_auth and _valid_api_credentials(request):
        return None  # (checked first: they are not WebUI logins, which would count as failed ones)
    webui_throttled = False
    if auth_dependency is not None:
        from remi.server.auth import Auth, basic_credentials, client_key

        auth_obj = _auth_owner(app, auth_dependency)
        has_basic = basic_credentials(request.headers) is not None
        webui_throttled = auth_obj is not None and has_basic and auth_obj.throttled(client_key(request))
        if isinstance(auth_obj, Auth) and getattr(auth_dependency, "__name__", None) == "user_for":
            user = auth_dependency(request, count_failures=not api_auth, basic=not webui_throttled)
        else:
            user = auth_dependency(request)
    elif api_auth:
        # No WebUI login on this app (--nowebui): --api-auth is the login, as for /sdapi
        return _api_auth_refusal(request)
    else:
        return None
    if user is None and api_auth:
        return _api_auth_refusal(request)
    if user is not None:
        return None
    if webui_throttled:
        return 429, "Too many failed logins; wait a minute"
    return 401, "Not authenticated"


def _valid_api_credentials(request) -> bool:
    from remi.server.auth import API_AUTH_THROTTLE, client_key

    return not API_AUTH_THROTTLE.throttled(client_key(request)) and _has_api_credentials(request)


def _api_auth_refusal(request) -> tuple[int, str] | None:
    """--api-auth Basic credentials, failures throttled per client."""
    from remi.server.auth import api_auth_refusal

    return api_auth_refusal(request)


def _wrap(app, routes, require_login: bool, accept_api_auth: bool = False, api_route: bool = False) -> int:
    from starlette.requests import HTTPConnection, Request
    from starlette.responses import JSONResponse
    from starlette.websockets import WebSocketClose

    from remi.server.auth import BASIC_CHALLENGE

    wrapped = 0
    for route in routes:
        if getattr(route, "_forge_route_guarded", False) or not hasattr(route, "app"):
            continue
        original = route.app

        async def guarded(scope, receive, send, original=original):
            kind = scope.get("type")
            if kind == "http":
                refused = refusal(app, Request(scope, receive), require_login, accept_api_auth, api_route)
                if refused is not None:
                    status, reason = refused
                    # as the WebUI's own refusals: JSON, and a 401 offers HTTP Basic, which
                    # these routes accept (they are for API clients and extension pages)
                    response = JSONResponse({"detail": reason}, status_code=status, headers=BASIC_CHALLENGE if status == 401 else None)
                    await response(scope, receive, send)
                    return
            elif kind == "websocket":
                refused = refusal(app, HTTPConnection(scope), require_login, accept_api_auth, api_route)
                if refused is not None:
                    await WebSocketClose(code=1008, reason=refused[1])(scope, receive, send)
                    return
            await original(scope, receive, send)

        route.app = guarded
        route._forge_route_guarded = True
        wrapped += 1
    return wrapped


def _routes(app):
    return list(getattr(app, "router", app).routes)


def guard_routes(app, prefixes: Iterable[str]) -> int:
    """Login + cross-site checks for UI-only routes under ``prefixes``;
    returns how many were wrapped. Under --nowebui there is no WebUI login:
    --api-auth credentials are the login, as for /sdapi. Not with the UI: on a
    server with --api-auth but no WebUI login they would refuse the UI's own
    browser requests, which carry no Basic credentials."""
    prefixes = tuple(prefixes)
    routes = [r for r in _routes(app) if getattr(r, "path", "").startswith(prefixes)]
    return _wrap(app, routes, True, accept_api_auth=bool(getattr(_cmd_opts(), "nowebui", False)))


def snapshot_routes(app) -> set:
    return {id(route) for route in _routes(app)}


def _login_required(cmd_opts, app=None) -> bool:
    """Whether extension routes need a login. Under --nowebui (no WebUI):
    whenever --api-auth is set, on any bind, as /sdapi requires it. Otherwise
    whenever the WebUI has a login (--auth / --auth-file), on any bind: the
    admin asked for one, and a loopback-only server may still be reached
    through a reverse proxy or tunnel on this machine. Local API clients get
    in without one only with --api-no-auth-on-localhost
    (:func:`local_api_client_exempt`, checked per request)."""
    if getattr(cmd_opts, "nowebui", False):
        return bool(getattr(cmd_opts, "api_auth", None))
    if getattr(getattr(getattr(app, "state", None), "auth", None), "required", False):
        return True  # the app's own logins (remi.server.auth.Auth)
    return bool(getattr(cmd_opts, "auth", None) or getattr(cmd_opts, "auth_file", None))


def guard_new_routes(app, before: set, exclude: Iterable[str] = ()) -> int:
    """Cross-site checks for every route added since ``before`` (i.e. by
    extensions), except under ``exclude``. Login (:func:`_login_required`)
    under --nowebui whenever --api-auth is set (Basic credentials, as
    /sdapi), and with the WebUI whenever --auth / --auth-file is set (the
    WebUI session cookie or Basic credentials, or --api-auth Basic
    credentials); without a login configured there is nothing to log in
    with and only the cross-site checks apply."""
    exclude = tuple(exclude)
    routes = [
        route
        for route in _routes(app)
        if id(route) not in before and not (exclude and getattr(route, "path", "").startswith(exclude))
    ]
    return _wrap(app, routes, _login_required(_cmd_opts(), app), accept_api_auth=True, api_route=True)
