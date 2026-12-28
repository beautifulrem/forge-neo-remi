"""The FastAPI application of the Remi WebUI (no Gradio on this path)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import secrets
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.dependencies.utils import get_flat_params
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import validation_error_definition, validation_error_response_definition
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware import Middleware
from starlette.requests import HTTPConnection
from starlette.types import Scope

from remi.server.api_docs import add_docs_routes
from remi.server.auth import BASE_HEADERS, PUBLIC_PATHS, Auth, BaseHeadersMiddleware, SecurityMiddleware, credentials_from_cmd_opts, load_secret, route_path
from remi.server.limits import PUBLIC_BODY_LIMIT, BodyLimitMiddleware, body_limit
from remi.server.services import Services, default_services
from remi.server.source import current_source
from remi.server.spa import DIST, RetiredApis, Spa
from remi.server.ws import Hub
from remi.setting_values import encodable
from remi.ui import ParamError, ValidationError
from remi.ui.errors import DomainError, UnusableModel
from remi.ui.sentence import error_fields

log = logging.getLogger(__name__)

API_PREFIX = "/api/v2"


def version() -> str:
    """Remi's release, channel and commit, then the Forge Neo base: ``0.0.1 (alpha), dev 391521d04 · Forge neo 2.33``."""

    from remi.release import current

    text = current().describe()
    try:
        from modules_forge import forge_version

        return f"{text} · Forge {forge_version.version} {forge_version.release}"
    except Exception:
        return text


def auth_from_cmd_opts(root: Path) -> Auth:
    from modules.shared_cmd_options import cmd_opts

    credentials = credentials_from_cmd_opts(cmd_opts)
    secure = bool(cmd_opts.tls_keyfile and cmd_opts.tls_certfile)
    path = f"/{cmd_opts.subpath.strip('/')}" if cmd_opts.subpath else "/"
    if not credentials:
        return Auth(cookie_path=path)
    return Auth(credentials, load_secret(root / "secret.key"), secure_cookies=secure, cookie_path=path, revoked_path=root / "revoked-sessions.json")


def _phrase(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def _json_safe_encode(value: Any, *, custom_encoder: dict[Any, Callable[[Any], Any]] | None = None) -> Any:
    def _leaf(item: Any) -> Any:
        if isinstance(item, float):
            return repr(item) if not math.isfinite(item) else item
        if custom_encoder is not None:
            if isinstance(item, (bytes, bytearray, memoryview)):
                return _echoed_bytes(bytes(item))
            if not isinstance(item, (str, int, bool, type(None))):
                return jsonable_encoder(item, custom_encoder=custom_encoder)
        return item

    if not isinstance(value, (dict, list, tuple)) and not (custom_encoder is not None and isinstance(value, (set, frozenset))):
        return _leaf(value)

    sentinel: list[Any] = [None]
    stack: list[tuple[Any, Any, Any]] = [(sentinel, 0, value)]
    while stack:
        parent, key, item = stack.pop()
        if isinstance(item, dict):
            copy: dict[Any, Any] = {}
            parent[key] = copy
            for k, v in reversed(list(item.items())):
                stack.append((copy, k if custom_encoder is None or isinstance(k, (str, int, float, bool, type(None))) else _leaf(k), v))
        elif isinstance(item, (list, tuple)) or (custom_encoder is not None and isinstance(item, (set, frozenset))):
            seq = list(item) if isinstance(item, (set, frozenset)) else item
            lst: list[Any] = [None] * len(seq)
            parent[key] = lst
            for idx in range(len(seq) - 1, -1, -1):
                stack.append((lst, idx, seq[idx]))
        else:
            parent[key] = _leaf(item)
    return sentinel[0]


def json_safe(value: Any) -> Any:
    """``value`` with every non-finite float (``inf``, ``nan``: what a JSON
    body like ``1e999`` parses to) as its text, so it can be encoded."""

    return _json_safe_encode(value)


class TextSafeResponse(JSONResponse):
    """The API's JSON. Text with an unpaired surrogate ("\\udc80") cannot be
    UTF-8: a setting an extension stored (``/sdapi/v1/options`` once did) and
    read back by a tab's schema or the system info failed those requests until
    the next start. Such text is written with JSON escapes."""

    def render(self, content: Any) -> bytes:
        try:
            return super().render(content)
        except UnicodeEncodeError:
            return json.dumps(content, ensure_ascii=True, allow_nan=False, indent=None, separators=(",", ":")).encode("ascii")


class ErrorResponse(TextSafeResponse):
    """The error handlers' JSON: errors echo the request's values, which may
    be non-finite numbers (strict JSON cannot encode them) or text with an
    unpaired surrogate: the plain response would fail with a 500 and a logged
    traceback instead."""

    def render(self, content: Any) -> bytes:
        return super().render(json_safe(content))


def handle_exception(request: Request, error: Exception) -> JSONResponse:
    """Unhandled errors as JSON. A server error (5xx) answers only a generic
    message and a correlation id; the exception, its message and any body it
    carries (a ``ResponseValidationError`` holds the whole response) go to
    the server log under that id, never to the client. An ``HTTPException``
    that reaches this handler (raised where Starlette's own handler does not
    run, as ``BodyTooLarge`` from a body read) keeps its status, and a 4xx
    keeps its ``detail``: it is meant for the client. A status on any other
    exception is not Remi's answer: a remote service's 401 that an extension
    let escape is a server error, not a refused session."""

    status = error.status_code if isinstance(error, StarletteHTTPException) else None
    status = status if isinstance(status, int) and 400 <= status < 600 else 500
    if status < 500:
        detail = getattr(error, "detail", None)
        return ErrorResponse(status_code=status, content={"detail": detail if isinstance(detail, str) and detail else _phrase(status)})
    error_id = secrets.token_hex(6)
    log.error("%s %s failed (error id %s)", request.method, request.url.path, error_id, exc_info=error)
    # this handler runs in Starlette's outermost middleware, outside the one that adds the base headers
    headers = {name.decode(): value.decode() for name, value in BASE_HEADERS}
    return ErrorResponse(status_code=status, content={"error": _phrase(status), "detail": f"Internal server error (id {error_id}); the details are in the server log", "id": error_id}, headers=headers)


# Longest raw body text an error echoes back (an upload can be megabytes)
ECHO_LIMIT = 1024


def _echoed_bytes(value: bytes) -> str:
    """Raw body bytes a validation error echoes as its ``input`` (a multipart
    upload sent to a JSON route): short UTF-8 text as is, anything else as a
    placeholder. ``jsonable_encoder`` decodes bytes as UTF-8, so binary data
    (a PNG) raised inside the error handler and answered 500."""

    if len(value) <= ECHO_LIMIT:
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return f"<{len(value)} bytes of binary data>"


def _request_validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    """422 for a request that fails its model (also for bodies holding
    ``1e999`` / ``NaN`` or binary data, which the default handler could not
    encode: a 500 and a traceback per request from any client). A client
    error: logged at debug level, without a traceback."""

    log.debug("%s %s: invalid request (%d errors)", request.method, request.url.path, len(error.errors()))
    encoders = {bytes: _echoed_bytes, bytearray: lambda value: _echoed_bytes(bytes(value)), memoryview: lambda value: _echoed_bytes(value.tobytes())}
    return ErrorResponse(status_code=422, content={"detail": _json_safe_encode(error.errors(), custom_encoder=encoders)})


def _validation_error(request: Request, error: ValidationError) -> JSONResponse:
    return ErrorResponse(status_code=422, content=error.to_json())


def _domain_error(request: Request, error: DomainError) -> JSONResponse:
    """A domain operation the server refuses: its English ``detail`` plus
    ``template``/``params`` whenever its message is a translatable ``Sentence``.
    422 errors carrying ``as_validation_error=True`` format as a ``ValidationError``."""

    if error.status == 422 and getattr(error, "as_validation_error", False):
        return ErrorResponse(status_code=422, content=ValidationError([ParamError(error.message, param=getattr(error, "param", None))]).to_json())
    return ErrorResponse(status_code=error.status, content={"detail": str(error), **error_fields(error.message)})


def _unusable_model(request: Request, error: UnusableModel) -> JSONResponse:
    """A model the backend refuses to run (an SVDQuant FP4 file before RTX 50,
    an unsupported layout), from any route that loads one (``/sdapi/v1/txt2img``
    loads the selected model first): 422 and its message, as
    ``POST /api/v2/models/reload`` answers, not a 500 with an error id. The
    message names the file and what to use instead; it holds no server data."""

    log.warning("%s %s: the model was not loaded: %s", request.method, request.url.path, error)
    return ErrorResponse(status_code=422, content={"detail": f"the model was not loaded: {error}", **error_fields(error.message)})


REQUEST_422 = {"$ref": "#/components/schemas/HTTPValidationError"}


def _auto_title(key: str) -> set[str]:
    spaced = re.sub(r"[_\-]+", " ", key)
    return {key, spaced, spaced.title(), spaced.capitalize()}


def _clean_schema(node: Any, key: str | None = None) -> None:
    """Remove Pydantic's redundant auto-generated ``title`` strings and collapse
    verbose nullable ``anyOf: [{type: T}, {type: "null"}]`` to OpenAPI 3.1
    ``type: [T, "null"]`` while preserving custom titles and all descriptions."""

    if isinstance(node, list):
        for item in node:
            _clean_schema(item)
        return
    if not isinstance(node, dict):
        return
    title = node.get("title")
    if isinstance(title, str) and key is not None and title in _auto_title(key):
        del node["title"]
    any_of = node.get("anyOf")
    if isinstance(any_of, list) and len(any_of) == 2 and {"type": "null"} in any_of:
        other = any_of[0] if any_of[1] == {"type": "null"} else any_of[1]
        if (
            isinstance(other, dict)
            and isinstance(other.get("type"), str)
            and not ({"$ref", "anyOf", "oneOf", "allOf", "enum", "const", "not"} & other.keys())
            and not ((other.keys() - {"type"}) & node.keys())
        ):
            del node["anyOf"]
            node["type"] = [other["type"], "null"]
            for ok, ov in other.items():
                if ok != "type":
                    node[ok] = ov
    for prop_key, prop_val in (node.get("properties") or {}).items():
        _clean_schema(prop_val, prop_key)
    for k, val in node.items():
        if k == "properties":
            continue
        if isinstance(val, (dict, list)):
            child_key = val.get("name") if isinstance(val, dict) and isinstance(val.get("name"), str) else None
            _clean_schema(val, child_key)


def _response_ref_name(status: str, response: dict[str, Any]) -> str:
    schema = response.get("content", {}).get("application/json", {}).get("schema")
    if not isinstance(schema, dict):
        return f"Status{status}"
    ref = schema.get("$ref")
    if isinstance(ref, str) and "/" in ref:
        return f"{ref.rsplit('/', 1)[-1]}{status}"
    parts = [entry["$ref"].rsplit("/", 1)[-1] for entry in schema.get("anyOf", []) if isinstance(entry, dict) and isinstance(entry.get("$ref"), str)]
    if parts:
        return f"{'Or'.join(parts)}{status}"
    return f"Response{status}"


def _normalize_openapi(document: dict[str, Any]) -> None:
    """Make the generated OpenAPI document concise and idiomatic:
    strip auto-generated Pydantic titles, omit synthetic ``operationId``s,
    and hoist repeated responses into ``components.responses``."""

    for schema_name, schema_obj in (document.get("components", {}).get("schemas") or {}).items():
        _clean_schema(schema_obj, schema_name)
    for path_item in (document.get("paths") or {}).values():
        if not isinstance(path_item, dict):
            continue
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            operation.pop("operationId", None)
            _clean_schema(operation.get("parameters"))
            _clean_schema(operation.get("requestBody"))
            _clean_schema(operation.get("responses"))

    counts: dict[tuple[str, str], list[tuple[dict[str, Any], str]]] = {}
    payloads: dict[tuple[str, str], dict[str, Any]] = {}
    for path_item in (document.get("paths") or {}).values():
        if not isinstance(path_item, dict):
            continue
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            responses = operation.get("responses")
            if not isinstance(responses, dict):
                continue
            for status, resp in responses.items():
                if not isinstance(resp, dict) or "$ref" in resp:
                    continue
                if status == "200" and resp.get("content", {}).get("application/json", {}).get("schema", {}).get("type") == "array":
                    continue
                canonical = json.dumps(resp, sort_keys=True, separators=(",", ":"))
                sig = (status, canonical)
                counts.setdefault(sig, []).append((responses, status))
                payloads.setdefault(sig, resp)

    shared = document.setdefault("components", {}).setdefault("responses", {})
    for (status, canonical), sites in sorted(counts.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(sites) < 2:
            continue
        resp = payloads[(status, canonical)]
        base = _response_ref_name(status, resp)
        name = base
        suffix = 2
        while name in shared and shared[name] != resp:
            name = f"{base}_{suffix}"
            suffix += 1
        shared[name] = resp
        ref = {"$ref": f"#/components/responses/{name}"}
        for responses, st in sites:
            responses[st] = dict(ref)


def _listing_request_422s(app: FastAPI) -> Callable[[], dict[str, Any]]:
    """``app.openapi`` that lists FastAPI's 422 (a request that fails its model,
    ``{"detail": [...]}``) on every route that takes parameters or a body.
    FastAPI lists it only on a route that declares no 422 of its own, and
    Remi's routes that declare one (a refused value, a refused operation)
    still answer FastAPI's to a malformed request."""

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        document = FastAPI.openapi(app)
        listed = False
        for route in app.routes:
            if not (isinstance(route, APIRoute) and route.include_in_schema and (get_flat_params(route.dependant) or route.body_field)):
                continue
            for method in route.methods:
                operation = document.get("paths", {}).get(route.path_format, {}).get(method.lower(), {})
                content = operation.get("responses", {}).get("422", {}).get("content", {}).get("application/json")
                if content is None or content.get("schema") == REQUEST_422:
                    continue
                content["schema"] = {"anyOf": [*content["schema"].get("anyOf", [content["schema"]]), REQUEST_422]}
                listed = True
        if listed:
            schemas = document.setdefault("components", {}).setdefault("schemas", {})
            schemas.setdefault("ValidationError", validation_error_definition)
            schemas.setdefault("HTTPValidationError", validation_error_response_definition)
        _normalize_openapi(document)
        return document

    return openapi


BROKEN_TEXT = "the text has a broken character (an unpaired surrogate)"
# routes that check their values themselves and report each setting (remi/server/options.py)
CHECKED_PER_SETTING = (f"{API_PREFIX}/options", f"{API_PREFIX}/options/validate")
# An unpaired surrogate in a JSON body: escaped (\ud800 to \udfff) or as raw bytes, which `json.loads`
# takes (0xED 0xA0-0xBF; Hangul is 0xED 0x80-0x9F)
_MAYBE_BROKEN = re.compile(rb"\\u[dD][89a-fA-F]|\xed[\xa0-\xbf]")


def _broken_text_at(value: Any) -> tuple[str, ...] | None:
    """Where in ``value`` the first text UTF-8 cannot write is, or None
    (without recursion: a body can be nested as deep as the parser goes)."""

    pending: list[tuple[Any, tuple[str, ...]]] = [(value, ())]
    while pending:
        item, path = pending.pop()
        if isinstance(item, str):
            if not encodable(item):
                return path
            continue
        children = list(item.items()) if isinstance(item, dict) else list(enumerate(item)) if isinstance(item, list) else []
        for key, _child in children:
            if not encodable(key):
                return (*path, str(key).encode("utf-8", "backslashreplace").decode("utf-8"))
        pending.extend((child, (*path, str(key))) for key, child in reversed(children))
    return None


async def refuse_broken_text(connection: HTTPConnection) -> None:
    """Every JSON body (``/api/v2``, ``/sdapi/v1``): text UTF-8 cannot write is
    refused (422) before a route keeps it. JSON can carry an unpaired surrogate
    (escaped, "\\udc80", half of an emoji, or as raw bytes); UTF-8 cannot hold
    one, so a value of any kind (a setting, a recipe's patch, a pipeline, a
    model's metadata) failed in the middle of its write to a file or to SQLite;
    ``/sdapi/v1/options`` stored it and left config.json cut short, every
    setting lost at the next start.
    Typed text fields refused it already (pydantic); this covers values of
    any kind. FastAPI reads a body as JSON without a content type, and with
    one in any case, and in any of the encodings JSON allows."""

    if not isinstance(connection, Request):
        return
    kind = connection.headers.get("content-type", "").lower()
    if kind and "json" not in kind:
        return  # uploads and forms: their routes read text of their own
    if connection.scope["path"].endswith(CHECKED_PER_SETTING):
        return  # these name each refused setting for the settings page
    body = await connection.body()
    # `json.loads` reads UTF-16 and UTF-32 too, whose bytes the patterns never match: parse those
    if json.detect_encoding(body) in ("utf-8", "utf-8-sig") and not _MAYBE_BROKEN.search(body):
        return
    try:
        data = await connection.json()  # the route's own parse (Starlette keeps it): the body is read once
    except (ValueError, RecursionError):
        return  # the route's own validation answers (a body nested too deep: 400)
    path = _broken_text_at(data)
    if path is not None:
        raise ValidationError([ParamError(BROKEN_TEXT, owner="body", param=".".join(path) or "body")])


def snapshot_events(services: Services) -> list[dict[str, Any]]:
    """What a client connecting mid-job needs: the queue and the running job."""

    events: list[dict[str, Any]] = [{"type": "queue.changed", **services.queue.status()}]
    ref = services.queue.current_ref()
    if ref is not None:
        events.append({"type": "job.started", **ref.fields()})
    if ref is not None and ref.begun:  # before that, the progress state is still the previous task's
        try:
            events.append({"type": "job.progress", **ref.fields(), **services.bridge.progress_snapshot()})
        except Exception:
            pass
    elif ref is not None:  # a remote job: its last worker progress tick
        try:
            progress = services.queue.remote_progress(ref.job_id)
            if progress is not None:
                events.append({"type": "job.progress", **ref.fields(), **progress})
        except Exception:
            pass
    return events


UNCOMPRESSED_PATHS = ("/api/v2/files/", "/api/v2/thumbs/")
"""Already compressed media (images, videos): not worth gzipping."""


class GZipExceptMedia:
    """``GZipMiddleware``, except for :data:`UNCOMPRESSED_PATHS`."""

    def __init__(self, app: Any, minimum_size: int = 1000) -> None:
        from starlette.middleware.gzip import GZipMiddleware

        self.app = app
        self.gzip = GZipMiddleware(app, minimum_size=minimum_size)

    async def __call__(self, scope: Scope, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and route_path(scope).startswith(UNCOMPRESSED_PATHS):
            await self.app(scope, receive, send)
        else:
            await self.gzip(scope, receive, send)


def _configure_middleware(app: FastAPI) -> None:
    """Install GZip, CORS (no ``Allow-Credentials`` on wildcard origins), and
    outermost security headers in a single middleware stack."""

    from starlette.middleware.cors import CORSMiddleware

    from modules.shared_cmd_options import cmd_opts
    from remi.server import guard

    app.user_middleware.insert(0, Middleware(GZipExceptMedia, minimum_size=1000))
    # With a wildcard CORS origin (* or regex admitting every site) never send
    # Allow-Credentials, or any site could read answers with the user's cookie.
    cors_options: dict[str, Any] = {
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "allow_credentials": not guard.cors_allows_every_origin(cmd_opts),
    }
    if cmd_opts.cors_allow_origins:
        cors_options["allow_origins"] = cmd_opts.cors_allow_origins.split(",")
    if cmd_opts.cors_allow_origins_regex:
        cors_options["allow_origin_regex"] = cmd_opts.cors_allow_origins_regex
    app.user_middleware.insert(0, Middleware(CORSMiddleware, **cors_options))
    app.user_middleware.insert(0, Middleware(BaseHeadersMiddleware))


def _cmd_flag(name: str) -> bool:
    from modules.shared_cmd_options import cmd_opts

    return bool(getattr(cmd_opts, name, False))


def create_app(
    *,
    services: Services | None = None,
    auth: Auth | None = None,
    webui: bool = True,
    sdapi: bool | None = None,
    spa_dir: Path | None = None,
    start_services: bool = True,
    server_stop: bool | None = None,
) -> FastAPI:
    """The app: ``/api/v2`` (REST + WebSocket), ``/internal``, ``/sdapi/v1``
    (``sdapi``; default: ``--api`` or ``--nowebui``; without it, only
    ``/sdapi/v1/server-kill|restart|stop`` with ``server_stop``, default
    ``--api-server-stop``) and, with ``webui``, the SPA from ``webui/dist``.
    ``services`` default to the process-wide ones (worker, file index, ...),
    started with the app."""

    services = services or default_services()
    auth = auth or auth_from_cmd_opts(services.root)
    if sdapi is None:
        from modules.shared_cmd_options import cmd_opts

        sdapi = bool(cmd_opts.api or cmd_opts.nowebui)
    hub = Hub(version=version(), snapshot=lambda: snapshot_events(services))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        hub.bind(asyncio.get_running_loop())
        unsubscribe = services.bus.subscribe(hub)
        if start_services:
            services.start()
        try:
            yield
        finally:
            unsubscribe()
            await hub.close_all()

    from remi.release import label

    app = FastAPI(
        title="Remi WebUI",
        version=label(),  # the API document's version: the release, not the commit (openapi.json is committed)
        lifespan=lifespan,
        # FastAPI's docs pages load their viewers from a CDN: ours serve the build's copies
        docs_url=None,
        redoc_url=None,
        default_response_class=TextSafeResponse,
        exception_handlers=cast(Any, {Exception: handle_exception, RequestValidationError: _request_validation_error, ValidationError: _validation_error, DomainError: _domain_error, UnusableModel: _unusable_model}),
        # every route's JSON body, /sdapi's (added below) included
        dependencies=[Depends(refuse_broken_text)],
        # A body without a Content-Type is read as JSON, as Forge Neo's FastAPI reads it: A1111 API
        # clients post JSON without one (FastAPI 0.132+ answers them 422 otherwise). Cross-site
        # requests are refused by their Origin / Sec-Fetch-Site (SecurityMiddleware), not by it.
        strict_content_type=False,
    )
    app.openapi = _listing_request_422s(app)  # type: ignore[method-assign]
    app.state.services = services
    app.state.auth = auth
    app.state.hub = hub
    app.state.sdapi = sdapi
    app.state.source = current_source()  # where users get the source (AGPL-3.0 section 13)
    # extension_route_guard asks the app who is logged in
    cast(Any, app).auth_dependency = auth.user_for

    from remi.server.routes import admin, boards, chains, core, extensions, files, jobs, library, networks, prompt_tools, queue_tools, recipes, system, workers

    api = APIRouter(prefix=API_PREFIX)
    for module in (core, jobs, files, networks, extensions, system, admin, queue_tools, library, boards, recipes, chains, workers, prompt_tools):
        api.include_router(module.router)
    app.include_router(api)
    app.include_router(system.internal, prefix="/internal")
    system.add_progress_routes(app)
    add_docs_routes(app, spa_dir or DIST, serve_assets=not webui)

    if sdapi:
        from modules.api.api import Api
        from modules.call_queue import queue_lock

        Api(app, cast(Any, queue_lock))
    elif server_stop if server_stop is not None else _cmd_flag("api_server_stop"):
        # --api-server-stop on its own: just /sdapi/v1/server-kill|restart|stop
        from modules.api.api import Api

        Api.server_stop_routes(app)

    # (inside the security checks: a refused request is never read)
    def request_body_limit(scope: Scope) -> int:
        return PUBLIC_BODY_LIMIT if route_path(scope).startswith(PUBLIC_PATHS) else body_limit(services.files.max_upload_bytes)

    app.add_middleware(BodyLimitMiddleware, limit=request_body_limit)
    spa = None
    if webui:
        from modules import shared

        spa = Spa(auth, spa_dir, theme=getattr(shared.cmd_opts, "theme", None))
    app.add_middleware(SecurityMiddleware, auth=auth, login_page=spa.login_page if spa is not None else None)
    _configure_middleware(app)

    # the fallback of every request no route matched (routes extensions add later still win)
    app.router.default = spa if spa is not None else RetiredApis(app.router.default)  # type: ignore[assignment]
    return app
