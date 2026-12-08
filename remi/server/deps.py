"""Shared helpers of the route modules."""

from __future__ import annotations

import contextlib
import ipaddress
from collections.abc import Callable, Generator
from datetime import UTC, datetime
from typing import Annotated, Any, TypeVar

from fastapi import Depends, HTTPException, Request

from remi.server.services import Services

T = TypeVar("T")
Responses = dict[int | str, dict[str, Any]]


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def current_user(request: Request) -> str | None:
    return request.scope.get("state", {}).get("remi_user")


UserDep = Annotated[str | None, Depends(current_user)]


def iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, UTC).isoformat()


def hide_paths() -> bool:
    """Whether ``--hide-ui-dir-config`` is active (suppress server filesystem paths in responses)."""

    from modules import shared

    return bool(getattr(shared.cmd_opts, "hide_ui_dir_config", False))


def not_found(message: str = "Not Found") -> HTTPException:
    return HTTPException(status_code=404, detail=message)


def require_found(value: T | None, message: str = "Not Found") -> T:
    if value is None:
        raise not_found(message)
    return value


def error_responses(*codes: int, validation: bool = False) -> Responses:
    from remi.server import models as m

    res: Responses = {code: {"model": m.Detail} for code in codes}
    if validation:
        res[422] = {"model": m.ValidationErrorBody}
    return res


def deep_json_response(data: dict[str, Any], *, status_code: int = 200) -> Any:
    """Bypass Pydantic response serialization when ``data`` nests past
    ``200`` levels so ``pydantic_core``'s 255-level depth cap does not turn
    a valid payload into HTTP 500, while keeping ``response_model`` intact."""

    from remi.setting_values import nested_deeper

    if nested_deeper(data, 200):
        from remi.server.app import TextSafeResponse

        return TextSafeResponse(content=data, status_code=status_code)
    return data


@contextlib.contextmanager
def gpu_slot(services: Services) -> Generator[None, None, None]:
    """One of the :data:`~remi.server.services.GPU_REQUESTS` slots of the
    requests that wait for the GPU in a worker thread; 503 when none is free."""

    if not services.gpu_requests.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="too many requests are waiting for the GPU; try again when the generation finishes")
    try:
        yield
    finally:
        services.gpu_requests.release()


def behind_generation(services: Services, run: Callable[[], T]) -> T:
    """``run`` on the main thread behind the running job (the GPU's turn).
    The request waits in a worker thread meanwhile, in a :func:`gpu_slot`."""

    with gpu_slot(services), services.queue.lock:
        return services.queue.dispatch(run)


def opts() -> Any:
    from modules import shared

    return shared.opts


def publish_options_changed(services: Services, keys: list[str]) -> None:
    if keys:
        services.bus.publish("options.changed", keys=sorted(set(keys)))


PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded")
LOCAL_ONLY = "only a browser on the WebUI machine can open its folders"


def is_local_client(request: Request) -> bool:
    """A browser on the WebUI machine: a loopback peer that came through no
    proxy (folder actions open a window on this machine's desktop). A reverse
    proxy or tunnel on the same machine also connects from loopback; it is
    told apart only by the forwarding headers it adds, so one that adds none
    (``ssh -L``, a plain TCP tunnel) passes as local — hide folders with
    ``--hide-ui-dir-config`` when sharing the WebUI that way."""

    headers = getattr(request, "headers", None) or {}
    if any(name in headers for name in PROXY_HEADERS):
        return False
    host = request.client.host if request.client else ""
    if host in ("testclient", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_local_folders(request: Request, *, check_local: Callable[[Request], bool] | None = None) -> None:
    """Folder actions: refused with ``--hide-ui-dir-config`` and for browsers
    on other machines."""

    from modules import shared

    if getattr(shared.cmd_opts, "hide_ui_dir_config", False):
        raise HTTPException(status_code=403, detail="folders are hidden (--hide-ui-dir-config)")
    if not (check_local or is_local_client)(request):
        raise HTTPException(status_code=403, detail=LOCAL_ONLY)
