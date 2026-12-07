"""SSRF-safe public-IP validation and DNS-pinned HTTP fetching.

Shared by ``modules/api/api.py`` (``/sdapi/v1`` URL image fetching),
``remi/extensions_admin.py`` (client-named extension index fetches), and
``extensions-builtin/sd-forge-prompt-workshop`` (booru image downloads).
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import urllib.request
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Any, cast
from urllib.parse import urlparse

_PINNED_DNS: ContextVar[tuple[frozenset[str], tuple[str, ...]] | None] = ContextVar("_remi_pinned_dns", default=None)
_PIN_HOOK_LOCK = Lock()
_ORIG_CREATE_CONNECTION: Any = None
_UNSET = object()
_SOCKET_DEFAULT_TIMEOUT: Any = cast(Any, socket)._GLOBAL_DEFAULT_TIMEOUT


def _is_global_address(address: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    ip = ipaddress.ip_address(address) if isinstance(address, str) else address
    unwrapped = getattr(ip, "ipv4_mapped", None) or ip
    return bool(unwrapped.is_global and not unwrapped.is_multicast and not unwrapped.is_reserved)


def addresses_are_public(addresses: Iterable[str | ipaddress.IPv4Address | ipaddress.IPv6Address]) -> bool:
    """True when at least one address is present and every address (unwrapping
    IPv4-mapped IPv6) is a globally routable public internet address."""

    seen = False
    for address in addresses:
        seen = True
        if not _is_global_address(address):
            return False
    return seen


def host_variants(host: str) -> frozenset[str]:
    norm = host.strip("[]").lower().rstrip(".")
    hosts = {norm}
    try:
        hosts.add(norm.encode("idna").decode("ascii").lower())
    except UnicodeError:
        pass
    return frozenset(hosts)


def resolve_public_ips(host: str | None, port: int | None = None) -> tuple[frozenset[str], tuple[str, ...]] | None:
    """Resolve ``host`` once and verify every returned address is public.
    Returns ``(normalized_hostnames, unique_ips)`` or ``None`` if invalid/non-global."""

    if not host:
        return None
    try:
        raw_ips: list[str] = []
        seen: set[str] = set()
        for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            ip = str(info[4][0]).split("%", 1)[0]
            if not _is_global_address(ip):
                return None
            if ip not in seen:
                seen.add(ip)
                raw_ips.append(ip)
        return (host_variants(host), tuple(raw_ips)) if raw_ips else None
    except (OSError, UnicodeError, ValueError):
        return None


def host_is_public(host: str | None) -> bool:
    return resolve_public_ips(host) is not None


def verify_public_url(url: str) -> bool:
    try:
        host = urlparse(url).hostname
    except ValueError:
        return False
    return resolve_public_ips(host) is not None


def _connect_candidates(
    candidates: Iterable[tuple[int, int, int, tuple[Any, ...]]],
    *,
    timeout: Any,
    default_timeout: Any,
    source_address: tuple[str, int] | None = None,
    configure: Callable[[socket.socket], None] | None = None,
) -> socket.socket:
    last_error: OSError | None = None
    for family, socktype, proto, sockaddr in candidates:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socktype, proto)
            if configure is not None:
                configure(sock)
            if timeout is not default_timeout:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as error:
            last_error = error
            if sock is not None:
                sock.close()
    if last_error is not None:
        raise last_error
    raise OSError("getaddrinfo returns an empty list")


def _requests_connection() -> Any:
    import requests

    return cast(Any, requests.packages).urllib3.util.connection


def _pinned_create_connection(address: tuple[str, int], timeout: Any = _UNSET, source_address: Any = None, socket_options: Any = None) -> socket.socket:
    urllib3_connection = _requests_connection()

    if timeout is _UNSET:
        timeout = urllib3_connection._DEFAULT_TIMEOUT
    pinned = _PINNED_DNS.get()
    host, port = address
    norm_host = host.strip("[]").lower().rstrip(".")
    if pinned is None or norm_host not in pinned[0]:
        assert _ORIG_CREATE_CONNECTION is not None
        return _ORIG_CREATE_CONNECTION(address, timeout=timeout, source_address=source_address, socket_options=socket_options)

    family = urllib3_connection.allowed_gai_family()
    candidates = []
    for ip_str in pinned[1]:
        af = socket.AF_INET6 if ipaddress.ip_address(ip_str).version == 6 else socket.AF_INET
        if family != socket.AF_UNSPEC and af != family:
            continue
        sa: tuple[Any, ...] = (ip_str, port, 0, 0) if af == socket.AF_INET6 else (ip_str, port)
        candidates.append((af, socket.SOCK_STREAM, 0, sa))
    return _connect_candidates(
        candidates,
        timeout=timeout,
        default_timeout=urllib3_connection._DEFAULT_TIMEOUT,
        source_address=source_address,
        configure=lambda sock: urllib3_connection._set_socket_options(sock, socket_options),
    )


def _ensure_dns_pin_hook() -> None:
    urllib3_connection = _requests_connection()

    global _ORIG_CREATE_CONNECTION
    with _PIN_HOOK_LOCK:
        if urllib3_connection.create_connection is not _pinned_create_connection:
            _ORIG_CREATE_CONNECTION = urllib3_connection.create_connection
            urllib3_connection.create_connection = _pinned_create_connection


@contextmanager
def pin_dns(pinned: tuple[frozenset[str], tuple[str, ...]] | None):
    """Pin ``urllib3``/``requests`` socket connections for the validated host(s)
    to the already-resolved public IP(s), preventing DNS-rebinding TOCTOU."""

    if pinned is None:
        yield
        return
    _ensure_dns_pin_hook()
    token = _PINNED_DNS.set(pinned)
    try:
        yield
    finally:
        _PINNED_DNS.reset(token)


def create_public_connection(
    address: tuple[str, int],
    timeout: Any = _SOCKET_DEFAULT_TIMEOUT,
    source_address: tuple[str, int] | None = None,
    *,
    on_refuse: Callable[[], Exception] | None = None,
) -> socket.socket:
    """Resolve ``address`` once, reject if any returned IP is non-global, and
    connect directly to the validated ``sockaddr`` without a second DNS lookup."""

    host, port = address
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    addresses = [str(info[4][0]).split("%", 1)[0] for info in infos]
    try:
        is_public = addresses_are_public(addresses)
    except ValueError:
        is_public = False
    if not is_public:
        raise on_refuse() if on_refuse is not None else ValueError(f"{host} resolves to a non-public address")
    return _connect_candidates(
        [(family, socktype, proto, sockaddr) for family, socktype, proto, _canon, sockaddr in infos],
        timeout=timeout,
        default_timeout=_SOCKET_DEFAULT_TIMEOUT,
        source_address=source_address,
    )


def open_public_url(
    request: urllib.request.Request,
    timeout: float,
    *,
    redirect_handler: type[urllib.request.HTTPRedirectHandler],
    connect_fn: Callable[..., socket.socket] = create_public_connection,
) -> Any:
    """``urlopen`` for client-named URLs: proxies disabled, redirects verified
    by ``redirect_handler``, and sockets opened via ``connect_fn``."""

    class _Pinned:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = connect_fn  # type: ignore[attr-defined]

    class _HTTP(_Pinned, http.client.HTTPConnection):
        pass

    class _HTTPS(_Pinned, http.client.HTTPSConnection):
        pass

    class _HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_HTTP, req)

    class _HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_HTTPS, req, context=getattr(self, "_context", None))

    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        redirect_handler,
        _HTTPHandler,
        _HTTPSHandler,
    ).open(request, timeout=timeout)
