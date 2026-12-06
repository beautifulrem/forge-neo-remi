"""Compatibility re-export of :mod:`remi.server.guard` for A1111/Forge
extensions that import ``modules.extension_route_guard``."""

from __future__ import annotations

from remi.server.guard import (
    _allowed_by_cors as _allowed_by_cors,
)
from remi.server.guard import (
    _bind_host as _bind_host,
)
from remi.server.guard import (
    _cmd_opts as _cmd_opts,
)
from remi.server.guard import (
    _cors_origins as _cors_origins,
)
from remi.server.guard import (
    _cross_site_read as _cross_site_read,
)
from remi.server.guard import (
    _has_api_credentials as _has_api_credentials,
)
from remi.server.guard import (
    _is_loopback_name as _is_loopback_name,
)
from remi.server.guard import (
    _is_loopback_only as _is_loopback_only,
)
from remi.server.guard import (
    _login_required as _login_required,
)
from remi.server.guard import (
    _same_origin as _same_origin,
)
from remi.server.guard import (
    _trusted_proxy as _trusted_proxy,
)
from remi.server.guard import (
    cors_allows_every_origin as cors_allows_every_origin,
)
from remi.server.guard import (
    guard_new_routes as guard_new_routes,
)
from remi.server.guard import (
    guard_routes as guard_routes,
)
from remi.server.guard import (
    is_cross_site as is_cross_site,
)
from remi.server.guard import (
    is_rebound_host as is_rebound_host,
)
from remi.server.guard import (
    local_api_client_exempt as local_api_client_exempt,
)
from remi.server.guard import (
    refusal as refusal,
)
from remi.server.guard import (
    snapshot_routes as snapshot_routes,
)
