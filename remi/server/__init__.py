"""The Remi WebUI server: a FastAPI app serving ``/api/v2`` (REST and the
WebSocket hub), the A1111 ``/sdapi/v1`` API and the React SPA, with the
persistent job queue behind it. See docs/remi-webui/architecture.md."""

import mimetypes

# The types the SPA and the API docs are served with. On Windows mimetypes reads them from the
# registry, where an installed editor may have set .js to text/plain: with nosniff, a browser then
# refuses every module script and the page stays blank. Registered here, before any file is served.
for _type, _extensions in (
    ("text/javascript", (".js", ".mjs")),
    ("text/css", (".css",)),
    ("application/json", (".json", ".map")),
    ("image/svg+xml", (".svg",)),
    ("application/wasm", (".wasm",)),
    ("font/woff2", (".woff2",)),
    ("image/webp", (".webp",)),
):
    for _extension in _extensions:
        mimetypes.add_type(_type, _extension)

from remi.server.app import create_app  # noqa: E402
from remi.server.services import Services, default_services  # noqa: E402

__all__ = ["Services", "create_app", "default_services"]
