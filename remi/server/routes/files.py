"""Uploads, files and thumbnails by opaque id, and the outputs gallery."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.responses import FileResponse

from remi.files import FileRecord
from remi.library import gallery_for
from remi.server import models as m
from remi.server.deps import ServicesDep, error_responses, iso, not_found, require_found, require_local_folders

router = APIRouter()

UPLOAD_BODY = {
    "requestBody": {
        "required": True,
        "content": {"multipart/form-data": {"schema": {"type": "object", "required": ["file"], "properties": {"file": {"type": "string", "format": "binary"}}}}},
    }
}
FILE_CACHE = "private, max-age=31536000, immutable"
REVALIDATE = "private, no-cache"
"""network previews: the file behind an id may change on disk"""
FORM_OVERHEAD = 64 * 1024
"""multipart boundaries and headers allowed on top of the upload limit"""


class BodyTooLarge(MultiPartException):
    """(a MultiPartException, so the parser closes its temporary files)"""

    def __init__(self) -> None:
        super().__init__("the body is too large")


async def limited(stream: AsyncIterator[bytes], limit: int) -> AsyncGenerator[bytes, None]:
    """``stream``, raising :class:`BodyTooLarge` past ``limit`` bytes (also
    for chunked bodies, which have no ``Content-Length``)."""

    size = 0
    async for chunk in stream:
        size += len(chunk)
        if size > limit:
            raise BodyTooLarge()
        yield chunk


def upload_json(record: FileRecord) -> dict[str, Any]:
    return {"id": record.id, "width": record.width, "height": record.height, "name": record.name, "mime": record.mime, "size": record.size}


@router.post("/uploads", response_model=m.Upload, status_code=201, openapi_extra=UPLOAD_BODY, responses=error_responses(400, 413, 415, 422), summary="Upload an image or file (multipart field `file`)")
async def upload(request: Request, services: ServicesDep) -> dict[str, Any]:
    limit = services.files.max_upload_bytes
    too_large = HTTPException(status_code=413, detail=f"the file is larger than {limit // (1024 * 1024)} MB")
    length = (request.headers.get("content-length") or "").strip()
    if length and length.isdigit() and int(length) > limit + FORM_OVERHEAD:
        raise too_large
    media_type = (request.headers.get("content-type") or "").partition(";")[0].strip().lower()
    if media_type != "multipart/form-data":
        raise HTTPException(status_code=422, detail="the form needs a `file` field (multipart/form-data)")
    # Parse the body ourselves: Request.form() spools file parts of any size
    parser = MultiPartParser(request.headers, limited(request.stream(), limit + FORM_OVERHEAD), max_files=1, max_fields=8)
    try:
        form = await parser.parse()
    except (BodyTooLarge, ClientDisconnect) as error:
        for spooled in parser._files_to_close_on_error:  # Starlette closes them on MultiPartException only
            spooled.close()
        if isinstance(error, ClientDisconnect):  # the browser cancelled the upload: not a server error
            raise HTTPException(status_code=400, detail="the upload was cancelled") from error
        raise too_large from error
    except MultiPartException as error:
        raise HTTPException(status_code=400, detail=f"malformed upload: {error.message}") from error
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=422, detail="the form needs a `file` field")

        def store() -> FileRecord:
            return services.files.add_upload(iter(lambda: file.file.read(1024 * 1024), b""), file.filename)

        record = await run_in_threadpool(store)
    finally:
        for _key, value in form.multi_items():
            if isinstance(value, UploadFile):
                await value.close()
    return upload_json(record)


def _record(services: Any, file_id: str) -> FileRecord:
    return require_found(services.files.get(file_id), "no such file")


def _output(services: Any, file_id: str) -> FileRecord:
    record = _record(services, file_id)
    if record.kind != "output":
        raise not_found("no such output")
    return record


def _cache(record: FileRecord) -> str:
    return REVALIDATE if record.kind == "network" else FILE_CACHE


def _etag(record: FileRecord, extra: str = "") -> str:
    try:
        stat = os.stat(record.path)
    except OSError as error:
        raise HTTPException(status_code=404, detail=f"no file {record.id!r}") from error
    return f'"{record.id}-{int(stat.st_mtime)}-{stat.st_size}{extra}"'


def _cached_file(record: FileRecord, if_none_match: str | None, extra: str = "") -> tuple[dict[str, str], Response | None]:
    etag = _etag(record, extra)
    headers = {"ETag": etag, "Cache-Control": _cache(record), "X-Content-Type-Options": "nosniff"}
    return headers, Response(status_code=304, headers=headers) if if_none_match == etag else None


@router.get("/files/{file_id}", response_class=FileResponse, responses={200: {"content": {"application/octet-stream": {}}}, 304: {}, 404: {"model": m.Detail}}, summary="A file by id")
def get_file(file_id: str, services: ServicesDep, download: bool = False, if_none_match: str | None = Header(None)) -> Response:
    record = _record(services, file_id)
    headers, cached = _cached_file(record, if_none_match)
    if cached is not None:
        return cached
    media_type = record.mime if record.mime.startswith(("image/", "video/")) else "application/octet-stream"
    disposition = "attachment" if download or media_type == "application/octet-stream" else "inline"
    return FileResponse(record.path, media_type=media_type, filename=record.name, content_disposition_type=disposition, headers=headers)


@router.get("/thumbs/{file_id}", response_class=FileResponse, responses={200: {"content": {"image/webp": {}}}, 304: {}, 404: {"model": m.Detail}, 415: {"model": m.Detail}}, summary="A WebP thumbnail (width snapped to a fixed set)")
def get_thumb(file_id: str, services: ServicesDep, w: int | None = Query(None, ge=1, le=4096), if_none_match: str | None = Header(None)) -> Response:
    from PIL import Image

    from remi.files import snap_width
    from remi.image_meta import image_read_error

    record = _record(services, file_id)
    width = snap_width(w)
    headers, cached = _cached_file(record, if_none_match, f"-w{width}")
    if cached is not None:
        return cached
    try:
        path = services.files.thumbnail(record, width)
    except (Image.DecompressionBombError, OSError) as error:
        raise HTTPException(status_code=415, detail=image_read_error(error)) from error
    return FileResponse(path, media_type="image/webp", headers=headers)


def output_json(record: FileRecord) -> dict[str, Any]:
    kind = "image" if record.is_image else "video" if record.mime.startswith("video/") else "file"
    return {"id": record.id, "kind": kind, "name": record.name, "width": record.width, "height": record.height, "infotext": record.infotext, "created_at": iso(record.created), "job_id": record.job_id, "tab": record.tab}


@router.get("/outputs", response_model=m.Page[m.OutputItem], summary="Generated images, newest first; `q` searches infotext and names")
def list_outputs(services: ServicesDep, cursor: str | None = None, q: str | None = None, tab: str | None = None, limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    records, next_cursor, total = services.files.list_outputs(cursor=cursor, limit=limit, query=q, tab=tab)
    return {"items": [output_json(record) for record in records], "next_cursor": next_cursor, "total": total}


@router.delete("/outputs/{file_id}", status_code=204, responses=error_responses(404), summary="Remove an output from the gallery (`delete_file` also deletes it on disk)")
def delete_output(file_id: str, services: ServicesDep, delete_file: bool = False) -> Response:
    _output(services, file_id)
    gallery_for(services.files).delete([file_id], delete_files=delete_file)  # its star, board entries and lineage too
    services.bus.publish("outputs.changed", ids=[file_id])
    return Response(status_code=204)


@router.post("/outputs/save", response_model=m.SaveResult, responses=error_responses(404, 415), summary='Save copies to the "Save" folder (`outdir_save`, log.csv); `zip` also packs them')
def save_outputs(body: m.SaveRequest, services: ServicesDep) -> dict[str, Any]:
    from remi.server.gallery import save_outputs as save

    records = [_output(services, file_id) for file_id in dict.fromkeys(body.ids)]
    result = save(records, make_zip=body.zip)
    archive = services.files.register_path(result.zip_path, kind="export") if result.zip_path else None
    return {"saved": result.saved, "zip": archive.id if archive else None}


@router.post("/outputs/open-folder", response_model=m.Ok, responses=error_responses(403, 404), summary="Open an output folder in the file manager of the WebUI machine")
def open_output_folder(body: m.OpenFolderRequest, request: Request) -> dict[str, Any]:
    from remi.server.gallery import open_folder, output_folder

    require_local_folders(request)
    open_folder(output_folder(body.folder))
    return {"ok": True}


@router.post("/outputs/refresh", response_model=m.ScanResult, summary="Index images in the output folders")
def refresh_outputs(services: ServicesDep) -> dict[str, Any]:
    from remi.server.services import output_dirs

    # the FileStore's own outputs/ too: images written there are picked up again
    # when the job's index insert failed (the file stays recoverable, no re-run)
    return {"added": services.files.scan_outputs([services.files.outputs_dir, *output_dirs()])}
