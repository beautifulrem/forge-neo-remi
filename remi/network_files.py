"""Sidecar metadata, preview images, blurred placeholders, and folder trees for extra networks.

Split from :mod:`remi.networks` so filesystem I/O and background placeholder
generation stay cleanly separated from provider discovery and search indexing.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import os
import queue
import secrets
import sys
import threading
import time
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from remi import network_metadata as nm
from remi.image_meta import utf8_text
from remi.setting_values import MAX_NESTING, nested_deeper
from remi.ui.errors import DomainError, Refused
from remi.ui.sentence import Sentence

if TYPE_CHECKING:
    from remi.networks import NetworkEntry

log = logging.getLogger(__name__)

PREVIEW_EXTENSIONS = ("png", "jpg", "jpeg", "webp", "gif", "avif", "jxl", "heif", "heic", "mp4", "webm")
"""Preview files next to a model (images first; as upstream, short videos too)."""
PREVIEW_SIZE = 1024
PLACEHOLDER_SIZE = 16


class NetworkError(DomainError, LookupError):
    status = 404


class NetworkReadOnly(Refused):
    """The entry has no model file to keep a sidecar or preview next to (409,
    said with its sentence)."""


class SidecarUnreadable(Exception):
    """The entry's ``<model>.json`` is there but is not a JSON object this can
    read: what the user or another tool kept in it is not known, so an edit
    must not replace it."""

    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


def read_safetensors_metadata(filename: str) -> dict[str, Any]:
    try:
        with open(filename, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            if not 0 < size < 64 * 1024 * 1024:
                return {}
            header = nm.loads(file.read(size))
    except (OSError, ValueError, RecursionError):
        return {}
    metadata = header.get("__metadata__") if isinstance(header, dict) else None
    return dict(metadata) if isinstance(metadata, dict) else {}


def read_sidecar(entry: NetworkEntry) -> dict[str, Any]:
    """The JSON sidecar ``<model>.json`` (sd_forge_lora's format; one another
    tool wrote with a BOM too): {} when there is none or it is blank, and
    :class:`SidecarUnreadable` when it is there but cannot be read."""

    path = entry.base + ".json"
    try:
        with open(path, encoding="utf-8-sig") as file:
            text = file.read()
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:  # ValueError: not UTF-8
        raise SidecarUnreadable(path, str(error)) from error
    if not text.strip():
        return {}
    try:
        data = nm.loads(text)
    except ValueError as error:
        raise SidecarUnreadable(path, f"not JSON: {error}") from error
    except RecursionError as error:
        raise SidecarUnreadable(path, "nested too deeply to read") from error
    if not isinstance(data, dict):
        raise SidecarUnreadable(path, "not a JSON object")
    # Read, but no answer could hold it (the serializer gives up past a few hundred levels) nor could it be walked
    if nested_deeper(data, MAX_NESTING):
        raise SidecarUnreadable(path, f"nested deeper than {MAX_NESTING} levels")
    return utf8_text(data)


def read_user_metadata(entry: NetworkEntry) -> dict[str, Any]:
    """The sidecar's user metadata; an unreadable sidecar as none (a listing
    does not fail on one: an edit refuses it, ``update_user_metadata``)."""

    if not entry.on_disk:
        return {}
    try:
        return read_sidecar(entry)
    except SidecarUnreadable:
        return {}


def _replace(temp: str, target: str, *, attempts: int = 20) -> None:
    """``os.replace``, retried on Windows for a moment: there it fails with "Access is denied" while
    another writer renames onto the same file, or a reader has it open, and succeeds once they are
    done. Elsewhere a rename never waits for others."""

    for attempt in range(attempts):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if sys.platform != "win32" or attempt == attempts - 1:
                raise
            time.sleep(0.025 * (attempt + 1))


@contextlib.contextmanager
def replacing(target: str | os.PathLike, *, fsync: bool = False) -> Generator[IO[bytes], None, None]:
    """A file to write that replaces ``target`` whole once it is written: a
    reader never sees half of it, a failed write leaves the old one, and two
    writers at once each write a temporary file of their own."""

    folder, name = os.path.split(os.fspath(target))
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    while True:
        temp = os.path.join(folder, f".{name}.{secrets.token_hex(6)}.tmp")
        try:
            descriptor = os.open(temp, flags, 0o666)  # the umask applies, as it does for open()
            break
        except FileExistsError:
            continue
    try:
        with os.fdopen(descriptor, "wb") as file:
            yield file
            if fsync:
                file.flush()
                os.fsync(file.fileno())
        _replace(temp, os.fspath(target))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def editable(entry: NetworkEntry) -> bool:
    """Files may be written next to the entry (an absolute path to an
    existing file)."""

    return entry.on_disk and os.path.isfile(entry.filename)


def require_file(entry: NetworkEntry) -> None:
    if not editable(entry):
        raise NetworkReadOnly(Sentence("{{name}} has no model file to keep metadata or a preview next to", name=repr(entry.name)))


def write_user_metadata(entry: NetworkEntry, data: dict[str, Any]) -> None:
    require_file(entry)
    text = json.dumps(data, indent=4, ensure_ascii=False)
    with replacing(entry.base + ".json") as file:
        file.write(text.encode("utf8"))


def find_preview(entry: NetworkEntry) -> str | None:
    if not entry.on_disk:
        return None
    for ext in PREVIEW_EXTENSIONS:
        for candidate in (f"{entry.base}.preview.{ext}", f"{entry.base}.{ext}"):
            if os.path.isfile(candidate):
                return candidate
    return None


def find_description(entry: NetworkEntry) -> str | None:
    if not entry.on_disk:
        return None
    for candidate in (f"{entry.base}.txt", f"{entry.base}.description.txt"):
        try:
            with open(candidate, encoding="utf-8", errors="replace") as file:
                return file.read()
        except OSError:
            continue
    return None


def preview_image(image: Any) -> Any:
    """``image`` as a preview: the first frame, RGB or RGBA (CMYK, palette
    and 16-bit modes converted), downscaled to fit ``PREVIEW_SIZE``."""

    from PIL import Image

    if getattr(image, "is_animated", False):
        image.seek(0)
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info)
    image = image.convert("RGBA" if has_alpha else "RGB")
    if max(image.size) > PREVIEW_SIZE:
        image.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS)
    return image


def placeholder_data_uri(path: str) -> str | None:
    """A ``PLACEHOLDER_SIZE`` px WebP of the image as a data URI (a few
    hundred bytes; the browser blurs it while the thumbnail loads)."""

    from PIL import Image

    try:
        with Image.open(path) as image:
            if getattr(image, "is_animated", False):
                image.seek(0)
            image.draft("RGB", (PLACEHOLDER_SIZE * 4, PLACEHOLDER_SIZE * 4))
            image = image.convert("RGB")
            image.thumbnail((PLACEHOLDER_SIZE, PLACEHOLDER_SIZE), Image.Resampling.BILINEAR)
            buffer = io.BytesIO()
            image.save(buffer, format="WEBP", quality=40, method=2)
    except Exception:
        return None
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()


def is_hidden(relpath: str) -> bool:
    """In a hidden ("."-prefixed) folder, or a hidden file itself."""

    return any(part.startswith(".") for part in relpath.split("/") if part)


class PlaceholderCache:
    """Blurred-placeholder data URIs by preview file id, computed on a
    background thread and kept in ``<root>/placeholders.json`` (with the
    preview's path, so entries of deleted or replaced previews are pruned)."""

    LIMIT = 50_000
    IDLE_TIMEOUT = 5.0
    """seconds the worker waits for more work before it exits"""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._data: dict[str, tuple[str, str]] = {}
        """file id → (data URI or "" when unreadable, source path)"""
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._pending: set[str] = set()
        self._thread: threading.Thread | None = None
        self._dirty = 0
        if path is not None:
            try:
                data = json.loads(path.read_text(encoding="utf8"))
            except (OSError, ValueError):
                data = None
            if isinstance(data, dict):
                # the old format (id → URI) has no paths: those are recomputed
                self._data = {str(key): (str(value[0]), str(value[1])) for key, value in data.items() if isinstance(value, list) and len(value) == 2}

    def get(self, file_id: str, path: str) -> str | None:
        with self._lock:
            found = self._data.get(file_id)
            if found is not None:
                return found[0]
            if file_id in self._pending:
                return None
            self._pending.add(file_id)
            # queued under the lock: the worker only exits after seeing an
            # empty queue under the same lock, so nothing queued is left behind
            self._queue.put((file_id, path))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="remi-network-placeholders", daemon=True)
                self._thread.start()
        return None

    def compute_now(self) -> None:
        """Process the queue on this thread (tests)."""

        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            self._process(*item)
        # the background worker may have taken an item just before: wait for it
        # (it only writes the file when idle), then write what is computed
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with self._lock:
                if not self._pending:
                    break
            time.sleep(0.01)
        self.flush()

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=self.IDLE_TIMEOUT)
            except queue.Empty:
                self.flush()
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            self._process(*item)
            if self._dirty >= 64:
                self.flush()

    def _process(self, file_id: str, path: str) -> None:
        networks_mod = sys.modules.get("remi.networks")
        builder = getattr(networks_mod, "placeholder_data_uri", placeholder_data_uri)
        uri = builder(path) or ""
        with self._lock:
            self._pending.discard(file_id)
            if len(self._data) >= self.LIMIT:
                self._data.clear()
            self._data[file_id] = (uri, path)
            self._dirty += 1

    def prune(self) -> int:
        """Forget placeholders whose preview file is gone or was replaced
        (a newer id for the same path); returns how many were dropped."""

        with self._lock:
            items = list(self._data.items())
        latest: dict[str, str] = {}
        for file_id, (_uri, path) in items:
            latest[path] = file_id  # insertion order: the last one is the newest
        gone = [file_id for file_id, (_uri, path) in items if latest[path] != file_id or not os.path.isfile(path)]
        if gone:
            with self._lock:
                for file_id in gone:
                    self._data.pop(file_id, None)
                self._dirty += len(gone)
            self.flush()
        return len(gone)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def flush(self) -> None:
        if self.path is None:
            return
        with self._flush_lock:
            with self._lock:
                if not self._dirty:
                    return
                text = json.dumps({key: list(value) for key, value in self._data.items()})
                self._dirty = 0
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with replacing(self.path) as file:
                    file.write(text.encode("utf8"))
            except OSError:
                with self._lock:
                    self._dirty += 1  # retry without counting the same entries toward every batch
                log.exception("saving network placeholders")


def folder_tree(folders: Iterable[str], *, hide_hidden: bool = False) -> list[dict[str, Any]]:
    """``[{path, name, count, children}]`` from item folders; a node counts
    the items in it and in its subfolders. ``hide_hidden`` leaves out
    "."-folders (their items still count in the visible parents)."""

    counts: dict[str, int] = {}
    for folder in folders:
        if not folder:
            continue
        parts = folder.split("/")
        for depth in range(1, len(parts) + 1):
            if hide_hidden and parts[depth - 1].startswith("."):
                break
            path = "/".join(parts[:depth])
            counts[path] = counts.get(path, 0) + 1
    nodes: dict[str, dict[str, Any]] = {}
    roots: list[dict[str, Any]] = []
    for path in sorted(counts, key=lambda path: [part.casefold() for part in path.split("/")]):
        parent, _, name = path.rpartition("/")
        node = {"path": path, "name": name, "count": counts[path], "children": []}
        nodes[path] = node
        (nodes[parent]["children"] if parent else roots).append(node)
    return roots
