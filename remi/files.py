"""Files the WebUI serves by opaque id only: uploads, generation outputs and
extra-network previews (``/api/v2/files/{id}``, ``/api/v2/thumbs/{id}``).

The browser never sees a filesystem path: every file is registered in a
small SQLite index (``files.db`` under the Remi data directory) and
addressed by an id. Uploads are sniffed by content (not by the declared type
or name), size-limited, deduplicated by SHA-256 and stored under
``uploads/``. Outputs keep their infotext for the gallery search.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import logging
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, PngImagePlugin

from remi.image_meta import clip_infotext, open_checked_image, prepare_image_mode, utf8_text
from remi.sqlite_util import (
    SqliteStore,
    atomic_replace,
    chunks,
    like_terms,
    path_inside,
    placeholders,
    replacing,
    transaction,
)
from remi.sqlite_util import (
    same_file as _same_file,
)
from remi.ui.errors import DomainError

log = logging.getLogger(__name__)

ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
THUMB_WIDTHS = (64, 128, 192, 256, 320, 384, 512, 768, 1024)
DEFAULT_MAX_UPLOAD = 64 * 1024 * 1024
MAX_UPLOAD_PIXELS = 2 * 89_478_485
"""Pillow's own decompression-bomb limit, enforced here even when something
else lifted ``Image.MAX_IMAGE_PIXELS`` for the process (X/Y/Z plot does)"""
MAX_UPLOAD_FRAMES = 2_000
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif", ".jxl", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".webm", ".avi", ".mov", ".mkv")
TEXT_EXTENSIONS = (".txt", ".csv", ".json", ".yaml", ".yml", ".cube")  # .cube: 3D LUTs (Post Processing Suite)


class FileError(DomainError, ValueError):
    """A rejected upload; ``status`` is the HTTP status to answer with."""

    status = 400


class OutputIndexError(Exception):
    """``save_output_image`` wrote the file but ``register_output`` failed;
    ``path`` is the written file, so the caller can retry the index without
    saving it again."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = path
        super().__init__("Output saved but not indexed")


@dataclass(frozen=True)
class FileRecord:
    id: str
    kind: str
    """``upload``, ``output`` or ``network`` (a preview image)"""
    path: str
    name: str
    mime: str
    size: int
    width: int | None
    height: int | None
    created: float
    job_id: str | None = None
    tab: str | None = None
    infotext: str | None = None

    @property
    def is_image(self) -> bool:
        return self.mime.startswith("image/")


@dataclass(frozen=True)
class Sniffed:
    kind: str  # "image" | "video" | "text" | "model"
    mime: str
    ext: str


_MAGIC_PREFIXES: tuple[tuple[bytes | tuple[bytes, ...], Sniffed], ...] = (
    (b"\x89PNG\r\n\x1a\n", Sniffed("image", "image/png", ".png")),
    (b"\xff\xd8\xff", Sniffed("image", "image/jpeg", ".jpg")),
    ((b"GIF87a", b"GIF89a"), Sniffed("image", "image/gif", ".gif")),
    (b"BM", Sniffed("image", "image/bmp", ".bmp")),
    ((b"II*\x00", b"MM\x00*"), Sniffed("image", "image/tiff", ".tif")),
    ((b"\xff\x0a", b"\x00\x00\x00\x0cJXL \r\n\x87\n"), Sniffed("image", "image/jxl", ".jxl")),
    (b"\x1aE\xdf\xa3", Sniffed("video", "video/webm", ".webm")),
)
_RIFF_TYPES = {b"WEBP": Sniffed("image", "image/webp", ".webp"), b"AVI ": Sniffed("video", "video/x-msvideo", ".avi")}
_FTYP_BRANDS = {
    **dict.fromkeys((b"avif", b"avis"), Sniffed("image", "image/avif", ".avif")),
    **dict.fromkeys((b"heic", b"heix", b"mif1", b"msf1"), Sniffed("image", "image/heic", ".heic")),
    b"qt  ": Sniffed("video", "video/quicktime", ".mov"),
}


def sniff(head: bytes, name: str = "") -> Sniffed | None:
    """The content type of a file from its first bytes (``name`` only
    disambiguates plain text). None: not a type the WebUI accepts."""

    if head[:4] == b"RIFF" and (riff := _RIFF_TYPES.get(head[8:12])):
        return riff
    for prefix, sniffed in _MAGIC_PREFIXES:
        if head.startswith(prefix):
            return sniffed
    if head[4:8] == b"ftyp":
        return _FTYP_BRANDS.get(head[8:12], Sniffed("video", "video/mp4", ".mp4"))
    if len(head) >= 9 and head[8:9] == b"{" and int.from_bytes(head[:8], "little") < 100 * 1024 * 1024:
        return Sniffed("model", "application/octet-stream", ".safetensors")
    ext = os.path.splitext(name)[1].lower()
    if ext in TEXT_EXTENSIONS and b"\x00" not in head:
        try:
            head.decode("utf-8")
        except UnicodeDecodeError as error:
            if error.start < len(head) - 4:  # not just a character cut at the end
                return None
        return Sniffed("text", "application/json" if ext == ".json" else "text/plain", ext)
    return None


def clean_name(name: str | None) -> str:
    """A display file name: the last path component, without control
    characters, at most 200 characters."""

    base = re.split(r"[\\/]", name or "")[-1]
    base = "".join(char for char in base if char.isprintable()).strip()
    return base[-200:] or "upload"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    name TEXT NOT NULL,
    mime TEXT NOT NULL,
    size INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    created REAL NOT NULL,
    sha256 TEXT,
    job_id TEXT,
    tab TEXT,
    infotext TEXT
);
DROP INDEX IF EXISTS files_kind_created;
CREATE INDEX IF NOT EXISTS files_kind_created_id ON files(kind, created, id);
DROP INDEX IF EXISTS files_kind_path;
CREATE UNIQUE INDEX IF NOT EXISTS files_kind_path_unique ON files(kind, path) WHERE kind <> 'upload';
CREATE INDEX IF NOT EXISTS files_kind_path_lookup ON files(kind, path);
CREATE INDEX IF NOT EXISTS files_sha ON files(sha256);
CREATE INDEX IF NOT EXISTS files_job ON files(job_id, kind, created);
CREATE TABLE IF NOT EXISTS removed (path TEXT PRIMARY KEY);
CREATE INDEX IF NOT EXISTS files_path_nocase ON files(path COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS removed_path_nocase ON removed(path COLLATE NOCASE);
"""
# ``removed``: outputs taken out of the gallery but kept on disk (the output
# folder scan skips them). The NOCASE indexes find an output stored under
# another spelling of its path (see `FileStore._output_at`). One record per
# file, except uploads: the same content uploaded under another name is a
# record of its own (its name) sharing the stored file.

_COLUMNS = "id, kind, path, name, mime, size, width, height, created, job_id, tab, infotext"


class FileStore(SqliteStore):
    """The id → file index plus the upload, output and thumbnail folders
    under ``root``. ``max_upload_bytes`` may be a callable (a live setting).
    ``outputs/`` holds images the save path did not write (saving off); they
    are temporary, see :meth:`prune_unsaved`."""

    def __init__(self, root: str | os.PathLike, *, max_upload_bytes: int | Callable[[], int] = DEFAULT_MAX_UPLOAD) -> None:
        self.root = Path(os.path.realpath(root))  # outputs are indexed by real path (outputs_dir is compared with them)
        self.uploads_dir = self.root / "uploads"
        self.outputs_dir = self.root / "outputs"
        self.thumbs_dir = self.root / "thumbs"
        self._max_upload = max_upload_bytes
        self._files_rev = 0
        self._single_output_inserts = 0
        """``_files_rev`` bumps that were a single output insert (``_insert``) —
        when a delta of both counters matches, only single output inserts happened."""
        self._open_db(self.root / "files.db")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._lock:
            if not self._schema_ready(
                {"files", "removed"},
                {"files_kind_created_id", "files_kind_path_unique", "files_kind_path_lookup", "files_sha", "files_job", "files_path_nocase", "removed_path_nocase"},
                {"files_kind_created", "files_kind_path"},
            ):
                self._db.executescript(_SCHEMA)

    def _exec_optional(self, sql: str, params: tuple[Any, ...]) -> int:
        with contextlib.suppress(sqlite3.OperationalError):
            return self._db.execute(sql, params).rowcount
        return 0

    @property
    def max_upload_bytes(self) -> int:
        limit = self._max_upload
        return int(limit if isinstance(limit, int) else limit())

    @max_upload_bytes.setter
    def max_upload_bytes(self, value: int | Callable[[], int]) -> None:
        self._max_upload = value

    # region Records

    def _record(self, row: tuple | None) -> FileRecord | None:
        return FileRecord(*row) if row else None

    def _valid_record(self, record: FileRecord | None) -> FileRecord | None:
        if record is None:
            return None
        if os.path.islink(record.path) or os.path.realpath(record.path) != record.path or not os.path.isfile(record.path):
            return None
        if record.kind == "upload" and path_inside(record.path, str(self.uploads_dir)) is None:
            return None
        return record

    def get(self, file_id: str) -> FileRecord | None:
        """The record of ``file_id`` when its file still exists."""

        if not isinstance(file_id, str) or not ID_RE.match(file_id):
            return None
        return self._valid_record(self._record(self._one(f"SELECT {_COLUMNS} FROM files WHERE id = ?", (file_id,))))

    def get_many(self, file_ids: Iterable[str]) -> dict[str, FileRecord]:
        """The records of those ``file_ids`` whose files still exist (as
        :meth:`get`, one query per 500 ids)."""

        wanted = list(dict.fromkeys(file_id for file_id in file_ids if isinstance(file_id, str) and ID_RE.match(file_id)))
        found: dict[str, FileRecord] = {}
        for chunk in chunks(wanted):
            rows = self._all(f"SELECT {_COLUMNS} FROM files WHERE id IN ({placeholders(len(chunk))})", chunk)
            for row in rows:
                record = self._valid_record(FileRecord(*row))
                if record is not None:
                    found[record.id] = record
        return found

    def _insert(self, record: FileRecord, sha256: str | None = None) -> FileRecord:
        with self._lock:
            self._db.execute(
                f"INSERT INTO files ({_COLUMNS}, sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (record.id, record.kind, record.path, record.name, record.mime, record.size, record.width, record.height, record.created, record.job_id, record.tab, record.infotext, sha256),
            )
            self._files_rev += 1
            if record.kind == "output":
                self._single_output_inserts += 1
        return record

    def _by_path(self, kind: str, path: str) -> FileRecord | None:
        return self._record(self._one(f"SELECT {_COLUMNS} FROM files WHERE kind = ? AND path = ?", (kind, path)))

    def _output_at(self, path: str) -> FileRecord | None:
        """The output record of the file at ``path``, also when it is stored
        under another spelling of that file: on a volume that ignores case,
        macOS keeps the spelling it is given (two settings can name one
        folder differently). Only ASCII letters are compared without case."""

        record = self._by_path("output", path)
        if record is not None:
            return record
        rows = self._all(f"SELECT {_COLUMNS} FROM files WHERE path = ? COLLATE NOCASE AND kind = 'output'", (path,))
        return next((record for record in map(self._record, rows) if record is not None and _same_file(record.path, path)), None)

    def _removed_as(self, path: str) -> list[str]:
        """The ``removed`` rows naming the file at ``path``, under its spelling or another."""

        rows = [row[0] for row in self._all("SELECT path FROM removed WHERE path = ? COLLATE NOCASE", (path,))]
        return [row for row in rows if row == path or _same_file(row, path)]

    def delete(self, file_id: str, *, delete_file: bool = False, created_before: float | None = None) -> bool:
        """Forget a file; uploads and unsaved outputs are deleted, other
        outputs only with ``delete_file`` (else the folder scan skips them
        from now on). ``created_before``: only if still that old (a prune;
        a re-upload refreshes the time)."""

        with self._tx() as db:
            row = db.execute("SELECT path, kind, created FROM files WHERE id = ?", (file_id,)).fetchone()
            if row is None or (created_before is not None and row[2] >= created_before):
                return False
            db.execute("DELETE FROM files WHERE id = ?", (file_id,))
            self._files_rev += 1
            for sql, params in (
                ("DELETE FROM gallery_meta WHERE file_id = ?", (file_id,)),
                ("DELETE FROM board_items WHERE file_id = ?", (file_id,)),
                ("DELETE FROM asset_lineage WHERE child_id = ? OR parent_id = ?", (file_id, file_id)),
            ):
                self._exec_optional(sql, params)
            path, kind, _ = row
            remove = delete_file or kind == "upload" or self._unsaved(path, self._outputs_real())
            if kind == "output" and not remove:
                db.execute("INSERT OR IGNORE INTO removed (path) VALUES (?)", (path,))
            if kind == "upload":
                # Under the lock: an upload of the same content writes this very path. Kept
                # while that content is still uploaded under another name
                if db.execute("SELECT 1 FROM files WHERE kind = 'upload' AND path = ? LIMIT 1", (path,)).fetchone() is None:
                    Path(path).unlink(missing_ok=True)
                remove = False
        if remove:
            Path(path).unlink(missing_ok=True)
        self.delete_thumbnails(file_id)
        return True

    def delete_thumbnails(self, file_id: str) -> None:
        """Remove the cached thumbnails of ``file_id`` (by name: a glob would
        list the whole thumbnail folder for each file)."""

        for width in THUMB_WIDTHS:
            (self.thumbs_dir / f"{file_id}-{width}.webp").unlink(missing_ok=True)

    # endregion

    # region Uploads

    def add_upload(self, chunks: Iterable[bytes], name: str | None = None) -> FileRecord:
        """Store an upload (its bytes, in chunks). Raises :class:`FileError`
        (413 when too large, 415 for a type the WebUI does not accept)."""

        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        head = b""
        temp = self.uploads_dir / f".incoming-{secrets.token_hex(8)}"
        try:
            with open(temp, "wb") as file:
                for chunk in chunks:
                    size += len(chunk)
                    if size > self.max_upload_bytes:
                        raise FileError(f"the file is larger than {self.max_upload_bytes // (1024 * 1024)} MB", 413)
                    if len(head) < 64:
                        head += chunk[: 64 - len(head)]
                    digest.update(chunk)
                    file.write(chunk)
            if size == 0:
                raise FileError("the file is empty")
            name = clean_name(name)
            sniffed = sniff(head, name)
            if sniffed is None:
                raise FileError("unsupported file type", 415)
            width = height = None
            if sniffed.kind == "image":
                width, height = _image_size(temp, max_pixels=MAX_UPLOAD_PIXELS)
            sha = digest.hexdigest()
            target = self.uploads_dir / sha[:2] / f"{sha}{sniffed.ext}"
            moved_to_target = False
            try:
                with self._lock, transaction(self._db):  # one record per content and name, even for concurrent uploads
                    existing = self._upload_by_sha(sha, name)
                    if existing is not None:
                        return self._touch(existing)  # a re-upload: not old enough to prune
                    stored = self._upload_by_sha(sha)
                    if stored is not None:  # the same content under another name: its file, this name
                        target = Path(stored.path)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        atomic_replace(temp, target)
                        moved_to_target = True
                        self._db.execute("DELETE FROM files WHERE kind = 'upload' AND path = ?", (str(target),))  # its file was gone
                    record = FileRecord(secrets.token_urlsafe(16), "upload", str(target), name, sniffed.mime, size, width, height, time.time())
                    return self._insert(record, sha)
            except BaseException:
                if moved_to_target:
                    target.unlink(missing_ok=True)
                raise
        finally:
            temp.unlink(missing_ok=True)

    def add_upload_bytes(self, data: bytes, name: str | None = None) -> FileRecord:
        return self.add_upload([data], name)

    def _touch(self, record: FileRecord) -> FileRecord:
        now = time.time()
        self._exec("UPDATE files SET created = ? WHERE id = ?", (now, record.id))
        return dataclasses.replace(record, created=now)

    def _upload_by_sha(self, sha: str, name: str | None = None) -> FileRecord | None:
        """An upload of this content (``name``: under that name) whose file still exists."""

        query = f"SELECT {_COLUMNS} FROM files WHERE kind = 'upload' AND sha256 = ?" + (" AND name = ?" if name is not None else "")
        return self._valid_record(self._record(self._one(query, (sha, name) if name is not None else (sha,))))

    def _validated_upload(self, node: Any, file_id: str) -> tuple[FileRecord, bool]:
        from remi.ui.errors import ParamError
        from remi.ui.sentence import Sentence

        record = self.get(file_id)
        if record is None or record.kind not in ("upload", "output"):
            raise ParamError(Sentence("unknown upload {{id}}", id=repr(file_id)))
        is_file = getattr(node, "type", None) == "file"
        if not is_file and not record.is_image:
            raise ParamError("the upload is not an image")
        return record, is_file

    def resolve_upload(self, node: Any, file_id: str) -> Any:
        """``remi.ui`` upload resolver: a PIL image for image inputs (with
        the original name as ``image.filename``), the path for ``File``."""

        record, is_file = self._validated_upload(node, file_id)
        if is_file:
            return record.path
        from modules import images

        opened = open_checked_image(record.path)
        image = images.fix_image(opened)
        if image is not opened:
            opened.close()
        try:
            image.load()
        except BaseException:
            image.close()  # a truncated file: do not leave it open
            raise
        image.filename = record.name
        return image

    def check_upload(self, node: Any, file_id: str) -> str:
        """Upload resolver for validation only: the id, if it names a file."""

        self._validated_upload(node, file_id)
        return file_id

    @staticmethod
    def _unlink_older(directory: Path, pattern: str, cutoff: float) -> None:
        if directory.is_dir():
            for partial in directory.glob(pattern):
                with contextlib.suppress(OSError):
                    if partial.stat().st_mtime < cutoff:
                        partial.unlink()

    def prune_uploads(self, max_age: float, keep: set[str] | frozenset[str] = frozenset()) -> int:
        """Delete uploads older than ``max_age`` seconds, except ``keep``, and
        partial uploads (``.incoming-*``) a killed process left that long ago."""

        cutoff = time.time() - max_age
        rows = self._all("SELECT id FROM files WHERE kind = 'upload' AND created < ?", (cutoff,))
        removed = sum(1 for (file_id,) in rows if file_id not in keep and self.delete(file_id, created_before=cutoff))
        self._unlink_older(self.uploads_dir, ".incoming-*", cutoff)
        return removed

    def prune_unsaved(self, max_age: float, keep: set[str] | frozenset[str] = frozenset()) -> int:
        """Delete outputs older than ``max_age`` seconds that the save path
        did not write (``outputs/``: generated with saving turned off), except
        ``keep`` (ids a queued job still reads), and stale thumbnail temps."""

        cutoff = time.time() - max_age
        rows = self._all("SELECT id, path FROM files WHERE kind = 'output' AND created < ?", (cutoff,))
        outputs = self._outputs_real()
        removed = sum(1 for file_id, path in rows if file_id not in keep and self._unsaved(path, outputs) and self.delete(file_id))
        self._unlink_older(self.thumbs_dir, "*.tmp", time.time() - min(max_age, 3600.0))
        return removed

    def _outputs_real(self) -> str:
        """The real path of ``outputs/`` (a link to another disk, say): outputs are stored under theirs."""

        return os.path.realpath(self.outputs_dir)

    def _unsaved(self, path: str, outputs: str) -> bool:
        """The output at ``path`` is one the save path did not write (in ``outputs/``)."""

        parent = Path(path).parent
        return parent == self.outputs_dir or str(parent) == outputs

    # endregion

    # region Outputs

    def _resolve_output_path(self, raw_path: str) -> str:
        if os.path.islink(raw_path):
            raise FileError("symbolic links cannot be registered as outputs", 400)
        real = os.path.realpath(raw_path)
        from remi.setting_values import output_dirs

        real_bases = [os.path.realpath(os.fspath(base)) for base in (self.root, self.outputs_dir, *output_dirs()) if base]
        base_ids: set[tuple[int, int]] = set()
        for base in real_bases:
            with contextlib.suppress(OSError):
                st = os.stat(base)
                base_ids.add((st.st_dev, st.st_ino))

        def _inside_real_bases(candidate_real: str) -> bool:
            if any(path_inside(candidate_real, base) is not None for base in real_bases):
                return True
            if not base_ids:
                return False
            cand_path = Path(candidate_real)
            for ancestor in (cand_path, *cand_path.parents):
                try:
                    st = os.stat(ancestor)
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) in base_ids:
                    return True
            return False

        if not _inside_real_bases(real):
            p_obj = Path(raw_path)
            cur = os.path.realpath(p_obj.anchor) if p_obj.is_absolute() else os.path.realpath(os.getcwd())
            parts = p_obj.parts[1:] if p_obj.is_absolute() else p_obj.parts
            for part in parts:
                if part == ".":
                    continue
                if part == "..":
                    cur = os.path.realpath(os.path.dirname(cur))
                    continue
                nxt = os.path.join(cur, part)
                if os.path.islink(nxt) and _inside_real_bases(cur):
                    raise FileError("symbolic link escapes output directory", 400)
                cur = os.path.realpath(nxt)
        return real

    def register_output(self, path: str | os.PathLike, *, job_id: str | None = None, tab: str | None = None, infotext: str | None = None, width: int | None = None, height: int | None = None, created: float | None = None) -> FileRecord:
        """Index a generated file (idempotent per path). Its infotext is kept up
        to :data:`~remi.image_meta.MAX_INFOTEXT_CHARS` (an image's own text can be any size),
        with its parameters line."""

        if infotext is not None:
            infotext = utf8_text(clip_infotext(infotext))
        path = self._resolve_output_path(os.fspath(path))
        stale = self._removed_as(path)
        # A first look, so that the file is read (stat, type, size) before the transaction
        existing = self._output_at(path)
        record = None if existing is not None and not _overwritten(existing, job_id) else self._new_output(path, job_id, tab, infotext, width, height, created)
        # The lookup and the insert in one write transaction: a job saving one spelling of a
        # file while the folder scan (or the worker process, with a store of its own) indexes
        # another each found nothing and inserted a row of its own
        with self._lock, transaction(self._db):
            self._db.executemany("DELETE FROM removed WHERE path = ?", [(removed,) for removed in stale])
            existing = self._output_at(path)
            if existing is not None and _overwritten(existing, job_id):
                # Another job's output: this job wrote over it (a fixed file name, "Override"). A record
                # of its own, so the old job's file id neither shows nor deletes this image
                self._forget_row(existing)
                existing = None
            if existing is None:
                record = record or self._new_output(path, job_id, tab, infotext, width, height, created)
                try:
                    return self._insert(record)
                except sqlite3.IntegrityError:  # its path or its id is taken: the row that has the path, or a new id
                    existing = self._output_at(path)
                    if existing is None:
                        return self._insert(dataclasses.replace(record, id=secrets.token_urlsafe(16)))
            return self._claim(existing, job_id, tab, infotext, width, height, created) if job_id and existing.job_id is None else existing

    def _forget_row(self, record: FileRecord) -> None:
        """Drop an output's record (and its gallery row and thumbnails), keeping the file."""

        with self._lock:
            self._db.execute("DELETE FROM files WHERE id = ?", (record.id,))
            self._files_rev += 1
            self._exec_optional("DELETE FROM gallery_meta WHERE file_id = ?", (record.id,))
        self.delete_thumbnails(record.id)

    def _new_output(self, path: str, job_id: str | None, tab: str | None, infotext: str | None, width: int | None, height: int | None, created: float | None) -> FileRecord:
        stat = os.stat(path)
        sniffed = sniff(_read_head(path), path)
        mime = sniffed.mime if sniffed else "application/octet-stream"
        if sniffed and sniffed.kind == "image" and (width is None or height is None):
            try:
                width, height = _image_size(path)
            except FileError:
                pass
        return FileRecord(secrets.token_urlsafe(16), "output", path, os.path.basename(path), mime, stat.st_size, width, height, created or stat.st_mtime, job_id, tab, infotext)

    def _claim(self, record: FileRecord, job_id: str, tab: str | None, infotext: str | None, width: int | None, height: int | None, created: float | None = None) -> FileRecord:
        """Give an output the folder scan indexed while its job still ran
        (no job, no tab) the job's fields, and let the gallery file it again
        (its category follows the tab). The job's own infotext and size win:
        the scan may have indexed an older file the job overwrote (so its
        time is the job's file's too, or the gallery files it weeks back)."""

        try:
            stat = os.stat(record.path)
            size, mtime = stat.st_size, stat.st_mtime
        except OSError:
            size, mtime = record.size, record.created
        fields = {"job_id": job_id, "tab": tab or record.tab, "infotext": infotext or record.infotext, "size": size, "width": width or record.width, "height": height or record.height, "created": created or mtime}
        with self._lock:
            self._db.execute("UPDATE files SET job_id = ?, tab = ?, infotext = ?, size = ?, width = ?, height = ?, created = ? WHERE id = ?", (*fields.values(), record.id))
            self._files_rev += 1
            self._exec_optional("DELETE FROM gallery_meta WHERE file_id = ? AND starred = 0", (record.id,))
        if size != record.size:
            self.delete_thumbnails(record.id)  # of the overwritten file
        return dataclasses.replace(record, **fields)

    def save_output_image(self, image: Image.Image, infotext: str | None, **fields: Any) -> FileRecord:
        """Store an image that the normal save path did not write (sample
        saving off) as PNG with its infotext, and index it."""

        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        metadata = PngImagePlugin.PngInfo()
        texts = {key: value for key, value in (image.info or {}).items() if isinstance(key, str) and isinstance(value, str)}
        if infotext:
            texts.setdefault("parameters", infotext)
        for key, value in texts.items():
            metadata.add_text(key, value)
        path = self.outputs_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}.png"
        ready, converted = prepare_image_mode(image, "png")
        try:
            with replacing(path) as file:
                ready.save(file, format="PNG", pnginfo=metadata if texts else None)
        finally:
            if converted is not None:
                converted.close()
        try:
            return self.register_output(path, infotext=infotext, width=image.width, height=image.height, **fields)
        except Exception as error:
            raise OutputIndexError(path) from error

    def list_outputs(self, *, cursor: str | None = None, limit: int = 50, query: str | None = None, tab: str | None = None) -> tuple[list[FileRecord], str | None, int]:
        """Newest first: ``(records, next_cursor, total)``; ``query`` terms
        must all appear in the infotext or the file name."""

        where, args = ["kind = 'output'"], []
        if tab:
            where.append("tab = ?")
            args.append(tab)
        for pattern in like_terms(query):
            where.append("(infotext LIKE ? ESCAPE '\\' OR name LIKE ? ESCAPE '\\')")
            args += [pattern, pattern]
        rows, next_cursor, total = self._page_created(
            "files", f"{_COLUMNS}, rowid", " AND ".join(where), args, cursor=cursor, limit=limit, key_col="rowid", key_type=int, created_index=8, key_index=-1
        )
        return [FileRecord(*row[:-1]) for row in rows], next_cursor, total

    def scan_outputs(self, directories: Iterable[str | os.PathLike], *, limit: int = 50_000) -> int:
        """Index images found in ``directories`` that are not indexed yet
        (outputs from before Remi, or saved by other tools); returns how many."""

        from modules import images

        with self._lock:
            known_exact: dict[str, str] = {}
            known_lower: dict[str, list[tuple[str, str]]] = {}
            for path_val, file_id in self._db.execute("SELECT path, id FROM files WHERE kind = 'output'"):
                known_exact[path_val] = file_id
                known_lower.setdefault(path_val.lower(), []).append((path_val, file_id))
            removed_exact: set[str] = set()
            removed_lower: dict[str, list[str]] = {}
            for (path_val,) in self._db.execute("SELECT path FROM removed"):
                removed_exact.add(path_val)
                removed_lower.setdefault(path_val.lower(), []).append(path_val)
            missing_ids: set[str] = set()
            with contextlib.suppress(sqlite3.OperationalError):
                missing_ids = {file_id for (file_id,) in self._db.execute("SELECT file_id FROM gallery_meta WHERE missing_since IS NOT NULL")}

        def find_known(real_path: str) -> str | None:
            hit = known_exact.get(real_path)
            if hit is not None:
                return hit
            for stored, file_id in known_lower.get(real_path.lower(), ()):
                if _same_file(stored, real_path):
                    return file_id
            return None

        def is_removed_path(real_path: str) -> bool:
            if real_path in removed_exact:
                return True
            return any(_same_file(stored, real_path) for stored in removed_lower.get(real_path.lower(), ()))

        added = 0
        pending_records: list[FileRecord] = []
        pending_restore: list[tuple[str]] = []

        def flush() -> int:
            nonlocal pending_records, pending_restore
            if not pending_records and not pending_restore:
                return 0
            batch_records, batch_restore = pending_records, pending_restore
            pending_records, pending_restore = [], []
            inserted = 0
            with self._lock, transaction(self._db):
                if batch_restore:
                    with contextlib.suppress(sqlite3.OperationalError):
                        before = self._db.total_changes
                        self._db.executemany(
                            "UPDATE gallery_meta SET missing_since = NULL WHERE file_id = ? AND missing_since IS NOT NULL",
                            batch_restore,
                        )
                        inserted += self._db.total_changes - before
                if batch_records:
                    before = self._db.total_changes
                    self._db.executemany(
                        f"INSERT OR IGNORE INTO files ({_COLUMNS}, sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (r.id, r.kind, r.path, r.name, r.mime, r.size, r.width, r.height, r.created, r.job_id, r.tab, r.infotext, None)
                            for r in batch_records
                        ],
                    )
                    new_rows = self._db.total_changes - before
                    if new_rows:
                        self._files_rev += 1
                    inserted += new_rows
            return inserted

        for path, dir_real in _walk_images_under(directories):
            if added + len(pending_records) + len(pending_restore) >= limit:
                break
            if os.path.islink(path):
                log.debug("not indexing symlink %r", path)
                continue
            real = os.path.realpath(path)
            if path_inside(real, dir_real) is None:
                log.debug("not indexing %r: resolves outside %r", real, dir_real)
                continue
            if utf8_text(real) != real:
                # a file name that is not UTF-8 (Linux keeps its bytes as surrogates): no row can hold it
                log.debug("not indexing %r: its name is not UTF-8", real)
                continue
            existing_id = find_known(real)
            if existing_id is not None:
                if existing_id in missing_ids:
                    missing_ids.discard(existing_id)
                    pending_restore.append((existing_id,))
                    if len(pending_restore) >= 500:
                        added += flush()
                continue
            if is_removed_path(real):
                continue
            infotext = width = height = None
            try:
                if os.path.splitext(real)[1].lower() in VIDEO_EXTENSIONS:
                    # no PIL validation: the file's own magic must say it is a video
                    sniffed = sniff(_read_head(real), real)
                    if sniffed is None or sniffed.kind != "video":
                        continue
                    record = self._new_output(real, None, None, None, None, None, None)
                else:
                    with Image.open(real) as image:
                        width, height = image.size
                        infotext, _ = images.read_info_from_image(image)
                    if infotext is not None:
                        infotext = utf8_text(clip_infotext(infotext))
                    record = self._new_output(real, None, None, infotext, width, height, None)
            except Exception:
                log.debug("not indexing %r", real, exc_info=True)
                continue
            known_exact[real] = record.id
            known_lower.setdefault(real.lower(), []).append((real, record.id))
            pending_records.append(record)
            if len(pending_records) >= 500:
                added += flush()
        added += flush()
        return added

    def is_removed(self, path: str | os.PathLike) -> bool:
        """``path`` was taken out of the gallery (kept on disk)."""

        return bool(self._removed_as(os.path.realpath(path)))

    # endregion

    # region Network previews

    def register_path(self, path: str | os.PathLike, kind: str = "network") -> FileRecord | None:
        """Index an existing file under an id stable while the file is
        unchanged (path, size and mtime: a changed file gets a new id, so
        cached copies are not reused); None when it is gone."""

        path = os.path.realpath(path)
        if utf8_text(path) != path:  # a file name that is not UTF-8 (Linux): no row can hold it
            return None
        try:
            stat = os.stat(path)
        except OSError:
            return None
        existing = self._by_path(kind, path)
        if existing is not None:
            if existing.size == stat.st_size and existing.created == stat.st_mtime:
                return existing
            self.delete(existing.id)
        sniffed = sniff(_read_head(path), path)
        record = FileRecord(_stable_id(kind, path, stat.st_size, stat.st_mtime_ns), kind, path, os.path.basename(path), sniffed.mime if sniffed else "application/octet-stream", stat.st_size, None, None, stat.st_mtime)
        try:
            return self._insert(record)
        except sqlite3.IntegrityError:
            return self._by_path(kind, path)

    # endregion

    # region Thumbnails

    def thumbnail(self, record: FileRecord, width: int | None) -> Path:
        """A cached WebP thumbnail ``width`` wide (snapped to a fixed set)."""

        if not record.is_image:
            raise FileError("not an image", 415)
        width = snap_width(width)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        target = self.thumbs_dir / f"{record.id}-{width}.webp"
        try:
            source_mtime = os.path.getmtime(record.path)
        except FileNotFoundError as error:
            raise FileError("file not found", 404) from error
        if target.is_file() and target.stat().st_mtime >= source_mtime:
            return target
        temp = target.with_suffix(f".{secrets.token_hex(4)}.tmp")
        try:
            with open_checked_image(record.path, max_pixels=MAX_UPLOAD_PIXELS) as image:
                if getattr(image, "is_animated", False):
                    image.seek(0)
                image.draft("RGB", (width, width * 4))
                with image.convert("RGBA" if image.mode in ("RGBA", "LA", "P") else "RGB") as converted:
                    if converted.width > width:
                        converted.thumbnail((width, max(1, round(converted.height * width / converted.width))), Image.Resampling.LANCZOS)
                    converted.save(temp, format="WEBP", quality=82, method=4)
            atomic_replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        return target

    # endregion


def snap_width(width: int | None) -> int:
    if not width or width <= 0:
        return 256
    return next((size for size in THUMB_WIDTHS if size >= width), THUMB_WIDTHS[-1])


def _stable_id(kind: str, path: str, size: int, mtime_ns: int) -> str:
    return "n" + base64.urlsafe_b64encode(hashlib.sha256(f"{kind}\0{path}\0{size}\0{mtime_ns}".encode()).digest()[:18]).decode()


def _read_head(path: str, size: int = 64) -> bytes:
    try:
        with open(path, "rb") as file:
            return file.read(size)
    except OSError:
        return b""


def _image_size(path: str | os.PathLike, *, max_pixels: int | None = None) -> tuple[int, int]:
    """Width and height from the header (nothing is decoded). ``max_pixels``:
    refuse larger images (and animations of more frames than
    :data:`MAX_UPLOAD_FRAMES`) whatever ``Image.MAX_IMAGE_PIXELS`` is."""

    try:
        with Image.open(path) as image:  # raises DecompressionBombError past Pillow's pixel limit
            width, height = image.size
            if max_pixels is not None and (width * height > max_pixels or getattr(image, "n_frames", 1) > MAX_UPLOAD_FRAMES):
                raise Image.DecompressionBombError(f"{width}x{height}")
            return width, height
    except Image.DecompressionBombError as error:
        raise FileError("the image is too large", 413) from error
    except Exception as error:
        # Pillow's message names the file (a path in the data folder): logged,
        # never sent to the client
        log.debug("not a readable image: %s", error)
        raise FileError("not a readable image", 415) from error


def _overwritten(record: FileRecord, job_id: str | None) -> bool:
    """``record`` is another job's output that the job ``job_id`` wrote over."""

    return bool(job_id) and record.job_id not in (None, job_id)


def _walk_images_under(directories: Iterable[str | os.PathLike]) -> Iterator[tuple[str, str]]:
    """The ``(image_or_video_path, real_directory)`` pairs below ``directories``,
    each folder walked once and symlinks skipped."""

    seen: set[tuple[int, int]] = set()

    def first_visit(path: str) -> bool:
        try:
            stat = os.stat(path, follow_symlinks=False)  # a link is not walked: its own identity
        except OSError:
            return False
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            return False
        seen.add(key)
        return True

    for directory in directories:
        if not directory or not os.path.isdir(directory):
            continue
        real = os.path.realpath(directory)
        if not first_visit(real):
            continue
        for current, dirs, files in os.walk(real):
            dirs[:] = [name for name in dirs if first_visit(os.path.join(current, name))]
            for name in files:
                if name.lower().endswith(IMAGE_EXTENSIONS + VIDEO_EXTENSIONS):
                    candidate = os.path.join(current, name)
                    if not os.path.islink(candidate):
                        yield candidate, real
