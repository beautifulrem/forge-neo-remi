"""Shared SQLite WAL lifecycle, cursor, LIKE, chunking, and schema helpers."""

from __future__ import annotations

import base64
import contextlib
import logging
import math
import os
import sqlite3
import threading
import weakref
from collections.abc import Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Self, TypeVar

log = logging.getLogger(__name__)

IN_CHUNK = 500
"""Maximum bind parameters per ``IN (...)`` clause (well below SQLite's limit)."""


def encode_cursor(*parts: Any) -> str:
    return base64.urlsafe_b64encode(":".join(str(part) for part in parts).encode()).decode().rstrip("=")


def _in_sqlite_range(part: str) -> bool:
    """False for an integer SQLite cannot bind (a crafted cursor: OverflowError)."""

    try:
        return -(2**63) <= int(part) < 2**63
    except ValueError:
        digits = part.strip().lstrip("+-")
        return not (digits.isascii() and digits.isdigit())


def decode_cursor(cursor: str | None, count: int) -> list[str] | None:
    if not cursor:
        return None
    try:
        parts = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode().split(":")
    except (ValueError, UnicodeDecodeError):
        return None
    if len(parts) != count or any(not _in_sqlite_range(part) for part in parts):
        return None
    return parts


_CursorKey = TypeVar("_CursorKey", int, str)


def decode_created_cursor(cursor: str | None, key_type: type[_CursorKey]) -> tuple[float, _CursorKey] | None:
    """Read a creation timestamp plus its numeric or text sort tie-breaker."""

    parts = decode_cursor(cursor, 2)
    if parts is None:
        return None
    try:
        created, key = float(parts[0]), key_type(parts[1])
    except ValueError:
        return None
    return (created, key) if math.isfinite(created) else None


def decode_offset(cursor: str | None) -> int:
    """The offset of an ``encode_cursor(offset)`` cursor; 0 for none or a
    malformed one (``"²".isdigit()`` is true, ``int("²")`` raises)."""

    position = decode_cursor(cursor, 1)
    text = position[0] if position else ""
    return int(text) if text.isascii() and text.isdigit() else 0


def like_pattern(text: str) -> str:
    """Match literal text anywhere in a SQLite LIKE expression using backslash as ESCAPE."""

    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def like_terms(query: str | None) -> list[str]:
    """Literal substring patterns for the first eight whitespace-separated terms."""

    return [like_pattern(term) for term in (query or "").split()[:8]]


def placeholders(count: int) -> str:
    return ",".join("?" * count)


def chunks(items: Sequence[Any], size: int = IN_CHUNK) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def connect(path: Path) -> sqlite3.Connection:
    """A WAL-mode SQLite connection shared between threads (callers lock)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
    except BaseException:
        db.close()
        raise
    return db


def close_db(db: sqlite3.Connection) -> None:
    """Checkpoint the WAL cleanly (best-effort) and close ``db``."""

    try:
        if db.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                db.execute("ROLLBACK")
        with contextlib.suppress(sqlite3.Error):
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.ProgrammingError:
        return
    finally:
        with contextlib.suppress(sqlite3.Error):
            db.close()


def readonly_uri(path: str | os.PathLike) -> str:
    """The ``file:`` URI that opens the SQLite database at ``path`` read-only."""

    uri = Path(path).resolve().as_uri()
    if uri.startswith("file://") and not uri.startswith("file:///"):
        uri = "file:////" + uri[len("file://") :]
    return uri + "?mode=ro"


@contextlib.contextmanager
def transaction(db: Any, begin: str = "BEGIN IMMEDIATE") -> Generator[None, None, None]:
    """``begin`` … ``COMMIT`` around the block (the caller holds the connection's lock)."""

    db.execute(begin)
    try:
        yield
    except BaseException:
        if db.in_transaction:
            try:
                db.execute("ROLLBACK")
            except sqlite3.Error:
                log.warning("rolling back a failed transaction failed too", exc_info=True)
        raise
    try:
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                db.execute("ROLLBACK")
        raise


def ensure_columns(db: sqlite3.Connection, table: str, columns: Mapping[str, str]) -> None:
    """Add any missing ``columns`` (``name -> SQL type/default``) to ``table``."""

    present = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, declaration in columns.items():
        if name not in present:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


class SqliteStore:
    """Thread-safe WAL SQLite lifecycle mixin with deterministic cleanup."""

    _lock: threading.RLock
    _db: sqlite3.Connection
    _owns_db: bool
    _finalizer: weakref.finalize | None

    def _open_db(self, path: Path) -> None:
        self._lock = threading.RLock()
        self._db = connect(path)
        self._owns_db = True
        self._finalizer = weakref.finalize(self, close_db, self._db)

    def _attach_db(self, db: sqlite3.Connection, lock: threading.RLock) -> None:
        self._lock = lock
        self._db = db
        self._owns_db = False
        self._finalizer = None

    def close(self) -> None:
        if self._owns_db:
            with self._lock:
                if self._finalizer is not None:
                    self._finalizer.detach()
                close_db(self._db)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def _tx(self, begin: str = "BEGIN IMMEDIATE") -> Generator[sqlite3.Connection, None, None]:
        with self._lock, transaction(self._db, begin):
            yield self._db

    def _all(self, sql: str, params: Sequence[Any] = ()) -> list[Any]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _one(self, sql: str, params: Sequence[Any] = ()) -> Any:
        with self._lock:
            return self._db.execute(sql, params).fetchone()
