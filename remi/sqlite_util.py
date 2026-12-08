"""Shared SQLite WAL lifecycle, cursor, LIKE, chunking, and schema helpers."""

from __future__ import annotations

import base64
import contextlib
import datetime
import logging
import math
import os
import secrets
import sqlite3
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Generic, Self, TypeVar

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
def readonly_connection(path: str | os.PathLike, *, timeout: float = 30, row_factory: Any = None) -> Generator[sqlite3.Connection, None, None]:
    """Open ``path`` read-only and close the connection on exit."""

    db = sqlite3.connect(readonly_uri(path), uri=True, timeout=timeout)
    try:
        if row_factory is not None:
            db.row_factory = row_factory
        yield db
    finally:
        db.close()


def iso_utc(when: float | None) -> str | None:
    """Format a POSIX timestamp as an ISO-8601 UTC string ending in ``Z``."""

    if when is None:
        return None
    return datetime.datetime.fromtimestamp(when, datetime.UTC).isoformat().replace("+00:00", "Z")


def parse_iso_timestamp(value: Any, *, allow_numeric: bool = True) -> float | None:
    """Parse a numeric or ISO-8601 timestamp (naive assumed UTC) to POSIX seconds, or ``None``."""

    if value is None or isinstance(value, bool):
        return None
    if allow_numeric and isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    text = str(value).strip()
    if not text:
        return None
    if allow_numeric:
        try:
            parsed = float(text)
            return parsed if math.isfinite(parsed) else None
        except ValueError:
            pass
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return dt.timestamp()


def atomic_replace(temp: str | os.PathLike[str], target: str | os.PathLike[str], *, attempts: int = 20) -> None:
    """``os.replace``, retried on Windows while another reader/writer holds ``target``."""

    src, dst = os.fspath(temp), os.fspath(target)
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if sys.platform != "win32" or attempt == attempts - 1:
                raise
            time.sleep(0.025 * (attempt + 1))


@contextlib.contextmanager
def replacing(
    target: str | os.PathLike[str],
    *,
    fsync: bool = False,
    mode: int = 0o666,
    chmod_mode: int | None = None,
) -> Generator[IO[bytes], None, None]:
    """Yield a binary file handle that atomically replaces ``target`` on exit."""

    folder, name = os.path.split(os.fspath(target))
    if mode == 0o600:
        descriptor, temp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=folder or ".")
    else:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        while True:
            temp = os.path.join(folder, f".{name}.{secrets.token_hex(6)}.tmp")
            try:
                descriptor = os.open(temp, flags, mode)
                break
            except FileExistsError:
                continue
    try:
        with os.fdopen(descriptor, "wb") as file:
            yield file
            if fsync:
                file.flush()
                os.fsync(file.fileno())
        if chmod_mode is not None:
            os.chmod(temp, chmod_mode)
        atomic_replace(temp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def path_inside(path: str, folder: str) -> str | None:
    """The part of ``path`` below ``folder`` (``""``: the folder itself), also
    when ``path`` spells the folder another way on a volume that ignores case;
    None when it is not inside."""

    prefix = folder.rstrip(os.sep)
    if path in (folder, prefix):
        return ""
    if path.startswith(prefix + os.sep):
        return path[len(prefix) + 1 :]
    lowered = path.lower()
    if len(lowered) != len(path) or not (lowered == prefix.lower() or lowered.startswith(prefix.lower() + os.sep)):
        return None
    if not same_file(path[: len(prefix)], prefix):
        return None
    return path[len(prefix) + 1 :]


def unique_archive_name(name: str, used: set[str], fallback: str = "image") -> str:
    """Return a case-insensitively unique filename within ``used`` and record it."""

    base, ext = os.path.splitext(name or fallback)
    candidate, index = base + ext, 1
    while candidate.lower() in used:
        candidate = f"{base}-{index}{ext}"
        index += 1
    used.add(candidate.lower())
    return candidate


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


def walk_strings(value: Any) -> Iterator[str]:
    """Yield every string leaf inside nested mappings, lists, and tuples without recursion."""

    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


def parse_json_ids(rows: Iterable[tuple[Any, ...]], *, field: str | None = None) -> set[str]:
    """Extract non-empty string ids from single-column JSON array rows (bare strings or dicts by ``field``)."""

    import json

    found: set[str] = set()
    for (raw,) in rows:
        try:
            items = json.loads(raw or "[]")
        except ValueError:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            val = item.get(field) if field is not None and isinstance(item, dict) else (item if field is None else None)
            if isinstance(val, str) and val:
                found.add(val)
    return found


def build_updates(updates: Sequence[tuple[str, Any]]) -> tuple[list[str], list[Any]]:
    """Filter ``(column, value)`` pairs skipping ``...`` sentinels into SQL SET fragments and bind args."""

    sets = [f"{col} = ?" for col, val in updates if val is not ...]
    args = [val for _col, val in updates if val is not ...]
    return sets, args


def place_between(
    db: sqlite3.Connection,
    table: str,
    *,
    id_val: str,
    scope_sql: str,
    scope_args: Sequence[Any],
    renumber_sql: str,
    renumber_args: Sequence[Any],
    after: str | None = None,
    before: str | None = None,
    on_missing_before: Callable[[], BaseException] | None = None,
) -> float | None:
    """Compute a fractional ``position`` after ``after`` (else before ``before``) within ``scope_sql``,
    renumbering via ``renumber_sql`` once if positions are tied or have no IEEE-754 midpoint."""

    def pos_of(other: str | None) -> float | None:
        if not other or other == id_val:
            return None
        row = db.execute(f"SELECT position FROM {table} WHERE id = ? AND {scope_sql}", (other, *scope_args)).fetchone()
        return float(row[0]) if row is not None else None

    for _attempt in range(2):
        low = pos_of(after)
        high: float | None = None
        if low is not None:
            row = db.execute(f"SELECT MIN(position) FROM {table} WHERE {scope_sql} AND position > ? AND id != ?", (*scope_args, low, id_val)).fetchone()
            high = float(row[0]) if row is not None and row[0] is not None else None
        else:
            high = pos_of(before)
            if high is None:
                if before and on_missing_before is not None:
                    raise on_missing_before()
                return None
            row = db.execute(f"SELECT MAX(position) FROM {table} WHERE {scope_sql} AND position < ? AND id != ?", (*scope_args, high, id_val)).fetchone()
            low = float(row[0]) if row is not None and row[0] is not None else None
        tied = db.execute(f"SELECT COUNT(*) - COUNT(DISTINCT position) FROM {table} WHERE {scope_sql} AND id != ?", (*scope_args, id_val)).fetchone()[0]
        if not tied:
            if low is None:
                assert high is not None
                return high - 1.0
            if high is None:
                return low + 1.0
            middle = (low + high) / 2
            if low < middle < high:
                return middle
        ids = [r[0] for r in db.execute(renumber_sql, renumber_args).fetchall()]
        db.executemany(f"UPDATE {table} SET position = ? WHERE id = ?", [(float(idx + 1), oid) for idx, oid in enumerate(ids)])
    raise AssertionError("renumbered positions always leave a gap")


_OwnerT = TypeVar("_OwnerT")
_StoreT = TypeVar("_StoreT")


class AttachedStoreRegistry(Generic[_OwnerT, _StoreT]):
    """Thread-safe one-per-owner store cache keyed weakly by owner instance."""

    def __init__(self, factory: Callable[[_OwnerT], _StoreT]) -> None:
        self._factory = factory
        self._stores: weakref.WeakKeyDictionary[_OwnerT, _StoreT] = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def get(self, owner: _OwnerT) -> _StoreT:
        with self._lock:
            store = self._stores.get(owner)
            if store is None:
                store = self._stores[owner] = self._factory(owner)
            return store

    def __contains__(self, owner: _OwnerT) -> bool:
        with self._lock:
            return owner in self._stores

    def __len__(self) -> int:
        with self._lock:
            return len(self._stores)

    def close(self, owner: _OwnerT) -> None:
        with self._lock:
            store = self._stores.pop(owner, None)
        if store is not None:
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()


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

    def _scalar(self, sql: str, params: Sequence[Any] = (), default: Any = None) -> Any:
        row = self._one(sql, params)
        return default if row is None else row[0]

    def _exec(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            return self._db.execute(sql, params).rowcount

    def _delete_by(self, table: str, column: str, value: Any) -> bool:
        return self._exec(f"DELETE FROM {table} WHERE {column} = ?", (value,)) > 0

    def _mutate_unique(self, sql: str, params: Sequence[Any], on_conflict: Callable[[], BaseException]) -> int:
        with self._lock:
            try:
                return self._db.execute(sql, params).rowcount
            except sqlite3.IntegrityError as error:
                raise on_conflict() from error

    def _schema_ready(self, tables: set[str] | frozenset[str], indexes: set[str] | frozenset[str], obsolete: set[str] | frozenset[str] = frozenset()) -> bool:
        rows = self._db.execute("SELECT type, name FROM sqlite_master WHERE type IN ('table', 'index')").fetchall()
        have_tables = {name for kind, name in rows if kind == "table"}
        have_indexes = {name for kind, name in rows if kind == "index"}
        return tables <= have_tables and indexes <= have_indexes and not (obsolete & have_indexes)

    def _db_version(self) -> tuple[int, int]:
        """Monotonic change token covering both external connections and writes on this connection."""

        return (int(self._db.execute("PRAGMA data_version").fetchone()[0]), self._db.total_changes)

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._one("SELECT value FROM meta WHERE key = ?", (key,))
        return row[0] if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))

    def _page_created(
        self,
        table: str,
        select_sql: str,
        where_sql: str,
        args: Sequence[Any],
        *,
        cursor: str | None,
        limit: int,
        key_col: str,
        key_type: type[_CursorKey],
        created_index: int,
        key_index: int,
        page_where_sql: str | None = None,
        max_limit: int = 200,
        repr_created: bool = False,
    ) -> tuple[list[Any], str | None, int]:
        """Keyset-paginated ``created DESC, <key_col> DESC`` query returning ``(rows, next_cursor, total)``."""

        page_where = page_where_sql or where_sql
        page_args = list(args)
        position = decode_created_cursor(cursor, key_type)
        if position is not None:
            created, key = position
            page_where += f" AND (created < ? OR (created = ? AND {key_col} < ?))"
            page_args += [created, created, key]
        limit = min(max(int(limit), 1), max_limit)
        with self._lock:
            total = int(self._db.execute(f"SELECT COUNT(*) FROM {table} WHERE {where_sql}", args).fetchone()[0])
            rows = self._db.execute(
                f"SELECT {select_sql} FROM {table} WHERE {page_where} ORDER BY created DESC, {key_col} DESC LIMIT ?",
                [*page_args, limit + 1],
            ).fetchall()
        page_rows = rows[:limit]
        next_cursor = None
        if len(rows) > limit and page_rows:
            last = page_rows[-1]
            c_val = repr(last[created_index]) if repr_created else last[created_index]
            next_cursor = encode_cursor(c_val, last[key_index])
        return page_rows, next_cursor, total

    def _page_offset(
        self,
        from_sql: str,
        select_sql: str,
        where_sql: str,
        args: Sequence[Any],
        order_sql: str,
        *,
        cursor: str | None,
        limit: int,
        max_limit: int = 200,
        count_sql: str | None = None,
    ) -> tuple[list[Any], str | None, int]:
        """Offset-paginated query returning ``(rows, next_cursor, total)``."""

        offset = decode_offset(cursor)
        limit = min(max(int(limit), 1), max_limit)
        count_query = count_sql or f"SELECT COUNT(*) FROM {from_sql} {where_sql}"
        with self._lock:
            total = int(self._db.execute(count_query, args).fetchone()[0])
            rows = self._db.execute(f"SELECT {select_sql} FROM {from_sql} {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
        next_cursor = encode_cursor(offset + limit) if offset + limit < total else None
        return rows, next_cursor, total
