"""Persistent data of the prompt tools (``<remi data>/prompt-tools.db``):
completion usage counts, prompt history, favorites and their collections,
and cached translations. One SQLite connection behind a lock (WAL)."""

from __future__ import annotations

import calendar
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from remi.sqlite_util import SqliteStore, chunks, like_terms, place_between, placeholders, readonly_connection
from remi.ui.errors import ParamError, Refused, ValidationError
from remi.ui.sentence import Sentence

SCHEMA_VERSION = 1
FAVORITE_KINDS = ("prompt", "negative", "tags")
MAX_TEXT = 64 * 1024
MAX_NAME = 200
MAX_IMPORT = 50_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS usage (
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    uses_pos INTEGER NOT NULL DEFAULT 0,
    uses_neg INTEGER NOT NULL DEFAULT 0,
    last_used REAL NOT NULL,
    PRIMARY KEY (name, type)
);
CREATE TABLE IF NOT EXISTS history (
    id TEXT PRIMARY KEY,
    tab TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL,
    negative TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    last_used REAL NOT NULL,
    uses INTEGER NOT NULL DEFAULT 1,
    UNIQUE (prompt, negative)
);
CREATE INDEX IF NOT EXISTS history_last_used ON history (last_used DESC);
CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS favorites (
    id TEXT PRIMARY KEY,
    collection_id TEXT REFERENCES collections (id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    position REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS favorites_collection ON favorites (collection_id, position);
CREATE INDEX IF NOT EXISTS favorites_text ON favorites (collection_id, kind, text);
CREATE TABLE IF NOT EXISTS translations (
    provider TEXT NOT NULL,
    target TEXT NOT NULL,
    text TEXT NOT NULL,
    translation TEXT NOT NULL,
    created REAL NOT NULL,
    PRIMARY KEY (provider, target, text)
);
"""


class StoreError(Refused):
    """A rejected change, said with a :class:`Sentence` the UI translates; ``status`` is the HTTP
    status to answer with: 404 for an item that is gone, 409 for a name taken, 413 for too many at
    once, 422 (the default) for what cannot be kept. A value the store refuses that is one field of
    a request is a :class:`ParamError` on that field instead (``ValidationError``)."""

    status = 422


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


def _clean_text(text: str, param: str) -> str:
    """``text`` as it is kept; one that is not a string, or too long, is a refused value on the
    request field ``param``: ``text`` (a favorite's), ``prompt`` or ``negative_prompt`` (a history
    entry's)."""

    if not isinstance(text, str):
        raise ValidationError([ParamError("must be text", param=param)])
    if len(text) > MAX_TEXT:
        if param == "prompt":
            raise ValidationError([ParamError(Sentence("a prompt must be at most {{maximum}} characters", maximum=MAX_TEXT), param=param)])
        if param == "negative_prompt":
            raise ValidationError([ParamError(Sentence("a negative prompt must be at most {{maximum}} characters", maximum=MAX_TEXT), param=param)])
        raise ValidationError([ParamError(Sentence("a favorite must be at most {{maximum}} characters", maximum=MAX_TEXT), param=param)])
    return text


def _clean_name(name: str | None) -> str:
    """A favorite's or a history entry's name, stripped; a too long one is a refused value on ``name``."""

    name = (name or "").strip()
    if len(name) > MAX_NAME:
        raise ValidationError([ParamError(Sentence("a name must be at most {{maximum}} characters", maximum=MAX_NAME), param="name")])
    return name


def _collection_name(name: str | None) -> str:
    """A collection's name, stripped; a blank or too long one is a refused value on ``name``."""

    name = (name or "").strip()
    if not name:
        raise ValidationError([ParamError("a collection needs a name", param="name")])
    if len(name) > MAX_NAME:
        raise ValidationError([ParamError(Sentence("a collection name must be at most {{maximum}} characters", maximum=MAX_NAME), param="name")])
    return name


class PromptToolsStore(SqliteStore):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._open_db(self.path)
        # the searches lower-case the terms in Python; SQLite's lower() folds ASCII letters only
        self._db.create_function("py_lower", 1, lambda text: text.lower() if isinstance(text, str) else text, deterministic=True)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
            self._db.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema', ?)", (str(SCHEMA_VERSION),))

    def meta(self, key: str) -> str | None:
        return self.get_meta(key)

    def secret(self, name: str) -> str | None:
        """A secret (an API key): write-only for clients, never listed."""

        return self.meta(f"secret:{name}")

    def set_secret(self, name: str, value: str | None) -> None:
        """Stores a secret; None or "" removes it."""

        if value and len(value) > 4096:
            raise StoreError(Sentence("the secret is too long"))
        with self._tx() as db:
            if value:
                db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (f"secret:{name}", value))
            else:
                db.execute("DELETE FROM meta WHERE key = ?", (f"secret:{name}",))

    # region Usage (frequency sorting)

    def record_use(self, name: str, type: str, negative: bool = False, *, when: float | None = None) -> None:
        name = name.strip()
        if not name or len(name) > 512:
            raise ValidationError([ParamError("invalid name", param="name")])
        column = "uses_neg" if negative else "uses_pos"
        with self._tx() as db:
            db.execute(
                f"INSERT INTO usage (name, type, {column}, last_used) VALUES (?, ?, 1, ?) "
                f"ON CONFLICT (name, type) DO UPDATE SET {column} = {column} + 1, last_used = excluded.last_used",
                (name, type, when if when is not None else time.time()),
            )

    def uses(self, names: Iterable[str], type: str, negative: bool = False, *, max_age_days: float = 0) -> dict[str, int]:
        """``name → uses`` (in the positive or negative prompt) of the
        ``names`` used within ``max_age_days`` (0: any time)."""

        names = list(dict.fromkeys(name for name in names if name))
        if not names:
            return {}
        column = "uses_neg" if negative else "uses_pos"
        since = time.time() - max_age_days * 86400 if max_age_days > 0 else 0
        found: dict[str, int] = {}
        for chunk in chunks(names):
            for row in self._all(f"SELECT name, {column} AS n FROM usage WHERE type = ? AND last_used >= ? AND name IN ({placeholders(len(chunk))})", (type, since, *chunk)):
                if row["n"]:
                    found[row["name"]] = int(row["n"])
        return found

    def reset_use(self, name: str, type: str) -> bool:
        with self._tx() as db:
            return db.execute("DELETE FROM usage WHERE name = ? AND type = ?", (name, type)).rowcount > 0

    # endregion

    # region History

    @staticmethod
    def _upsert_history(db: sqlite3.Connection, prompt: str, negative: str, tab: str, when: float, name: str = "") -> None:
        db.execute(
            "INSERT INTO history (id, tab, prompt, negative, name, created, last_used, uses) VALUES (?, ?, ?, ?, ?, ?, ?, 1) "
            "ON CONFLICT (prompt, negative) DO UPDATE SET last_used = MAX(last_used, excluded.last_used), uses = uses + 1, tab = excluded.tab, "
            "name = CASE WHEN excluded.name != '' THEN excluded.name ELSE name END",
            (_new_id(), tab, prompt, negative, name, when, when),
        )

    @staticmethod
    def _trim_history(db: sqlite3.Connection, limit: int) -> None:
        if limit > 0:
            db.execute("DELETE FROM history WHERE name = '' AND id NOT IN (SELECT id FROM history WHERE name = '' ORDER BY last_used DESC LIMIT ?)", (limit,))

    def record_history(self, prompt: str, negative: str = "", tab: str = "", *, when: float | None = None, limit: int = 0, name: str = "") -> dict[str, Any] | None:
        """Adds a prompt pair, or moves an identical one to the top (``uses``
        counts the generations). ``limit`` > 0 keeps that many unnamed entries."""

        prompt, negative = _clean_text(prompt or "", "prompt"), _clean_text(negative or "", "negative_prompt")
        if not prompt.strip() and not negative.strip():
            return None
        now = when if when is not None else time.time()
        with self._tx() as db:
            self._upsert_history(db, prompt, negative, tab, now, _clean_name(name))
            self._trim_history(db, limit)
            row = db.execute("SELECT * FROM history WHERE prompt = ? AND negative = ?", (prompt, negative)).fetchone()
        return self._history_item(row) if row else None

    @staticmethod
    def _history_item(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["negative_prompt"] = item.pop("negative")
        return item

    def history(self, *, query: str | None = None, field: str | None = None, tab: str | None = None, cursor: str | None = None, limit: int = 50) -> tuple[list[dict[str, Any]], str | None, int]:
        """Newest first. ``field`` ``prompt`` / ``negative``: one item per
        distinct text of that field (the latest entry, uses summed); search
        terms must all appear in the prompts or the name."""

        where, params = [], []
        if field == "prompt":
            where.append("prompt != ''")
        elif field == "negative":
            where.append("negative != ''")
        if tab:
            where.append("tab = ?")
            params.append(tab)
        haystack = {"prompt": "prompt || ' ' || name", "negative": "negative || ' ' || name"}.get(field or "", "prompt || ' ' || negative || ' ' || name")
        for term in like_terms(query.lower() if query else None):
            where.append(f"py_lower({haystack}) LIKE ? ESCAPE '\\'")
            params.append(term)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        if field in ("prompt", "negative"):
            base = f"SELECT id, tab, prompt, negative, name, created, MAX(last_used) AS last_used, SUM(uses) AS uses FROM history {clause} GROUP BY {field}"
            rows, next_cursor, total = self._page_offset(f"({base})", "*", "", params, "last_used DESC", cursor=cursor, limit=limit, count_sql=f"SELECT COUNT(*) FROM ({base})")
        else:
            rows, next_cursor, total = self._page_offset("history", "*", clause, params, "last_used DESC", cursor=cursor, limit=limit)
        return [self._history_item(row) for row in rows], next_cursor, total

    def history_entry(self, entry_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM history WHERE id = ?", (entry_id,))
        return self._history_item(row) if row else None

    @staticmethod
    def _entry_scope(db: sqlite3.Connection, entry_id: str, field: str | None) -> tuple[str, tuple[Any, ...]] | None:
        """The rows an action on ``entry_id`` covers: the entry itself, or with
        ``field`` (a grouped list: one item per distinct prompt / negative
        prompt) every entry with the same text in that field."""

        if field not in ("prompt", "negative"):
            row = db.execute("SELECT id FROM history WHERE id = ?", (entry_id,)).fetchone()
            return ("id = ?", (entry_id,)) if row else None
        row = db.execute(f"SELECT {field} AS text FROM history WHERE id = ?", (entry_id,)).fetchone()
        return (f"{field} = ?", (row["text"],)) if row else None

    def rename_history(self, entry_id: str, name: str, *, field: str | None = None) -> dict[str, Any]:
        """Names an entry (``field``: every entry of its group, see :meth:`history`)."""

        with self._tx() as db:
            scope = self._entry_scope(db, entry_id, field)
            if scope is None:
                raise StoreError(Sentence("no such history entry"), 404)
            db.execute(f"UPDATE history SET name = ? WHERE {scope[0]}", (_clean_name(name), *scope[1]))
        entry = self.history_entry(entry_id)
        assert entry is not None
        return entry

    def delete_history(self, entry_id: str, *, field: str | None = None) -> int:
        """Removes an entry (``field``: its whole group); the number removed."""

        with self._tx() as db:
            scope = self._entry_scope(db, entry_id, field)
            if scope is None:
                return 0
            return db.execute(f"DELETE FROM history WHERE {scope[0]}", scope[1]).rowcount

    def clear_history(self, *, keep_named: bool = True) -> int:
        with self._tx() as db:
            return db.execute("DELETE FROM history" + (" WHERE name = ''" if keep_named else "")).rowcount

    # endregion

    # region Favorites and collections

    def collections(self) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT c.id, c.name, c.created, COUNT(f.id) AS count FROM collections c LEFT JOIN favorites f ON f.collection_id = c.id GROUP BY c.id ORDER BY lower(c.name)"
        )
        unsorted = int(self._scalar("SELECT COUNT(*) FROM favorites WHERE collection_id IS NULL", (), 0))
        return [{"id": None, "name": "", "created": 0.0, "count": unsorted}, *(dict(row) for row in rows)]

    def create_collection(self, name: str) -> dict[str, Any]:
        name = _collection_name(name)
        collection_id, now = _new_id(), time.time()
        self._mutate_unique(
            "INSERT INTO collections (id, name, created) VALUES (?, ?, ?)",
            (collection_id, name, now),
            lambda: StoreError(Sentence("a collection named {{name}} already exists", name=name), 409),
        )
        return {"id": collection_id, "name": name, "created": now, "count": 0}

    def rename_collection(self, collection_id: str, name: str) -> None:
        name = _collection_name(name)
        changed = self._mutate_unique(
            "UPDATE collections SET name = ? WHERE id = ?",
            (name, collection_id),
            lambda: StoreError(Sentence("a collection named {{name}} already exists", name=name), 409),
        )
        if changed == 0:
            raise StoreError(Sentence("no such collection"), 404)

    def delete_collection(self, collection_id: str) -> bool:
        """Deletes the collection and its favorites."""

        return self._delete_by("collections", "id", collection_id)

    def _check_collection(self, db: sqlite3.Connection, collection_id: str | None) -> None:
        if collection_id is not None and db.execute("SELECT 1 FROM collections WHERE id = ?", (collection_id,)).fetchone() is None:
            raise StoreError(Sentence("no such collection"), 404)

    @staticmethod
    def _favorite_item(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    def _favorite_query(self, *, collection_id: str | None, all_collections: bool, kinds: Iterable[str] | str | None, query: str | None) -> tuple[str, list[Any]]:
        where: list[str] = []
        params: list[Any] = []
        if not all_collections:
            if collection_id is None:
                where.append("collection_id IS NULL")
            else:
                where.append("collection_id = ?")
                params.append(collection_id)
        wanted = [kinds] if isinstance(kinds, str) else list(dict.fromkeys(kinds or ()))
        wanted = [kind for kind in wanted if kind]
        if wanted:
            where.append(f"kind IN ({placeholders(len(wanted))})")
            params.extend(wanted)
        for term in like_terms(query.lower() if query else None):
            where.append("py_lower(text || ' ' || name) LIKE ? ESCAPE '\\'")
            params.append(term)
        return (f"WHERE {' AND '.join(where)}" if where else ""), params

    def favorites_page(
        self,
        *,
        collection_id: str | None = None,
        all_collections: bool = False,
        kinds: Iterable[str] | str | None = None,
        query: str | None = None,
        cursor: str | None = None,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], str | None, int]:
        """A page of favorites in their order (``kinds``: any of them);
        the next cursor and the number of matches."""

        clause, params = self._favorite_query(collection_id=collection_id, all_collections=all_collections, kinds=kinds, query=query)
        rows, next_cursor, total = self._page_offset("favorites", "*", clause, params, "position, created", cursor=cursor, limit=limit, max_limit=500)
        return [self._favorite_item(row) for row in rows], next_cursor, total

    def favorites(self, *, collection_id: str | None = None, all_collections: bool = False, kind: str | None = None, query: str | None = None, kinds: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """Every matching favorite, in order (no paging)."""

        clause, params = self._favorite_query(collection_id=collection_id, all_collections=all_collections, kinds=kinds if kinds is not None else kind, query=query)
        rows = self._all(f"SELECT * FROM favorites {clause} ORDER BY position, created", params)
        return [self._favorite_item(row) for row in rows]

    def favorite(self, favorite_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM favorites WHERE id = ?", (favorite_id,))
        return self._favorite_item(row) if row else None

    def _insert_favorite(self, db: sqlite3.Connection, text: str, kind: str, name: str, collection_id: str | None, *, at_end: bool = False) -> str:
        self._check_collection(db, collection_id)
        if at_end:
            last = db.execute("SELECT MAX(position) AS p FROM favorites WHERE collection_id IS ?", (collection_id,)).fetchone()["p"]
            position = (last if last is not None else 0.0) + 1.0
        else:
            top = db.execute("SELECT MIN(position) AS p FROM favorites WHERE collection_id IS ?", (collection_id,)).fetchone()["p"]
            position = (top if top is not None else 0.0) - 1.0
        favorite_id = _new_id()
        db.execute(
            "INSERT INTO favorites (id, collection_id, kind, text, name, created, position) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (favorite_id, collection_id, kind, text, name, time.time(), position),
        )
        return favorite_id

    def add_favorite(self, text: str, kind: str = "prompt", *, name: str | None = None, collection_id: str | None = None) -> dict[str, Any]:
        text = _clean_text(text, "text").strip()
        if not text:
            raise ValidationError([ParamError("nothing to save", param="text")])
        if kind not in FAVORITE_KINDS:
            raise ValidationError([ParamError(Sentence("kind must be one of {{kinds}}", kinds=", ".join(FAVORITE_KINDS)), param="kind")])
        with self._tx() as db:
            favorite_id = self._insert_favorite(db, text, kind, _clean_name(name), collection_id)
        fav = self.favorite(favorite_id)
        assert fav is not None
        return fav

    def update_favorite(self, favorite_id: str, changes: Mapping[str, Any]) -> dict[str, Any]:
        """``name``, ``text``, ``collection_id`` (None: unsorted) and
        ``before`` (an id in the same collection to move in front of; None:
        to the end)."""

        with self._tx() as db:
            row = db.execute("SELECT * FROM favorites WHERE id = ?", (favorite_id,)).fetchone()
            if row is None:
                raise StoreError(Sentence("no such favorite"), 404)
            sets, params = [], []
            collection_id = row["collection_id"]
            if "name" in changes:
                sets.append("name = ?")
                params.append(_clean_name(changes["name"]))
            if "text" in changes:
                text = _clean_text(changes["text"], "text").strip()
                if not text:
                    raise ValidationError([ParamError("nothing to save", param="text")])
                sets.append("text = ?")
                params.append(text)
            if "collection_id" in changes:
                collection_id = changes["collection_id"]
                self._check_collection(db, collection_id)
                sets.append("collection_id = ?")
                params.append(collection_id)
            if "before" in changes or "collection_id" in changes:
                before = changes.get("before")
                if before and before == favorite_id and collection_id == row["collection_id"]:
                    pass  # moving before itself in the same collection is a no-op
                elif before:
                    position = self._position_before(db, collection_id, before, favorite_id)
                    sets.append("position = ?")
                    params.append(position)
                else:
                    last = db.execute("SELECT MAX(position) AS p FROM favorites WHERE collection_id IS ? AND id != ?", (collection_id, favorite_id)).fetchone()["p"]
                    position = (last if last is not None else 0.0) + 1.0
                    sets.append("position = ?")
                    params.append(position)
            if sets:
                db.execute(f"UPDATE favorites SET {', '.join(sets)} WHERE id = ?", (*params, favorite_id))
        fav = self.favorite(favorite_id)
        assert fav is not None
        return fav

    @staticmethod
    def _position_before(db: sqlite3.Connection, collection_id: str | None, before: str, favorite_id: str) -> float:
        pos = place_between(
            db,
            "favorites",
            id_val=favorite_id,
            scope_sql="collection_id IS ?",
            scope_args=(collection_id,),
            renumber_sql="SELECT id FROM favorites WHERE collection_id IS ? AND id != ? ORDER BY position, created",
            renumber_args=(collection_id, favorite_id),
            before=before,
            on_missing_before=lambda: StoreError(Sentence("no such favorite to move before"), 404),
        )
        assert pos is not None
        return pos

    def delete_favorite(self, favorite_id: str) -> bool:
        return self._delete_by("favorites", "id", favorite_id)

    def export_favorites(self) -> dict[str, Any]:
        """Every favorite (with its collection's name), in order."""

        collections = {item["id"]: item["name"] for item in self.collections() if item["id"]}
        return {
            "version": 1,
            "favorites": [
                {"collection": collections.get(item["collection_id"], ""), "kind": item["kind"], "text": item["text"], "name": item["name"]}
                for item in self.favorites(all_collections=True)
            ],
        }

    def _bulk_insert_favorites(self, db: sqlite3.Connection, entries: Iterable[tuple[str | None, str, str, str]]) -> int:
        """Bulk-insert ``(collection_name, kind, text, name)`` skipping existing duplicates."""

        col_by_name: dict[str, str] = {row["name"]: row["id"] for row in db.execute("SELECT id, name FROM collections")}
        existing: set[tuple[str | None, str, str]] = {
            (row["collection_id"], row["kind"], row["text"]) for row in db.execute("SELECT collection_id, kind, text FROM favorites")
        }
        max_pos: dict[str | None, float] = {
            row["collection_id"]: float(row["p"]) for row in db.execute("SELECT collection_id, MAX(position) AS p FROM favorites GROUP BY collection_id") if row["p"] is not None
        }
        now = time.time()
        new_cols: list[tuple[str, str, float]] = []
        new_favs: list[tuple[str, str | None, str, str, str, float, float]] = []
        for collection_name, kind, text, name in entries:
            collection_id: str | None = None
            if collection_name:
                collection_id = col_by_name.get(collection_name)
                if collection_id is None:
                    collection_id = _new_id()
                    col_by_name[collection_name] = collection_id
                    new_cols.append((collection_id, collection_name, now))
            key = (collection_id, kind, text)
            if key in existing:
                continue
            existing.add(key)
            position = max_pos.get(collection_id, 0.0) + 1.0
            max_pos[collection_id] = position
            new_favs.append((_new_id(), collection_id, kind, text, name, now, position))
        if new_cols:
            db.executemany("INSERT INTO collections (id, name, created) VALUES (?, ?, ?)", new_cols)
        if new_favs:
            db.executemany(
                "INSERT INTO favorites (id, collection_id, kind, text, name, created, position) VALUES (?, ?, ?, ?, ?, ?, ?)",
                new_favs,
            )
        return len(new_favs)

    def import_favorites(self, data: Mapping[str, Any]) -> int:
        """Adds the favorites of an export, in its order (collections by
        name, duplicates in the same collection and malformed items skipped;
        one transaction); returns how many were added."""

        items = data.get("favorites") if isinstance(data, Mapping) else None
        if not isinstance(items, list):
            raise ValidationError([ParamError("not a favorites export", param="favorites")])
        if len(items) > MAX_IMPORT:
            raise StoreError(Sentence("at most {{maximum}} favorites can be imported at once", maximum=MAX_IMPORT), 413)
        parsed: list[tuple[str | None, str, str, str]] = []
        for item in items:
            if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
                continue
            text = item["text"].strip()
            if not text or len(text) > MAX_TEXT:
                continue
            kind = item.get("kind") if item.get("kind") in FAVORITE_KINDS else "prompt"
            collection = str(item.get("collection") or "").strip()[:MAX_NAME] or None
            parsed.append((collection, kind, text, str(item.get("name") or "").strip()[:MAX_NAME]))
        with self._tx() as db:
            return self._bulk_insert_favorites(db, parsed)

    # endregion

    # region Translation cache

    def cached_translations(self, provider: str, target: str, texts: Iterable[str]) -> dict[str, str]:
        texts = list(dict.fromkeys(texts))
        found: dict[str, str] = {}
        for chunk in chunks(texts):
            for row in self._all(f"SELECT text, translation FROM translations WHERE provider = ? AND target = ? AND text IN ({placeholders(len(chunk))})", (provider, target, *chunk)):
                found[row["text"]] = row["translation"]
        return found

    def cache_translations(self, provider: str, target: str, pairs: Mapping[str, str]) -> None:
        now = time.time()
        with self._tx() as db:
            db.executemany(
                "INSERT OR REPLACE INTO translations (provider, target, text, translation, created) VALUES (?, ?, ?, ?, ?)",
                [(provider, target, text, translation, now) for text, translation in pairs.items() if text and translation],
            )

    # endregion

    # region Legacy data (tag autocomplete and Prompt All-in-One)

    LEGACY_TYPES = {1: "tag", 2: "tag", 3: "embedding", 4: "wildcard-value", 5: "wildcard", 6: "wildcard", 7: "wildcard", 8: "lora", 9: "lora", 10: "chant"}
    """tag autocomplete's ``ResultType`` → usage type (extra tags count as tags,
    as :meth:`PromptTools.record_use` records them; ``styleName`` is dropped)"""

    def import_tag_frequency(self, path: str | Path) -> int:
        """Usage counts of the tag autocomplete extension's
        ``tag_frequency.db`` (once; one transaction; bad rows skipped)."""

        if self.meta("imported:tag_frequency") or not os.path.isfile(path):
            return 0
        try:
            with readonly_connection(path) as source:
                rows = source.execute("SELECT name, type, count_pos, count_neg, last_used FROM tag_frequency").fetchall()
        except sqlite3.Error:
            return 0
        added = 0
        with self._tx() as db:
            for name, legacy_type, pos, neg, last_used in rows:
                try:
                    kind = self.LEGACY_TYPES.get(int(legacy_type or 0))
                    name = str(name or "").strip()
                    if not kind or not name or len(name) > 512:
                        continue
                    positive, negative = max(int(pos or 0), 0), max(int(neg or 0), 0)
                except (TypeError, ValueError):
                    continue
                try:
                    # TagComplete's CURRENT_TIMESTAMP is UTC
                    when = calendar.timegm(time.strptime(str(last_used)[:19], "%Y-%m-%d %H:%M:%S")) if last_used else time.time()
                except (ValueError, OverflowError):
                    when = time.time()
                db.execute(
                    "INSERT INTO usage (name, type, uses_pos, uses_neg, last_used) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (name, type) DO UPDATE SET uses_pos = uses_pos + excluded.uses_pos, uses_neg = uses_neg + excluded.uses_neg, last_used = MAX(last_used, excluded.last_used)",
                    (name, kind, positive, negative, when),
                )
                added += 1
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('imported:tag_frequency', ?)", (str(time.time()),))
        return added

    def _import_aio_items(self, db: sqlite3.Connection, directory: Path, tab: str, *, negative: bool) -> int:
        suffix = "_neg" if negative else ""
        added = 0
        for item in _read_aio_json_list(directory / f"history.{tab}{suffix}.json"):
            text = _aio_prompt_text(item)
            if text is None:
                continue
            self._upsert_history(db, "" if negative else text, text if negative else "", tab, _aio_timestamp(item), _aio_name(item))
            added += 1
        kind = "negative" if negative else "prompt"
        collection_name = f"Prompt All-in-One · {tab}{' negative' if negative else ''}"
        fav_entries = [
            (collection_name, kind, text, _aio_name(item))
            for item in _read_aio_json_list(directory / f"favorite.{tab}{suffix}.json")
            if (text := _aio_prompt_text(item)) is not None
        ]
        if fav_entries:
            added += self._bulk_insert_favorites(db, fav_entries)
        return added

    def import_prompt_all_in_one(self, storage_dir: str | Path) -> int:
        """History and favorites of Prompt All-in-One's JSON storage (once):
        ``history.<tab>[_neg].json`` and ``favorite.<tab>[_neg].json``, with
        their names, in their order. One transaction: malformed items are
        skipped, and the import is marked done together with its data."""

        if self.meta("imported:prompt_all_in_one"):
            return 0
        directory = Path(storage_dir)
        if not directory.is_dir():
            return 0
        added = 0
        with self._tx() as db:
            for tab in ("txt2img", "img2img"):
                for negative in (False, True):
                    added += self._import_aio_items(db, directory, tab, negative=negative)
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('imported:prompt_all_in_one', ?)", (str(time.time()),))
        return added

    # endregion


def _read_aio_json_list(path: Path) -> list[Any]:
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _aio_prompt_text(item: Any) -> str | None:
    if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
        return None
    text = item["prompt"].strip()
    return text if text and len(text) <= MAX_TEXT else None


def _aio_timestamp(item: dict[str, Any]) -> float:
    try:
        value = float(item.get("time") or 0)
    except (TypeError, ValueError):
        return time.time()
    # seconds; a millisecond timestamp is scaled down
    if value > 1e11:
        value /= 1000
    return value if 0 < value < 1e11 else time.time()


def _aio_name(item: dict[str, Any]) -> str:
    return str(item.get("name") or "").strip()[:MAX_NAME]
