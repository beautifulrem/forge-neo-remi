"""Persistent job records (SQLite, WAL) for the generation queue.

Queued jobs run by priority (higher first), then by position (the order the
user arranged), then by submission. A job that was running when the server
stopped is marked ``interrupted`` on the next start (retry it to run it
again); queued jobs survive restarts.

Jobs can be starred (kept by "clear history"), searched (prompt, infotext,
parameters) and carry ``meta``: where an imported job came from, notes on
its mapping and, for jobs whose arguments could not all be mapped to the
current parameters, the unmapped arguments (``replayable`` is then false:
such a job is never run or retried as it is).
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from remi.jobs.texts import NOT_REPLAYABLE, SERVER_STOPPED
from remi.sqlite_util import SqliteStore, build_updates, ensure_columns, like_terms, parse_json_ids, place_between, placeholders, walk_strings
from remi.ui.errors import DomainError

QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED, INTERRUPTED = "queued", "running", "completed", "failed", "cancelled", "interrupted"
STATUSES = (QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED, INTERRUPTED)
FINISHED = frozenset({COMPLETED, FAILED, CANCELLED, INTERRUPTED})
MAX_REORDER = 500
"""ids :meth:`JobStore.reorder` considers (SQLite's variable limit)"""


class JobError(DomainError, ValueError):
    """A queue operation that cannot be done (``status``: HTTP status)."""

    status = 409


@dataclass
class Job:
    id: str
    seq: int
    tab: str
    core: dict[str, Any]
    scripts: dict[str, Any]
    layout_hash: str = ""
    schema_version: int = 1
    priority: int = 0
    position: float = 0.0
    status: str = QUEUED
    created: float = 0.0
    started: float | None = None
    finished: float | None = None
    outputs: list[dict[str, Any]] = field(default_factory=list)
    infotext: str | None = None
    error: str | None = None
    errors: list[dict[str, Any]] | None = None
    summary: str = ""
    forever: bool = False
    user: str | None = None
    retry_of: str | None = None
    starred: bool = False
    replayable: bool = True
    meta: dict[str, Any] = field(default_factory=dict)
    """``source`` (an importer), ``source_id``, ``name``, ``warnings`` (notes
    on script errors during the run), ``notes`` (list of
    strings), ``opaque`` (arguments kept as they were, not replayable) and
    ``upscale_from`` (txt2img: the file id of the image Hires. fix starts from)"""

    @property
    def id_task(self) -> str:
        """The task id of the progress registry (``/internal/progress``)."""

        return f"task(remi-{self.id})"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    tab TEXT NOT NULL,
    core TEXT NOT NULL,
    scripts TEXT NOT NULL,
    layout_hash TEXT NOT NULL DEFAULT '',
    schema_version INTEGER NOT NULL DEFAULT 1,
    priority INTEGER NOT NULL DEFAULT 0,
    position REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    outputs TEXT NOT NULL DEFAULT '[]',
    infotext TEXT,
    error TEXT,
    errors TEXT,
    summary TEXT NOT NULL DEFAULT '',
    forever INTEGER NOT NULL DEFAULT 0,
    user TEXT,
    retry_of TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, priority DESC, position, seq);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created DESC, seq DESC);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS imports (
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    PRIMARY KEY (source, source_id)
);
"""
# ``imports``: records an importer already brought in (importing twice is a no-op)

CHAIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS chains (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    current_stage INTEGER NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 0,
    user TEXT,
    model_fingerprint TEXT NOT NULL DEFAULT '',
    error TEXT,
    created REAL NOT NULL,
    updated REAL NOT NULL,
    started REAL,
    finished REAL
);
CREATE INDEX IF NOT EXISTS chains_created ON chains(created DESC);
CREATE TABLE IF NOT EXISTS stage_runs (
    chain_id TEXT NOT NULL,
    stage_index INTEGER NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    tab TEXT NOT NULL,
    core TEXT NOT NULL DEFAULT '{}',
    scripts TEXT NOT NULL DEFAULT '{}',
    config TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    stage_hash TEXT,
    cached INTEGER NOT NULL DEFAULT 0,
    job_id TEXT,
    output_file_ids TEXT NOT NULL DEFAULT '[]',
    output_prompt TEXT,
    infotext TEXT,
    error TEXT,
    started REAL,
    finished REAL,
    PRIMARY KEY (chain_id, stage_index)
);
CREATE INDEX IF NOT EXISTS stage_runs_job ON stage_runs(job_id);
CREATE TABLE IF NOT EXISTS stage_cache (
    stage_hash TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    output_file_ids TEXT NOT NULL DEFAULT '[]',
    output_prompt TEXT,
    infotext TEXT,
    job_id TEXT,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chain_templates (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    model_family TEXT,
    stages TEXT NOT NULL DEFAULT '[]',
    tags TEXT NOT NULL DEFAULT '[]',
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chain_force (
    chain_id TEXT PRIMARY KEY,
    stages TEXT NOT NULL DEFAULT '[]'
);
"""
"""The pipeline tables (:mod:`remi.jobs.chains`): in the jobs database, where
:meth:`JobStore.referenced_strings` reads them, or in a database of their own."""
_SCHEMA += CHAIN_SCHEMA

CACHE_ADDED_COLUMNS = {"output_identities": "TEXT"}
"""columns added to ``stage_cache`` after the first release: ``ensure_columns``
on open for the current generation, :data:`remi.data_version.MIGRATIONS` for
a database written by an older one."""

_ADDED_COLUMNS = {
    "starred": "INTEGER NOT NULL DEFAULT 0",
    "replayable": "INTEGER NOT NULL DEFAULT 1",
    "meta": "TEXT",
}
"""columns added after the first release (``ALTER TABLE`` on open)"""

_COLUMNS = "id, seq, tab, core, scripts, layout_hash, schema_version, priority, position, status, created, started, finished, outputs, infotext, error, errors, summary, forever, user, retry_of, starred, replayable, meta"
_QUEUE_ORDER = "priority DESC, position, seq"


def _job(row: tuple) -> Job:
    values = dict(zip(_COLUMNS.split(", "), row, strict=True))
    for key in ("core", "scripts", "outputs"):
        values[key] = json.loads(values[key])
    values["errors"] = json.loads(values["errors"]) if values["errors"] else None
    values["forever"] = bool(values["forever"])
    values["starred"] = bool(values["starred"])
    values["replayable"] = bool(values["replayable"])
    values["meta"] = json.loads(values["meta"]) if values["meta"] else {}
    return Job(**values)


def _json_text(query: str | None) -> str:
    """``query`` with each word as ``json.dumps`` writes it inside a string
    (non-ASCII as ``\\uXXXX``), the form it has in the stored parameters."""

    return " ".join(json.dumps(term)[1:-1] for term in (query or "").split())


class JobStore(SqliteStore):
    def __init__(self, path: str | Path) -> None:
        self._open_db(Path(path))
        self._db.executescript(_SCHEMA)
        with self._lock:
            ensure_columns(self._db, "jobs", _ADDED_COLUMNS)

    def _fetch(self, sql: str, args: tuple | list = ()) -> list[Job]:
        return [_job(row) for row in self._all(sql, args)]

    def _insert_job(self, job: Job, *, after: str | None = None, imported: tuple[str, str] | None = None) -> Job:
        with self._tx() as db:
            return self._insert_row(db, job, after=after, imported=imported)

    def _insert_row(self, db: sqlite3.Connection, job: Job, *, after: str | None = None, imported: tuple[str, str] | None = None) -> Job:
        """Insert ``job`` inside the caller's transaction and answer the stored record."""

        job_id = secrets.token_hex(8)
        if job.status in (QUEUED, RUNNING) and not job.replayable:
            job = replace(job, status=CANCELLED, finished=job.finished or time.time())
        cols = _COLUMNS.replace("id, seq, ", "", 1)
        cursor = db.execute(
            f"INSERT INTO jobs ({cols}, id) VALUES ({placeholders(len(_COLUMNS.split(', ')) - 1)})",
            (
                job.tab,
                json.dumps(job.core),
                json.dumps(job.scripts),
                job.layout_hash,
                job.schema_version,
                int(job.priority),
                0.0,
                job.status,
                job.created or time.time(),
                job.started,
                job.finished,
                json.dumps(job.outputs or []),
                job.infotext,
                job.error,
                json.dumps(job.errors) if job.errors else None,
                job.summary,
                int(job.forever),
                job.user,
                job.retry_of,
                int(job.starred),
                int(job.replayable),
                json.dumps(job.meta) if job.meta else None,
                job_id,
            ),
        )
        seq = cursor.lastrowid
        assert seq is not None
        db.execute("UPDATE jobs SET position = ? WHERE seq = ?", (self._tail_position(seq, int(job.priority)), seq))
        if after:
            anchor = db.execute("SELECT position, priority FROM jobs WHERE id = ? AND status = ?", (after, QUEUED)).fetchone()
            if anchor is not None:
                db.execute("UPDATE jobs SET priority = ? WHERE seq = ?", (anchor[1], seq))
                self._place(job_id, anchor[1], after, None)
        if imported is not None:
            db.execute("INSERT OR REPLACE INTO imports (source, source_id, job_id) VALUES (?, ?, ?)", (*imported, job_id))
        created = self.get(job_id)
        assert created is not None
        return created

    def add(self, tab: str, core: dict, scripts: dict, *, priority: int = 0, layout_hash: str = "", schema_version: int = 1, summary: str = "", forever: bool = False, user: str | None = None, retry_of: str | None = None, after: str | None = None, meta: dict | None = None) -> Job:
        """Queue a job at the end, or right after the queued job ``after``
        (same priority, so it runs next to it)."""

        return self._insert_job(
            Job(id="", seq=0, tab=tab, core=core, scripts=scripts, layout_hash=layout_hash, schema_version=schema_version, priority=int(priority), status=QUEUED, created=time.time(), summary=summary, forever=forever, user=user, retry_of=retry_of, meta=meta or {}),
            after=after,
        )

    def add_record(self, job: Job, *, imported: tuple[str, str] | None = None) -> Job:
        """Insert a job as it is (an imported one: any status, its own times
        and outputs); a new id and sequence number are given. A job that is
        not replayable is never stored queued (it is stored cancelled).
        ``imported``: the ``(source, source_id)`` it came from, recorded in
        the same transaction (a job stored without it would be imported again)."""

        return self._insert_job(job, imported=imported)

    def add_many(self, job: Job, repeat: int) -> list[Job]:
        """``repeat`` copies of ``job`` in one transaction: either all queue or
        none does (a repeat submission is never committed halfway)."""

        with self._tx() as db:
            return [self._insert_row(db, job) for _ in range(repeat)]

    def _tail_position(self, seq: int, priority: int) -> float:
        """The position of a job added at the end of its priority group: its
        sequence number, or past the last queued job when moves put that one
        further (a job moved to the end gets the last position + 1, which can
        exceed the sequence numbers of jobs submitted after it)."""

        last = self._db.execute("SELECT MAX(position) FROM jobs WHERE status = ? AND priority = ? AND seq != ?", (QUEUED, priority, seq)).fetchone()[0]
        return float(seq) if last is None else max(float(seq), last + 1.0)

    def get(self, job_id: str) -> Job | None:
        jobs = self._fetch(f"SELECT {_COLUMNS} FROM jobs WHERE id = ?", (job_id,))
        return jobs[0] if jobs else None

    def queued(self) -> list[Job]:
        """Queued jobs in run order."""

        return self._fetch(f"SELECT {_COLUMNS} FROM jobs WHERE status = ? ORDER BY {_QUEUE_ORDER}", (QUEUED,))

    def count(self, status: str = QUEUED) -> int:
        return int(self._scalar("SELECT COUNT(*) FROM jobs WHERE status = ?", (status,), 0))

    def claim_next(self) -> Job | None:
        """Mark the first queued job running and return it. A queued job
        that is not replayable (none should be: :meth:`add_record` stores
        them cancelled) is cancelled on the way, so the queue never counts
        a job it will not run."""

        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET status = ?, finished = ?, error = COALESCE(error, ?) WHERE status = ? AND replayable = 0",
                (CANCELLED, time.time(), NOT_REPLAYABLE, QUEUED),
            )
            row = db.execute(f"SELECT id FROM jobs WHERE status = ? ORDER BY {_QUEUE_ORDER} LIMIT 1", (QUEUED,)).fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status = ?, started = ? WHERE id = ?", (RUNNING, time.time(), row[0]))
            return self.get(row[0])

    def finish(self, job_id: str, status: str, *, outputs: list[dict] | None = None, infotext: str | None = None, error: str | None = None, errors: list[dict] | None = None, warnings: list[dict] | None = None) -> Job | None:
        """``warnings``: what went wrong without failing the job (``meta["warnings"]``)."""

        if status not in FINISHED:
            raise ValueError(f"not a final status: {status}")
        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET status = ?, finished = ?, outputs = ?, infotext = ?, error = ?, errors = ? WHERE id = ?",
                (status, time.time(), json.dumps(outputs or []), infotext, error, json.dumps(errors) if errors else None, job_id),
            )
            if warnings:
                row = db.execute("SELECT meta FROM jobs WHERE id = ?", (job_id,)).fetchone()
                meta = json.loads(row[0]) if row and row[0] else {}
                db.execute("UPDATE jobs SET meta = ? WHERE id = ?", (json.dumps({**meta, "warnings": warnings}), job_id))
        return self.get(job_id)

    def cancel_queued(self, job_id: str) -> bool:
        return self._exec("UPDATE jobs SET status = ?, finished = ? WHERE id = ? AND status = ?", (CANCELLED, time.time(), job_id, QUEUED)) > 0

    def delete(self, job_id: str) -> bool:
        return self._exec("DELETE FROM jobs WHERE id = ? AND status != ?", (job_id, RUNNING)) > 0

    def update(self, job_id: str, *, priority: int | None = None, forever: bool | None = None) -> Job | None:
        sets, args = build_updates(
            (
                ("priority", int(priority) if priority is not None else ...),
                ("forever", int(forever) if forever is not None else ...),
            )
        )
        if sets:
            self._exec(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", (*args, job_id))
        return self.get(job_id)

    def _requeue(self, job: Job, *, forever: bool, meta: dict | None) -> Job:
        return self.add(
            job.tab,
            job.core,
            job.scripts,
            priority=job.priority,
            layout_hash=job.layout_hash,
            schema_version=job.schema_version,
            summary=job.summary,
            forever=forever,
            user=job.user,
            retry_of=job.id,
            meta=meta,
        )

    def requeue_forever(self, job_id: str) -> Job | None:
        """Queue a copy of ``job_id`` if it is still marked generate-forever
        (atomic with :meth:`clear_forever`)."""

        with self._lock:
            job = self.get(job_id)
            if job is None or not job.forever:
                return None
            meta = {key: job.meta[key] for key in ("upscale_from", "mlx_model") if job.meta.get(key)}
            return self._requeue(job, forever=True, meta=meta or None)

    def requeue_failed(self, job: Job, meta: dict) -> Job:
        """Queue a failed ``job`` again, marked generate-forever only if it
        still is (atomic with :meth:`clear_forever`: a stop while it ran holds)."""

        with self._lock:
            current = self.get(job.id)
            return self._requeue(job, forever=bool(current and current.forever), meta=meta)

    def clear_forever(self) -> int:
        return self._exec("UPDATE jobs SET forever = 0 WHERE forever = 1")

    def reorder(self, ids: list[str]) -> None:
        """Reorder selected queued jobs within the slots they already occupy in each priority."""

        ids = list(dict.fromkeys(ids))[:MAX_REORDER]
        if not ids:
            return
        with self._tx() as db:
            rows = db.execute(f"SELECT id, priority, position FROM jobs WHERE status = ? AND id IN ({placeholders(len(ids))}) ORDER BY position DESC", (QUEUED, *ids))
            priorities: dict[str, int] = {}
            positions: dict[int, list[float]] = {}
            for job_id, priority, position in rows:
                priorities[job_id] = priority
                positions.setdefault(priority, []).append(position)
            db.executemany(
                "UPDATE jobs SET position = ? WHERE id = ?",
                [(positions[priorities[job_id]].pop(), job_id) for job_id in ids if job_id in priorities],
            )

    def move(self, job_id: str, *, after: str | None = None, before: str | None = None, priority: int | None = None) -> bool:
        """Move a queued job right after the queued job ``after`` (else right
        before ``before``) of its priority group, given the new ``priority``
        first. Neighbours that are not queued in that group are ignored (they
        started meanwhile); with neither, only the priority changes. False
        when ``job_id`` is not queued."""

        with self._tx() as db:
            row = db.execute("SELECT priority FROM jobs WHERE id = ? AND status = ?", (job_id, QUEUED)).fetchone()
            if row is None:
                return False
            group = row[0] if priority is None else int(priority)
            if priority is not None:
                db.execute("UPDATE jobs SET priority = ? WHERE id = ?", (group, job_id))
            self._place(job_id, group, after, before)
            return True

    def _place(self, job_id: str, group: int, after: str | None, before: str | None) -> None:
        spot = place_between(
            self._db,
            "jobs",
            id_val=job_id,
            scope_sql="status = ? AND priority = ?",
            scope_args=(QUEUED, group),
            renumber_sql=f"SELECT id FROM jobs WHERE status = ? ORDER BY {_QUEUE_ORDER}",
            renumber_args=(QUEUED,),
            after=after,
            before=before,
        )
        if spot is not None:
            self._db.execute("UPDATE jobs SET position = ? WHERE id = ?", (spot, job_id))

    def history(self, *, cursor: str | None = None, limit: int = 50, status: str | None = None, query: str | None = None, starred: bool | None = None, tab: str | None = None) -> tuple[list[Job], str | None, int]:
        """Newest first (by submission time): ``(jobs, next_cursor, total)``."""

        where, args = ["1"], []
        if status:
            wanted = [item for item in status.split(",") if item in STATUSES]
            where.append(f"status IN ({placeholders(len(wanted))})" if wanted else "0")
            args += wanted
        for pattern, encoded in zip(like_terms(query), like_terms(_json_text(query)), strict=True):
            where.append("(summary LIKE ? ESCAPE '\\' OR infotext LIKE ? ESCAPE '\\' OR core LIKE ? ESCAPE '\\' OR meta LIKE ? ESCAPE '\\')")
            args += [pattern] * 4
            if encoded != pattern:
                where[-1] = where[-1][:-1] + " OR core LIKE ? ESCAPE '\\' OR meta LIKE ? ESCAPE '\\')"
                args += [encoded] * 2
        if starred is not None:
            where.append("starred = ?")
            args.append(int(starred))
        if tab:
            where.append("tab = ?")
            args.append(tab)
        filters = " AND ".join(where)
        rows, next_cursor, total = self._page_created(
            "jobs",
            _COLUMNS,
            filters,
            args,
            cursor=cursor,
            limit=limit,
            key_col="seq",
            key_type=int,
            created_index=10,
            key_index=1,
            page_where_sql=filters.replace("status IN (", "+status IN (", 1),
            repr_created=True,
        )
        return [_job(row) for row in rows], next_cursor, total

    def set_starred(self, ids: list[str], starred: bool) -> int:
        ids = list(dict.fromkeys(ids))[:MAX_REORDER]
        return self._exec(f"UPDATE jobs SET starred = ? WHERE id IN ({placeholders(len(ids))})", (int(starred), *ids)) if ids else 0

    def starred_output_ids(self) -> set[str]:
        """The output file ids of the starred jobs (kept, saved or not, by the
        unsaved-output clean-up)."""

        return parse_json_ids(self._all("SELECT outputs FROM jobs WHERE starred = 1"), field="id")

    def update_params(self, job_id: str, core: dict, scripts: dict, *, layout_hash: str, schema_version: int, summary: str) -> Job | None:
        """Replace a queued job's parameters; None when it is not queued (any more)."""

        changed = self._exec(
            "UPDATE jobs SET core = ?, scripts = ?, layout_hash = ?, schema_version = ?, summary = ? WHERE id = ? AND status = ?",
            (json.dumps(core), json.dumps(scripts), layout_hash, schema_version, summary, job_id, QUEUED),
        )
        return self.get(job_id) if changed else None

    def clear_finished(self, *, keep_starred: bool = True, before: float | None = None) -> int:
        """Delete finished jobs (but the starred ones, with ``keep_starred``;
        with ``before``, only those that finished before that time)."""

        args: list[Any] = sorted(FINISHED)
        sql = f"DELETE FROM jobs WHERE status IN ({placeholders(len(FINISHED))})" + (" AND starred = 0" if keep_starred else "")
        if before is not None:
            sql += " AND COALESCE(finished, created) < ?"
            args.append(before)
        return self._exec(sql, args)

    def imported_job(self, source: str, source_id: str) -> str | None:
        """The job an importer made of ``source_id`` (while it exists)."""

        return self._scalar("SELECT imports.job_id FROM imports JOIN jobs ON jobs.id = imports.job_id WHERE source = ? AND source_id = ?", (source, source_id))

    def recover(self) -> int:
        """Mark jobs left running by a previous process interrupted."""

        return self._exec("UPDATE jobs SET status = ?, finished = ?, error = ? WHERE status = ?", (INTERRUPTED, time.time(), SERVER_STOPPED, RUNNING))

    def referenced_strings(self) -> set[str]:
        """Every string value in the queued jobs' parameters, the unfinished
        pipelines' stages and the saved pipeline templates (upload ids still
        needed)."""

        found: set[str] = set()
        for job in self._fetch(f"SELECT {_COLUMNS} FROM jobs WHERE status IN (?, ?)", (QUEUED, RUNNING)):
            found.update(walk_strings((job.core, job.scripts, job.meta.get("upscale_from"))))
        rows = self._all("SELECT sr.core, sr.scripts, sr.config, sr.output_file_ids FROM stage_runs sr JOIN chains c ON c.id = sr.chain_id WHERE c.status IN ('queued', 'running', 'paused')") + self._all("SELECT stages FROM chain_templates")
        for row in rows:
            for raw in row:
                try:
                    found.update(walk_strings(json.loads(raw)))
                except Exception:
                    pass
        return found

    def find_chain_stage_job(self, chain_id: str, stage_index: int, *, stage_started: float | None = None) -> Job | None:
        """Return the newest job matching ``(chain_id, stage_index)`` (and ``stage_started`` when given)."""

        pattern = f"%{json.dumps(chain_id)}%"
        for job in self._fetch(f"SELECT {_COLUMNS} FROM jobs WHERE meta LIKE ? ORDER BY seq DESC", (pattern,)):
            if job.meta.get("chain_id") != chain_id or job.meta.get("stage_index") != stage_index:
                continue
            if stage_started is not None and job.meta.get("stage_started") != stage_started:
                continue
            return job
        return None
