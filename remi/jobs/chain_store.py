"""Data models, stage hashing, JSON serialization, and SQLite persistence for job chains."""

from __future__ import annotations

import contextlib
import hashlib
import json
import secrets
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from remi.files import FileStore, close_db, connect, decode_created_cursor, encode_cursor, transaction
from remi.jobs.queue import JobError
from remi.jobs.store import CHAIN_SCHEMA, JobStore
from remi.setting_values import first_non_finite
from remi.ui.sentence import Sentence

STAGE_KINDS = ("prompt_upsample", "generate", "refine", "finish")
DEFAULT_STAGE_TABS = {
    "prompt_upsample": "prompt_upsample",
    "generate": "txt2img",
    "refine": "img2img",
    "finish": "extras",
}
CHAIN_STATUSES = ("queued", "running", "paused", "completed", "failed", "cancelled")
STAGE_STATUSES = ("pending", "running", "cached", "completed", "failed", "skipped", "cancelled")
TERMINAL_CHAIN_STATUSES = ("completed", "failed", "cancelled")
MAX_STAGES = 8
MAX_STAGE_CACHE_ENTRIES = 2000
STAGE_HASH_VERSION = 3
"""Bumped when the hash inputs change, so entries keyed the old way never hit."""
SEEDED_TABS = ("txt2img", "img2img")
"""Tabs whose output depends on the seed (``extras`` and prompt upsampling do not)."""


class ChainError(JobError):
    """A chain validation or state error with an HTTP status code."""


@dataclass
class StageSpec:
    kind: str
    name: str = ""
    enabled: bool = True
    tab: str = ""
    core: dict[str, Any] = field(default_factory=dict)
    scripts: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    index: int = 0

    def __post_init__(self) -> None:
        if self.kind not in STAGE_KINDS:
            raise ChainError(Sentence("stage kind must be one of {{kinds}}", kinds=", ".join(STAGE_KINDS)), status=422)
        if not self.tab:
            self.tab = DEFAULT_STAGE_TABS[self.kind]
        if not self.name:
            self.name = self.kind.replace("_", " ").title()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "name": self.name,
            "enabled": self.enabled,
            "tab": self.tab,
            "core": dict(self.core),
            "scripts": {k: dict(v) if isinstance(v, Mapping) else v for k, v in self.scripts.items()},
            "config": dict(self.config),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], index: int = 0) -> StageSpec:
        kind = str(data.get("kind") or "")
        raw_index = data.get("index")
        return cls(
            index=index if raw_index is None else int(raw_index),
            kind=kind,
            name=str(data.get("name") or ""),
            enabled=bool(data.get("enabled", True)),
            tab=str(data.get("tab") or ""),
            core=dict(data.get("core") or {}),
            scripts=dict(data.get("scripts") or {}),
            config=dict(data.get("config") or {}),
        )


@dataclass
class StageRun:
    chain_id: str
    index: int
    kind: str
    name: str
    enabled: bool
    tab: str
    core: dict[str, Any] = field(default_factory=dict)
    scripts: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    stage_hash: str | None = None
    cached: bool = False
    job_id: str | None = None
    output_file_ids: list[str] = field(default_factory=list)
    output_prompt: str | None = None
    infotext: str | None = None
    error: str | None = None
    started: float | None = None
    finished: float | None = None

    def to_spec(self) -> StageSpec:
        return StageSpec(
            index=self.index,
            kind=self.kind,
            name=self.name,
            enabled=self.enabled,
            tab=self.tab,
            core=dict(self.core),
            scripts=dict(self.scripts),
            config=dict(self.config),
        )


@dataclass
class JobChain:
    id: str
    name: str
    status: str
    current_stage: int
    stages: list[StageRun] = field(default_factory=list)
    priority: int = 0
    user: str | None = None
    model_fingerprint: str = ""
    error: str | None = None
    created: float = 0.0
    updated: float = 0.0
    started: float | None = None
    finished: float | None = None


@dataclass
class ChainTemplate:
    id: str
    name: str
    description: str = ""
    model_family: str | None = None
    stages: list[StageSpec] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    created: float = 0.0
    updated: float = 0.0


@dataclass(frozen=True)
class CachedStageOutput:
    stage_hash: str
    kind: str
    output_file_ids: tuple[str, ...]
    output_prompt: str | None
    infotext: str | None
    job_id: str | None
    created: float  # stored, or last reused by a pipeline


def check_stages_finite(stages: Sequence[StageSpec]) -> None:
    """Refuse NaN and Infinity in what a chain or template stores (JSON has
    neither: the stored stage would no longer read back as it was sent)."""

    for index, spec in enumerate(stages):
        for part in ("core", "scripts", "config"):
            invalid = first_non_finite(getattr(spec, part), f"stages[{index}].{part}")
            if invalid is not None:
                cur, _ = invalid
                raise ChainError(Sentence("{{path}} must not contain NaN or Infinity", path=cur), status=422)


def _random_seed(value: Any) -> bool:
    if value is None or value == "":
        return True
    try:
        return int(float(value)) == -1
    except (TypeError, ValueError):
        return False


def uses_random_seed(spec: StageSpec) -> bool:
    """Whether the stage draws a new seed each time it runs (``-1`` or no seed
    given, which the form defaults to ``-1``; also a random variation seed
    with a non-zero strength)."""

    if spec.tab not in SEEDED_TABS:
        return False
    seed_values = spec.scripts.get("seed")
    seed_values = seed_values if isinstance(seed_values, Mapping) else {}
    if _random_seed(seed_values.get("seed", spec.core.get("seed"))):
        return True
    try:
        strength = float(seed_values.get("subseed_strength") or 0)
    except (TypeError, ValueError):
        strength = 0.0
    return strength > 0 and _random_seed(seed_values.get("subseed"))


def compute_stage_hash(
    spec: StageSpec,
    *,
    upstream_hash: str = "",
    upstream_outputs: Sequence[str] = (),
    upstream_prompt: str | None = None,
    model_fingerprint: str = "",
    salt: str = "",
) -> str:
    """Deterministic content-addressed hash of a stage's effective inputs
    (``salt``: what else the output depends on, e.g. the chain of a random seed)."""

    payload = {
        "v": STAGE_HASH_VERSION,
        "salt": salt,
        "kind": spec.kind,
        "enabled": bool(spec.enabled),
        "tab": spec.tab,
        "core": spec.core,
        "scripts": spec.scripts,
        "config": spec.config,
        "upstream_hash": upstream_hash,
        "upstream_outputs": list(upstream_outputs),
        "upstream_prompt": upstream_prompt,
        "model_fingerprint": model_fingerprint,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def stage_json(stage: StageRun, iso: Callable[[float | None], str | None]) -> dict[str, Any]:
    return {
        "index": stage.index,
        "kind": stage.kind,
        "name": stage.name,
        "enabled": stage.enabled,
        "tab": stage.tab,
        "core": stage.core,
        "scripts": stage.scripts,
        "config": stage.config,
        "status": stage.status,
        "stage_hash": stage.stage_hash,
        "cached": stage.cached,
        "job_id": stage.job_id,
        "output_file_ids": list(stage.output_file_ids),
        "output_prompt": stage.output_prompt,
        "infotext": stage.infotext,
        "error": stage.error,
        "started_at": iso(stage.started),
        "finished_at": iso(stage.finished),
    }


def chain_json(chain: JobChain, iso: Callable[[float | None], str | None]) -> dict[str, Any]:
    return {
        "id": chain.id,
        "name": chain.name,
        "status": chain.status,
        "current_stage": chain.current_stage,
        "total_stages": len(chain.stages),
        "stages": [stage_json(stage, iso) for stage in chain.stages],
        "created_at": iso(chain.created) or "",
        "updated_at": iso(chain.updated) or "",
        "started_at": iso(chain.started),
        "finished_at": iso(chain.finished),
        "error": chain.error,
    }


def template_json(template: ChainTemplate, iso: Callable[[float | None], str | None]) -> dict[str, Any]:
    return {
        "id": template.id,
        "name": template.name,
        "description": template.description,
        "model_family": template.model_family,
        "stages": [spec.to_dict() for spec in template.stages],
        "tags": list(template.tags),
        "created_at": iso(template.created) or "",
        "updated_at": iso(template.updated) or "",
    }


class ChainStore:
    """SQLite persistence for :class:`JobChain`, :class:`StageRun`, stage cache and templates.

    Accepts either an existing :class:`JobStore` (sharing its connection and lock)
    or a standalone database path (closed explicitly by :meth:`close`).
    """

    def __init__(self, target: JobStore | str | Path) -> None:
        if isinstance(target, JobStore):
            self._db = target._db
            self._lock = target._lock
            self._owns_db = False
            self._finalizer = None
        else:
            self._lock = threading.RLock()
            self._db = connect(Path(target))
            self._owns_db = True
            self._finalizer = weakref.finalize(self, close_db, self._db)
        with self._lock:
            self._db.executescript(CHAIN_SCHEMA)

    def close(self) -> None:
        if self._owns_db:
            with self._lock:
                if self._finalizer is not None:
                    self._finalizer.detach()
                close_db(self._db)

    def __enter__(self) -> ChainStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def _transaction(self) -> Generator[None, None, None]:
        """Several writes that land together or not at all (the connection
        autocommits otherwise)."""

        with self._lock, transaction(self._db, "BEGIN IMMEDIATE"):
            yield

    def _insert_stages(self, chain_id: str, stages: Sequence[StageSpec]) -> None:
        for idx, spec in enumerate(stages):
            self._db.execute(
                """
                INSERT INTO stage_runs (chain_id, stage_index, kind, name, enabled, tab, core, scripts, config, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chain_id,
                    idx,
                    spec.kind,
                    spec.name,
                    int(spec.enabled),
                    spec.tab,
                    json.dumps(spec.core, ensure_ascii=False),
                    json.dumps(spec.scripts, ensure_ascii=False),
                    json.dumps(spec.config, ensure_ascii=False),
                    "pending" if spec.enabled else "skipped",
                ),
            )

    def _load_stages(self, chain_ids: Sequence[str]) -> dict[str, list[StageRun]]:
        """The stages of each chain (one query for a page of chains)."""

        stages: dict[str, list[StageRun]] = {chain_id: [] for chain_id in chain_ids}
        if not stages:
            return stages
        rows = self._db.execute(
            f"""
            SELECT chain_id, stage_index, kind, name, enabled, tab, core, scripts, config,
                   status, stage_hash, cached, job_id, output_file_ids, output_prompt,
                   infotext, error, started, finished
            FROM stage_runs WHERE chain_id IN ({",".join("?" * len(stages))}) ORDER BY chain_id, stage_index ASC
            """,
            list(stages),
        ).fetchall()
        for row in rows:
            stages[row[0]].append(
                StageRun(
                    chain_id=row[0],
                    index=int(row[1]),
                    kind=row[2],
                    name=row[3],
                    enabled=bool(row[4]),
                    tab=row[5],
                    core=json.loads(row[6]),
                    scripts=json.loads(row[7]),
                    config=json.loads(row[8]),
                    status=row[9],
                    stage_hash=row[10],
                    cached=bool(row[11]),
                    job_id=row[12],
                    output_file_ids=json.loads(row[13]),
                    output_prompt=row[14],
                    infotext=row[15],
                    error=row[16],
                    started=row[17],
                    finished=row[18],
                )
            )
        return stages

    def _row_to_chain(self, row: tuple[Any, ...], stages: list[StageRun]) -> JobChain:
        return JobChain(
            id=row[0],
            name=row[1],
            status=row[2],
            current_stage=int(row[3]),
            priority=int(row[4]),
            user=row[5],
            model_fingerprint=row[6],
            error=row[7],
            created=float(row[8]),
            updated=float(row[9]),
            started=row[10],
            finished=row[11],
            stages=stages,
        )

    def create_chain(
        self,
        stages: Sequence[StageSpec],
        *,
        name: str = "",
        priority: int = 0,
        user: str | None = None,
        model_fingerprint: str = "",
        status: str = "queued",
    ) -> JobChain:
        if not stages:
            raise ChainError(Sentence("a chain requires at least one stage"), status=422)
        if len(stages) > MAX_STAGES:
            raise ChainError(Sentence("a chain may have at most {{maximum}} stages", maximum=MAX_STAGES), status=422)
        check_stages_finite(stages)
        chain_id = secrets.token_hex(8)
        now = time.time()
        clean_name = (name or "").strip()[:200] or f"Pipeline {chain_id[:6]}"
        with self._transaction():
            self._db.execute(
                """
                INSERT INTO chains (id, name, status, current_stage, priority, user, model_fingerprint, error, created, updated)
                VALUES (?, ?, ?, 0, ?, ?, ?, NULL, ?, ?)
                """,
                (chain_id, clean_name, status, int(priority), user, model_fingerprint, now, now),
            )
            self._insert_stages(chain_id, stages)
        created = self.get_chain(chain_id)
        assert created is not None
        return created

    def get_chain(self, chain_id: str) -> JobChain | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id, name, status, current_stage, priority, user, model_fingerprint, error, created, updated, started, finished FROM chains WHERE id = ?",
                (chain_id,),
            ).fetchone()
            return self._row_to_chain(row, self._load_stages([chain_id])[chain_id]) if row is not None else None

    def list_chains(self, *, status: str | None = None, cursor: str | None = None, limit: int = 50) -> tuple[list[JobChain], str | None, int]:
        where = ["1=1"]
        args: list[Any] = []
        if status:
            wanted = [item.strip() for item in status.split(",") if item.strip() in CHAIN_STATUSES]
            where.append(f"status IN ({','.join('?' * len(wanted))})" if wanted else "0=1")
            args.extend(wanted)
        filters = " AND ".join(where)
        page_where = filters
        page_args = list(args)
        position = decode_created_cursor(cursor, str)
        if position is not None:
            created, cid = position
            page_where += " AND (created < ? OR (created = ? AND id < ?))"
            page_args.extend([created, created, cid])
        limit = min(max(int(limit), 1), 200)
        with self._lock:
            total = self._db.execute(f"SELECT COUNT(*) FROM chains WHERE {filters}", args).fetchone()[0]
            rows = self._db.execute(
                f"SELECT id, name, status, current_stage, priority, user, model_fingerprint, error, created, updated, started, finished FROM chains WHERE {page_where} ORDER BY created DESC, id DESC LIMIT ?",
                [*page_args, limit + 1],
            ).fetchall()
            stages = self._load_stages([row[0] for row in rows[:limit]])
            items = [self._row_to_chain(row, stages[row[0]]) for row in rows[:limit]]
        next_cursor = encode_cursor(repr(items[-1].created), items[-1].id) if len(rows) > limit and items else None
        return items, next_cursor, int(total)

    def update_chain(
        self,
        chain_id: str,
        *,
        status: str | None = None,
        current_stage: int | None = None,
        model_fingerprint: str | None = None,
        error: Any = ...,
        started: Any = ...,
        finished: Any = ...,
    ) -> JobChain | None:
        sets = ["updated = ?"]
        args: list[Any] = [time.time()]
        updates = (
            ("status", status if status is not None else ...),
            ("current_stage", int(current_stage) if current_stage is not None else ...),
            ("model_fingerprint", model_fingerprint if model_fingerprint is not None else ...),
            ("error", error),
            ("started", started),
            ("finished", finished),
        )
        for col, value in updates:
            if value is not ...:
                sets.append(f"{col} = ?")
                args.append(value)
        args.append(chain_id)
        with self._lock:
            self._db.execute(f"UPDATE chains SET {', '.join(sets)} WHERE id = ?", args)
        return self.get_chain(chain_id)

    def replace_stages(self, chain_id: str, stages: Sequence[StageSpec]) -> None:
        if not stages or len(stages) > MAX_STAGES:
            raise ChainError(Sentence("stages count must be between 1 and {{maximum}}", maximum=MAX_STAGES), status=422)
        check_stages_finite(stages)
        with self._transaction():
            self._db.execute("DELETE FROM stage_runs WHERE chain_id = ?", (chain_id,))
            self._insert_stages(chain_id, stages)

    def reset_stages(self, chain_id: str) -> None:
        """Every stage back to pending (skipped when disabled), results cleared."""

        with self._transaction():
            self._db.execute(
                """
                UPDATE stage_runs SET status = CASE WHEN enabled THEN 'pending' ELSE 'skipped' END,
                    stage_hash = NULL, cached = 0, job_id = NULL, output_file_ids = '[]', output_prompt = NULL,
                    infotext = NULL, error = NULL, started = NULL, finished = NULL
                WHERE chain_id = ?
                """,
                (chain_id,),
            )
            self._db.execute("UPDATE chains SET updated = ? WHERE id = ?", (time.time(), chain_id))

    def get_forced(self, chain_id: str) -> set[int]:
        """Stages a re-run must execute even when their output is cached."""

        with self._lock:
            row = self._db.execute("SELECT stages FROM chain_force WHERE chain_id = ?", (chain_id,)).fetchone()
        return {int(i) for i in json.loads(row[0])} if row else set()

    def set_forced(self, chain_id: str, stages: set[int]) -> None:
        with self._lock:
            if stages:
                self._db.execute(
                    "INSERT INTO chain_force (chain_id, stages) VALUES (?, ?) ON CONFLICT(chain_id) DO UPDATE SET stages = excluded.stages",
                    (chain_id, json.dumps(sorted(stages))),
                )
            else:
                self._db.execute("DELETE FROM chain_force WHERE chain_id = ?", (chain_id,))

    def update_stage(
        self,
        chain_id: str,
        stage_index: int,
        *,
        status: str | None = None,
        stage_hash: Any = ...,
        cached: bool | None = None,
        job_id: Any = ...,
        output_file_ids: Sequence[str] | None = None,
        output_prompt: Any = ...,
        infotext: Any = ...,
        error: Any = ...,
        started: Any = ...,
        finished: Any = ...,
    ) -> None:
        sets: list[str] = []
        args: list[Any] = []
        updates = (
            ("status", status if status is not None else ...),
            ("stage_hash", stage_hash),
            ("cached", int(cached) if cached is not None else ...),
            ("job_id", job_id),
            ("output_file_ids", json.dumps(list(output_file_ids), ensure_ascii=False) if output_file_ids is not None else ...),
            ("output_prompt", output_prompt),
            ("infotext", infotext),
            ("error", error),
            ("started", started),
            ("finished", finished),
        )
        for col, value in updates:
            if value is not ...:
                sets.append(f"{col} = ?")
                args.append(value)
        if not sets:
            return
        args.extend([chain_id, int(stage_index)])
        with self._transaction():
            self._db.execute(f"UPDATE stage_runs SET {', '.join(sets)} WHERE chain_id = ? AND stage_index = ?", args)
            self._db.execute("UPDATE chains SET updated = ? WHERE id = ?", (time.time(), chain_id))

    def find_stage_by_job(self, job_id: str) -> tuple[str, int] | None:
        with self._lock:
            row = self._db.execute("SELECT chain_id, stage_index FROM stage_runs WHERE job_id = ?", (job_id,)).fetchone()
        return (row[0], int(row[1])) if row is not None else None

    def delete_chain(self, chain_id: str) -> bool:
        with self._transaction():
            self._db.execute("DELETE FROM stage_runs WHERE chain_id = ?", (chain_id,))
            self._db.execute("DELETE FROM chain_force WHERE chain_id = ?", (chain_id,))
            return self._db.execute("DELETE FROM chains WHERE id = ?", (chain_id,)).rowcount > 0

    # region Stage cache

    def get_cached(self, stage_hash: str) -> CachedStageOutput | None:
        with self._lock:
            row = self._db.execute(
                "SELECT stage_hash, kind, output_file_ids, output_prompt, infotext, job_id, created FROM stage_cache WHERE stage_hash = ?",
                (stage_hash,),
            ).fetchone()
        if row is None:
            return None
        return CachedStageOutput(
            stage_hash=row[0],
            kind=row[1],
            output_file_ids=tuple(json.loads(row[2])),
            output_prompt=row[3],
            infotext=row[4],
            job_id=row[5],
            created=float(row[6]),
        )

    def cached_file_ids(self) -> set[str]:
        """Output file ids currently referenced by ``stage_cache`` entries."""

        with self._lock:
            rows = self._db.execute("SELECT output_file_ids FROM stage_cache").fetchall()
        found: set[str] = set()
        for (raw,) in rows:
            try:
                ids = json.loads(raw or "[]")
            except ValueError:
                continue
            if isinstance(ids, list):
                for fid in ids:
                    if isinstance(fid, str) and fid:
                        found.add(fid)
        return found

    def put_cached(
        self,
        stage_hash: str,
        kind: str,
        *,
        output_file_ids: Sequence[str] = (),
        output_prompt: str | None = None,
        infotext: str | None = None,
        job_id: str | None = None,
        max_entries: int = MAX_STAGE_CACHE_ENTRIES,
    ) -> None:
        with self._transaction():
            self._db.execute(
                """
                INSERT OR REPLACE INTO stage_cache (stage_hash, kind, output_file_ids, output_prompt, infotext, job_id, created)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (stage_hash, kind, json.dumps(list(output_file_ids), ensure_ascii=False), output_prompt, infotext, job_id, time.time()),
            )
            if max_entries > 0:
                self._db.execute(
                    "DELETE FROM stage_cache WHERE stage_hash NOT IN (SELECT stage_hash FROM stage_cache ORDER BY created DESC LIMIT ?)",
                    (int(max_entries),),
                )

    def touch_cached(self, stage_hash: str, when: float) -> None:
        """A pipeline reused this entry at ``when``: its ``created`` is the
        last use from now on, so :meth:`prune_cache` keeps the entries in use."""

        with self._lock:
            self._db.execute("UPDATE stage_cache SET created = ? WHERE stage_hash = ?", (when, stage_hash))

    def prune_cache(
        self,
        older_than: float,
        *,
        max_entries: int = MAX_STAGE_CACHE_ENTRIES,
        files: FileStore | None = None,
    ) -> int:
        """Forget cached stage outputs older than ``older_than``, cap entries at
        ``max_entries``, and (when ``files`` is given) drop entries whose outputs
        were deleted from disk/index."""

        with self._transaction():
            removed = self._db.execute("DELETE FROM stage_cache WHERE created < ?", (older_than,)).rowcount
            if max_entries > 0:
                removed += self._db.execute(
                    "DELETE FROM stage_cache WHERE stage_hash NOT IN (SELECT stage_hash FROM stage_cache ORDER BY created DESC LIMIT ?)",
                    (int(max_entries),),
                ).rowcount
            if files is not None:
                rows = self._db.execute("SELECT stage_hash, kind, output_file_ids FROM stage_cache WHERE kind != 'prompt_upsample'").fetchall()
                dead: list[tuple[str]] = []
                all_ids: list[str] = []
                parsed: list[tuple[str, list[str]]] = []
                for stage_hash, _kind, raw_ids in rows:
                    try:
                        ids = json.loads(raw_ids or "[]")
                    except ValueError:
                        dead.append((stage_hash,))
                        continue
                    if not isinstance(ids, list) or not ids:
                        dead.append((stage_hash,))
                        continue
                    str_ids = [fid for fid in ids if isinstance(fid, str)]
                    if len(str_ids) != len(ids):
                        dead.append((stage_hash,))
                        continue
                    parsed.append((stage_hash, str_ids))
                    all_ids.extend(str_ids)
                present = files.get_many(all_ids) if all_ids else {}
                for stage_hash, str_ids in parsed:
                    if not all(fid in present for fid in str_ids):
                        dead.append((stage_hash,))
                if dead:
                    removed += self._db.executemany("DELETE FROM stage_cache WHERE stage_hash = ?", dead).rowcount
        return removed

    # endregion

    # region Chain templates

    def _row_to_template(self, row: tuple[Any, ...]) -> ChainTemplate:
        raw_stages = json.loads(row[4])
        stages = [StageSpec.from_mapping(item, idx) for idx, item in enumerate(raw_stages)]
        return ChainTemplate(
            id=row[0],
            name=row[1],
            description=row[2],
            model_family=row[3],
            stages=stages,
            tags=json.loads(row[5]),
            created=float(row[6]),
            updated=float(row[7]),
        )

    def list_templates(self) -> list[ChainTemplate]:
        with self._lock:
            rows = self._db.execute("SELECT id, name, description, model_family, stages, tags, created, updated FROM chain_templates ORDER BY updated DESC, name ASC").fetchall()
        return [self._row_to_template(row) for row in rows]

    def get_template(self, template_id: str) -> ChainTemplate | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id, name, description, model_family, stages, tags, created, updated FROM chain_templates WHERE id = ?",
                (template_id,),
            ).fetchone()
        return self._row_to_template(row) if row is not None else None

    def create_template(
        self,
        name: str,
        stages: Sequence[StageSpec],
        *,
        description: str = "",
        model_family: str | None = None,
        tags: Sequence[str] = (),
    ) -> ChainTemplate:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ChainError(Sentence("template name is required"), status=422)
        if not stages or len(stages) > MAX_STAGES:
            raise ChainError(Sentence("template must contain 1..{{maximum}} stages", maximum=MAX_STAGES), status=422)
        check_stages_finite(stages)
        template_id = secrets.token_hex(8)
        now = time.time()
        clean_tags = list(dict.fromkeys(str(t).strip() for t in tags if str(t).strip()))
        with self._lock:
            try:
                self._db.execute(
                    """
                    INSERT INTO chain_templates (id, name, description, model_family, stages, tags, created, updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        template_id,
                        clean_name[:200],
                        (description or "").strip()[:2000],
                        model_family.strip() if isinstance(model_family, str) and model_family.strip() else None,
                        json.dumps([spec.to_dict() for spec in stages], ensure_ascii=False),
                        json.dumps(clean_tags, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise ChainError(Sentence("a chain template named {{name}} already exists", name=repr(clean_name)), status=409) from error
        tmpl = self.get_template(template_id)
        assert tmpl is not None
        return tmpl

    def delete_template(self, template_id: str) -> bool:
        with self._lock:
            return self._db.execute("DELETE FROM chain_templates WHERE id = ?", (template_id,)).rowcount > 0

    # endregion


__all__ = [
    "CHAIN_STATUSES",
    "DEFAULT_STAGE_TABS",
    "MAX_STAGES",
    "MAX_STAGE_CACHE_ENTRIES",
    "SEEDED_TABS",
    "STAGE_HASH_VERSION",
    "STAGE_KINDS",
    "STAGE_STATUSES",
    "TERMINAL_CHAIN_STATUSES",
    "CachedStageOutput",
    "ChainError",
    "ChainStore",
    "ChainTemplate",
    "JobChain",
    "StageRun",
    "StageSpec",
    "chain_json",
    "check_stages_finite",
    "compute_stage_hash",
    "stage_json",
    "template_json",
    "uses_random_seed",
]
