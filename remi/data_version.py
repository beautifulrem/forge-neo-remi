"""Versioned Remi data: the stamp in ``remi-data/``, the snapshot taken before an update or a
rollback changes the data, the data migrations, and restoring a snapshot.

``remi-data/remi-version.json`` records the Remi version (or Nightly build),
release channel, commit, and the data generation (:data:`DATA_GENERATION`) that
last opened the folder. When a different Remi starts on it (an update, a switch
of channel, a rollback), :func:`prepare` first copies the databases and the
settings file into ``remi-data/backups/`` (the newest :data:`KEEP` are kept),
then runs the migrations up to this Remi's generation. A Remi older than the
data's generation refuses to start rather than write into a layout it does not
know: restore the snapshot taken before the update
(``python -m remi.data_version restore NAME``) or start a newer Remi.

The stores still add their own columns as they open (``JobStore._migrate``): an
additive change an older Remi ignores needs no new generation. Raise
:data:`DATA_GENERATION` and add a function to :data:`MIGRATIONS` for one an older
Remi would misread (docs/remi-webui/releasing.md, "Data migrations").

    python -m remi.data_version [--data-dir DIR] list
    python -m remi.data_version [--data-dir DIR] snapshot
    python -m remi.data_version [--data-dir DIR] restore NAME   # with Remi stopped
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from remi.sqlite_util import ensure_columns, replacing
from remi.ui.version import REMI_VERSION

log = logging.getLogger(__name__)

DATA_GENERATION = 2
"""The layout generation of ``remi-data/`` this Remi reads and writes."""


def _to_2(root: Path) -> None:
    # Generation 1 would ignore a queued job's ``mlx_model`` and run it on
    # Forge; generation-1 jobs carry no route override. Upgrade the optional
    # pipeline-cache table in place so generation 2's identity column exists.
    from remi.jobs.store import CACHE_ADDED_COLUMNS

    path = root / "jobs.db"
    if not path.is_file():
        return
    with contextlib.closing(sqlite3.connect(path)) as db, db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='stage_cache'").fetchone():
            ensure_columns(db, "stage_cache", CACHE_ADDED_COLUMNS)


MIGRATIONS: dict[int, Callable[[Path], None]] = {2: _to_2}
"""``{generation: migrate}``: ``migrate(root)`` brings ``remi-data/`` from the generation before
to this one. Each must be safe to run again (an interrupted start runs it again)."""

STAMP = "remi-version.json"
BACKUPS = "backups"
MANIFEST = "snapshot.json"
KEEP = 3
DATABASES = ("jobs.db", "files.db", "recipes.db", "prompt-tools.db")
UNVERSIONED = "unversioned"
"""The version of data written before the stamp existed (generation 1)."""
ALLOW_NEWER_ENV = "REMI_ALLOW_NEWER_DATA"


class NewerDataError(RuntimeError):
    """The data was written by a Remi with a newer data generation."""


@dataclass(frozen=True)
class Stamp:
    version: str
    generation: int
    commit: str | None = None
    channel: str | None = None


def _infer_channel(version: str, channel: str | None) -> str:
    if channel:
        return channel
    return "nightly" if "-nightly." in version else "stable"


def _same_channel(stamp: Stamp, channel: str | None) -> bool:
    if channel is None or channel == "unknown":
        return True
    return _infer_channel(stamp.version, stamp.channel) == channel


def _format_version(version: str, channel: object) -> str:
    return f"{version} ({channel})" if isinstance(channel, str) and channel else version


def read_stamp(root: Path) -> Stamp | None:
    try:
        data = json.loads((root / STAMP).read_text(encoding="utf-8"))
        channel = data.get("channel")
        return Stamp(
            str(data["version"]),
            int(data["generation"]),
            data.get("commit"),
            str(channel) if isinstance(channel, str) and channel else None,
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        log.warning("%s is unreadable; treating the data as unversioned", root / STAMP)
        return None


def write_stamp(root: Path, stamp: Stamp) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps({"version": stamp.version, "generation": stamp.generation, "commit": stamp.commit, "channel": stamp.channel, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2) + "\n").encode("utf-8")
    with replacing(root / STAMP) as handle:
        handle.write(payload)


def _copy_database(source: Path, target: Path) -> None:
    # the stores use WAL: the backup API copies the committed pages, the -wal file included
    with contextlib.closing(sqlite3.connect(source)) as src, contextlib.closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ".-_" else "_" for ch in text)


def snapshot(root: Path, settings_file: Path | None, *, from_stamp: Stamp | None, to_version: str, to_generation: int, to_channel: str | None = None, reason: str = "update") -> Path:
    """Copy the databases and the settings file into ``backups/<time>-<from>-to-<to>/``."""

    from_version = from_stamp.version if from_stamp else UNVERSIONED
    from_channel = from_stamp.channel if from_stamp else None
    if from_stamp is not None and from_channel is None and to_channel is not None:
        from_channel = _infer_channel(from_stamp.version, None)
    same_version_channel_switch = from_version == to_version and from_channel != to_channel
    from_label = f"{from_version}-{from_channel}" if same_version_channel_switch and from_channel else from_version
    to_label = f"{to_version}-{to_channel}" if same_version_channel_switch and to_channel else to_version
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{_safe(from_label)}-to-{_safe(to_label)}"
    target = root / BACKUPS / name
    suffix = 1
    while target.exists():
        suffix += 1
        target = root / BACKUPS / f"{name}-{suffix}"
    target.mkdir(parents=True)
    files = []
    for database in DATABASES:
        if (root / database).is_file():
            _copy_database(root / database, target / database)
            files.append(database)
    if settings_file is not None and settings_file.is_file():
        shutil.copy2(settings_file, target / "config.json")
        files.append("config.json")
    manifest = {
        "reason": reason,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "created_ns": time.time_ns(),
        "from_version": from_version,
        "from_generation": from_stamp.generation if from_stamp else 1,
        "from_commit": from_stamp.commit if from_stamp else None,
        "from_channel": from_channel,
        "to_version": to_version,
        "to_generation": to_generation,
        "to_channel": to_channel,
        "settings_file": str(settings_file) if settings_file else None,
        "files": files,
    }
    (target / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def snapshots(root: Path) -> list[tuple[Path, dict]]:
    """The snapshots with readable manifests, oldest first."""

    found: list[tuple[int, Path, dict]] = []
    for directory in (root / BACKUPS).glob("*"):
        try:
            manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                continue
            if not all(isinstance(manifest.get(key), str) for key in ("from_version", "to_version")):
                continue
            files = manifest.get("files")
            if not isinstance(files, list) or not all(isinstance(name, str) for name in files):
                continue
            created_ns = int(manifest.get("created_ns") or 0)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            continue
        found.append((created_ns, directory, manifest))
    # by creation (names taken within one second do not sort by version)
    found.sort(key=lambda item: (item[0], item[1].name))
    return [(directory, manifest) for _, directory, manifest in found]


def prune(root: Path, keep: int = KEEP) -> list[Path]:
    removed = []
    for directory, _manifest in snapshots(root)[:-keep] if keep > 0 else snapshots(root):
        shutil.rmtree(directory, ignore_errors=True)
        removed.append(directory)
    return removed


def prepare(
    root: str | Path,
    *,
    settings_file: str | Path | None = None,
    version: str = REMI_VERSION,
    generation: int = DATA_GENERATION,
    commit: str | None = None,
    channel: str | None = None,
    migrations: dict[int, Callable[[Path], None]] | None = None,
    allow_newer: bool | None = None,
) -> Path | None:
    """Make ``remi-data/`` ready for this Remi before any store opens it: refuse data of a newer
    generation, snapshot it when another Remi wrote it last, migrate it, stamp it. Returns the
    snapshot taken, if any. Run once, in the main process."""

    root = Path(root)
    settings = Path(settings_file) if settings_file else None
    migrations = MIGRATIONS if migrations is None else migrations
    allow_newer = os.environ.get(ALLOW_NEWER_ENV) == "1" if allow_newer is None else allow_newer
    stamp = read_stamp(root)
    has_data = any((root / database).is_file() for database in DATABASES)
    if stamp is None and not has_data:
        write_stamp(root, Stamp(version, generation, commit, channel))
        return None
    if stamp is not None and stamp.generation > generation and not allow_newer:
        raise NewerDataError(f"{root} was last used by Remi {stamp.version} (data generation {stamp.generation}); this Remi {version} reads generation {generation}. Start Remi {stamp.version} or newer, or restore the snapshot taken before that update: python -m remi.data_version list, then restore NAME (set {ALLOW_NEWER_ENV}=1 to start anyway).")
    if stamp is not None and stamp.version == version and stamp.generation == generation and _same_channel(stamp, channel):
        target_channel = channel if channel is not None else stamp.channel
        if stamp.commit != commit or stamp.channel != target_channel:
            write_stamp(root, Stamp(version, generation, commit, target_channel))
        return None
    taken = snapshot(root, settings, from_stamp=stamp, to_version=version, to_generation=generation, to_channel=channel)
    from_channel = _infer_channel(stamp.version, stamp.channel) if stamp and (stamp.channel or channel is not None) else None
    log.info("Remi data snapshot before %s -> %s: %s", _format_version(stamp.version, from_channel) if stamp else UNVERSIONED, _format_version(version, channel), taken)
    start = stamp.generation if stamp else 1
    for step in range(start + 1, generation + 1):
        if step in migrations:
            log.info("migrating %s to data generation %d", root, step)
            migrations[step](root)
    write_stamp(root, Stamp(version, max(generation, start), commit, channel))
    prune(root)
    return taken


def restore(root: str | Path, name: str, *, settings_file: str | Path | None = None) -> Path:
    """Put a snapshot's databases (and settings file) back, after a snapshot of the current data
    (reason ``restore``). Remi must be stopped. Returns that safety snapshot."""

    root = Path(root)
    source = root / BACKUPS / name
    if source.parent != root / BACKUPS or not (source / MANIFEST).is_file():
        raise FileNotFoundError(f"no snapshot {name!r} in {root / BACKUPS}")
    manifest = json.loads((source / MANIFEST).read_text(encoding="utf-8"))
    settings = Path(settings_file) if settings_file else (Path(manifest["settings_file"]) if manifest.get("settings_file") else None)
    current = read_stamp(root)
    raw_from_channel = manifest.get("from_channel")
    from_channel = str(raw_from_channel) if isinstance(raw_from_channel, str) and raw_from_channel else None
    safety = snapshot(root, settings, from_stamp=current, to_version=manifest["from_version"], to_generation=int(manifest["from_generation"]), to_channel=from_channel, reason="restore")
    for database in manifest["files"]:
        if database == "config.json":
            continue
        for leftover in (root / database, root / f"{database}-wal", root / f"{database}-shm"):
            leftover.unlink(missing_ok=True)
        _copy_database(source / database, root / database)
    if "config.json" in manifest["files"] and settings is not None:
        shutil.copy2(source / "config.json", settings)
    if manifest["from_version"] == UNVERSIONED:
        (root / STAMP).unlink(missing_ok=True)
    else:
        write_stamp(root, Stamp(manifest["from_version"], int(manifest["from_generation"]), manifest.get("from_commit"), from_channel))
    return safety


def _say(text: str, stream=None) -> None:
    (stream or sys.stdout).write(f"{text}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m remi.data_version", description="List, take and restore snapshots of the Remi data (remi-data/).")
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1]), help="the WebUI's --data-dir (default: the installation directory)")
    parser.add_argument("--ui-settings-file", default=None, help="the WebUI's --ui-settings-file (default: <data-dir>/config.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the snapshots, oldest first")
    sub.add_parser("snapshot", help="take a snapshot now")
    restore_parser = sub.add_parser("restore", help="put a snapshot back (stop Remi first)")
    restore_parser.add_argument("name")
    args = parser.parse_args(argv)
    root = Path(args.data_dir) / "remi-data"
    settings = Path(args.ui_settings_file) if args.ui_settings_file else Path(args.data_dir) / "config.json"
    stamp = read_stamp(root)
    if args.command == "list":
        if stamp:
            details = f"{stamp.channel}, data generation {stamp.generation}" if stamp.channel else f"data generation {stamp.generation}"
            _say(f"{root}: Remi {stamp.version} ({details})")
        else:
            _say(f"{root}: unversioned")
        for directory, manifest in snapshots(root):
            src = _format_version(manifest["from_version"], manifest.get("from_channel"))
            dst = _format_version(manifest["to_version"], manifest.get("to_channel"))
            _say(f"  {directory.name}  [{manifest.get('reason', 'update')}] {src} -> {dst}  {', '.join(manifest['files']) or '(empty)'}")
        return 0
    if args.command == "snapshot":
        _say(str(snapshot(root, settings, from_stamp=stamp, to_version=stamp.version if stamp else UNVERSIONED, to_generation=stamp.generation if stamp else 1, to_channel=stamp.channel if stamp else None, reason="manual")))
        return 0
    try:
        safety = restore(root, args.name, settings_file=settings)
    except FileNotFoundError as error:
        _say(str(error), sys.stderr)
        return 1
    _say(f"restored {args.name}; the data it replaced is in {safety}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
