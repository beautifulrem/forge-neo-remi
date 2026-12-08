"""Per-user JSON state of the bundled Anima extensions (templates, panel values).

It lives under ``<data dir>/extension-data/<extension>/``, like the other
bundled extensions' state, instead of inside the (possibly read-only, git
tracked) install tree.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import tempfile  # noqa: F401 -- monkeypatched by descriptor-leak tests
import threading
from pathlib import Path

from modules import paths_internal

logger = logging.getLogger(__name__)

# One lock per data file, so concurrent edits (two UI requests, the API) of the
# same file apply one after the other instead of the last write dropping the other
_EDIT_LOCKS: dict[str, threading.Lock] = {}
_EDIT_LOCKS_GUARD = threading.Lock()


def _edit_lock(path: Path) -> threading.Lock:
    key = os.path.abspath(path)
    with _EDIT_LOCKS_GUARD:
        return _EDIT_LOCKS.setdefault(key, threading.Lock())


class UnreadableDataFile(ValueError):
    """The file exists but is not a JSON object; it must not be overwritten."""


class TemplateRefused(Exception):
    """A refused template edit; the store is left as it was."""


def data_file(extension: str, filename: str, *, seed=None) -> Path:
    """``<data dir>/extension-data/<extension>/<filename>``. If it does not exist
    yet, ``seed`` (a default shipped with the extension, or the file an older
    version kept in its own folder) is copied there first, atomically and
    under the file's edit lock: a concurrent edit is never overwritten."""

    path = Path(paths_internal.data_path) / "extension-data" / extension / filename
    if seed is not None:
        migrate_legacy_file(seed, path)
    return path


def migrate_legacy_file(legacy, target, *, mode: int | None = None) -> bool:
    """Copy ``legacy`` to ``target`` atomically if ``target`` does not exist yet.
    Returns True if a file was migrated, False otherwise."""

    legacy_path, target_path = Path(legacy), Path(target)
    if target_path.exists() or not legacy_path.is_file():
        return False
    with _edit_lock(target_path):
        if not target_path.exists():
            _copy_atomic(legacy_path, target_path, mode=mode)
            return True
    return False


def _process_umask() -> int:
    """The process umask. It can only be read by setting it, so this is done
    once, at import, before worker threads create files."""

    current = os.umask(0o022)
    os.umask(current)
    return current


_UMASK = _process_umask()


def new_file_mode() -> int:
    """The permissions a plain ``open(path, "w")`` gives a new file."""

    return 0o666 & ~_UMASK


def atomic_replace(path, write, *, mode: int | None = None) -> None:
    """Replace ``path`` with what ``write(handle)`` writes to a binary handle
    of a temporary file next to it, so that ``path`` is always either the old
    or the new complete file. The temporary file is removed when anything
    raises (Ctrl+C included).

    The new file gets ``mode`` if given, else the replaced file's permissions,
    else those of a plain new file (:func:`new_file_mode`)."""

    from remi.sqlite_util import replacing

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode is None:
        try:
            mode = os.stat(path).st_mode & 0o777
        except OSError:
            mode = new_file_mode()
    with replacing(path, fsync=True, mode=0o600, chmod_mode=mode) as handle:
        write(handle)


def _copy_atomic(source, path: Path, *, mode: int | None = None) -> None:
    def copy(handle):
        with open(source, "rb") as original:
            shutil.copyfileobj(original, handle)

    atomic_replace(path, copy, mode=mode)


def read_json_object(path) -> dict:
    """The JSON object in ``path``, ``{}`` when the file is missing.

    A file that cannot be parsed raises UnreadableDataFile instead of reading
    as ``{}``: a later read-modify-write would otherwise replace it with just
    the one new entry."""

    path = Path(path)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise UnreadableDataFile(f"{path} cannot be read: {error}") from error
    if not isinstance(data, dict):
        raise UnreadableDataFile(f"{path} does not hold a JSON object")
    return data


def write_json_atomic(path, data, *, mode: int | None = None) -> None:
    """Write ``data`` as JSON with :func:`atomic_replace`."""

    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_replace(path, lambda handle: handle.write(payload), mode=mode)


def edit_json_object(
    path,
    change,
    *,
    default_on_unreadable: bool = False,
    mode: int | None = None,
    fallback_path=None,
):
    """Apply ``change(data)`` under ``path``'s per-file lock and write back
    atomically when mutated (unless ``change`` returns ``False``).

    An unreadable file raises :class:`UnreadableDataFile` unless
    ``default_on_unreadable`` is true. If ``path`` does not exist yet and
    ``fallback_path`` does, ``fallback_path`` seeds the initial dict."""

    target = Path(path)
    with _edit_lock(target):
        read_path = target if target.exists() or fallback_path is None else Path(fallback_path)
        try:
            data = read_json_object(read_path)
        except UnreadableDataFile:
            if not default_on_unreadable:
                raise
            data = {}
        before = copy.deepcopy(data)
        result = change(data)
        if result is not False and (data != before or not target.exists()):
            write_json_atomic(target, data, mode=mode)
    return result


class TemplateStore:
    """An extension's saved templates: one JSON object of ``name: template``
    in ``data_file(extension, filename, seed=seed)``."""

    def __init__(self, extension: str, filename: str, *, seed=None):
        self.extension = extension
        self.filename = filename
        self.seed = seed

    def path(self) -> Path:
        return data_file(self.extension, self.filename, seed=self.seed)

    def load(self) -> dict:
        """The templates for display; an unreadable file reads as ``{}`` and is left alone."""

        try:
            return read_json_object(self.path())
        except UnreadableDataFile:
            logger.exception("Failed to read the %s templates", self.extension)
            return {}

    def edit(self, change):
        """Apply ``change(templates)`` to the templates on disk, write them back
        atomically if it changed them, and return its result. Edits of the same
        file are serialised. An unreadable file raises UnreadableDataFile and is
        never overwritten."""

        return edit_json_object(self.path(), change)

    def apply(self, change, on_unreadable):
        """Run ``change(data)`` via :meth:`edit`, converting ``UnreadableDataFile``
        and :class:`TemplateRefused` into ``(value, status, ok)``."""

        try:
            value, status = self.edit(change)
        except UnreadableDataFile as error:
            return None, on_unreadable(error), False
        except TemplateRefused as refused:
            return refused.args[1] if len(refused.args) > 1 else None, refused.args[0], False
        return value, status, True


def resolve_template_name(value, choices, renamed: tuple[str, str] | None = None):
    """Keep ``value`` if still in ``choices``, follow ``renamed=(old, new)``, or fall back to ``choices[0]`` / ``None``."""
    name = str(value or "").strip() if value is not None else ""
    if value in choices:
        return value
    if name in choices:
        return name
    if renamed is not None and value == renamed[0] and renamed[1] in choices:
        return renamed[1]
    return choices[0] if choices else None
