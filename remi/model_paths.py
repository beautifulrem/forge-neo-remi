"""Validated, bounded directory-membership indexes for model-file resolution.

:func:`directory_index` snapshots a root's recursive file membership once and
reuses it while every directory it lists still stats identically — a writer
who adds, removes, or renames anything under a directory changes its
mtime/ctime/inode, so a changed listing is rebuilt instead of trusted. Each
directory is stamped before being scanned and re-stamped after: an unstable
one raises ``OSError``, as does an unreadable one or a symlinked nested
directory (not followed — a root escape would index files outside it).

The cache only holds paths and directory stamps, never file identities:
callers re-stat the files they select on every use. ``NetworkIndex.invalidate``
clears it via :func:`clear_model_paths` whenever a registry refreshes.
"""

from __future__ import annotations

import errno
import os
import stat as statmod
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

_INDEX_MAX = 8
"""Most-recently-used roots kept in memory (LoRA/VAE/module dirs are few)."""

LORA_EXTENSIONS = (".safetensors", ".pt", ".ckpt")
"""Filename endings the LoRA fallback map keeps."""

_lock = threading.RLock()
_indexes: OrderedDict[str, DirectoryIndex] = OrderedDict()
_generation = 0
"""Bumped by :func:`clear_model_paths`; a publish racing a clear is dropped."""


@dataclass(frozen=True)
class DirectoryIndex:
    """One root's membership: every directory's stat stamp, every file path,
    and filename + stem lookups (a name seen twice maps to ``None`` — ambiguous,
    never a presumed first). ``lora_names`` is the same map filtered to
    :data:`LORA_EXTENSIONS` so the LoRA resolver does not rebuild it per call."""

    directories: dict[str, tuple[int, ...]]
    files: tuple[str, ...]
    names: dict[str, str | None]
    lora_names: dict[str, str | None]


def _dir_stamp(path: str) -> tuple[int, ...]:
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, statmod.S_IMODE(st.st_mode))


def _scan(root: str) -> DirectoryIndex:
    files: list[str] = []
    directories: dict[str, tuple[int, ...]] = {}
    stack = [root]
    while stack:
        directory = stack.pop()
        before = _dir_stamp(directory)
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        dirs: list[str] = []
        for entry in entries:
            if entry.is_symlink():
                if entry.is_dir(follow_symlinks=True):
                    raise OSError(errno.ELOOP, "nested directory symlink", entry.path)
                files.append(entry.path)  # a file symlink is a member; realpath resolves it
            elif entry.is_dir(follow_symlinks=False):
                dirs.append(entry.path)
            elif entry.is_file(follow_symlinks=False):
                files.append(entry.path)
        if _dir_stamp(directory) != before:
            raise OSError(errno.EBUSY, "directory changed while scanning", directory)
        directories[directory] = before
        stack.extend(reversed(dirs))  # sorted visits, depth-first
    files.sort()
    names: dict[str, str | None] = {}
    lora_names: dict[str, str | None] = {}
    for path in files:
        base = os.path.basename(path)
        keys = (base, os.path.splitext(base)[0])
        for key in keys:
            if names.get(key, path) != path:
                names[key] = None  # same name in two places: ambiguous
            else:
                names.setdefault(key, path)
        if base.lower().endswith(LORA_EXTENSIONS):
            for key in keys:
                if lora_names.get(key, path) != path:
                    lora_names[key] = None
                else:
                    lora_names.setdefault(key, path)
    return DirectoryIndex(directories, tuple(files), names, lora_names)


def _publish(root: str, index: DirectoryIndex) -> None:
    _indexes[root] = index
    _indexes.move_to_end(root)
    while len(_indexes) > _INDEX_MAX:
        _indexes.popitem(last=False)


def directory_index(root: Any) -> DirectoryIndex:
    """The membership index of ``root`` — fresh, or the cached one re-validated
    by re-statting every directory it covers. Any unreadable, unstable, or
    vanished directory raises ``OSError`` rather than answering partial data."""

    root = os.path.normpath(os.fspath(root))
    with _lock:
        cached = _indexes.get(root)
        generation = _generation
    if cached is not None and all(_dir_stamp(directory) == stamp for directory, stamp in cached.directories.items()):
        with _lock:
            if _generation == generation:  # a clear raced the check: do not repopulate it
                _publish(root, cached)
        return cached
    fresh = _scan(root)
    with _lock:
        if _generation == generation:
            _publish(root, fresh)
    return fresh


def clear_model_paths() -> None:
    """Drop every cached membership index (a network registry refreshed)."""

    global _generation
    with _lock:
        _indexes.clear()
        _generation += 1
