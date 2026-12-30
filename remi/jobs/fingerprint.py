"""Model, VAE, additional-module, and LoRA file fingerprinting for pipeline
stage caching (:mod:`remi.jobs.chains`).

Reuses :func:`remi.networks.module_roots` for VAE and text-encoder discovery
so directory resolution stays defined in one place.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat as statmod
import sys
from collections.abc import Sequence
from typing import Any

from remi.model_paths import directory_index

_LORA_TAG_RE = re.compile(r"<(?:lora|lyco):([^:<>]+)(?::[^<>]*)?>", re.IGNORECASE)
_CTIME_IS_CREATION_TIME = sys.platform == "win32"


def _stat_identity(st: os.stat_result) -> dict[str, Any]:
    """Device, inode, size, mtime and ctime in nanoseconds, and permission bits."""

    return {"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns, "mode": statmod.S_IMODE(st.st_mode)}


def _file_identity(path: Any) -> dict[str, Any]:
    """The normalized identity a fingerprint payload carries for ``path`` —
    resolved symlink target plus :func:`_stat_identity`; a sharded-HF
    directory's every file, which an unreadable or empty one makes raise
    instead of answering a partial identity."""

    resolved = os.path.realpath(os.fspath(path))
    identity: dict[str, Any] = {"path": resolved, **_stat_identity(os.stat(resolved))}
    link = os.path.abspath(os.fspath(path))
    if link != resolved:
        identity["link"] = link
    if os.path.isdir(resolved):
        # membership comes from the directory index, but every shard file is
        # still re-stat'd here on every fingerprint: the cache holds no identities
        shards = [{"rel": os.path.relpath(full, resolved).replace("\\", "/"), **_stat_identity(os.stat(full))} for full in directory_index(resolved).files]
        if not shards:
            raise OSError(errno.ENOENT, "empty model directory", resolved)
        identity["shards"] = shards
    return identity


def _media_identity(path: str) -> dict[str, Any]:
    """Identify stage inputs and outputs even after a same-size rewrite with restored mtime."""
    identity = _file_identity(path)
    if _CTIME_IS_CREATION_TIME:
        # Windows ctime does not track writes. Hash only stage media, never model weights.
        with open(path, "rb") as media:
            identity["sha256"] = hashlib.file_digest(media, "sha256").hexdigest()
    return identity


def _identity_key(identity: Any) -> str:
    """A file identity as one canonical string for a ``name@identity`` slot."""

    return json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str) if identity else ""


def _find_in_dirs(name: str, search_dirs: Sequence[Any], *, allow_dirs: bool = False) -> str | None:
    from remi.sqlite_util import path_inside

    base = os.path.basename(name)
    for root_dir in search_dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        direct = os.path.join(root_dir, name)
        if os.path.exists(direct) and path_inside(os.path.realpath(direct), os.path.realpath(root_dir)) is not None:
            return direct
        index = directory_index(root_dir)  # an unreadable/unstable root is unresolvable, not skipped
        if base in index.names:
            return index.names[base]  # present-but-None is ambiguous: do not guess the next root
        if allow_dirs:
            dirs = [directory for directory in index.directories if os.path.basename(directory) == base]
            if len(dirs) == 1:
                return dirs[0]
            if len(dirs) > 1:
                return None  # ambiguous directories too
    return None


def _module_search_dirs(*kinds: str) -> list[str]:
    try:
        from remi.networks import module_roots

        roots = module_roots()
        return [path for kind in kinds for path in roots.get(kind, ())]
    except Exception:
        return []


def _resolve_module_path(entry: Any) -> str | None:
    if not isinstance(entry, (str, os.PathLike)):
        return None
    text = os.fspath(entry).strip()
    if not text:
        return None
    if os.path.exists(text):
        return text
    main_entry = sys.modules.get("modules_forge.main_entry")
    if main_entry is not None:
        module_list = getattr(main_entry, "module_list", None) or {}
        for key in (text, os.path.basename(text)):
            candidate = module_list.get(key)
            if candidate and os.path.exists(candidate):
                return os.fspath(candidate)
    return _find_in_dirs(text, _module_search_dirs("vae", "text_encoders"), allow_dirs=True)


def _resolve_vae_identity(vae_name: str) -> dict[str, Any] | None:
    """The file identity of a named VAE — ``None`` when nothing resolves to a
    real path (the fingerprint treats it as unresolvable, not as absent)."""

    if os.path.exists(vae_name):
        return _file_identity(vae_name)
    sd_vae = sys.modules.get("modules.sd_vae")
    if sd_vae is not None:
        vae_dict = getattr(sd_vae, "vae_dict", None) or {}
        candidate = vae_dict.get(vae_name) or vae_dict.get(os.path.basename(vae_name))
        if candidate and os.path.exists(candidate):
            return _file_identity(candidate)
    found = _find_in_dirs(vae_name, _module_search_dirs("vae"))
    return _file_identity(found) if found is not None else None


def _lora_search_dirs() -> list[str]:
    try:
        from modules import paths, shared

        cmd_opts = getattr(shared, "cmd_opts", None)
        extra = getattr(cmd_opts, "lora_dirs", None) or ()
        raw = [
            getattr(cmd_opts, "lora_dir", None),
            *(extra if isinstance(extra, (list, tuple, set)) else (extra,)),
            getattr(cmd_opts, "lyco_dir_backcompat", None),
            os.path.join(paths.models_path, "Lora"),
        ]
        return [d for d in dict.fromkeys(raw) if isinstance(d, str) and d and os.path.isdir(d)]
    except Exception:
        return []


def _scan_lora_dirs() -> dict[str, str | None]:
    """Map filename/stem -> path over the configured LoRA dirs — ``None`` for a
    name seen in more than one place (ambiguous, never a presumed first). The
    filtered name map is part of each root's index, built once per scan."""

    roots = _lora_search_dirs()
    if len(roots) == 1:
        return directory_index(roots[0]).lora_names
    found: dict[str, str | None] = {}
    for root_dir in roots:
        for key, path in directory_index(root_dir).lora_names.items():
            if path is None or found.get(key, path) != path:
                found[key] = None  # ambiguous within or across roots
            else:
                found.setdefault(key, path)
    return found


def _resolve_lora_identity(
    name: str,
    *,
    allow_direct_path: bool = False,
    _scanned: list[dict[str, str | None] | None] | None = None,
) -> dict[str, Any] | None:
    clean = name.strip()
    if not clean or clean == "None":
        return None
    if allow_direct_path and os.path.exists(clean):
        return _file_identity(clean)
    networks_mod = sys.modules.get("networks")
    if networks_mod is not None:
        available = getattr(networks_mod, "available_networks", None) or {}
        aliases = getattr(networks_mod, "available_network_aliases", None)
        forbidden = getattr(networks_mod, "forbidden_network_aliases", None) or set()
        for key in (clean, os.path.splitext(os.path.basename(clean))[0]):
            # the runtime registry's own routing (sd_forge_lora/networks.py:380):
            # forbidden aliases resolve by name, everything else by alias — and a
            # provider without an alias map answers from available_networks alone
            entry = available.get(key) if key.lower() in forbidden or aliases is None else aliases.get(key)
            if entry is not None:
                filename = getattr(entry, "filename", None)
                if not filename:
                    return None
                return _file_identity(filename)  # a gone file raises: uncached, not a guess
    if _scanned is not None:
        if _scanned[0] is None:
            _scanned[0] = _scan_lora_dirs()
        index = _scanned[0]
    else:
        index = _scan_lora_dirs()
    stem = os.path.splitext(os.path.basename(clean))[0]
    match = index[clean] if clean in index else index.get(stem)
    return _file_identity(match) if match else None


def _prompt_lora_identities(*texts: str | None, _scanned: list[dict[str, str | None] | None] | None = None) -> str | None:
    """``name@identity`` slots for every LoRA tag the texts carry — ``None``
    when one does not resolve to a file, so the stage hash goes uncached
    instead of keying an output on a network it could not name. ``_scanned``
    shares one directory scan across every tag (and every stage of a plan)."""

    names: set[str] = set()
    for text in texts:
        if isinstance(text, str) and text:
            for match in _LORA_TAG_RE.finditer(text):
                name = match.group(1).strip()
                if name:
                    names.add(name)
    if not names:
        return ""
    scanned = _scanned if _scanned is not None else [None]
    slots = {}
    for name in sorted(names):
        identity = _resolve_lora_identity(name, _scanned=scanned)
        if identity is None:
            return None
        slots[name] = _identity_key(identity)
    return ",".join(f"{name}@{slots[name]}" for name in sorted(names))


_FAMILIES_BY_FLAG = {"moss": "moss", "anima": "anima", "qwen": "qwen", "edit": "qwen", "qwen21": "qwen21", "zimage_omni": "zit"}
"""The ``backend.args.dynamic_args`` flag that says an engine family is live."""

_OPTION_KEYS = (
    "forge_unet_storage_dtype",
    "CLIP_stop_at_last_layers",
    "emphasis",
    "eta_noise_seed_delta",
    "randn_source",
    "s_min_uncond",
    "upcast_sampling",
    "extra_networks_default_multiplier",
)
"""Settings every family's output depends on (typed values, not truthiness)."""

_EDIT_SETTINGS = ("reference_max_side", "img2img_background_color")
"""Settings only the reference/edit families read."""


def _setting_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else ([value] if value else [])


def _checkpoint_identity(checkpoint: str) -> dict[str, Any] | None:
    """The selected checkpoint's file identity; ``None`` when no checkpoint is
    selected (an executor-only fingerprint), an error when one is named but
    cannot be resolved to a file."""

    if not checkpoint:
        return None
    try:
        from modules import sd_models

        info = sd_models.get_closet_checkpoint_match(checkpoint)
    except Exception:
        info = None
    filename = getattr(info, "filename", None) if info is not None else None
    if filename is None and os.path.exists(checkpoint):
        filename = checkpoint
    if filename is None:
        raise RuntimeError(f"unresolvable checkpoint {checkpoint!r}")
    return _file_identity(filename)


def _default_model_fingerprint() -> str:
    """What the loaded model and the settings that change every image amount to.

    Canonical JSON, so ``None``/``0``/``False`` stay distinct values: the
    checkpoint, VAE, additional modules (including sharded HF directories),
    and active global LoRA go in by name and file identity, the
    conditioning-settings policy of the live engine family(ies) (or of all
    of them while no family is known) by option. A pick held for the running
    generation, or anything unresolvable, makes the fingerprint empty — and
    with it every stage hash — rather than risk a stale reuse."""

    try:
        from remi.model_selection import held

        if held():
            return ""

        from remi.setting_values import setting

        raw_preset = str(setting("forge_preset", "") or "")
        args_module = sys.modules.get("backend.args")
        dynamic = getattr(args_module, "dynamic_args", None)
        live = {family for flag, family in _FAMILIES_BY_FLAG.items() if getattr(dynamic, flag, False)}

        from backend.nn.model_capabilities import CONDITIONING_SETTINGS, normalize_preset_name

        family = normalize_preset_name(raw_preset or "")
        families = ({family} & set(CONDITIONING_SETTINGS)) | live
        if not families and (not raw_preset or dynamic is None or family != "sd"):
            families = set(CONDITIONING_SETTINGS)  # the selection cannot be named: hash every family's settings

        conditioning = {key: setting(key, None) for fam in families for key in CONDITIONING_SETTINGS[fam]}
        if families:
            for key in _EDIT_SETTINGS:
                conditioning[key] = setting(key, None)

        checkpoint_name = str(setting("sd_model_checkpoint", "") or "")
        modules = [_resolve_module_path(mod) for mod in _setting_list(setting("forge_additional_modules", None))]
        if any(path is None for path in modules):
            raise RuntimeError("unresolvable additional module")
        vae_name = str(setting("sd_vae", "") or "")
        vae = None if vae_name in ("", "None", "Automatic") else _resolve_vae_identity(vae_name)
        if vae is None and vae_name not in ("", "None", "Automatic"):
            raise RuntimeError(f"unresolvable VAE {vae_name!r}")
        sd_lora = str(setting("sd_lora", "") or "")
        lora = _resolve_lora_identity(sd_lora, allow_direct_path=True) if sd_lora and sd_lora != "None" else None
        if lora is None and sd_lora and sd_lora != "None":
            raise RuntimeError(f"unresolvable LoRA {sd_lora!r}")

        payload = {
            "checkpoint": {"name": checkpoint_name, "file": _checkpoint_identity(checkpoint_name)},
            "vae": {"name": vae_name, "file": vae},
            "modules": [_file_identity(path) for path in modules],  # module order is positional (Module N)
            "lora": {"name": sd_lora, "file": lora},
            "preset": raw_preset,
            "options": {key: setting(key, None) for key in _OPTION_KEYS},
            "conditioning": conditioning,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        return ""
