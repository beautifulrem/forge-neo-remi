"""Model, VAE, additional-module, and LoRA file fingerprinting for pipeline
stage caching (:mod:`remi.jobs.chains`).

Reuses :func:`remi.networks.module_roots` for VAE and text-encoder discovery
so directory resolution stays defined in one place.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from collections.abc import Sequence
from typing import Any

_LORA_TAG_RE = re.compile(r"<(?:lora|lyco):([^:<>]+)(?::[^<>]*)?>", re.IGNORECASE)


def _file_identity(path: Any) -> str:
    try:
        target = os.fspath(path)
        stat = os.stat(target)
    except (OSError, TypeError, ValueError):
        return ""
    if os.path.isdir(target):
        digest = hashlib.sha256()
        entries: list[tuple[str, int, int]] = []
        try:
            for root, dirs, files in os.walk(target):
                dirs.sort()
                for name in sorted(files):
                    full = os.path.join(root, name)
                    try:
                        fst = os.stat(full, follow_symlinks=False)
                    except OSError:
                        continue
                    rel = os.path.relpath(full, target).replace("\\", "/")
                    entries.append((rel, fst.st_size, fst.st_mtime_ns))
        except OSError:
            return f"{stat.st_size}:{stat.st_mtime_ns}"
        for rel, size, mtime_ns in entries:
            digest.update(f"{rel}\0{size}\0{mtime_ns}\n".encode("utf-8", "surrogateescape"))
        return f"dir:{digest.hexdigest()[:24]}"
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def _find_in_dirs(name: str, search_dirs: Sequence[Any], *, allow_dirs: bool = False) -> str | None:
    from remi.sqlite_util import path_inside

    base = os.path.basename(name)
    for root_dir in search_dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        direct = os.path.join(root_dir, name)
        if os.path.exists(direct) and path_inside(os.path.realpath(direct), os.path.realpath(root_dir)) is not None:
            return direct
        for cur, dirs, files in os.walk(root_dir):
            if base in files or (allow_dirs and base in dirs):
                return os.path.join(cur, base)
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


def _resolve_vae_identity(vae_name: str) -> str:
    if not vae_name or vae_name in ("None", "Automatic"):
        return ""
    if os.path.exists(vae_name):
        return _file_identity(vae_name)
    sd_vae = sys.modules.get("modules.sd_vae")
    if sd_vae is not None:
        vae_dict = getattr(sd_vae, "vae_dict", None) or {}
        candidate = vae_dict.get(vae_name) or vae_dict.get(os.path.basename(vae_name))
        if candidate and os.path.exists(candidate):
            return _file_identity(candidate)
    found = _find_in_dirs(vae_name, _module_search_dirs("vae"))
    return _file_identity(found) if found is not None else ""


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


def _scan_lora_dirs() -> dict[str, str]:
    """Walk configured LoRA dirs once and map filename/stem -> first matching path."""

    found: dict[str, str] = {}
    for root_dir in _lora_search_dirs():
        for cur, _dirs, files in os.walk(root_dir):
            for fname in files:
                full = os.path.join(cur, fname)
                found.setdefault(fname, full)
                found.setdefault(os.path.splitext(fname)[0], full)
    return found


def _resolve_lora_identity(
    name: str,
    *,
    allow_direct_path: bool = False,
    _scanned: list[dict[str, str] | None] | None = None,
) -> str:
    clean = name.strip()
    if not clean or clean == "None":
        return ""
    if allow_direct_path and os.path.exists(clean):
        return _file_identity(clean)
    networks_mod = sys.modules.get("networks")
    if networks_mod is not None:
        for attr in ("available_networks", "available_network_aliases"):
            mapping = getattr(networks_mod, attr, None) or {}
            entry = mapping.get(clean) or mapping.get(os.path.splitext(clean)[0])
            filename = getattr(entry, "filename", None) if entry is not None else None
            if filename and os.path.exists(filename):
                return _file_identity(filename)
    if _scanned is not None:
        if _scanned[0] is None:
            _scanned[0] = _scan_lora_dirs()
        index = _scanned[0]
    else:
        index = _scan_lora_dirs()
    stem = os.path.splitext(os.path.basename(clean))[0]
    match = index.get(clean) or index.get(stem)
    return _file_identity(match) if match else ""


def _prompt_lora_identities(*texts: str | None) -> str:
    names: set[str] = set()
    for text in texts:
        if isinstance(text, str) and text:
            for match in _LORA_TAG_RE.finditer(text):
                name = match.group(1).strip()
                if name:
                    names.add(name)
    if not names:
        return ""
    scanned: list[dict[str, str] | None] = [None]
    return ",".join(f"{name}@{_resolve_lora_identity(name, _scanned=scanned)}" for name in sorted(names))


def _default_model_fingerprint() -> str:
    """What the loaded model and the settings that change every image amount to.

    The checkpoint, VAE, additional modules (including sharded HF directories),
    and active global LoRA go in by name and file identity, so a file replaced
    under the same name does not reuse old outputs."""

    try:
        from remi.setting_values import setting

        checkpoint = str(setting("sd_model_checkpoint", "") or "")
        identity = ""
        try:
            from modules import sd_models

            info = sd_models.get_closet_checkpoint_match(checkpoint) if checkpoint else None
            if info is not None:
                checkpoint = str(getattr(info, "name", None) or checkpoint)
                identity = _file_identity(getattr(info, "filename", None))
        except Exception:
            pass
        modules = setting("forge_additional_modules", []) or []
        module_parts = [f"{mod}@{_file_identity(_resolve_module_path(mod) or mod)}" for mod in modules]
        vae = str(setting("sd_vae", "") or "")
        vae_id = _resolve_vae_identity(vae)
        sd_lora = str(setting("sd_lora", "") or "")
        lora_id = _resolve_lora_identity(sd_lora, allow_direct_path=True) if sd_lora and sd_lora != "None" else ""
        parts = [
            checkpoint,
            identity,
            setting("forge_preset", "") or "",
            setting("forge_unet_storage_dtype", "") or "",
            f"{vae}@{vae_id}" if vae else "",
            ",".join(sorted(module_parts)),
            f"{sd_lora}@{lora_id}" if sd_lora and sd_lora != "None" else "",
            setting("CLIP_stop_at_last_layers") or "",
            setting("emphasis") or "",
            setting("eta_noise_seed_delta") or "",
            setting("randn_source") or "",
            setting("s_min_uncond") or "",
            setting("upcast_sampling") or "",
            setting("extra_networks_default_multiplier") or "",
        ]
        return "|".join(str(p) for p in parts)
    except Exception:
        return ""
