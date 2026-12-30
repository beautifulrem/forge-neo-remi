"""Time and picture of real checkpoints, variant against variant, through a running WebUI.

    python tools/perf/bench_models.py plan.json /tmp/bench             # run (again: go on where it stopped)
    python tools/perf/bench_models.py plan.json /tmp/bench --report    # only the table

The plan (JSON):

- ``options``: settings to apply (``sd_model_checkpoint``, ``forge_additional_modules``, ...);
- ``request``: the ``/sdapi/v1/txt2img`` body every image shares (size, steps, sampler, ...);
- ``variants``: ``{name: {"request": {...}, "options": {...}, "args": [...], "env": {...}}}``, all
  optional; the first one is the reference. ``options`` here, ``args`` (launch flags) and ``env``
  need a server of their own;
- ``prompts`` (default ``prompts.json``, next to this file: a path, or ids of it), ``seeds``
  (default two) and ``rounds`` (default 1).

The variants take turns on every prompt and seed, and which one goes first changes with every
image. Variants that need another server take turns by round (reversing group order on odd rounds
by default). Each server applies its options (``PATCH /api/v2/options``), loads the selected
checkpoint (``POST /api/v2/models/reload``, timed as ``reload_wall_s``), and draws warmup images
that are not counted. A line per image goes to ``results.jsonl`` with the stages of
``serve_traced.py`` plus ``reload_wall_s`` and ``http_base64_delta``, run metadata goes to
``provenance.json``, and the picture to ``images/<variant>/<prompt>-<seed>.png`` (first round
only). The reload response confirms the loaded checkpoint before warmup. For a Diffusers
directory, the fingerprint covers the files of the whole directory, including every shard.
A request-level checkpoint override is applied as a server option so reload, warmup, and timed
images use the same weights. Other per-image overrides stay in the request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))

import smoke_real  # noqa: E402

STAGES = ("text", "load", "dit", "vae_encode", "vae_decode", "upscale", "save", "other")
_HASH_SUFFIX_RE = re.compile(r"\s+\[([0-9a-fA-F]+)\]$")
_MODEL_EXTS = frozenset((".ckpt", ".safetensors", ".gguf"))
_MODEL_BLACKLIST = (".vae.ckpt", ".vae.safetensors")


def _read_plan(path: Path) -> dict:
    plan: dict[str, Any] = {"options": {}, "request": {}, "seeds": [1001, 2002], "rounds": 1, "prompts": str(HERE / "prompts.json"), **json.loads(path.read_text(encoding="utf-8"))}
    chosen = plan["prompts"]
    if isinstance(chosen, str):
        plan["prompts"] = json.loads(Path(chosen).read_text(encoding="utf-8"))
    else:
        known = {entry["id"]: entry for entry in json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))}
        plan["prompts"] = [known[prompt] for prompt in chosen]
    if min(plan["seeds"]) < 0:
        raise SystemExit("a random seed (-1) draws another image for each variant: name the seeds")
    requests = [plan["request"], *(variant.get("request", {}) for variant in plan["variants"].values())]
    if any(request.get(key, 1) != 1 for request in requests for key in ("batch_size", "n_iter")):
        raise SystemExit("one image per request: batch_size and n_iter must be 1")
    return plan


def load_plan(path: Path) -> dict:
    return _apply_checkpoint_overrides(_read_plan(path))


def _apply_checkpoint_overrides(plan: dict) -> dict:
    """Normalize a fresh plan for execution only, after checking its original identity."""
    requests = [plan["request"], *(variant.get("request", {}) for variant in plan["variants"].values())]
    # draw() combines requests with a shallow update: an overriding dict replaces
    # the whole top-level override_settings, even when the overriding dict is empty.
    for variant in plan["variants"].values():
        effective_request = {**plan["request"], **variant.get("request", {})}
        overrides = effective_request.get("override_settings") or {}
        if "sd_model_checkpoint" in overrides:
            variant.setdefault("options", {})["sd_model_checkpoint"] = overrides["sd_model_checkpoint"]
    for request in requests:
        (request.get("override_settings") or {}).pop("sd_model_checkpoint", None)
    return plan


def server_groups(plan: dict) -> list[list[str]]:
    """The variants that can share a server, in the plan's order."""

    groups: dict[str, list[str]] = defaultdict(list)
    for name, variant in plan["variants"].items():
        groups[json.dumps([variant.get(key) for key in ("options", "args", "env")], sort_keys=True)].append(name)
    return list(groups.values())


def schedule(plan: dict, names: list[str], round_no: int, done: set[tuple]) -> list[tuple[str, dict, int]]:
    """``(variant, prompt, seed)`` of the images a round still needs, the variants taking turns."""

    images = [(prompt, seed) for prompt in plan["prompts"] for seed in plan["seeds"]]
    out = []
    for index, (prompt, seed) in enumerate(images):
        turn = (index + round_no) % len(names)
        out += [(name, prompt, seed) for name in names[turn:] + names[:turn] if (name, prompt["id"], seed, round_no) not in done]
    return out


def check_plan(plan: dict, out: Path, *, write: bool = True) -> None:
    """Refuse to go on in a folder whose images another plan drew. More rounds, seeds, prompts or variants are fine."""

    now = {"options": plan["options"], "request": plan["request"], **{f"variant {name}": variant for name, variant in plan["variants"].items()}, **{f"prompt {entry['id']}": entry["prompt"] for entry in plan["prompts"]}}
    path = out / "plan.json"
    before = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if changed := [key for key, value in now.items() if before.get(key, value) != value]:
        raise SystemExit(f"{out} holds the results of another plan ({', '.join(changed)}): use a new folder")
    if write:
        path.write_text(json.dumps({**before, **now}, ensure_ascii=False, indent=1), encoding="utf-8")


def read_rows(out: Path) -> list[dict]:
    path = out / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def _variant_requests_int8(plan: dict, name: str) -> bool:
    options = {**plan.get("options", {}), **plan.get("variants", {}).get(name, {}).get("options", {})}
    storage = str(options.get("forge_unet_storage_dtype") or "").strip().lower()
    return storage.startswith("int8")


def _git_sha(repo_root: Path = ROOT) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True, timeout=5).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _driver_version() -> str | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        for line in out.splitlines():
            line = line.strip()
            if line:
                return line
    except (OSError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            return f"macOS {mac_ver}"
    return None


def _commandline_args(variant: dict) -> str:
    return (variant.get("env") or {}).get("COMMANDLINE_ARGS", os.environ.get("COMMANDLINE_ARGS", ""))


def _effective_args(variant: dict) -> list[str]:
    # modules.paths_internal appends these flags to sys.argv at import time. Avoid importing
    # the server's parser in the driver. On Windows only double quotes group arguments.
    raw = _commandline_args(variant)
    if os.name == "nt":
        extra = [token.replace('"', "") for token in re.findall(r'(?:[^\s"]|"[^"]*(?:"|$))+', raw)]
    else:
        extra = shlex.split(raw)
    return [*(variant.get("args") or []), *extra]


def _device_args_from_variant(variant: dict) -> tuple[bool, str | None]:
    args = _effective_args(variant)
    force_cpu = False
    gpu_device_id: str | None = None
    for idx, arg in enumerate(args):
        if arg == "--cpu":
            force_cpu = True
        elif arg == "--gpu-device-id" and idx + 1 < len(args):
            gpu_device_id = str(args[idx + 1])
        elif arg.startswith("--gpu-device-id="):
            gpu_device_id = arg.split("=", 1)[1]
    return force_cpu, gpu_device_id


def _probe_server_env(python: str | None = None, env: dict[str, str] | None = None, *, force_cpu: bool = False) -> dict[str, str | None]:
    """Query Python, PyTorch, and accelerator metadata in a child process of the server interpreter.

    Always runs in a child process so the benchmark driver never imports ``torch`` or initializes a
    CUDA context that would consume GPU memory while timed servers run.
    """

    empty: dict[str, str | None] = {"python_version": None, "torch_version": None, "cuda_version": None, "device": None}
    if not python or (not Path(python).is_file() and shutil.which(python) is None):
        return empty
    probe_lines = [
        "import json, platform",
        "info = {'python_version': platform.python_version(), 'torch_version': None, 'cuda_version': None, 'device': 'cpu'}",
        "try:",
        "    import torch",
        "except Exception:",
        "    pass",
        "else:",
        "    info['torch_version'] = getattr(torch, '__version__', None)",
        "    info['cuda_version'] = getattr(getattr(torch, 'version', None), 'cuda', None)",
    ]
    if not force_cpu:
        probe_lines.extend(
            [
                "    cuda_mod = getattr(torch, 'cuda', None)",
                "    mps_mod = getattr(getattr(torch, 'backends', None), 'mps', None)",
                "    if cuda_mod is not None and cuda_mod.is_available():",
                "        idx = cuda_mod.current_device()",
                "        info['device'] = f'cuda:{idx} ({cuda_mod.get_device_name(idx)})'",
                "    elif mps_mod is not None and mps_mod.is_available():",
                "        info['device'] = f'mps ({platform.machine() or \"apple-silicon\"})'",
            ]
        )
    probe_lines.append("print(json.dumps(info))")
    probe = "\n".join(probe_lines)
    probe_env = {**os.environ, **(env or {})}
    try:
        raw = subprocess.check_output([python, "-c", probe], env=probe_env, stderr=subprocess.DEVNULL, text=True, timeout=15).strip()
        if raw:
            parsed = json.loads(raw.splitlines()[-1])
            return {
                "python_version": parsed.get("python_version"),
                "torch_version": parsed.get("torch_version"),
                "cuda_version": parsed.get("cuda_version"),
                "device": parsed.get("device"),
            }
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return empty


def _resolve_repo_path(raw: str, repo_root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else repo_root / path


def _checkpoint_search_dirs_for_variant(variant: dict, repo_root: Path = ROOT) -> list[Path]:
    dirs: list[Path] = []
    args = _effective_args(variant)
    model_ref: Path | None = None
    for idx, arg in enumerate(args):
        if arg in ("--ckpt-dir", "--ckpt-dirs") and idx + 1 < len(args):
            dirs.append(_resolve_repo_path(args[idx + 1], repo_root))
        elif arg.startswith(("--ckpt-dir=", "--ckpt-dirs=")):
            dirs.append(_resolve_repo_path(arg.split("=", 1)[1], repo_root))
        elif arg == "--model-ref" and idx + 1 < len(args):
            model_ref = _resolve_repo_path(args[idx + 1], repo_root)
        elif arg.startswith("--model-ref="):
            model_ref = _resolve_repo_path(arg.split("=", 1)[1], repo_root)
    effective_model_ref = model_ref if model_ref is not None else repo_root / "models"
    dirs.append(effective_model_ref / "Stable-diffusion")
    return list(dict.fromkeys(dirs))


def _iter_checkpoint_files(search_dirs: list[Path]) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    seen_files: set[Path] = set()
    for base in search_dirs:
        if not base.is_dir():
            continue
        seen_dirs: set[tuple[int, int]] = set()
        for current, dirs, files in os.walk(base, followlinks=True):
            try:
                st = os.stat(current)
            except OSError:
                dirs[:] = []
                continue
            dir_id = (st.st_dev, st.st_ino)
            if dir_id in seen_dirs:
                dirs[:] = []
                continue
            seen_dirs.add(dir_id)
            dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                lower = fname.lower()
                if os.path.splitext(lower)[1] not in _MODEL_EXTS or lower.endswith(_MODEL_BLACKLIST):
                    continue
                full_path = Path(current) / fname
                if not full_path.is_file():
                    continue
                # Keep a linked shard's original directory so we find the same
                # index as the loader, including a Hugging Face snapshot.
                resolved = full_path.absolute() if _shard_index(full_path) else full_path.resolve()
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                rel = os.path.relpath(full_path, base).replace("\\", "/")
                found.append((resolved, rel))
    return found


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _model_hash(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            handle.seek(0x100000)
            return hashlib.sha256(handle.read(0x10000)).hexdigest()[:8]
    except OSError:
        return None


def _shard_index(path: Path) -> Path | None:
    # Match backend.nn.anima_diffusers.find_sharded_index without importing torch in the driver.
    match = re.fullmatch(r"(.*)-\d{5}-of-\d{5}\.safetensors", path.name, re.I)
    if match is None:
        return None
    stem = match.group(1)
    names = (f"{stem}.index.json", f"{stem}.safetensors.index.json", "model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json")
    return next((path.with_name(name) for name in names if path.with_name(name).is_file()), None)


def _checkpoint_parts(path: Path) -> list[Path]:
    """Files contributing to this load, including indexed shards reached through symlinks."""
    if path.is_dir():
        parts = set()
        seen = set()
        for current, dirs, files in os.walk(path, followlinks=True):
            folder = Path(current)
            key = folder.resolve()
            if key in seen:
                dirs.clear()
                continue
            seen.add(key)
            dirs.sort()
            parts.update(folder / name for name in files if (folder / name).is_file())
        return sorted(parts, key=lambda item: item.relative_to(path).as_posix())

    index = _shard_index(path)
    if index is None:
        return [path]
    try:
        weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(weights, dict) or not weights:
            raise ValueError("missing weight map")
        parts = {path, index}
        for shard in set(weights.values()):
            relative = Path(shard)
            if relative.anchor or ".." in relative.parts or not (index.parent / relative).is_file():
                raise ValueError(f"invalid or missing shard {shard!r}")
            parts.add(index.parent / relative)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit(f"Cannot fingerprint checkpoint index {index}: {exc}") from exc
    return sorted(parts, key=lambda item: item.relative_to(index.parent).as_posix())


def _checkpoint_size(path: Path) -> int:
    return sum(item.stat().st_size for item in _checkpoint_parts(path))


def _checkpoint_digest(path: Path, expected_hash: str | None = None) -> str | None:
    """Match the server hash on the selected file, but fingerprint the full manifest for resume."""
    parts = _checkpoint_parts(path)
    folder = path.is_dir()
    manifest = hashlib.sha256()
    matched = False
    for item in parts:
        sha = _sha256_file(item)
        if (folder and item.suffix.lower() in _MODEL_EXTS) or item == path:
            matched |= not expected_hash or sha.startswith(expected_hash) or (len(expected_hash) == 8 and _model_hash(item) == expected_hash)
        if not folder and len(parts) == 1:
            return sha if matched else None
        manifest.update(json.dumps([item.relative_to(path if folder else path.parent).as_posix(), sha]).encode("ascii"))
    return manifest.hexdigest() if matched else None


def _resolve_checkpoint_path(name: str, search_dirs: list[Path]) -> tuple[Path, str] | None:
    """Resolve a checkpoint title against one server group's search directories.

    Supports subdirectory-qualified titles and ``[hash]`` suffixes (matching ``modules/sd_models.py``
    title rules). Returns ``None`` instead of guessing when a hash suffix does not match or multiple
    distinct files match ambiguously.
    """

    raw = name.strip()
    if not raw:
        return None
    match = _HASH_SUFFIX_RE.search(raw)
    if match:
        target_name = raw[: match.start()].strip()
        target_hash: str | None = match.group(1).lower()
    else:
        target_name = raw
        target_hash = None
    target_norm = target_name.replace("\\", "/")

    # A registered directory title has precedence over the stem of an
    # adjacent single-file checkpoint. Only consider relative model titles.
    relative = Path(target_norm)
    if not relative.parts or relative.anchor or ".." in relative.parts:
        return None
    folders = {(base / relative).resolve() for base in search_dirs if (base / relative).is_dir()}
    directories = [(path, digest) for path in folders if (digest := _checkpoint_digest(path, target_hash))]
    if directories:
        return directories[0] if len(directories) == 1 else None

    # The server looks up registered titles, not paths relative to the driver
    # (nor arbitrary absolute paths that happen to exist on this machine).
    exact_rel: list[Path] = []
    by_basename: list[Path] = []
    files = _iter_checkpoint_files(search_dirs)
    for path, rel in files:
        rel_stem = os.path.splitext(rel)[0]
        model_name = os.path.splitext(rel.replace("/", "_"))[0]
        if target_norm in (rel, rel_stem, rel.replace("/", "_"), model_name):
            exact_rel.append(path)
        elif target_norm in (Path(rel).name, Path(rel).stem):
            by_basename.append(path)

    if not exact_rel and not by_basename and not target_hash and re.fullmatch(r"(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{10}|[0-9a-fA-F]{64})", target_norm):
        # CheckpointInfo registers the legacy, short and full model hashes.
        target_hash = target_norm.lower()
        # Filter on the selected file first. An unrelated broken index must
        # not be opened, nor a full multi-shard manifest hashed for each part.
        if len(target_hash) == 8:
            exact_rel = [path for path, _ in files if _model_hash(path) == target_hash]
        else:
            exact_rel = [path for path, _ in files if _sha256_file(path).startswith(target_hash)]
    for tier in (exact_rel, by_basename):
        if not target_hash and len(tier) > 1:
            return None
        matched = [(path, sha) for path in tier if (sha := _checkpoint_digest(path, target_hash))]
        if matched:
            return matched[0] if len(matched) == 1 else None
    return None


def _collect_checkpoints(plan: dict, repo_root: Path = ROOT) -> list[dict[str, Any]]:
    top = plan.get("options", {}).get("sd_model_checkpoint")
    checkpoints: list[dict[str, Any]] = []
    for names in server_groups(plan):
        variant = plan["variants"][names[0]]
        ckpt = (variant.get("options") or {}).get("sd_model_checkpoint")
        effective = ckpt if isinstance(ckpt, str) and ckpt.strip() else (top if isinstance(top, str) and top.strip() else None)
        search_dirs = _checkpoint_search_dirs_for_variant(variant, repo_root)
        if effective in (None, "None", "none"):
            # With multiple candidates the server may select a saved setting. Never guess
            # which file it loaded or mistake an unresolved marker for a stable identity.
            effective = "server default"
            candidates = _iter_checkpoint_files(search_dirs)
            resolved = None
            if len(candidates) == 1:
                path = candidates[0][0]
                if digest := _checkpoint_digest(path):
                    resolved = path, digest
        else:
            resolved = _resolve_checkpoint_path(effective, search_dirs)
        if resolved is not None:
            path, sha256 = resolved
            checkpoints.append({"group": list(names), "name": effective, "path": str(path), "size_bytes": _checkpoint_size(path), "sha256": sha256})
        else:
            checkpoints.append({"group": list(names), "name": effective, "path": None, "size_bytes": None, "sha256": None})
    return checkpoints


def collect_provenance(
    plan: dict,
    *,
    python: str,
    cli_args: list[str] | None = None,
    warmup_images: int = 3,
    warmup_seconds: float = 0.0,
    alternate_groups: bool = True,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    groups = server_groups(plan)
    env_cache: dict[str, dict[str, str | None]] = {}
    group_envs: list[dict[str, Any]] = []
    for names in groups:
        variant = plan["variants"][names[0]]
        force_cpu, gpu_device_id = _device_args_from_variant(variant)
        variant_env = dict(variant.get("env") or {})
        if gpu_device_id is not None:
            variant_env["CUDA_VISIBLE_DEVICES"] = gpu_device_id
        key = json.dumps({"env": variant_env, "force_cpu": force_cpu}, sort_keys=True)
        if key not in env_cache:
            if force_cpu:
                env_cache[key] = _probe_server_env(python, env=variant_env or None, force_cpu=True)
            else:
                env_cache[key] = _probe_server_env(python, env=variant_env or None)
        group_envs.append({"group": list(names), **env_cache[key]})
    primary_env = group_envs[0] if group_envs else _probe_server_env(python)
    provenance: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(repo_root),
        "python_version": primary_env["python_version"],
        "python_executable": python,
        "torch_version": primary_env["torch_version"],
        "cuda_version": primary_env["cuda_version"],
        "device": primary_env["device"],
        "driver_version": _driver_version(),
        "platform": platform.platform(),
        "launch_args": {
            "cli": list(cli_args) if cli_args is not None else [],
            "warmup_images": warmup_images,
            "warmup_seconds": warmup_seconds,
            "alternate_groups": alternate_groups,
            "server_args": {name: list(variant.get("args") or []) for name, variant in plan.get("variants", {}).items()},
            # Detect changes to inherited flags without storing potentially private arguments.
            "commandline_sha256": {name: hashlib.sha256(raw.encode()).hexdigest() for name, variant in plan["variants"].items() if (raw := _commandline_args(variant))},
        },
        "checkpoints": _collect_checkpoints(plan, repo_root),
    }
    if len(env_cache) > 1:
        provenance["group_environments"] = group_envs
    return provenance


def _provenance_signature(provenance: dict[str, Any]) -> dict[str, Any]:
    launch = provenance.get("launch_args") or {}
    return {
        "git_sha": provenance.get("git_sha"),
        "python_executable": provenance.get("python_executable"),
        "python_version": provenance.get("python_version"),
        "torch_version": provenance.get("torch_version"),
        "cuda_version": provenance.get("cuda_version"),
        "device": provenance.get("device"),
        "driver_version": provenance.get("driver_version"),
        "platform": provenance.get("platform"),
        "warmup_images": launch.get("warmup_images"),
        "warmup_seconds": launch.get("warmup_seconds"),
        "alternate_groups": launch.get("alternate_groups"),
    }


def _checkpoints_by_variant(entries: list[dict[str, Any]]) -> dict[str, tuple[Any, ...]]:
    mapping: dict[str, tuple[Any, ...]] = {}
    for entry in entries:
        sig = (entry.get("name"), entry.get("path"), entry.get("size_bytes"), entry.get("sha256"))
        for name in entry.get("group") or []:
            mapping[name] = sig
    return mapping


def _environments_by_variant(provenance: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
    mapping: dict[str, tuple[Any, ...]] = {}
    if provenance.get("group_environments"):
        for entry in provenance["group_environments"]:
            sig = (entry.get("python_version"), entry.get("torch_version"), entry.get("cuda_version"), entry.get("device"))
            for name in entry.get("group") or []:
                mapping[name] = sig
    else:
        sig = (provenance.get("python_version"), provenance.get("torch_version"), provenance.get("cuda_version"), provenance.get("device"))
        for name in (provenance.get("launch_args") or {}).get("server_args") or {}:
            mapping[name] = sig
    return mapping


def _merge_or_validate_provenance(existing: dict[str, Any], current: dict[str, Any], out: Path) -> tuple[dict[str, Any], bool]:
    """Validate resume provenance compatibility and extend metadata for newly added variants."""

    before = _provenance_signature(existing)
    now = _provenance_signature(current)
    mismatched = [key for key, value in now.items() if before.get(key) != value]

    old_launch = existing.get("launch_args") or {}
    now_launch = current.get("launch_args") or {}
    old_server_args = dict(old_launch.get("server_args") or {})
    now_server_args = dict(now_launch.get("server_args") or {})
    if any(old_server_args[name] != now_server_args[name] for name in old_server_args if name in now_server_args):
        mismatched.append("server_args")
    old_flags = old_launch.get("commandline_sha256") or {}
    now_flags = now_launch.get("commandline_sha256") or {}
    if any(old_flags.get(name) != now_flags.get(name) for name in old_server_args.keys() & now_server_args.keys()):
        mismatched.append("COMMANDLINE_ARGS")

    old_ckpts = _checkpoints_by_variant(existing.get("checkpoints") or [])
    now_ckpts = _checkpoints_by_variant(current.get("checkpoints") or [])
    measured = {row["variant"] for row in read_rows(out)}
    refresh = set()
    for name in sorted(old_ckpts.keys() & now_ckpts.keys()):
        old, new = old_ckpts[name], now_ckpts[name]
        if name not in measured:
            if old != new:
                refresh.add(name)
            continue
        if not old[-1]:
            mismatched.append("unverified checkpoints, set options.sd_model_checkpoint")
            break
        # Multiple files can be installed. Confirm the actual selection from the running
        # server before adding any measurements to a group with an implicit checkpoint.
        if old[0] == new[0] == "server default" and (not new[-1] or Path(old[1]).is_dir()):
            continue
        if old != new:
            mismatched.append("checkpoints")
            break

    old_envs = _environments_by_variant(existing)
    now_envs = _environments_by_variant(current)
    if any(old_envs[name] != now_envs[name] for name in old_envs if name in now_envs):
        mismatched.append("group_environments")

    if mismatched:
        raise SystemExit(f"{out} holds results from another run ({', '.join(mismatched)}): use a new folder")

    new_variants = [name for name in now_server_args if name not in old_server_args]
    if not new_variants and not refresh:
        return existing, False

    new_set = set(new_variants)
    merged: dict[str, Any] = {
        **existing,
        "launch_args": {
            **old_launch,
            "server_args": {**old_server_args, **{name: now_server_args[name] for name in new_variants}},
            "commandline_sha256": {**old_flags, **{name: now_flags[name] for name in new_variants if name in now_flags}},
        },
    }

    merged_ckpts = []
    replace = new_set | refresh
    for entry in existing.get("checkpoints") or []:
        retained = [name for name in entry["group"] if name not in replace]
        if retained:
            merged_ckpts.append({**entry, "group": retained})
    for entry in current.get("checkpoints") or []:
        added = [name for name in entry["group"] if name in replace]
        if added:
            merged_ckpts.append({**entry, "group": added})
    merged["checkpoints"] = merged_ckpts

    if not new_variants:
        return merged, True

    primary_sig = (existing.get("python_version"), existing.get("torch_version"), existing.get("cuda_version"), existing.get("device"))
    if existing.get("group_environments") or any(now_envs.get(name) != primary_sig for name in new_variants):
        if existing.get("group_environments"):
            merged_envs = list(existing["group_environments"])
        elif old_server_args:
            merged_envs = [
                {
                    "group": list(old_server_args),
                    "python_version": existing.get("python_version"),
                    "torch_version": existing.get("torch_version"),
                    "cuda_version": existing.get("cuda_version"),
                    "device": existing.get("device"),
                }
            ]
        else:
            merged_envs = []
        if current.get("group_environments"):
            for entry in current["group_environments"]:
                added_names = [name for name in entry.get("group") or [] if name in new_set]
                if added_names:
                    merged_envs.append({**entry, "group": added_names})
        else:
            merged_envs.append(
                {
                    "group": list(new_variants),
                    "python_version": current.get("python_version"),
                    "torch_version": current.get("torch_version"),
                    "cuda_version": current.get("cuda_version"),
                    "device": current.get("device"),
                }
            )
        merged["group_environments"] = merged_envs

    return merged, True


class Bench:
    def __init__(
        self,
        plan: dict,
        out: Path,
        python: str,
        port: int,
        *,
        warmup_images: int = 3,
        warmup_seconds: float = 0.0,
        alternate_groups: bool = True,
        save_all_rounds: bool = False,
        cli_args: list[str] | None = None,
    ) -> None:
        if warmup_images < 0:
            raise ValueError("warmup_images must be >= 0")
        if not math.isfinite(warmup_seconds) or warmup_seconds < 0:
            raise ValueError("warmup_seconds must be a finite number >= 0")
        self.plan, self.out, self.python, self.port = plan, out, python, port
        self.warmup_images = warmup_images
        self.warmup_seconds = warmup_seconds
        self.alternate_groups = alternate_groups
        self.save_all_rounds = save_all_rounds
        self.cli_args = list(cli_args) if cli_args is not None else []
        self.trace = out / "trace.jsonl"
        self.group_metadata: list[dict[str, Any]] = []

    def _has_pending_work(self) -> bool:
        done = {(r["variant"], r["prompt"], r["seed"], r["round"]) for r in read_rows(self.out)}
        for round_no in range(self.plan["rounds"]):
            for names in server_groups(self.plan):
                if schedule(self.plan, names, round_no, done):
                    return True
        return False

    def write_provenance(self) -> Path:
        path = self.out / "provenance.json"
        provenance = collect_provenance(
            self.plan,
            python=self.python,
            cli_args=self.cli_args,
            warmup_images=self.warmup_images,
            warmup_seconds=self.warmup_seconds,
            alternate_groups=self.alternate_groups,
        )
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            merged, updated = _merge_or_validate_provenance(existing, provenance, self.out)
            if updated:
                path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return path
        path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def draw(self, server, name: str, prompt: dict, seed: int) -> tuple[dict, str, str]:
        """One image: its stages (with ``wall`` and ``http_base64_delta``), its PNG as base64, its infotext."""

        body = {"save_images": True, **self.plan["request"], **self.plan["variants"][name].get("request", {}), "prompt": prompt["prompt"], "seed": seed}
        self.trace.write_text("", encoding="utf-8")
        start = time.perf_counter()
        answer = server.request("POST", "/sdapi/v1/txt2img", body, timeout=3600)
        wall = time.perf_counter() - start
        records = [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]
        record = [entry for entry in records if entry["e"] == "stages"][-1]
        row = {
            "wall": round(wall, 4),
            "http_base64_delta": round(wall - record["total"], 4),
            **{key: record[key] for key in ("total", "stages", "dit_steps", "peak_mb")},
        }
        if "fp8_mode" in record:
            row["fp8_mode"] = record["fp8_mode"]
        if "int8_backend" in record:
            row["int8_backend"] = record["int8_backend"]
        if "rowwise_fallback_count" in record:
            row["rowwise_fallback_count"] = record["rowwise_fallback_count"]
        if isinstance(record.get("adaptive_cfg"), dict):
            row["adaptive_cfg"] = record["adaptive_cfg"]
        if _variant_requests_int8(self.plan, name) and row.get("int8_backend") == "unsupported":
            row["quant_unsupported"] = True
        return row, answer["images"][0], json.loads(answer["info"])["infotexts"][0]

    def _warmup(self, server, variants: list[str]) -> int:
        if not math.isfinite(self.warmup_seconds) or self.warmup_seconds < 0:
            raise ValueError("warmup_seconds must be a finite number >= 0")
        drawn = 0
        warmup_start = time.perf_counter()
        warmup_prompt = {"prompt": "a grey stone on a table"}
        for _ in range(self.warmup_images):
            for name in variants:
                self.draw(server, name, warmup_prompt, 1)
                drawn += 1
        if self.warmup_seconds > 0 and variants:
            extra = 0
            while time.perf_counter() - warmup_start < self.warmup_seconds:
                self.draw(server, variants[extra % len(variants)], warmup_prompt, 1)
                drawn += 1
                extra += 1
        return drawn

    def _confirm_checkpoint(self, loaded: str | None, names: list[str], variant: dict) -> None:
        """The reload message reports the loaded title, even if a saved option fell back."""
        resolved = _resolve_checkpoint_path(loaded, _checkpoint_search_dirs_for_variant(variant)) if loaded else None
        if resolved is None:
            raise SystemExit(f"Cannot verify the loaded checkpoint {loaded!r}. Set options.sd_model_checkpoint to a unique model.")
        model, digest = resolved
        actual = {"path": str(model), "size_bytes": _checkpoint_size(model), "sha256": digest}
        path = self.out / "provenance.json"
        provenance = json.loads(path.read_text(encoding="utf-8"))
        measured = {row["variant"] for row in read_rows(self.out)}
        changed = False
        for entry in provenance["checkpoints"]:
            if not set(names).intersection(entry["group"]) or all(entry.get(k) == v for k, v in actual.items()):
                continue
            if measured.intersection(entry["group"]):
                raise SystemExit(f"{self.out} holds results from another checkpoint: use a new folder")
            if entry["name"] != "server default":
                raise SystemExit(f"Loaded checkpoint {loaded!r} does not match requested checkpoint {entry['name']!r}. Use a unique model title.")
            entry.update(actual)
            changed = True
        if changed:
            path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def run_group(self, names: list[str], round_no: int) -> None:
        todo = schedule(self.plan, names, round_no, {(r["variant"], r["prompt"], r["seed"], r["round"]) for r in read_rows(self.out)})
        if not todo:
            return
        variant = self.plan["variants"][names[0]]
        env = {"REMI_PERF_STAGES": "1", "REMI_PERF_TRACE": str(self.trace), **variant.get("env", {})}
        data = self.out / "data" / names[0]  # one per group: a server saves its settings there
        data.mkdir(parents=True, exist_ok=True)
        server = smoke_real.Server(self.python, self.port, data, self.out / f"server-{names[0]}-{round_no}.log", variant.get("args"), env=env, launcher=str(HERE / "serve_traced.py"))
        try:
            if not server.wait_ready(900):
                raise RuntimeError(f"the server did not start: {server.log_path}")
            server.request("PATCH", "/api/v2/options", {"live_previews_enable": False, **self.plan["options"], **variant.get("options", {})}, timeout=1800)
            reload_start = time.perf_counter()
            reload_result = server.request("POST", "/api/v2/models/reload", {"force": False}, timeout=1800)
            reload_wall_s = round(time.perf_counter() - reload_start, 4)
            loaded = reload_result.get("message") if isinstance(reload_result, dict) else None
            self._confirm_checkpoint(loaded if isinstance(loaded, str) else None, names, variant)
            reload_id = uuid.uuid4().hex
            self.group_metadata.append({"round": round_no, "group": list(names), "reload_wall_s": reload_wall_s})
            self._warmup(server, list(dict.fromkeys(name for name, _, _ in todo)))
            with open(self.out / "results.jsonl", "a", encoding="utf-8") as results:
                for name, prompt, seed in todo:
                    row, image, infotext = self.draw(server, name, prompt, seed)
                    decoded = smoke_real.decode(image)
                    image_sha256 = _image_sha256(decoded)
                    if round_no == 0:
                        target = self.out / "images" / name / f"{prompt['id']}-{seed}.png"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        decoded.save(target)
                    if self.save_all_rounds:
                        round_target = self.out / "images" / name / f"round-{round_no}" / f"{prompt['id']}-{seed}.png"
                        round_target.parent.mkdir(parents=True, exist_ok=True)
                        decoded.save(round_target)
                    results.write(json.dumps({"variant": name, "prompt": prompt["id"], "seed": seed, "round": round_no, "reload_id": reload_id, "reload_wall_s": reload_wall_s, "image_sha256": image_sha256, **row, "infotext": infotext}, ensure_ascii=False) + "\n")
                    results.flush()
                    if row.get("quant_unsupported"):
                        suffix = " [UNSUPPORTED: INT8 fell back to full precision]"
                    elif _variant_requests_int8(self.plan, name) and not row.get("int8_backend"):
                        suffix = " [UNVERIFIED: no INT8 backend recorded]"
                    else:
                        suffix = ""
                    print(f"round {round_no} {name} {prompt['id']}-{seed}: {row['wall']:.2f} s{suffix}", flush=True)
        finally:
            server.stop()

    def run(self) -> None:
        if not self._has_pending_work():
            return
        self.write_provenance()
        groups = server_groups(self.plan)
        for round_no in range(self.plan["rounds"]):
            order = list(reversed(groups)) if (self.alternate_groups and round_no % 2 == 1) else groups
            for names in order:
                self.run_group(names, round_no)


def _image_sha256(image) -> str:
    """SHA-256 digest of decoded RGB pixel bytes (ignores PNG metadata/compression)."""

    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def spread(rows: list[dict]) -> float:
    """How far apart the rounds' medians are, in percent (0 for a single round)."""

    rounds = defaultdict(list)
    for row in rows:
        rounds[row["round"]].append(row["wall"])
    medians = [statistics.median(walls) for walls in rounds.values()]
    if not medians or min(medians) <= 0:
        return 0.0
    return (max(medians) / min(medians) - 1) * 100


def _cross_round_hash_mismatches(rows: list[dict]) -> dict[str, list[str]]:
    """Return ``{variant: ["prompt-seed", ...]}`` for any ``(variant, prompt, seed)`` with >1 distinct ``image_sha256``."""

    grouped: dict[tuple[str, Any, Any], set[str]] = defaultdict(set)
    for row in rows:
        digest = row.get("image_sha256")
        if not digest:
            continue
        grouped[(row["variant"], row.get("prompt"), row.get("seed"))].add(str(digest))
    mismatches: dict[str, list[str]] = defaultdict(list)
    for (variant, prompt, seed), digests in sorted(grouped.items(), key=lambda item: (str(item[0][0]), str(item[0][1]), str(item[0][2]))):
        if len(digests) > 1:
            mismatches[variant].append(f"{prompt}-{seed}")
    return dict(mismatches)


def collect_report_warnings(plan: dict, rows: list[dict], *, max_spread_pct: float = 3.0) -> list[str]:
    """Return all warning messages for ``report`` and ``--strict-gate``."""

    found = {name: [row for row in rows if row["variant"] == name] for name in plan["variants"]}
    found = {name: mine for name, mine in found.items() if mine}
    unverified = {name for name, mine in found.items() if _variant_requests_int8(plan, name) and any(not row.get("int8_backend") for row in mine)}
    unsupported = {name for name, mine in found.items() if any(row.get("quant_unsupported") or row.get("int8_backend") == "unsupported" for row in mine)}
    warnings: list[str] = []
    if unverified:
        warnings.append(f"Warning: {', '.join(sorted(unverified))} has no recorded INT8 backend. Rerun before comparing performance.")
    if unsupported:
        joined = ", ".join(sorted(unsupported))
        warnings.append(f"Warning: {joined} fell back to full precision (no active INT8 GEMM backend); exclude from FP8 vs INT8 comparisons.")
    mismatches = _cross_round_hash_mismatches([row for mine in found.values() for row in mine])
    if mismatches:
        details = ", ".join(f"{variant} ({', '.join(items)})" for variant, items in sorted(mismatches.items()))
        warnings.append(f"Warning: cross-round image_sha256 mismatch detected for {details}.")
    high_spread = [(name, spread(mine)) for name, mine in found.items() if spread(mine) > max_spread_pct]
    if high_spread:
        details = ", ".join(f"{name} ({pct:.1f}%)" for name, pct in high_spread)
        warnings.append(f"Warning: inter-round spread exceeds {max_spread_pct:.1f}% for {details}.")
    rowwise_fallbacks = [(name, total) for name, mine in found.items() if (total := sum(int(row.get("rowwise_fallback_count") or 0) for row in mine)) > 0]
    if rowwise_fallbacks:
        details = ", ".join(f"{name} ({total})" for name, total in rowwise_fallbacks)
        warnings.append(f"Warning: rowwise_fallback_count > 0 for {details}.")
    return warnings


def _row_http_base64_delta(row: dict) -> float | None:
    if row.get("http_base64_delta") is not None:
        return float(row["http_base64_delta"])
    if row.get("total") is not None and row.get("wall") is not None:
        return round(float(row["wall"]) - float(row["total"]), 4)
    return None


def _variant_reload_events(mine: list[dict]) -> list[float]:
    """Return one ``reload_wall_s`` per distinct reload event for a variant."""

    seen_ids: set[str] = set()
    seen_legacy: set[tuple[Any, float]] = set()
    events: list[float] = []
    for row in mine:
        val = row.get("reload_wall_s")
        if val is None:
            continue
        reload_val = float(val)
        reload_id = row.get("reload_id")
        if reload_id is not None:
            key = str(reload_id)
            if key in seen_ids:
                continue
            seen_ids.add(key)
        else:
            legacy_key = (row.get("round"), reload_val)
            if legacy_key in seen_legacy:
                continue
            seen_legacy.add(legacy_key)
        events.append(reload_val)
    return events


def report(plan: dict, rows: list[dict]) -> str:
    """Medians per variant: the request, its stages, a DiT step, peak memory, model reload wall time (``POST /api/v2/models/reload``), and HTTP/base64 delta."""

    headers = ["Variant", "Images", "Request (s)", "Speed-up", "Spread", *STAGES, "DiT step (ms)", "Peak (MiB)", "reload_wall_s", "http_base64_delta"]
    has_quant = any("fp8_mode" in row or "int8_backend" in row or "rowwise_fallback_count" in row or "quant_unsupported" in row for row in rows)
    has_quant = has_quant or any(_variant_requests_int8(plan, row["variant"]) for row in rows)
    has_adaptive_cfg = any(isinstance(row.get("adaptive_cfg"), dict) for row in rows)
    if has_quant:
        headers.extend(["Quant mode", "Rowwise fallbacks"])
    if has_adaptive_cfg:
        headers.append("Adaptive CFG skip")
    lines = [f"| {' | '.join(headers)} |", "|---|" + "---:|" * (len(headers) - 1)]
    found = {name: [row for row in rows if row["variant"] == name] for name in plan["variants"]}
    found = {name: mine for name, mine in found.items() if mine}
    walls = {name: statistics.median(row["wall"] for row in mine) for name, mine in found.items()}
    # Old data may lack telemetry. Neither a fallback nor an unverified baseline
    # is evidence of relative INT8 performance.
    unverified = {name for name, mine in found.items() if _variant_requests_int8(plan, name) and any(not row.get("int8_backend") for row in mine)}
    unsupported = {name for name, mine in found.items() if any(row.get("quant_unsupported") or row.get("int8_backend") == "unsupported" for row in mine)}
    excluded = unverified | unsupported
    baseline = next(iter(found), None)
    for name, mine in found.items():
        speed_up = "-" if baseline is None or baseline in excluded or name in excluded else f"{walls[baseline] / walls[name]:.2f}x"
        stages = [f"{statistics.median(row['stages'].get(stage, 0.0) for row in mine):.2f}" for stage in STAGES]
        step = statistics.median(seconds for row in mine for seconds in row["dit_steps"]) * 1000
        peak = max(row["peak_mb"] or 0 for row in mine)
        reloads = _variant_reload_events(mine)
        deltas = [delta for row in mine if (delta := _row_http_base64_delta(row)) is not None]
        reload_str = f"{statistics.median(reloads):.2f}" if reloads else "-"
        delta_str = f"{statistics.median(deltas):.2f}" if deltas else "-"
        cells = [name, str(len(mine)), f"{walls[name]:.2f}", speed_up, f"{spread(mine):.1f}%", *stages, f"{step:.0f}", str(peak), reload_str, delta_str]
        if has_quant:
            labels: list[str] = []
            for row in mine:
                if row.get("fp8_mode"):
                    labels.append(str(row["fp8_mode"]))
                if row.get("quant_unsupported") or row.get("int8_backend") == "unsupported":
                    labels.append("int8:unsupported")
                elif row.get("int8_backend"):
                    labels.append(f"int8:{row['int8_backend']}")
                elif name in unverified:
                    labels.append("int8:unverified")
            modes = list(dict.fromkeys(labels))
            mode_str = ",".join(modes) if modes else "-"
            fallbacks = sum(int(row.get("rowwise_fallback_count") or 0) for row in mine)
            cells.extend([mode_str, str(fallbacks)])
        if has_adaptive_cfg:
            acfg_rows = [row["adaptive_cfg"] for row in mine if isinstance(row.get("adaptive_cfg"), dict)]
            if acfg_rows:
                total_steps = sum(int(entry.get("total_steps") or 0) for entry in acfg_rows)
                uncond_skipped = sum(int(entry.get("uncond_skipped") or 0) for entry in acfg_rows)
                ratio = (uncond_skipped / total_steps * 100.0) if total_steps > 0 else 0.0
                cells.append(f"{uncond_skipped}/{total_steps} ({ratio:.1f}%)")
            else:
                cells.append("-")
        lines.append(f"| {' | '.join(cells)} |")
    for warning in collect_report_warnings(plan, rows):
        lines.append(f"\n{warning}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--python", default=sys.executable, help="the WebUI's interpreter")
    parser.add_argument("--port", type=int, default=7893)
    parser.add_argument("--report", action="store_true", help="only print the table of the results so far")
    parser.add_argument("--warmup-images", type=int, default=3, help="warmup images to discard per variant before timing (default: 3)")
    parser.add_argument("--warmup-seconds", type=float, default=0.0, help="optional minimum warmup duration in seconds per server group")
    parser.add_argument("--alternate-groups", action=argparse.BooleanOptionalAction, default=True, help="reverse server_groups order on odd rounds (default: enabled)")
    parser.add_argument("--save-all-rounds", action="store_true", help="persist per-round PNGs under images/<variant>/round-<r>/ in addition to round-0 paths")
    parser.add_argument("--strict-gate", action="store_true", help="exit non-zero if any report warning or gate violation is present")
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    options = parser.parse_args(argv)
    if options.warmup_images < 0:
        parser.error("--warmup-images must be >= 0")
    if not math.isfinite(options.warmup_seconds) or options.warmup_seconds < 0:
        parser.error("--warmup-seconds must be a finite number >= 0")
    plan, out = _read_plan(options.plan), options.out.resolve()
    if not options.report:
        out.mkdir(parents=True, exist_ok=True)
    check_plan(plan, out, write=not options.report)
    _apply_checkpoint_overrides(plan)
    if not options.report:
        Bench(
            plan,
            out,
            options.python,
            options.port,
            warmup_images=options.warmup_images,
            warmup_seconds=options.warmup_seconds,
            alternate_groups=options.alternate_groups,
            save_all_rounds=options.save_all_rounds,
            cli_args=raw_argv,
        ).run()
    rows = read_rows(out)
    print(report(plan, rows))
    if options.strict_gate and collect_report_warnings(plan, rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
