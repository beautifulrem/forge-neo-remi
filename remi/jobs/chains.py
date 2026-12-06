"""Non-node linear multi-stage pipelines (:class:`JobChain` & :class:`StageRun`)
with content-addressed stage caching and zero-node partial re-execution.

Supported ordered stage kinds:
- ``prompt_upsample`` — optional multimodal/local Prompt Upsampler (PUP)
- ``generate`` — base generation (``txt2img`` / ``img2img``)
- ``refine`` — refinement pass (``img2img`` / Inpaint / ADetailer)
- ``finish`` — finishing pass (Hires ``upscale_from`` or ``extras``)

Each stage's deterministic ``stage_hash`` hashes its canonical parameters,
its upstream stage's hash/output file IDs/prompt, and the fingerprint of the
model loaded when the stage runs. Re-running a chain after tweaking a downstream
stage (e.g. ``refine`` or ``finish``) automatically reuses cached upstream stage
output ``file_id``s without re-executing unchanged upstream stages.

A stage whose seed is random (``-1`` or unset) makes a new image every time,
so its hash is salted with the chain id: re-running that chain reuses it, a
new chain does not.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from remi.files import FileStore
from remi.jobs import texts
from remi.jobs.chain_store import (
    CHAIN_STATUSES,
    DEFAULT_STAGE_TABS,
    SEEDED_TABS,
    STAGE_KINDS,
    STAGE_STATUSES,
    TERMINAL_CHAIN_STATUSES,
    CachedStageOutput,
    ChainError,
    ChainStore,
    ChainTemplate,
    JobChain,
    StageRun,
    StageSpec,
    chain_json,
    check_stages_finite,
    compute_stage_hash,
    stage_json,
    template_json,
    uses_random_seed,
)
from remi.jobs.chain_store import (
    MAX_STAGE_CACHE_ENTRIES as MAX_STAGE_CACHE_ENTRIES,
)
from remi.jobs.chain_store import (
    MAX_STAGES as MAX_STAGES,
)
from remi.jobs.chain_store import (
    STAGE_HASH_VERSION as STAGE_HASH_VERSION,
)
from remi.jobs.queue import JobQueue, Submission
from remi.jobs.store import CANCELLED, COMPLETED, FAILED, INTERRUPTED, Job
from remi.realtime import EventBus
from remi.ui.sentence import Sentence

log = logging.getLogger(__name__)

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
    base = os.path.basename(name)
    for root_dir in search_dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        direct = os.path.join(root_dir, name)
        if os.path.exists(direct):
            return direct
        for cur, dirs, files in os.walk(root_dir):
            if base in files or (allow_dirs and base in dirs):
                return os.path.join(cur, base)
    return None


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
    try:
        from modules import paths, shared

        cmd_opts = getattr(shared, "cmd_opts", None)
        search_dirs = [
            os.path.join(paths.models_path, "VAE"),
            os.path.join(paths.models_path, "text_encoder"),
            *(getattr(cmd_opts, "vae_dirs", None) or ()),
            *(getattr(cmd_opts, "text_encoder_dirs", None) or ()),
        ]
        return _find_in_dirs(text, search_dirs, allow_dirs=True)
    except Exception:
        return None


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
    try:
        from modules import paths, shared

        search_dirs = [
            os.path.join(paths.models_path, "VAE"),
            *(getattr(getattr(shared, "cmd_opts", None), "vae_dirs", None) or ()),
        ]
        found = _find_in_dirs(vae_name, search_dirs)
        if found is not None:
            return _file_identity(found)
    except Exception:
        pass
    return ""


def _resolve_lora_identity(name: str) -> str:
    clean = name.strip()
    if not clean or clean == "None":
        return ""
    if os.path.exists(clean):
        return _file_identity(clean)
    networks_mod = sys.modules.get("networks")
    if networks_mod is not None:
        for attr in ("available_networks", "available_network_aliases"):
            mapping = getattr(networks_mod, attr, None) or {}
            entry = mapping.get(clean) or mapping.get(os.path.splitext(clean)[0])
            filename = getattr(entry, "filename", None) if entry is not None else None
            if filename and os.path.exists(filename):
                return _file_identity(filename)
    try:
        from modules import paths, shared

        cmd_opts = getattr(shared, "cmd_opts", None)
        lora_dirs = [
            getattr(cmd_opts, "lora_dir", None),
            getattr(cmd_opts, "lyco_dir_backcompat", None),
            os.path.join(paths.models_path, "Lora"),
        ]
        stem = os.path.splitext(os.path.basename(clean))[0]
        for root_dir in lora_dirs:
            if not root_dir or not os.path.isdir(root_dir):
                continue
            for cur, _dirs, files in os.walk(root_dir):
                for fname in files:
                    if fname == clean or os.path.splitext(fname)[0] == stem:
                        return _file_identity(os.path.join(cur, fname))
    except Exception:
        pass
    return ""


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
    resolved = [f"{name}@{_resolve_lora_identity(name)}" for name in sorted(names)]
    return ",".join(resolved)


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
        module_parts: list[str] = []
        for mod in modules:
            resolved = _resolve_module_path(mod)
            module_parts.append(f"{mod}@{_file_identity(resolved or mod)}")
        vae = str(setting("sd_vae", "") or "")
        vae_id = _resolve_vae_identity(vae)
        sd_lora = str(setting("sd_lora", "") or "")
        lora_id = _resolve_lora_identity(sd_lora) if sd_lora and sd_lora != "None" else ""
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


UpsamplerFunc = Callable[[StageRun, str | None, Sequence[str]], str]


def _default_upsampler(stage: StageRun, upstream_prompt: str | None, upstream_outputs: Sequence[str], *, config: Any = None) -> str:
    """Default ``prompt_upsample`` stage handler (``remi.prompt_tools.pup``);
    ``config``: the prompt tools' provider (endpoint, model, key), as
    ``POST /prompt-tools/upsample`` passes it.

    Errors propagate: the stage fails instead of passing the base prompt on
    as if it had been upsampled (and caching that)."""

    base_prompt = str(stage.core.get("prompt") or upstream_prompt or "")
    if not base_prompt.strip():
        return base_prompt
    from remi.prompt_tools.translate import TranslationError

    cfg = stage.config or {}
    local_model_path = cfg.get("local_model_path")
    if local_model_path:
        from modules import shared

        # the same guard as the upsample route: a client-given path is a server folder
        if getattr(getattr(shared, "cmd_opts", None), "hide_ui_dir_config", False):
            raise TranslationError(Sentence("local_model_path is disabled under --hide-ui-dir-config"), 403)
    else:
        from remi.prompt_tools import registry

        # the endpoint is the prompt tools' provider: off with them, as the upsample route is
        if not registry.tools_enabled:
            raise TranslationError(Sentence("the prompt tools are disabled"), 409)
    from remi.prompt_tools.pup import upsample_prompt

    res = upsample_prompt(
        base_prompt,
        model_family=cfg.get("model_family"),
        aspect_ratio=cfg.get("aspect_ratio"),
        bbox_draft=cfg.get("bbox_draft"),
        mode=str(cfg.get("mode") or "auto"),
        local_model_path=local_model_path,
        config=config,
    )
    return res.prompt


def _stage_images(job: Job) -> list[str]:
    """The images a stage hands on: its results, not the grid or extra images
    (ControlNet maps) that come with them."""

    return [out["id"] for out in (job.outputs or []) if isinstance(out, Mapping) and out.get("kind", "image") == "image" and not out.get("role") and isinstance(out.get("id"), str)]


class ChainRunner:
    """Orchestrates linear multi-stage pipelines over :class:`JobQueue` with stage caching.

    ``model_fingerprint`` describes the model loaded now; it is read when a
    stage is looked up and again when its job finishes (a model picked while
    it waited is the one it ran on). A chain's stored ``model_fingerprint`` is
    the caller's extra salt, never a substitute for it."""

    def __init__(
        self,
        store: ChainStore,
        queue: JobQueue,
        files: FileStore,
        bus: EventBus,
        *,
        upsampler: UpsamplerFunc | None = None,
        model_fingerprint: Callable[[], str] = _default_model_fingerprint,
        upsample_identity: Callable[[], str] = lambda: "",
    ) -> None:
        self.store = store
        self.queue = queue
        self.files = files
        self.bus = bus
        self.upsampler = upsampler or _default_upsampler
        self.model_fingerprint = model_fingerprint
        self.upsample_identity = upsample_identity
        """the endpoint and model ``upsampler`` asks (never its API key): part of
        a ``prompt_upsample`` stage's hash, as the model is of a generation's"""
        self._lock = threading.RLock()
        self._threads: set[threading.Thread] = set()
        self._run_fingerprints: dict[str, str] = {}
        self._local_upsample_guard = threading.Lock()
        self._local_upsample: str | None = None
        """the chain whose local model's upsample stage runs now, behind the generation lock (one at
        a time): set while the queue's state is that stage's to flip, so Cancel stops it as Interrupt does"""
        """job id → the model fingerprint when the stage job started"""
        self._unhook = queue.add_completion_hook(self.on_job_finished)
        self._unhook_start: Callable[[], None] | None = queue.add_start_hook(self._on_job_started)
        self._unhook_busy: Callable[[], None] | None = queue.add_busy_check(self.busy)

    def close(self) -> None:
        if self._unhook is not None:
            self._unhook()
            self._unhook = None
        if self._unhook_start is not None:
            self._unhook_start()
            self._unhook_start = None
        if self._unhook_busy is not None:
            self._unhook_busy()
            self._unhook_busy = None
        for thread in list(self._threads):
            thread.join(timeout=10)
        self.store.close()

    def busy(self) -> bool:
        """Whether a pipeline is still queued or running (its next stage may
        not be a queued job yet: prompt upsampling runs on its own thread)."""

        _chains, _cursor, total = self.store.list_chains(status="queued,running", limit=1)
        return total > 0

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Wait for inline stages (prompt upsampling) running in the background."""

        deadline = time.monotonic() + timeout
        for thread in list(self._threads):
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return not any(thread.is_alive() for thread in self._threads)

    def _fingerprint(self, salt: str = "", *, model: str | None = None) -> str:
        fp = self.model_fingerprint() if model is None else model
        return f"{fp}#{salt}" if salt else fp

    def _on_job_started(self, job: Job) -> None:
        # the model is in place now (a pick held while the job waited was applied just before);
        # settings changed while it runs need not have reached it, so this is the fingerprint it ran with
        if job.meta.get("chain_id"):
            self._run_fingerprints[job.id] = self.model_fingerprint()

    def _stage_hash(
        self,
        spec: StageSpec,
        upstream: tuple[str, Sequence[str], str | None],
        *,
        fingerprint: str,
        chain_id: str | None,
    ) -> str:
        upstream_hash, upstream_outputs, upstream_prompt = upstream
        salt = ""
        if uses_random_seed(spec):
            # a new chain draws a new seed; without a chain (a preview) nothing can match
            salt = f"chain:{chain_id}" if chain_id else f"once:{secrets.token_hex(8)}"
        if spec.kind == "prompt_upsample":
            # another endpoint or model writes another prompt (a local model is in the config)
            provider = "local" if spec.config.get("local_model_path") else self.upsample_identity()
            fingerprint = f"{fingerprint}|upsample:{provider}"
        elif spec.tab in SEEDED_TABS:
            lora_ids = _prompt_lora_identities(
                spec.core.get("prompt") or upstream_prompt,
                spec.core.get("negative_prompt"),
            )
            if lora_ids:
                fingerprint = f"{fingerprint}|loras:{lora_ids}"
        return compute_stage_hash(
            spec,
            upstream_hash=upstream_hash,
            upstream_outputs=upstream_outputs,
            upstream_prompt=upstream_prompt,
            model_fingerprint=fingerprint,
            salt=salt,
        )

    def _cache_valid(self, entry: CachedStageOutput | None) -> bool:
        if entry is None:
            return False
        if entry.kind == "prompt_upsample":
            return entry.output_prompt is not None
        if not entry.output_file_ids:
            return False
        return all(self.files.get(fid) is not None for fid in entry.output_file_ids)

    def plan_chain(
        self,
        stages: Sequence[StageSpec],
        *,
        model_fingerprint: str | None = None,
        chain_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Dry-run cache evaluation: reports per-stage ``stage_hash`` and ``cache_hit``.

        ``chain_id``: plan a re-run of that chain (its random-seed stages can
        hit); without it a random-seed stage always runs. Disabled stages pass
        their upstream on untouched, as :meth:`_advance` does."""

        check_stages_finite(stages)
        salt = model_fingerprint
        if salt is None and chain_id:
            existing = self.store.get_chain(chain_id)
            salt = existing.model_fingerprint if existing is not None else ""
        fp = self._fingerprint(salt or "")
        plan: list[dict[str, Any]] = []
        upstream_hash = ""
        upstream_outputs: list[str] = []
        upstream_prompt: str | None = None
        chain_cache_intact = True

        for idx, spec in enumerate(stages):
            stage_hash = self._stage_hash(spec, (upstream_hash, upstream_outputs, upstream_prompt), fingerprint=fp, chain_id=chain_id)
            entry = {"index": idx, "kind": spec.kind, "name": spec.name, "enabled": bool(spec.enabled), "stage_hash": stage_hash, "cache_hit": False, "cached_outputs": [], "cached_prompt": None}
            if not spec.enabled:
                plan.append(entry)
                continue
            cached = self.store.get_cached(stage_hash) if chain_cache_intact else None
            upstream_hash = stage_hash
            if self._cache_valid(cached) and cached is not None:
                if cached.output_file_ids:
                    upstream_outputs = list(cached.output_file_ids)
                if cached.output_prompt is not None:
                    upstream_prompt = cached.output_prompt
                entry.update(cache_hit=True, cached_outputs=list(cached.output_file_ids), cached_prompt=cached.output_prompt)
            else:
                chain_cache_intact = False
                upstream_outputs = []
            plan.append(entry)
        return plan

    def create_chain(
        self,
        stages: Sequence[StageSpec],
        *,
        name: str = "",
        run_now: bool = True,
        priority: int = 0,
        user: str | None = None,
        model_fingerprint: str | None = None,
    ) -> JobChain:
        """``model_fingerprint``: extra salt for the stage hashes (what else the
        caller knows the output depends on), added to the loaded model's."""

        chain = self.store.create_chain(stages, name=name, priority=priority, user=user, model_fingerprint=model_fingerprint or "", status="queued" if run_now else "paused")
        self._publish_chain(chain)
        if run_now:
            return self._advance(chain.id)
        return chain

    def rerun_chain(
        self,
        chain_id: str,
        *,
        stages: Sequence[StageSpec] | None = None,
        from_stage: int | None = None,
        force_stages: Sequence[int] = (),
        model_fingerprint: str | None = None,
    ) -> JobChain:
        with self._lock:
            chain = self.store.get_chain(chain_id)
            if chain is None:
                raise ChainError(Sentence("no chain {{id}}", id=repr(chain_id)), status=404)
            if chain.status == "running" or any(st.status == "running" for st in chain.stages):
                raise ChainError(Sentence("cancel or pause the running chain before re-running"), status=409)
            if stages is not None:
                self.store.replace_stages(chain_id, stages)
            else:
                self.store.reset_stages(chain_id)
            forced = {int(i) for i in force_stages}
            if from_stage is not None:
                total = len(stages) if stages is not None else len(chain.stages)
                forced |= set(range(max(0, int(from_stage)), total))
            self.store.set_forced(chain_id, forced)
            salt = model_fingerprint if model_fingerprint is not None else chain.model_fingerprint
            self.store.update_chain(chain_id, status="queued", current_stage=0, model_fingerprint=salt, error=None, started=None, finished=None)
        return self._advance(chain_id)

    def pause_chain(self, chain_id: str) -> JobChain:
        with self._lock:
            chain = self.store.get_chain(chain_id)
            if chain is None:
                raise ChainError(Sentence("no chain {{id}}", id=repr(chain_id)), status=404)
            if chain.status in TERMINAL_CHAIN_STATUSES:
                raise ChainError(Sentence("cannot pause chain in status {{status}}", status=repr(chain.status)), status=409)
            updated = self.store.update_chain(chain_id, status="paused")
            assert updated is not None
            self._publish_chain(updated)
            return updated

    def resume_chain(self, chain_id: str) -> JobChain:
        """Continue a paused chain (a stage still running finishes first)."""

        with self._lock:
            chain = self.store.get_chain(chain_id)
            if chain is None:
                raise ChainError(Sentence("no chain {{id}}", id=repr(chain_id)), status=404)
            if chain.status != "paused":
                raise ChainError(Sentence("chain is {{status}}, not paused", status=repr(chain.status)), status=409)
            running = any(st.status == "running" for st in chain.stages)
            updated = self.store.update_chain(chain_id, status="running" if running else "queued")
            assert updated is not None
            if running:
                self._publish_chain(updated)
                return updated
        return self._advance(chain_id)

    def cancel_chain(self, chain_id: str) -> JobChain:
        with self._lock:
            chain = self.store.get_chain(chain_id)
            if chain is None:
                raise ChainError(Sentence("no chain {{id}}", id=repr(chain_id)), status=404)
            if chain.status in TERMINAL_CHAIN_STATUSES:
                raise ChainError(Sentence("chain is already {{status}}", status=chain.status), status=409)
            now = time.time()
            active_jobs = [st.job_id for st in chain.stages if st.status == "running" and st.job_id]
            for st in chain.stages:
                if st.status in ("pending", "running"):
                    self.store.update_stage(chain_id, st.index, status="cancelled", finished=now)
            updated = self.store.update_chain(chain_id, status="cancelled", finished=now)
            self.store.set_forced(chain_id, set())
        for job_id in active_jobs:
            try:
                self.queue.interrupt(job_id)
            except Exception:
                pass
        # a local model's upsample stage is no job: it stops on the queue's state, which is its own
        # while it runs (it holds the generation lock); a stage asking an endpoint runs beside jobs
        with self._local_upsample_guard:
            if self._local_upsample == chain_id:
                state = self.queue.state()
                if state is not None:
                    state.interrupt()
        assert updated is not None
        self._publish_chain(updated)
        return updated

    def delete_chain(self, chain_id: str) -> bool:
        with self._lock:  # not between a resume or re-run and the stage job it queues
            chain = self.store.get_chain(chain_id)
            if chain is None:
                return False
            if chain.status == "running" or any(st.status == "running" for st in chain.stages):
                raise ChainError(Sentence("cannot delete a running chain; cancel it first"), status=409)
            return self.store.delete_chain(chain_id)

    def reconcile(self) -> int:
        """Settle chains a previous process left mid-run (call once the queue
        has started, so jobs it left running are already marked interrupted).

        A stage whose job finished is recorded as if the job had just ended; a
        stage whose job is gone, or an inline stage nobody runs any more,
        cancels its chain (also a paused one); queued chains continue. Returns
        how many chains moved."""

        moved = 0
        cursor: str | None = None
        while True:
            chains, cursor, _total = self.store.list_chains(status="queued,running,paused", cursor=cursor, limit=200)
            for chain in chains:
                if self._reconcile_one(chain):
                    moved += 1
            if cursor is None:
                return moved

    def _reconcile_one(self, chain: JobChain) -> bool:
        from remi.jobs.store import FINISHED

        finished_jobs: list[Job] = []
        with self._lock:
            now = time.time()
            for stage in chain.stages:
                if stage.status == "pending" and stage.job_id is None and stage.started is not None:
                    find_orphan = getattr(self.queue.store, "find_chain_stage_job", None)
                    orphan = find_orphan(chain.id, stage.index, stage_started=stage.started) if callable(find_orphan) else None
                    if orphan is not None:
                        self.store.update_stage(chain.id, stage.index, status="running", job_id=orphan.id)
                        if orphan.status in FINISHED:
                            finished_jobs.append(orphan)
                            continue
                        return False
                if stage.status != "running":
                    continue
                job = self.queue.store.get(stage.job_id) if stage.job_id and stage.kind != "prompt_upsample" else None
                if job is not None and job.status in FINISHED:
                    finished_jobs.append(job)
                elif job is None:
                    error = texts.STAGE_SERVER_STOPPED if stage.kind == "prompt_upsample" or not stage.job_id else texts.STAGE_JOB_DELETED
                    self.store.update_stage(chain.id, stage.index, status="cancelled", error=error, finished=now)
                    updated = self.store.update_chain(chain.id, status="cancelled", error=error, finished=now)
                    self.store.set_forced(chain.id, set())
                    assert updated is not None
                    self._publish_chain(updated)
                    return True
                else:
                    return False  # still queued: its hook will move the chain on
        if not finished_jobs and chain.status == "paused":
            return False  # nothing was running: it waits for its resume
        for job in finished_jobs:
            self.on_job_finished(job)
        if not finished_jobs:
            self._advance(chain.id)
        return True

    def _upstream_state(self, chain: JobChain, before_index: int) -> tuple[str, list[str], str | None]:
        upstream_hash = ""
        upstream_outputs: list[str] = []
        upstream_prompt: str | None = None
        for st in chain.stages:
            if st.index >= before_index:
                break
            if st.stage_hash:
                upstream_hash = st.stage_hash
            if st.output_file_ids:
                upstream_outputs = list(st.output_file_ids)
            if st.output_prompt is not None:
                upstream_prompt = st.output_prompt
        return upstream_hash, upstream_outputs, upstream_prompt

    def _build_stage_submission(self, chain: JobChain, stage: StageRun, upstream_outputs: list[str], upstream_prompt: str | None) -> Submission:
        core = dict(stage.core)
        scripts = {k: dict(v) if isinstance(v, Mapping) else v for k, v in stage.scripts.items()}
        config = stage.config or {}
        tab = stage.tab if stage.tab in ("txt2img", "img2img", "extras") else DEFAULT_STAGE_TABS.get(stage.kind, "txt2img")
        upscale_from: str | None = None
        primary_img = upstream_outputs[0] if upstream_outputs else None

        if upstream_prompt and not core.get("prompt") and tab in ("txt2img", "img2img"):
            core["prompt"] = upstream_prompt

        if stage.kind == "refine" and primary_img:
            target_field = str(config.get("input_field") or "init_img")
            if not core.get(target_field):
                core[target_field] = primary_img
        elif stage.kind == "finish" and primary_img:
            if tab == "extras":
                if not core.get("image"):
                    core["image"] = primary_img
            elif tab == "txt2img":
                upscale_from = primary_img
            elif tab == "img2img" and not core.get("init_img"):
                core["init_img"] = primary_img

        meta: dict[str, Any] = {
            "chain_id": chain.id,
            "stage_index": stage.index,
            "stage_kind": stage.kind,
        }
        if upstream_outputs:
            meta["upstream_file_ids"] = list(upstream_outputs)
        return Submission(tab=tab, core=core, scripts=scripts, priority=chain.priority, upscale_from=upscale_from, meta=meta)

    def _fail_chain(self, chain_id: str, stage_index: int, message: str, *, status: str = "failed", **stage_fields: Any) -> JobChain:
        """Record a stage that ended the chain (``status``: failed or cancelled); the caller holds the lock."""

        now = time.time()
        self.store.update_stage(chain_id, stage_index, status=status, error=message, finished=now, **stage_fields)
        updated = self.store.update_chain(chain_id, status=status, error=message, finished=now)
        self.store.set_forced(chain_id, set())
        assert updated is not None
        self._publish_stage_completed(updated.stages[stage_index])
        self._publish_chain(updated)
        return updated

    def _advance(self, chain_id: str) -> JobChain:
        while True:
            with self._lock:
                chain = self.store.get_chain(chain_id)
                if chain is None:
                    raise ChainError(Sentence("no chain {{id}}", id=repr(chain_id)), status=404)
                if chain.status in ("paused", *TERMINAL_CHAIN_STATUSES):
                    return chain
                if any(st.status == "running" for st in chain.stages):
                    return chain

                next_stage = next((st for st in chain.stages if st.status == "pending"), None)
                if next_stage is None:
                    done = self.store.update_chain(chain_id, status="completed", finished=time.time())
                    self.store.set_forced(chain_id, set())
                    assert done is not None
                    self._publish_chain(done)
                    return done

                now = time.time()
                if chain.started is None:
                    self.store.update_chain(chain_id, status="running", current_stage=next_stage.index, started=now)
                else:
                    self.store.update_chain(chain_id, status="running", current_stage=next_stage.index)
                try:
                    started = self._start_stage(chain, next_stage, now)
                except Exception as error:
                    # a chain left running with no stage running would never move again
                    log.exception("starting stage %d of chain %s", next_stage.index, chain_id)
                    return self._fail_chain(chain_id, next_stage.index, f"{type(error).__name__}: {error}")
                if started is not None:
                    return started

    def _start_stage(self, chain: JobChain, next_stage: StageRun, now: float) -> JobChain | None:
        """Under the lock: answer the stage from the cache (None: go on to the
        next one), or start it (the chain as it is now)."""

        chain_id = chain.id
        upstream = self._upstream_state(chain, next_stage.index)
        _upstream_hash, upstream_outputs, upstream_prompt = upstream
        stage_hash = self._stage_hash(next_stage.to_spec(), upstream, fingerprint=self._fingerprint(chain.model_fingerprint), chain_id=chain.id)

        forced = self.store.get_forced(chain_id)
        cached_entry = None if next_stage.index in forced else self.store.get_cached(stage_hash)
        if self._cache_valid(cached_entry) and cached_entry is not None:
            self.store.touch_cached(stage_hash, now)
            self.store.update_stage(
                chain_id,
                next_stage.index,
                status="cached",
                stage_hash=stage_hash,
                cached=True,
                job_id=cached_entry.job_id,
                output_file_ids=list(cached_entry.output_file_ids),
                output_prompt=cached_entry.output_prompt,
                infotext=cached_entry.infotext,
                started=now,
                finished=now,
            )
            updated_chain = self.store.get_chain(chain_id)
            assert updated_chain is not None
            self._publish_stage_completed(updated_chain.stages[next_stage.index])
            self._publish_chain(updated_chain)
            return None

        if next_stage.kind == "prompt_upsample":
            # Runs in the background: a request or the queue worker must not wait for it.
            # A local model (VRAM) also runs behind the generation lock (_run_upsample).
            self.store.update_stage(chain_id, next_stage.index, status="running", stage_hash=stage_hash, cached=False, started=now)
            thread = threading.Thread(
                target=self._run_upsample,
                args=(chain_id, next_stage, stage_hash, now, upstream_prompt, list(upstream_outputs)),
                name=f"remi-chain-upsample-{chain_id[:6]}",
                daemon=True,
            )
            self._threads.add(thread)
            try:
                thread.start()
            except BaseException:
                self._threads.discard(thread)
                raise
            updated_chain = self.store.get_chain(chain_id)
            assert updated_chain is not None
            self._publish_chain(updated_chain)
            return updated_chain

        # Queue a generation stage job (the completion hook waits for this lock,
        # so it sees the job id even when the job ends at once).
        # Record `started` before submit so a crash between queue.submit() and
        # update_stage() links the orphaned job on restart instead of duplicating it.
        find_orphan = getattr(self.queue.store, "find_chain_stage_job", None)
        if next_stage.started is not None and callable(find_orphan):
            existing = find_orphan(chain_id, next_stage.index, stage_started=next_stage.started)
            if existing is not None:
                self.store.update_stage(
                    chain_id,
                    next_stage.index,
                    status="running",
                    stage_hash=stage_hash,
                    cached=False,
                    job_id=existing.id,
                    started=next_stage.started,
                )
                updated_chain = self.store.get_chain(chain_id)
                assert updated_chain is not None
                self._publish_chain(updated_chain)
                return updated_chain

        self.store.update_stage(
            chain_id,
            next_stage.index,
            stage_hash=stage_hash,
            cached=False,
            started=now,
        )
        try:
            submission = self._build_stage_submission(chain, next_stage, upstream_outputs, upstream_prompt)
            submission.meta = {**(submission.meta or {}), "stage_started": now}
            jobs = self.queue.submit(submission, user=chain.user)
        except Exception as error:
            return self._fail_chain(chain_id, next_stage.index, f"{type(error).__name__}: {error}", stage_hash=stage_hash, started=now)

        job = jobs[0]
        self.store.update_stage(
            chain_id,
            next_stage.index,
            status="running",
            stage_hash=stage_hash,
            cached=False,
            job_id=job.id,
            started=now,
        )
        updated_chain = self.store.get_chain(chain_id)
        assert updated_chain is not None
        self._publish_chain(updated_chain)
        return updated_chain

    def _run_upsample(self, chain_id: str, stage: StageRun, stage_hash: str, started: float, upstream_prompt: str | None, upstream_outputs: list[str]) -> None:
        from remi.prompt_tools.translate import GenerationInterrupted, TranslationError

        def run_local() -> str:
            # Interrupt flips the queue's state while this holds the lock: the local model stops on it
            with self.queue.interruptible():
                with self._local_upsample_guard:
                    self._local_upsample = chain_id
                try:
                    return self.upsampler(stage, upstream_prompt, upstream_outputs)
                finally:
                    # before interruptible() clears the flag: one Cancel set cannot reach what runs next
                    with self._local_upsample_guard:
                        self._local_upsample = None

        try:
            result: str | None = None
            error: str | None = None
            interrupted = False
            try:
                if stage.config.get("local_model_path"):
                    # a local model loads into VRAM: behind the generation lock, on the main thread
                    with self.queue.lock:
                        if self._stage_running(chain_id, stage.index, stage_hash, started):
                            result = self.queue.dispatch(run_local)
                elif self._stage_running(chain_id, stage.index, stage_hash, started):
                    # the prompt tools' endpoint is only a network request: jobs go on meanwhile
                    result = self.upsampler(stage, upstream_prompt, upstream_outputs)
            except GenerationInterrupted as exc:
                error, interrupted = str(exc), True
            except TranslationError as exc:
                # the sentence itself, as the pipeline's other errors: one without values is a key
                # of the server catalogs; one with values (a service's own words) is its English
                error = str(exc)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            should_advance = False
            with self._lock:
                if not self._stage_running(chain_id, stage.index, stage_hash, started):
                    return  # cancelled, deleted, or re-run (another thread runs it now)
                if interrupted:  # as an interrupted generation stage: the pipeline is cancelled, nothing cached
                    self._fail_chain(chain_id, stage.index, error or "", status="cancelled")
                    self.queue.recheck_done()
                    return
                if error is not None or result is None:
                    self._fail_chain(chain_id, stage.index, error or texts.UPSAMPLE_NOTHING)
                    self.queue.recheck_done()  # the pipeline ended here, where no job's end looks at the queue
                    return
                self.store.update_stage(chain_id, stage.index, status="completed", output_prompt=result, finished=time.time())
                self.store.put_cached(stage_hash, stage.kind, output_prompt=result)
                updated = self.store.get_chain(chain_id)
                assert updated is not None
                self._publish_stage_completed(updated.stages[stage.index])
                self._publish_chain(updated)
                should_advance = updated.status in ("running", "queued")
            if should_advance and self._advance(chain_id).status in ("completed", "failed"):
                self.queue.recheck_done()  # the last stage, or the next one refused: as above
        except Exception:
            log.exception("prompt upsampling stage of chain %s", chain_id)
        finally:
            self._threads.discard(threading.current_thread())

    def _stage_running(self, chain_id: str, stage_index: int, stage_hash: str, started: float) -> bool:
        """Whether this run of the stage is still the one wanted. A re-run of the
        chain starts the stage over, maybe with the same parameters: ``started``
        (when this run began) tells a cancelled run's late answer from the re-run's."""

        chain = self.store.get_chain(chain_id)
        if chain is None or chain.status in TERMINAL_CHAIN_STATUSES or stage_index >= len(chain.stages):
            return False
        stage = chain.stages[stage_index]
        return stage.status == "running" and stage.stage_hash == stage_hash and stage.started == started

    def on_job_finished(self, job: Job) -> None:
        """Completion hook called by :class:`JobQueue` when a job reaches a final status
        (also with a cancelled copy of a queued job that was deleted)."""

        should_advance = False
        run_fingerprint = self._run_fingerprints.pop(job.id, None)
        with self._lock:
            found = self.store.find_stage_by_job(job.id)
            if found is None:
                return
            chain_id, stage_index = found
            chain = self.store.get_chain(chain_id)
            if chain is None or stage_index >= len(chain.stages):
                return
            stage = chain.stages[stage_index]
            if stage.status != "running":
                return
            output_ids = _stage_images(job)
            if job.status == COMPLETED and not output_ids:
                self._fail_chain(chain_id, stage_index, texts.STAGE_NO_IMAGE)
                return
            if job.status == COMPLETED:
                # keyed by the model it ran on, not the one loaded when it was queued; when that is
                # unknown (it ended before a restart), by what was expected at submission
                stage_hash = stage.stage_hash
                if run_fingerprint is not None or not stage_hash:
                    stage_hash = self._stage_hash(
                        stage.to_spec(),
                        self._upstream_state(chain, stage_index),
                        fingerprint=self._fingerprint(chain.model_fingerprint, model=run_fingerprint),
                        chain_id=chain.id,
                    )
                self.store.update_stage(
                    chain_id,
                    stage_index,
                    status="completed",
                    stage_hash=stage_hash,
                    output_file_ids=output_ids,
                    infotext=job.infotext,
                    finished=time.time(),
                )
                self.store.put_cached(stage_hash, stage.kind, output_file_ids=output_ids, infotext=job.infotext, job_id=job.id)
                updated = self.store.get_chain(chain_id)
                assert updated is not None
                self._publish_stage_completed(updated.stages[stage_index])
                self._publish_chain(updated)
                should_advance = updated.status in ("running", "queued")
            elif job.status in (CANCELLED, INTERRUPTED):
                self._fail_chain(chain_id, stage_index, job.error or texts.STAGE_JOB_STOPPED, status="cancelled")
            elif job.status == FAILED:
                self._fail_chain(chain_id, stage_index, job.error or texts.STAGE_JOB_FAILED)
        if should_advance:
            self._advance(chain_id)

    def _publish_stage_completed(self, stage: StageRun) -> None:
        self.bus.publish(
            "chain.stage_completed",
            chain_id=stage.chain_id,
            stage_index=stage.index,
            kind=stage.kind,
            status=stage.status,
            cached=stage.cached,
            job_id=stage.job_id,
            output_file_ids=list(stage.output_file_ids),
            output_prompt=stage.output_prompt,
        )

    def _publish_chain(self, chain: JobChain) -> None:
        """``chain.updated`` carries the whole chain, as ``GET /chains/{id}`` returns it."""

        from datetime import UTC, datetime

        def _iso(ts: float | None) -> str | None:
            return datetime.fromtimestamp(ts, UTC).isoformat() if ts is not None else None

        self.bus.publish("chain.updated", chain_id=chain.id, **chain_json(chain, _iso))


__all__ = [
    "CHAIN_STATUSES",
    "DEFAULT_STAGE_TABS",
    "STAGE_KINDS",
    "STAGE_STATUSES",
    "TERMINAL_CHAIN_STATUSES",
    "CachedStageOutput",
    "ChainError",
    "ChainRunner",
    "ChainStore",
    "ChainTemplate",
    "JobChain",
    "StageRun",
    "StageSpec",
    "chain_json",
    "compute_stage_hash",
    "stage_json",
    "template_json",
    "uses_random_seed",
]
