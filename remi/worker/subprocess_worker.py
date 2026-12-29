"""Supervised out-of-process inference worker (``--worker-process``).

Runs inference in a child Python process speaking newline-delimited JSON
(:mod:`remi.worker.protocol`) over stdin/stdout pipes. If the worker crashes
(CUDA illegal memory access, MPS hang, OOM kill, segfault), the supervisor
captures the failure cleanly, returns a structured :class:`WorkerResult`, and
automatically respawns a fresh worker process so the FastAPI control plane,
React SPA, and SQLite queue survive with zero data loss.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

from remi.worker.protocol import (
    JobEnvelope,
    PreviewCallback,
    PreviewChunk,
    ProgressCallback,
    WorkerCapabilities,
    WorkerHeartbeat,
    WorkerMessage,
    WorkerProgress,
    WorkerResult,
    WorkerState,
    _BaseWorker,
    decode_message,
    encode_message,
    terminate_process,
)

log = logging.getLogger(__name__)

DEFAULT_MAX_RESTARTS = 5
DEFAULT_STARTUP_TIMEOUT = 15.0
FORGE_STARTUP_TIMEOUT = 180.0
"""the real Forge child imports the backend and builds the runtime first (slow)"""
DEFAULT_JOB_TIMEOUT = 3600.0
DEFAULT_FORGE_HANDLER = "remi.worker.subprocess_worker:default_forge_handler"
WORKER_ARGS_ENV = "REMI_FORGE_WORKER_ARGS"
"""the child's launch args (JSON list); marks the Forge bootstrap in ``main``"""
TINY_APP_ENV = "REMI_TINY_ANIMA_APP"
"""``tools/tiny_anima.py serve`` sets this so its worker children patch the loader too"""
STDERR_TAIL_BYTES = 64 * 1024
"""how much of a worker's stderr is kept for the crash message"""
STDOUT_QUEUE_MAX = 4096
"""upper bound on unread stdout lines so a chatty idle worker cannot grow memory unbounded"""


class _Pipes:
    """A worker process's output, read by two threads from the start: its
    stdout lines into :attr:`lines` (``None`` at the end), the end of its
    stderr into a bounded buffer. A pipe nobody reads fills up and blocks
    the child (a chatty library at startup never answered the ping), and a
    queue lets the supervisor wait for a line with a timeout."""

    def __init__(self, proc: Any) -> None:
        self.lines: queue.Queue[bytes | None] = queue.Queue(maxsize=STDOUT_QUEUE_MAX)
        self._stderr: deque[bytes] = deque()
        self._stderr_lock = threading.Lock()
        self._stderr_size = 0
        self._threads = [
            threading.Thread(target=self._read_lines, args=(proc.stdout,), name=f"worker-stdout-{proc.pid}", daemon=True),
            threading.Thread(target=self._read_stderr, args=(proc.stderr,), name=f"worker-stderr-{proc.pid}", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _read_lines(self, stream: Any) -> None:
        try:
            if stream is not None:
                for line in iter(stream.readline, b""):
                    self.lines.put(line)
        except (OSError, ValueError):  # closed
            pass
        finally:
            while True:
                try:
                    self.lines.put_nowait(None)
                    break
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        self.lines.get_nowait()

    def _read_stderr(self, stream: Any) -> None:
        with contextlib.suppress(OSError, ValueError):
            while stream is not None and (chunk := stream.read1(8192)):
                with self._stderr_lock:
                    self._stderr.append(chunk)
                    self._stderr_size += len(chunk)
                    while self._stderr_size - len(self._stderr[0]) >= STDERR_TAIL_BYTES:
                        self._stderr_size -= len(self._stderr.popleft())

    def stderr_tail(self, limit: int) -> str:
        """The last ``limit`` characters the process wrote to stderr (after
        waiting a moment for what a process that just ended wrote last)."""

        self._threads[1].join(timeout=1.0)
        with self._stderr_lock:
            snapshot = tuple(self._stderr)
        return b"".join(snapshot).decode("utf-8", errors="replace")[-limit:]

    def join(self, timeout: float) -> bool:
        """Wait for both readers to reach the end; whether they did."""

        for thread in self._threads:
            thread.join(timeout)
        return not any(thread.is_alive() for thread in self._threads)


_PIPES: weakref.WeakKeyDictionary[Any, _Pipes] = weakref.WeakKeyDictionary()
_SEEN_PROCS: weakref.WeakSet[Any] = weakref.WeakSet()
_PIPES_LOCK = threading.Lock()


def _pipes(proc: Any) -> _Pipes:
    """The output readers of ``proc``, started on first use."""

    with _PIPES_LOCK:
        pipes = _PIPES.get(proc)
        if pipes is None:
            pipes = _PIPES[proc] = _Pipes(proc)
            _SEEN_PROCS.add(proc)
        return pipes


def _peek_pipes(proc: Any) -> _Pipes | None:
    """Return existing output readers for ``proc`` without spawning new threads."""

    with _PIPES_LOCK:
        return _PIPES.get(proc)


class SubprocessWorker(_BaseWorker):
    """Supervised out-of-process worker implementing :class:`WorkerProtocol`."""

    def __init__(
        self,
        worker_id: str = "worker-0",
        *,
        gpu_id: str | None = None,
        command: Sequence[str] | None = None,
        handler_import: str = "remi.worker.subprocess_worker:default_forge_handler",
        env: dict[str, str] | None = None,
        auto_restart: bool = True,
        max_restarts: int = DEFAULT_MAX_RESTARTS,
        restart_backoff_s: float = 0.25,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        job_timeout: float = DEFAULT_JOB_TIMEOUT,
        forge_args: Sequence[str] | None = None,
    ) -> None:
        self._init_worker_state(worker_id, state="stopped")
        self.gpu_id = gpu_id
        self.handler_import = handler_import
        self._custom_command = list(command) if command is not None else None
        self._forge_args = list(forge_args) if forge_args is not None else None
        self._extra_env = dict(env or {})
        self.auto_restart = auto_restart
        self.max_restarts = max(0, int(max_restarts))
        self.restart_backoff_s = max(0.0, float(restart_backoff_s))
        self.startup_timeout = float(startup_timeout)
        self.job_timeout = float(job_timeout)

        self._exec_lock = threading.RLock()
        """one job at a time; :meth:`start`/:meth:`restart` take it to serialize handshake & process lifecycle"""
        self._stdin_lock = threading.Lock()
        """serializes writes/close on the active process stdin"""
        self._proc: subprocess.Popen[bytes] | None = None
        self._stop_gen: int = 0
        self._capabilities = WorkerCapabilities(
            backend="forge-pytorch",
            device=f"cuda:{gpu_id}" if gpu_id is not None else "auto",
        )

    def _build_command(self) -> list[str]:
        if self._custom_command is not None:
            return list(self._custom_command)
        module = "remi.server.worker_boot" if self._forge_args is not None else "remi.worker.subprocess_worker"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            module,
            "--worker-id",
            self.worker_id,
            "--handler",
            self.handler_import,
        ]
        if self.gpu_id is not None:
            cmd.extend(["--gpu", str(self.gpu_id)])
        return cmd

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # stdout/stderr are pipes: without UTF-8 mode a Windows child prints with the
        # ANSI code page and a non-ASCII model or file name raises UnicodeEncodeError
        env.setdefault("PYTHONUTF8", "1")
        if self.gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)
        if self._custom_command is None and self._forge_args is not None:
            # the Forge bootstrap: the child reads this and boots webui before the stdio loop
            env[WORKER_ARGS_ENV] = json.dumps(self._forge_args)
        else:
            env.pop(WORKER_ARGS_ENV, None)  # a plain handler child must not boot Forge
        env.update(self._extra_env)
        return env

    def _write_stdin(self, stdin: Any, raw: bytes) -> None:
        with self._stdin_lock:
            stdin.write(raw)
            stdin.flush()

    def start(self) -> None:
        with self._exec_lock:
            with self._lock:
                if self._proc is not None and self._proc.poll() is None:
                    return
                self._state = "starting"
                proc = subprocess.Popen(
                    self._build_command(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=self._build_env(),
                )
                self._proc = proc
                self._started_at = time.time()
                _pipes(proc)  # read from the start: a child writing to an unread pipe blocks
            # Wait for initial capabilities/heartbeat handshake
            try:
                self._handshake(proc)
            except BaseException:
                self._terminate_proc(proc, timeout=0.2, stdin_lock=self._stdin_lock)  # it did not answer: no grace period
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                    if self._state != "stopped":
                        self._state = "error"
                raise

    def _handshake(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdin is not None and proc.stdout is not None
        self._write_stdin(proc.stdin, encode_message(WorkerMessage("ping", {"worker_id": self.worker_id})))
        lines = _pipes(proc).lines
        deadline = time.monotonic() + self.startup_timeout
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0:
                    raise queue.Empty
                line = lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"worker {self.worker_id} did not answer startup ping within {self.startup_timeout}s") from None
            if line is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
                rc = proc.poll()
                pipes = _peek_pipes(proc)
                stderr_text = pipes.stderr_tail(500) if pipes is not None else ""
                raise RuntimeError(f"worker {self.worker_id} exited during startup (code={rc}): {stderr_text}")
            try:
                msg = decode_message(line)
            except ValueError as error:
                log.warning("worker %s ignoring non-protocol startup line: %s", self.worker_id, error)
                continue
            if msg.type == "capabilities":
                with self._lock:
                    self._capabilities = WorkerCapabilities.from_dict(msg.payload)
                    self._last_heartbeat = time.time()
            elif msg.type in ("pong", "heartbeat"):
                caps_data = msg.payload.get("capabilities")
                with self._lock:
                    if isinstance(caps_data, dict):
                        self._capabilities = WorkerCapabilities.from_dict(caps_data)
                    if self._proc is proc and self._state != "stopped":
                        self._state = "idle"
                    self._last_heartbeat = time.time()
                return

    @staticmethod
    def _terminate_proc(
        proc: subprocess.Popen[bytes] | None,
        timeout: float = 3.0,
        *,
        stdin_lock: threading.Lock | None = None,
    ) -> None:
        if proc is None:
            return
        with (stdin_lock if stdin_lock is not None else contextlib.nullcontext()), contextlib.suppress(Exception):
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(encode_message(WorkerMessage("shutdown")))
                proc.stdin.flush()
                proc.stdin.close()
        terminate_process(proc, graceful_timeout=timeout, term_timeout=2.0, kill_timeout=2.0)
        with _PIPES_LOCK:
            pipes = _PIPES.pop(proc, None)
            had_pipes = proc in _SEEN_PROCS
        # Only close stdout/stderr if this caller reclaimed the readers (or none were ever started)
        # and both reader threads finished; never close under a reader still blocked on the pipe.
        if pipes is not None:
            close_outputs = pipes.join(timeout=2.0)
        else:
            close_outputs = not had_pipes
        pipes_to_close = (proc.stdin, proc.stdout, proc.stderr) if close_outputs else (proc.stdin,)
        with (stdin_lock if stdin_lock is not None else contextlib.nullcontext()):
            for pipe in pipes_to_close:
                if pipe is not None and not pipe.closed:
                    with contextlib.suppress(Exception):
                        pipe.close()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._state = "stopped"
            self._current_job_id = None
            self._stop_gen += 1
        self._terminate_proc(proc, timeout=timeout, stdin_lock=self._stdin_lock)

    def restart(self) -> WorkerHeartbeat:
        """Replace the process. A job running in the old one ends as a
        failure (its process is stopped first, so a hung job cannot hold up
        the restart); the new process starts once that job's crash handling
        is done, so the two never race over which process is the worker's."""

        with self._lock:
            gen = self._stop_gen
            self._state = "restarting"
            proc = self._proc
            self._proc = None
            self._current_job_id = None
            self._restarts += 1
        self._terminate_proc(proc, timeout=2.0, stdin_lock=self._stdin_lock)
        with self._exec_lock:
            if self.restart_backoff_s > 0:
                time.sleep(self.restart_backoff_s)
            with self._lock:
                if self._stop_gen != gen or self._state == "stopped":
                    return self.status()
            self.start()
        return self.status()

    def is_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def capabilities(self) -> WorkerCapabilities:
        with self._lock:
            return self._capabilities

    def status(self) -> WorkerHeartbeat:
        with self._lock:
            proc = self._proc
            alive = proc is not None and proc.poll() is None
            state: WorkerState = self._state
            if proc is not None and not alive and state not in ("stopped", "restarting"):
                state = "error"
            return self._build_heartbeat(
                pid=proc.pid if alive and proc is not None else None,
                state=state,
                capabilities=self._capabilities,
                alive=alive,
            )

    def _send_job_signal(self, msg_type: str, job_id: str) -> bool:
        with self._lock:
            if self._current_job_id != job_id or self._proc is None or self._proc.poll() is not None:
                return False
            stdin = self._proc.stdin
        if stdin is None or stdin.closed:
            return False
        try:
            self._write_stdin(stdin, encode_message(WorkerMessage(msg_type, {"job_id": job_id})))
            return True
        except (OSError, ValueError):
            return False

    def cancel(self, job_id: str) -> bool:
        return self._send_job_signal("cancel", job_id)

    def skip(self, job_id: str) -> bool:
        return self._send_job_signal("skip", job_id)

    def stop_generating(self, job_id: str) -> bool:
        return self._send_job_signal("stop_generating", job_id)

    @staticmethod
    def _read_line(lines: queue.Queue[bytes | None], deadline: float | None) -> bytes | None:
        if deadline is None:
            return lines.get()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise queue.Empty
        return lines.get(timeout=remaining)

    def _parse_payload(self, kind: str, loader: Callable[[dict[str, Any]], Any], payload: dict[str, Any]) -> Any | None:
        try:
            return loader(payload)
        except (ValueError, KeyError, TypeError) as error:
            log.warning("worker %s ignoring malformed %s payload: %s", self.worker_id, kind, error)
            return None

    def _handle_message(
        self,
        job_id: str,
        msg: WorkerMessage,
        on_progress: ProgressCallback | None,
        on_preview: PreviewCallback | None,
    ) -> WorkerResult | None:
        if msg.type == "progress":
            if on_progress is not None and (progress := self._parse_payload("progress", WorkerProgress.from_dict, msg.payload)) is not None:
                on_progress(progress)
            return None
        if msg.type == "preview":
            if on_preview is not None and (preview := self._parse_payload("preview", PreviewChunk.from_dict, msg.payload)) is not None:
                on_preview(preview)
            return None
        if msg.type == "capabilities":
            if (caps := self._parse_payload("capabilities", WorkerCapabilities.from_dict, msg.payload)) is not None:
                with self._lock:
                    self._capabilities = caps
            return None
        if msg.type == "result":
            try:
                result = WorkerResult.from_dict(msg.payload)
            except (ValueError, KeyError, TypeError) as error:
                log.warning("worker %s received malformed result payload: %s", self.worker_id, error)
                self._finish_job("failed", job_id=job_id)
                return WorkerResult(job_id=job_id, status="failed", error=f"malformed worker result: {error}")
            if result.job_id != job_id:
                log.warning("worker %s ignoring stale result for job %s while waiting for %s", self.worker_id, result.job_id, job_id)
                return None
            self._finish_job(result.status, job_id=job_id)
            return result
        if msg.type == "error":
            detail = str(msg.payload.get("error") or "worker error")
            self._finish_job("failed", job_id=job_id)
            return WorkerResult(job_id=job_id, status="failed", error=detail)
        return None

    def execute(
        self,
        envelope: JobEnvelope,
        *,
        on_progress: ProgressCallback | None = None,
        on_preview: PreviewCallback | None = None,
        timeout: float | None = None,
    ) -> WorkerResult:
        effective_timeout = self.job_timeout if timeout is None else float(timeout)
        with self._exec_lock:
            if not self.is_alive():
                self.start()
            with self._lock:
                proc = self._proc
                if proc is None or proc.stdin is None:  # stopped meanwhile (a restart, stop())
                    return self._handle_crash(envelope.job_id, None, proc, detail="the worker process was stopped")
                self._state = "busy"
            lines = _pipes(proc).lines
            deadline = (time.monotonic() + max(0.0, effective_timeout)) if math.isfinite(effective_timeout) else None
            try:
                try:
                    raw = encode_message(WorkerMessage("run_job", envelope.to_dict()))
                except (ValueError, TypeError) as error:
                    self._finish_job("failed", job_id=envelope.job_id)
                    return WorkerResult(job_id=envelope.job_id, status="failed", error=f"invalid job payload: {error}")
                try:
                    self._write_stdin(proc.stdin, raw)
                except ValueError as error:
                    rc = proc.poll() if proc is not None else -1
                    return self._handle_crash(envelope.job_id, rc, proc, detail=str(error))
                with self._lock:
                    if self._proc is proc:  # run_job is in the pipe: cancels can follow it now
                        self._current_job_id = envelope.job_id
                while True:
                    try:
                        line = self._read_line(lines, deadline)
                    except queue.Empty:
                        return self._handle_crash(envelope.job_id, proc.poll(), proc, detail=f"job timed out after {effective_timeout:g}s")
                    if line is None:
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=1.0)
                        return self._handle_crash(envelope.job_id, proc.poll(), proc)
                    try:
                        msg = decode_message(line)
                    except ValueError as error:
                        log.warning("worker %s ignoring non-protocol stdout line: %s", self.worker_id, error)
                        continue
                    with self._lock:
                        self._last_heartbeat = time.time()
                    result = self._handle_message(envelope.job_id, msg, on_progress, on_preview)
                    if result is not None:
                        return result
            except OSError as error:
                rc = proc.poll() if proc is not None else -1
                return self._handle_crash(envelope.job_id, rc, proc, detail=str(error))
            finally:
                with self._lock:
                    if self._current_job_id == envelope.job_id:
                        self._current_job_id = None
                    if self._state == "busy":
                        self._state = "idle"

    def _handle_crash(self, job_id: str, returncode: int | None, proc: subprocess.Popen[bytes] | None, *, detail: str | None = None) -> WorkerResult:
        pipes = _peek_pipes(proc) if proc is not None else None
        self._terminate_proc(proc, timeout=1.0, stdin_lock=self._stdin_lock)
        stderr_hint = pipes.stderr_tail(2000).strip()[-300:] if pipes is not None else ""
        with self._lock:
            if self._proc is proc:
                self._proc = None
            self._current_job_id = None
            self._jobs_failed += 1
            stopped = self._state == "stopped"
            restarting = self._state == "restarting"
            stop_gen = self._stop_gen
            if not stopped and not restarting:
                self._state = "error"
            can_restart = (not stopped) and (not restarting) and self.auto_restart and self._restarts < self.max_restarts

        restarted = False
        if can_restart:
            with self._lock:
                still_stopped = self._state == "stopped" or self._stop_gen != stop_gen
            if not still_stopped:
                try:
                    self.restart()
                    restarted = True
                except Exception as err:
                    log.warning("worker %s auto-restart failed: %s", self.worker_id, err)

        reason = detail or f"exit code {returncode}"
        if stderr_hint:
            reason = f"{reason} ({stderr_hint})"
        suffix = "; worker automatically restarted" if restarted else ""
        return WorkerResult(
            job_id=job_id,
            status="failed",
            error=f"Worker process crashed: {reason}{suffix}",
        )


# region Child-process stdio loop


JobHandler = Callable[[JobEnvelope, Callable[[WorkerProgress], None], Callable[[PreviewChunk], None], threading.Event], WorkerResult]


class _JobCancelEvent(threading.Event):
    """``threading.Event`` for job cancellation carrying per-job ``skip_event``
    and ``stop_generating_event`` signals while preserving the 4-argument
    :data:`JobHandler` signature."""

    def __init__(self) -> None:
        super().__init__()
        self.skip_event = threading.Event()
        self.stop_generating_event = threading.Event()


def _interrupt_shared_state() -> None:
    shared = sys.modules.get("modules.shared")
    state = getattr(shared, "state", None) if shared is not None else None
    if state is not None and hasattr(state, "interrupt"):
        with contextlib.suppress(Exception):
            state.interrupt()


def _skip_shared_state() -> None:
    shared = sys.modules.get("modules.shared")
    state = getattr(shared, "state", None) if shared is not None else None
    if state is not None and hasattr(state, "skip"):
        with contextlib.suppress(Exception):
            state.skip()


def _stop_generating_shared_state() -> None:
    shared = sys.modules.get("modules.shared")
    state = getattr(shared, "state", None) if shared is not None else None
    if state is not None and hasattr(state, "stop_generating"):
        with contextlib.suppress(Exception):
            state.stop_generating()


def _state_in_live_iteration(state: Any) -> bool:
    """Whether ``shared.state`` is inside a live, unskipped iteration that will
    consume ``state.skipped`` (after ``modules/processing.py``'s per-iteration
    ``if state.skipped: state.skipped = False`` reset and, for sampling jobs,
    after a usable ``current_latent`` exists so ``launch_sampling()`` does not
    return ``None``)."""

    if state is None or bool(getattr(state, "skipped", False)):
        return False
    sampling_steps = getattr(state, "sampling_steps", 0)
    if isinstance(sampling_steps, int) and sampling_steps > 0:
        if hasattr(state, "current_latent"):
            return state.current_latent is not None
        return True
    job_no = getattr(state, "job_no", 0)
    return isinstance(job_no, int) and job_no > 0


def _apply_job_settings(envelope: JobEnvelope) -> dict[str, Any] | None:
    """Set the child's ``shared.opts.data`` to clean defaults + the job's
    snapshot, and prepend the job id to the samples filename pattern so two
    workers writing to one output folder cannot pick the same name. Answers
    the previous ``opts.data`` for the handler's ``finally``, or ``None``
    when there is nothing to apply (no Forge runtime, or an empty snapshot:
    plain-handler tests)."""

    settings = envelope.settings
    if not isinstance(settings, dict) or not settings:
        return None
    shared = sys.modules.get("modules.shared")
    opts = getattr(shared, "opts", None) if shared is not None else None
    if opts is None or not isinstance(getattr(opts, "data", None), dict):
        return None
    labels = getattr(opts, "data_labels", None)
    if isinstance(labels, dict) and labels:
        clean = {key: getattr(info, "default", None) for key, info in labels.items()}
        for key, value in settings.items():
            if key in labels:  # registered inference options only
                clean[key] = value
    else:
        clean = dict(settings)
    if "samples_filename_pattern" in clean:
        base = str(clean.get("samples_filename_pattern") or "")
        clean["samples_filename_pattern"] = f"{envelope.job_id}-{base}" if base else f"{envelope.job_id}-[seed]"
    previous = dict(opts.data)
    opts.data = clean
    return previous


def _restore_opts(previous: dict[str, Any]) -> None:
    shared = sys.modules.get("modules.shared")
    opts = getattr(shared, "opts", None) if shared is not None else None
    if opts is not None and isinstance(getattr(opts, "data", None), dict):
        opts.data = dict(previous)


def _resolve_worker_model() -> str | None:
    """Point the child's loading parameters at the checkpoint the job's
    snapshot asked for: resolve the name through ``sd_models`` exactly (a
    refresh on a miss, a failure on an unreadable list — never the silent
    fallback to the first checkpoint ``select_checkpoint`` would make), then
    refresh so the next ``forge_model_reload`` loads it. A failure message
    when the model cannot be resolved."""

    shared = sys.modules.get("modules.shared")
    opts = getattr(shared, "opts", None) if shared is not None else None
    if opts is None or not isinstance(getattr(opts, "data", None), dict):
        return None  # no Forge runtime in this process (tests, custom handlers)
    selected = opts.data.get("sd_model_checkpoint")
    if selected in (None, "", "None", "none"):
        return "the worker has no model checkpoint selected"
    try:
        from modules import sd_models
        from modules_forge import main_entry
    except ImportError:
        return None  # a Forge-less child (custom handlers) resolves nothing
    try:
        info = sd_models.checkpoint_aliases.get(str(selected))
        if info is None:
            sd_models.list_models()  # the option may name a file added after boot
            info = sd_models.checkpoint_aliases.get(str(selected))
    except Exception as error:
        return f"the worker could not list model checkpoints: {error}"
    if info is None:
        return f"the model checkpoint {selected!r} is not available to this worker"
    try:
        main_entry.refresh_models()
        main_entry.refresh_model_loading_parameters(disable_log=True)
    except Exception as error:
        return f"the worker could not resolve model {selected!r}: {error}"
    resolved = getattr(sd_models.model_data, "forge_loading_parameters", {}).get("checkpoint_info")
    if resolved is not info and getattr(resolved, "filename", None) != getattr(info, "filename", None):
        return f"the worker resolved {selected!r} to {getattr(resolved, 'title', resolved)!r} instead"
    return None


def default_forge_handler(
    envelope: JobEnvelope,
    emit_progress: Callable[[WorkerProgress], None],
    emit_preview: Callable[[PreviewChunk], None],
    cancel_event: threading.Event,
) -> WorkerResult:
    """Default production handler executing a :class:`JobEnvelope` via ``remi.jobs.runner``."""

    from remi.core import JobContext
    from remi.files import FileStore
    from remi.jobs.queue import MAX_WARNINGS, script_errors
    from remi.jobs.runner import register_result_outputs, run_job
    from remi.jobs.store import Job
    from remi.realtime import FORMAT_WEBP, EventBus, JobRef, PreviewEncoder, ProgressMonitor
    from remi.ui import ValidationError

    files = FileStore(envelope.file_store_root)
    bus = EventBus()
    monitor: ProgressMonitor | None = None
    encoder: PreviewEncoder | None = None
    done_event = threading.Event()
    ref = JobRef(envelope.job_id, envelope.seq, envelope.tab, begun=True)

    class _Relay:
        def send_event(self, event: dict[str, Any]) -> None:
            if event.get("type") != "job.progress":
                return
            try:
                emit_progress(
                    WorkerProgress(
                        job_id=envelope.job_id,
                        seq=envelope.seq,
                        step=int(event.get("step", 0)),
                        steps=int(event.get("steps", 0)),
                        job_no=int(event.get("job_no", 0)),
                        job_count=int(event.get("job_count", 1)),
                        progress=float(event.get("progress", 0.0)),
                        eta=event.get("eta"),
                        text=event.get("text"),
                    )
                )
            except Exception:
                log.debug("worker progress emit failed", exc_info=True)

        def send_frame(self, frame: Any) -> None:
            try:
                fmt: Any = "webp" if frame.fmt == FORMAT_WEBP else "jpeg"
                emit_preview(PreviewChunk.from_bytes(envelope.job_id, envelope.seq, frame.step, frame.data, fmt=fmt))
            except Exception:
                log.debug("worker preview emit failed", exc_info=True)

        def wants_frames(self) -> bool:
            return True

    unsubscribe = bus.subscribe(_Relay())

    def _get_state() -> Any:
        return getattr(sys.modules.get("modules.shared"), "state", None)

    def _get_opts() -> Any:
        return getattr(sys.modules.get("modules.shared"), "opts", None)

    skip_event: threading.Event | None = getattr(cancel_event, "skip_event", None)
    stop_generating_event: threading.Event | None = getattr(cancel_event, "stop_generating_event", None)
    begun_event = threading.Event()

    def _on_begin() -> None:
        nonlocal monitor, encoder
        if cancel_event.is_set():
            _interrupt_shared_state()
        elif stop_generating_event is not None and stop_generating_event.is_set():
            _stop_generating_shared_state()
        # Leave skip_event pending here: modules/processing.py clears
        # state.skipped at the start of each iteration before sampling, so
        # _watch_signals delivers it once a live iteration is active.
        begun_event.set()
        shared = sys.modules.get("modules.shared")
        if shared is not None and getattr(shared, "state", None) is not None and getattr(shared, "opts", None) is not None:
            monitor = ProgressMonitor(bus, lambda: ref, state=_get_state)
            encoder = PreviewEncoder(bus, lambda: ref, state=_get_state, opts=_get_opts, before_frame=monitor.publish_now)
            monitor.start()
            encoder.start()

    def _watch_signals() -> None:
        cancelled_applied = False
        stop_applied = False
        delivered_skip_job_no: int | None = None
        while not done_event.is_set():
            if not cancelled_applied and cancel_event.is_set():
                _interrupt_shared_state()
                cancelled_applied = True
                delivered_skip_job_no = None
            if not stop_applied and stop_generating_event is not None and stop_generating_event.is_set():
                _stop_generating_shared_state()
                stop_applied = True
            if begun_event.is_set() and not cancelled_applied:
                state = _get_state()
                if delivered_skip_job_no is not None and state is not None:
                    current_job_no = getattr(state, "job_no", None)
                    if current_job_no != delivered_skip_job_no:
                        delivered_skip_job_no = None
                    elif not bool(getattr(state, "skipped", False)) and not bool(getattr(state, "interrupted", False)):
                        # A per-image/per-iteration reset (e.g. modules/postprocessing.py
                        # clearing shared.state.skipped right after nextjob()) erased the
                        # flag before this iteration advanced; re-deliver it.
                        if _state_in_live_iteration(state):
                            _skip_shared_state()
                        elif skip_event is not None:
                            delivered_skip_job_no = None
                            skip_event.set()
                if skip_event is not None and skip_event.is_set() and _state_in_live_iteration(state):
                    current_job_no = getattr(state, "job_no", None)
                    skip_event.clear()
                    _skip_shared_state()
                    delivered_skip_job_no = current_job_no if isinstance(current_job_no, int) else None
            done_event.wait(0.01)

    watcher = threading.Thread(target=_watch_signals, name=f"worker-signals-{envelope.job_id}", daemon=True)
    watcher.start()
    previous_opts: dict[str, Any] | None = None
    try:
        job = Job(id=envelope.job_id, seq=envelope.seq, tab=envelope.tab, core=envelope.core, scripts=envelope.scripts, meta=envelope.meta)
        previous_opts = _apply_job_settings(envelope)
        if previous_opts is not None and envelope.tab != "extras":
            # the job's own checkpoint: refresh the child's loading parameters
            # so the next forge_model_reload loads what was asked, not the
            # model the boot picked
            model_error = _resolve_worker_model()
            if model_error is not None:
                return WorkerResult(job_id=envelope.job_id, status="failed", error=model_error)
        ctx = JobContext(id_task=job.id_task, user=envelope.user, resolve_upload=files.resolve_upload, on_begin=_on_begin)
        collected: list[dict[str, Any]] = []
        try:
            with script_errors(collected):  # a script hook that raised reports as a warning, like the queue's
                result = run_job(job, ctx)
        except ValidationError as error:
            return WorkerResult(job_id=envelope.job_id, status="failed", error=str(error), errors=error.to_json()["errors"])
        report = register_result_outputs(files, job.id, job.tab, result)
        # the cancel/stop signal wins over the storage report, as it does in the queue
        stopped = stop_generating_event is not None and stop_generating_event.is_set()
        status = (
            "cancelled"
            if (cancel_event.is_set() or ctx.interrupted)
            else "interrupted"
            if stopped
            else "failed"
            if report.error is not None
            else "completed"
        )
        warnings = report.notes()
        for note in [*collected, *(result.warnings or [])]:
            if note not in warnings and len(warnings) < MAX_WARNINGS:
                warnings.append(note)
        return WorkerResult(
            job_id=envelope.job_id,
            status=status,
            output_file_ids=[output["id"] for output in report.outputs],
            outputs=report.outputs,
            infotext=result.info,
            warnings=warnings,
            error=report.error if status == "failed" else None,
        )
    finally:
        if previous_opts is not None:
            _restore_opts(previous_opts)
        done_event.set()
        watcher.join(timeout=1.0)
        for thread in (encoder, monitor):
            if thread is not None:
                thread.stop()
                thread.join(timeout=2.0)
        unsubscribe()
        files.close()


def _resolve_handler(dotted: str) -> JobHandler:
    module_name, _, attr = dotted.rpartition(":")
    if not module_name or not attr:
        raise ValueError(f"handler must be 'module:callable' or 'path.py:callable', got {dotted!r}")
    if module_name.endswith(".py") and os.path.isfile(module_name):
        spec = importlib.util.spec_from_file_location("_remi_worker_handler", module_name)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load handler file {module_name!r}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    fn = getattr(module, attr)
    if not callable(fn):
        raise TypeError(f"handler {dotted!r} is not callable")
    return fn


def run_worker_stdio_loop(
    handler: JobHandler,
    *,
    worker_id: str = "worker-0",
    capabilities: WorkerCapabilities | None = None,
    caps_update: Callable[[], WorkerCapabilities] | None = None,
    stdin: Any = None,
    stdout: Any = None,
) -> int:
    """Main JSON-lines event loop inside the worker child process."""

    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    out_lock = threading.Lock()
    cancel_lock = threading.Lock()
    caps = capabilities or WorkerCapabilities(backend="forge-pytorch", device=os.environ.get("CUDA_VISIBLE_DEVICES", "cpu"))
    cancel_events: dict[str, _JobCancelEvent] = {}
    job_queue: queue.Queue[tuple[JobEnvelope, _JobCancelEvent] | None] = queue.Queue()

    def send(msg: WorkerMessage) -> None:
        raw = encode_message(msg)
        with out_lock:
            out_stream.write(raw)
            out_stream.flush()

    def _emit_progress(prog: WorkerProgress) -> None:
        send(WorkerMessage("progress", prog.to_dict()))

    def _emit_preview(chunk: PreviewChunk) -> None:
        send(WorkerMessage("preview", chunk.to_dict()))

    def _job_worker() -> None:
        nonlocal caps
        while True:
            item = job_queue.get()
            if item is None:
                return
            envelope, cancel_ev = item
            try:
                result = handler(envelope, _emit_progress, _emit_preview, cancel_ev)
                if caps_update is not None:
                    try:
                        caps = caps_update()  # the job may have switched the loaded model
                        send(WorkerMessage("capabilities", caps.to_dict()))
                    except Exception:
                        log.debug("worker caps update failed", exc_info=True)
                send(WorkerMessage("result", result.to_dict()))
            except BaseException as error:  # even a job's sys.exit(): the worker thread must not die
                send(WorkerMessage("result", WorkerResult(job_id=envelope.job_id, status="failed", error=f"{type(error).__name__}: {error}").to_dict()))
            finally:
                with cancel_lock:
                    if cancel_events.get(envelope.job_id) is cancel_ev:
                        cancel_events.pop(envelope.job_id, None)

    worker_thread = threading.Thread(target=_job_worker, name=f"worker-exec-{worker_id}", daemon=True)
    worker_thread.start()
    try:
        while True:
            line = in_stream.readline()
            if not line:
                return 0
            try:
                msg = decode_message(line)
            except Exception as error:
                send(WorkerMessage("error", {"error": f"protocol decode error: {error}"}))
                continue

            if msg.type == "shutdown":
                return 0
            if msg.type in ("ping", "heartbeat"):
                if caps_update is not None:
                    try:
                        caps = caps_update()  # live fields (the actually loaded model)
                    except Exception:
                        log.debug("worker caps update failed", exc_info=True)
                reply_type = "pong" if msg.type == "ping" else "heartbeat"
                send(WorkerMessage(reply_type, {"worker_id": worker_id, "pid": os.getpid(), "capabilities": caps.to_dict()}))
            elif msg.type == "cancel":
                jid = str(msg.payload.get("job_id") or "")
                with cancel_lock:
                    ev = cancel_events.get(jid)
                if ev is not None:
                    ev.set()
            elif msg.type == "skip":
                jid = str(msg.payload.get("job_id") or "")
                with cancel_lock:
                    ev = cancel_events.get(jid)
                if ev is not None:
                    ev.skip_event.set()
            elif msg.type == "stop_generating":
                jid = str(msg.payload.get("job_id") or "")
                with cancel_lock:
                    ev = cancel_events.get(jid)
                if ev is not None:
                    ev.stop_generating_event.set()
            elif msg.type == "run_job":
                try:
                    envelope = JobEnvelope.from_dict(msg.payload)
                except Exception as error:
                    send(WorkerMessage("error", {"error": f"invalid job envelope: {error}"}))
                    continue
                cancel_ev = _JobCancelEvent()
                with cancel_lock:
                    cancel_events[envelope.job_id] = cancel_ev
                job_queue.put((envelope, cancel_ev))
    finally:
        with cancel_lock:
            active_events = list(cancel_events.values())
        for ev in active_events:
            ev.set()
        if active_events:
            _interrupt_shared_state()
        job_queue.put(None)
        worker_thread.join(timeout=2.0)


# region Forge worker launch args

# the trusted subset of the parent's launch flags a Forge child re-runs
# (paths, device class, precision); never auth/secrets, server, device-id or
# worker flags — the GPU pick is CUDA_VISIBLE_DEVICES, validated in the child.
FORGE_BOOL_ARGS = {
    "cpu": "--cpu",
    "gpu_only": "--gpu-only",
    "highvram": "--highvram",
    "lowvram": "--lowvram",
    "novram": "--novram",
    "cpu_vae": "--cpu-vae",
    "cpu_text_enc": "--cpu-text-enc",
    "force_fp32": "--force-fp32",
    "force_fp16": "--force-fp16",
    "fp32_unet": "--fp32-unet",
    "bf16_unet": "--bf16-unet",
    "fp16_unet": "--fp16-unet",
    "fp8_e4m3fn_unet": "--fp8_e4m3fn-unet",
    "fp8_e5m2_unet": "--fp8_e5m2-unet",
    "fp8_e8m0fnu_unet": "--fp8_e8m0fnu-unet",
    "fp32_vae": "--fp32-vae",
    "bf16_vae": "--bf16-vae",
    "fp16_vae": "--fp16-vae",
    "fp32_text_enc": "--fp32-text-enc",
    "bf16_text_enc": "--bf16-text-enc",
    "fp16_text_enc": "--fp16-text-enc",
    "fp8_e4m3fn_text_enc": "--fp8_e4m3fn-text-enc",
    "fp8_e5m2_text_enc": "--fp8_e5m2-text-enc",
    "fp8_e8m0fnu_text_enc": "--fp8_e8m0fnu-text-enc",
    "use_ck_attention": "--use-ck-attention",
    "use_pytorch_cross_attention": "--use-pytorch-cross-attention",
    "force_xformers_vae": "--force-xformers-vae",
    "force_upcast_attention": "--force-upcast-attention",
    "force_w4a8": "--force-w4a8",
    "deterministic": "--deterministic",
    "disable_smart_memory": "--disable-smart-memory",
    "force_non_blocking": "--force-non-blocking",
    "cuda_malloc": "--cuda-malloc",
    "pin_shared_memory": "--pin-shared-memory",
    "expandable_segments": "--expandable-segments",
    "fast_fp8": "--fast-fp8",
    "fast_fp16": "--fast-fp16",
    "fast_fp16_excl_bf16": "--fast-fp16-excl-bf16",
    "autotune": "--autotune",
    "mmap_torch_files": "--mmap-torch-files",
    "disable_mmap": "--disable-mmap",
    "disable_sage": "--disable-sage",
    "disable_flash": "--disable-flash",
    "disable_xformers": "--disable-xformers",
    "disable_gpu_warning": "--disable-gpu-warning",
    "no_hashing": "--no-hashing",
    "skip_torch_cuda_test": "--skip-torch-cuda-test",
    "skip_version_check": "--skip-version-check",
    "disable_all_extensions": "--disable-all-extensions",
    "disable_extra_extensions": "--disable-extra-extensions",
    "sort_preset": "--sort-preset",
    "adv_samplers": "--adv-samplers",
    "disable_console_progressbars": "--disable-console-progressbars",
    "log_startup": "--log-startup",
    "unix_filenames_sanitization": "--unix-filenames-sanitization",
    "freeze_settings": "--freeze-settings",
    "no_prompt_history": "--no-prompt-history",
}
FORGE_VALUE_ARGS = {
    "data_dir": "--data-dir",
    "model_ref": "--model-ref",
    "embeddings_dir": "--embeddings-dir",
    "localizations_dir": "--localizations-dir",
    "controlnet_dir": "--controlnet-dir",
    "controlnet_preprocessor_models_dir": "--controlnet-preprocessor-models-dir",
    "codeformer_models_path": "--codeformer-models-path",
    "gfpgan_models_path": "--gfpgan-models-path",
    "esrgan_models_path": "--esrgan-models-path",
    "forge_ref_a1111_home": "--forge-ref-a1111-home",
    "forge_ref_comfy_home": "--forge-ref-comfy-home",
    "forge_ref_comfy_yaml": "--forge-ref-comfy-yaml",
    "text_enc_device": "--text-enc-device",
    "vae_device": "--vae-device",
    "reserve_vram": "--reserve-vram",
    "loglevel": "--loglevel",
    "filenames_max_length": "--filenames-max-length",
    "freeze_settings_in_sections": "--freeze-settings-in-sections",
    "freeze_specific_settings": "--freeze-specific-settings",
}
FORGE_LIST_ARGS = {
    "ckpt_dirs": "--ckpt-dirs",
    "lora_dirs": "--lora-dirs",
    "vae_dirs": "--vae-dirs",
    "text_encoder_dirs": "--text-encoder-dirs",
    "controlnet_dirs": "--controlnet-dirs",
    "styles_file": "--styles-file",
}


def forge_launch_args(cmd_opts: Any = None) -> list[str]:
    """The whitelisted launch flags a Forge worker child re-runs (from the
    parent's parsed ``cmd_opts``)."""

    if cmd_opts is None:
        try:
            from modules.shared_cmd_options import cmd_opts as active_opts

            cmd_opts = active_opts
        except Exception:
            cmd_opts = None
    args: list[str] = []
    if cmd_opts is not None:
        for attr, flag in FORGE_BOOL_ARGS.items():
            if bool(getattr(cmd_opts, attr, False)):
                args.append(flag)
        for attr, flag in FORGE_VALUE_ARGS.items():
            value = getattr(cmd_opts, attr, None)
            if value is not None and str(value) != "":
                args.extend([flag, str(value)])
        for attr, flag in FORGE_LIST_ARGS.items():
            for value in getattr(cmd_opts, attr, None) or []:
                args.extend([flag, str(value)])
        disabled = getattr(cmd_opts, "disable_preset", None) or []
        if disabled:
            args.extend(["--disable-preset", *[str(value) for value in disabled]])
        cuda_stream = getattr(cmd_opts, "cuda_stream", None)
        if cuda_stream is not None:
            args.extend(["--cuda-stream", str(cuda_stream)])
    return args


# endregion


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remi out-of-process inference worker")
    parser.add_argument("--worker-id", default="worker-0")
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--handler", default=DEFAULT_FORGE_HANDLER)
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = _resolve_handler(args.handler)
    device = f"cuda:{args.gpu}" if args.gpu is not None else "cpu"
    caps = WorkerCapabilities(backend="forge-pytorch", device=device)
    return run_worker_stdio_loop(handler, worker_id=args.worker_id, capabilities=caps)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_FORGE_HANDLER",
    "DEFAULT_MAX_RESTARTS",
    "FORGE_STARTUP_TIMEOUT",
    "TINY_APP_ENV",
    "WORKER_ARGS_ENV",
    "JobHandler",
    "SubprocessWorker",
    "default_forge_handler",
    "forge_launch_args",
    "run_worker_stdio_loop",
]
