"""Forge inference-worker child entry point (``python -m remi.server.worker_boot``).

Spawned by :class:`~remi.worker.subprocess_worker.SubprocessWorker` when it
carries Forge launch args (``REMI_FORGE_WORKER_ARGS``). Boots Forge like
``launch.py`` would — ``import webui``, callbacks, ``runtime.prepare()`` —
but without any server, then serves the JSON-lines stdio protocol on a copy
of the original stdout (fd 1 is redirected to stderr *before* ``webui`` is
imported, so nothing the runtime prints can corrupt the protocol). Jobs run
on the child's main thread through ``modules_forge.main_thread``, the same
way the server's own queue dispatches them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from remi.worker.protocol import JobEnvelope, PreviewChunk, WorkerCapabilities, WorkerProgress, WorkerResult
from remi.worker.subprocess_worker import (
    TINY_APP_ENV,
    WORKER_ARGS_ENV,
    default_forge_handler,
    run_worker_stdio_loop,
)


def forge_worker_main(args: argparse.Namespace, worker_args: list[str]) -> int:
    """Boot Forge, then serve the stdio loop until EOF or shutdown."""

    root = Path(__file__).resolve().parents[2]
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    os.environ.pop("COMMANDLINE_ARGS", None)
    os.environ.pop(WORKER_ARGS_ENV, None)
    for name in [name for name in os.environ if name.startswith("REMI_WORKER_")]:
        os.environ.pop(name, None)  # a worker child must never spawn workers of its own

    with tempfile.TemporaryDirectory(prefix="remi-worker-settings-") as settings_dir:
        sys.argv = [
            "launch.py",
            "--skip-prepare-environment",
            "--no-prompt-history",
            *worker_args,
            "--ui-settings-file",
            str(Path(settings_dir) / "config.json"),
        ]
        sys.path[:0] = [str(root), str(root / "modules_forge" / "packages")]
        os.chdir(root)

        from modules import launch_utils, logging_config

        logging_config.setup_logging(launch_utils.args.loglevel)
        import webui  # noqa: F401 — module scope initializes Forge

        if os.environ.get(TINY_APP_ENV) == "1":
            # a tiny-anima test server: its workers need the tiny loader patch too
            from tools.tiny_anima import install

            install()

        from modules import script_callbacks

        script_callbacks.before_ui_callback()
        from remi.server import runtime

        # no model at boot: the job's own settings name the checkpoint it must
        # run on (an extras job needs none) — the handler resolves and loads it
        runtime.prepare(models=False)

        from backend import memory_management
        from modules import sd_models
        from modules_forge import main_thread
        from remi.jobs.runner import run_on_main_thread

        if args.gpu is not None:
            if "--cpu" in worker_args:
                raise RuntimeError(f"worker was assigned GPU {args.gpu} but the launch flags force --cpu")
            device = memory_management.get_torch_device()
            if device.type != "cuda":
                raise RuntimeError(f"worker was assigned GPU {args.gpu} but the child's torch device is {device}")

        def child_caps() -> WorkerCapabilities:
            device = str(memory_management.get_torch_device())
            loaded = getattr(getattr(sd_models.model_data.sd_model, "sd_checkpoint_info", None), "title", None)
            return WorkerCapabilities(backend="forge-pytorch", device=device, loaded_model=loaded)

        def forge_handler(envelope: JobEnvelope, emit_progress: Callable[[WorkerProgress], None], emit_preview: Callable[[PreviewChunk], None], cancel_event: threading.Event) -> WorkerResult:
            return run_on_main_thread(lambda: default_forge_handler(envelope, emit_progress, emit_preview, cancel_event))

        stdio = threading.Thread(
            target=run_worker_stdio_loop,
            args=(forge_handler,),
            kwargs={"worker_id": args.worker_id, "capabilities": child_caps(), "caps_update": child_caps, "stdout": protocol_out},
            name=f"worker-stdio-{args.worker_id}",
            daemon=True,
        )
        stdio.start()

        def _end_loop() -> None:
            # EOF or a shutdown message ended the stdio loop: leave main_thread.loop()
            stdio.join()

            def _exit() -> None:
                raise SystemExit(0)

            main_thread.async_run(_exit)

        threading.Thread(target=_end_loop, name=f"worker-eof-{args.worker_id}", daemon=True).start()
        try:
            main_thread.loop()
        except SystemExit:
            pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remi Forge inference worker")
    parser.add_argument("--worker-id", default="worker-0")
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--handler", default="remi.worker.subprocess_worker:default_forge_handler")
    args = parser.parse_args(list(argv) if argv is not None else None)
    worker_args_raw = os.environ.get(WORKER_ARGS_ENV)
    worker_args: list[str] = []
    if worker_args_raw is not None:
        try:
            parsed = json.loads(worker_args_raw)
        except ValueError:
            parsed = []
        if isinstance(parsed, list):
            worker_args = [str(item) for item in parsed]
    return forge_worker_main(args, worker_args)


if __name__ == "__main__":
    raise SystemExit(main())
