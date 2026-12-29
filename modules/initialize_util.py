import json
import os
import re
import signal
import sys

from modules.timer import startup_timer


def fix_torch_version():
    import torch

    # truncate version number of nightly/local build of PyTorch
    if ".dev" in torch.__version__ or "+git" in torch.__version__:
        torch.__long_version__ = torch.__version__
        torch.__version__ = re.search(r"[\d.]+[\d]", torch.__version__).group(0)


def fix_asyncio_event_loop_policy():
    """
    The default `asyncio` event loop policy only automatically creates
    event loops in the main threads. Other threads must create event
    loops explicitly or `asyncio.get_event_loop` and `.IOLoop.current`
    will fail. Installing this policy allows event loops to be created
    automatically on any thread, matching the behavior of Tornado prior to 5.0
    """

    import asyncio

    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        # "Any thread" and "selector" should be orthogonal, but there's not a clean
        # interface for composing policies so pick the right base.
        _BasePolicy = asyncio.WindowsSelectorEventLoopPolicy  # type: ignore
    else:
        _BasePolicy = asyncio.DefaultEventLoopPolicy

    class AnyThreadEventLoopPolicy(_BasePolicy):  # type: ignore
        """Event loop policy that allows loop creation on any thread.
        Usage::

            asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())
        """

        def get_event_loop(self) -> asyncio.AbstractEventLoop:
            try:
                return super().get_event_loop()
            except (RuntimeError, AssertionError):
                # This was an AssertionError in python 3.4.2 (which ships with debian jessie)
                # and changed to a RuntimeError in 3.4.3.
                # "There is no current event loop in thread %r"
                loop = self.new_event_loop()
                self.set_event_loop(loop)
                return loop

    asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())


def restore_config_state_file():
    from modules import config_states, shared

    config_state_file = shared.opts.restore_config_state_file
    if config_state_file == "":
        return

    shared.opts.restore_config_state_file = ""
    shared.opts.save(shared.config_filename)

    if os.path.isfile(config_state_file):
        print(f"*** About to restore extension state from file: {config_state_file}")
        with open(config_state_file, "r", encoding="utf-8") as f:
            config_state = json.load(f)
            config_states.restore_extension_config(config_state)
        startup_timer.record("restore extension config")
    elif config_state_file:
        print(f"!!! Config state backup not found: {config_state_file}")


def validate_tls_options():
    from modules.shared_cmd_options import cmd_opts

    keyfile = cmd_opts.tls_keyfile
    certfile = cmd_opts.tls_certfile
    if not keyfile and not certfile:
        return

    if bool(keyfile) != bool(certfile):
        present_flag, missing_flag = ("--tls-keyfile", "--tls-certfile") if keyfile else ("--tls-certfile", "--tls-keyfile")
        raise RuntimeError(
            f"TLS startup validation failed: {present_flag} was provided without {missing_flag}. "
            f"Pass both --tls-keyfile and --tls-certfile, or remove {present_flag} to run plain HTTP."
        )

    for flag, path in (("--tls-keyfile", keyfile), ("--tls-certfile", certfile)):
        try:
            exists = os.path.exists(path)
            is_dir = os.path.isdir(path)
            is_file = os.path.isfile(path)
            readable = is_file and os.access(path, os.R_OK)
        except TypeError as exc:
            raise RuntimeError(
                f"TLS startup validation failed: {flag} has an invalid path value ({path!r}: {exc}). "
                "Provide readable file paths for both --tls-keyfile and --tls-certfile, or remove both flags to run plain HTTP."
            ) from exc

        if not exists:
            reason = f"file does not exist: '{path}'"
        elif is_dir:
            reason = f"path is a directory, not a file: '{path}'"
        elif not is_file:
            reason = f"path is not a regular file: '{path}'"
        elif not readable:
            reason = f"file is not readable: '{path}'"
        else:
            continue

        raise RuntimeError(
            f"TLS startup validation failed: {flag} {reason}. "
            "Provide readable file paths for both --tls-keyfile and --tls-certfile, or remove both flags to run plain HTTP."
        )

    print("Running with TLS")
    startup_timer.record("TLS")


def dumpstacks():
    import threading
    import traceback

    id2name = {th.ident: th.name for th in threading.enumerate()}
    code = []
    for threadId, stack in sys._current_frames().items():
        code.append(f"\n# Thread: {id2name.get(threadId, '')}({threadId})")
        for filename, lineno, name, line in traceback.extract_stack(stack):
            code.append(f"""File: "{filename}", line {lineno}, in {name}""")
            if line:
                code.append("  " + line.strip())

    print("\n".join(code))


def configure_sigint_handler():
    # make the program just exit at Ctrl + C without waiting for anything

    from modules import shared

    def sigint_handler(sig, frame):
        print(f"Interrupted with signal {sig} in {frame}")

        if shared.opts.dump_stacks_on_signal:
            dumpstacks()

        os._exit(0)

    if not os.environ.get("COVERAGE_RUN"):
        # Don't install the immediate-quit handler when running under coverage,
        # as then the coverage report won't be generated.
        signal.signal(signal.SIGINT, sigint_handler)


def reserve_memory():
    from backend.memory_management import set_reserved_memory
    from modules.shared import opts

    set_reserved_memory(opts.setting_allocated_vram)


def clear_references():
    from backend.args import dynamic_args
    from modules.processing import StableDiffusionProcessing, StableDiffusionProcessingTxt2Img

    dynamic_args.ref_latents.clear()
    # a cached conditioning holds the images an edit model encoded (Fibo 2.0, Krea 2: in the prompt
    # tokens): with the option changed, the same prompt and image must be encoded again
    for cache in (StableDiffusionProcessing.cached_c, StableDiffusionProcessing.cached_uc, StableDiffusionProcessingTxt2Img.cached_hr_c, StableDiffusionProcessingTxt2Img.cached_hr_uc):
        cache[:] = [None] * len(cache)


def configure_opts_onchange():
    from modules import shared

    shared.opts.onchange("setting_allocated_vram", reserve_memory)
    shared.opts.onchange("klein_do_reference", clear_references)
    shared.opts.onchange("anima_do_reference", clear_references)
    shared.opts.onchange("krea2_do_reference", clear_references)
    shared.opts.onchange("moss_do_reference", clear_references)
    shared.opts.onchange("flux3_do_reference", clear_references)
    shared.opts.onchange("fibo_do_reference", clear_references)
    shared.opts.onchange("fibo1_do_reference", clear_references)
    shared.opts.onchange("zimage_do_reference", clear_references)
    shared.opts.onchange("qwen21_do_reference", clear_references)
    startup_timer.record("opts onchange")
