# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_torch_compile.py

import logging
import os
import shutil
import sys
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.modules.k_model import KModel

import torch

from backend.args import args as cmd_args
from backend.logging import setup_logger
from backend.nn.dit_registry import capability_for_compile_preset, per_block_compile_presets
from backend.nn.model_capabilities import ensure_ext_capabilities_loaded
from backend.utils import get_attr, set_attr_raw
from modules import scripts
from modules.anima_support import process_ref
from remi import ui
from anima_block_compile import AnimaBlockCompileManager, block_compile_config, fresh_compile_config, needs_eager, without_inactive_modifiers

try:
    import triton  # noqa: F401 -- importing is the backend availability probe
except ImportError:
    TRITON_AVAILABLE = False
else:
    TRITON_AVAILABLE = True

_COMPILE_CONFIG_KEY = "_torch_compile_config"
_COMPILE_WRAPPER_KEY = "_torch_compile_wrapper"
_ORIG_APPLY_KEY = "_orig_apply_model"

logger = logging.getLogger("compile")
setup_logger(logger)


# Z-Image, ERNIE-Image and Bria Fibo 2.0 register their per-block presets
# from backend.nn.dit_capabilities_ext, loaded on demand: load it before the
# registry is read, so every registered per-block preset is offered.
ensure_ext_capabilities_loaded()
_PER_BLOCK_PRESETS = per_block_compile_presets()
_WHOLE_MODEL_PRESETS = (
    "guard_filter_fn",
    "dynamic",
    "max-autotune",
    "max-autotune-no-cudagraphs",
    "reduce-overhead",
)

PRESETS = (
    "Automatic",
    "Disable",
    *_PER_BLOCK_PRESETS,
    *_WHOLE_MODEL_PRESETS,
)

_DYNAMIC = "Support any Resolution / Batch Size"
_INDYNAMIC = "Require recompilation if Resolution / Batch Size is changed"
_NO_MALLOC = "Does not work with --cuda-malloc"

PRESET_HELP = rf"""
**torch.compile** speeds up the inference by compiling the model ahead of time
- **guard_filter_fn:** Compile the Fastest ; {_INDYNAMIC}
- **dynamic:** {_DYNAMIC} ; Slower to Compile
- **max-autotune:** Best Runtime Speed ; {_INDYNAMIC} ; {_NO_MALLOC}
- **max-autotune-no-cudagraphs:** {_DYNAMIC} ; Faster than **dynamic** ; Even Slower to Compile
- **reduce-overhead:** Similar to **max-autotune** ; {_INDYNAMIC} ; {_NO_MALLOC}
- **Anima per-block:** Compile each Anima transformer block separately; sizes are symbolic from the first call, so a changed Resolution / Batch Size reuses the graph and a size gives the same image in any job order (Batch Size 1, i.e. CFG 1 or steps outside the CFG range, and reference images get graphs of their own) ; the image differs slightly from eager, with the same composition and the same accuracy against an fp32 reference: compiled kernels round the bf16 element-wise math differently ; per model call about 3% faster on A100 at 1024², about 2% per image on L4 (matrix multiplications and attention, which compiling does not speed up, take about 88% of the time) ; lower graph-break risk than whole-model compile
- **MOSS-Image per-block:** Compile each MOSS-Image transformer layer separately; stays compiled with Skip Layer Guidance (SLG) and cached reference KV while keeping one-shot reference preprocessing eager ; lower graph-break risk than whole-model compile
- **Krea-2 per-block:** Compile each Krea 2 single-stream transformer block separately; keeps cached text fusion and RoPE outside the compiled blocks and stays compiled with Skip Layer Guidance (SLG) and Edit reference latents ; per model call about 2-3% faster on A100 at 1024², no measurable gain on L4, where a whole-model compile gains nothing either ; lower graph-break risk than whole-model compile
- **FLUX.3 per-block:** Compile each FLUX.3 joint single block separately; the text and reference per-mode blocks run once per prompt outside the compiled blocks ; lower graph-break risk than whole-model compile
- **Qwen-2.1 per-block:** Compile each Qwen-Image-2.1 transformer block separately; one-shot block-causal prefix KV prefill runs eager outside the compiled blocks while target denoising steps stay compiled ; per model call about 4% faster on A100 at 1024² (about 3% per image), about 1% per image on L4 (matrix multiplications and attention take about 88% of the time) ; a whole-model compile, default or max-autotune, gains no more on A100 ; lower graph-break risk than whole-model compile
- **Z-Image per-block:** Compile each Z-Image main transformer layer separately; the noise and context refiners (with the cached text refinement) and reference latent embedding run eager outside the compiled blocks ; per model call about 5% faster on A100 and L4 at 1024² (3-4% per image; matrix multiplications and attention take about 88% of the time) ; a whole-model compile, default or max-autotune, gains no more on A100 ; lower graph-break risk than whole-model compile
- **ERNIE-Image per-block:** Compile each ERNIE-Image transformer layer separately; patch and text embedding, RoPE and the shared timestep modulation run eager outside the compiled blocks ; lower graph-break risk than whole-model compile
- **Fibo-2.0 per-block:** Compile each Bria Fibo 2.0 transformer block separately ; lower graph-break risk than whole-model compile
""".strip()


def skip_torch_compile_dict(guard_entries):
    return [("transformer_options" not in entry.name) for entry in guard_entries]


def _windows_cpp_compiler_available() -> bool:
    if sys.platform != "win32":
        return True
    # Inductor on Windows only runs $CXX (default MSVC "cl"), never a g++ on PATH.
    return shutil.which(os.environ.get("CXX", "cl")) is not None


class TorchCompileForForge(scripts.Script):
    sorting_priority = 99999

    def __init__(self):
        torch._dynamo.config.cache_size_limit = 256
        torch._dynamo.config.suppress_errors = True

    def title(self):
        return "Torch Compile Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if TRITON_AVAILABLE else None

    def params(self, is_img2img):
        return ui.Section(
            self.title(),
            ui.Choice("preset", PRESETS, "Automatic", label="Preset", info='"Automatic" maintains the current compile status', preset="compile.preset"),
            ui.Markdown(PRESET_HELP),
        )

    def process_batch(self, p, preset: str, **kwargs):
        kmodel: "KModel" = p.sd_model.forge_objects.unet.model
        prev_config: tuple[str] = getattr(kmodel, _COMPILE_CONFIG_KEY, None)

        # The handler outlives this generation on the model: hold p weakly so
        # the finished generation (images, prompts) can be freed.
        process = process_ref(p)

        prev_cap = capability_for_compile_preset(prev_config)
        preset_cap = capability_for_compile_preset(preset)
        active_label = prev_config if prev_cap is not None else (preset if preset_cap is not None else "Anima per-block")

        def compile_fallback(error):
            message = f"{active_label} fell back to eager: {type(error).__name__}"
            try:
                process.extra_generation_params["Torch compile"] = message
            except ReferenceError:  # the generation has ended
                pass
            logger.error(
                message,
                exc_info=(type(error), error, error.__traceback__),
            )

        def keep_block_compile():
            """Point an installed per-block compile at this generation and
            record a fallback it already made to eager."""
            AnimaBlockCompileManager.update_fallback_handler(kmodel, compile_fallback)
            reason = AnimaBlockCompileManager.fallback_reason(kmodel)
            if reason is not None:
                p.extra_generation_params["Torch compile"] = f"{active_label} using eager fallback: {reason}"

        if preset == "Automatic":
            if AnimaBlockCompileManager.is_installed(kmodel):
                keep_block_compile()
            return

        if preset == "Disable":
            self._remove_compile_wrapper(kmodel)
            return

        if preset_cap is not None and preset_cap.matches_engine is not None and not preset_cap.matches_engine(p.sd_model):
            logger.warning(f"{preset} compile was ignored because the active model is not {preset_cap.engine_label}")
            p.extra_generation_params["Torch compile"] = preset_cap.non_matching_engine_reason or f"{preset} ignored: non-{preset_cap.engine_label} model"
            return

        if preset_cap is not None and not _windows_cpp_compiler_available():
            self._remove_compile_wrapper(kmodel)
            message = f"{preset} disabled: no C++ compiler found (install Visual Studio Build Tools)"
            logger.error(message)
            p.extra_generation_params["Torch compile"] = message
            return

        if preset in ("max-autotune", "reduce-overhead") and cmd_args.cuda_malloc:
            logger.error(f"{preset} does not support --cuda-malloc\nModel is not compiled...")
            return

        if prev_config == preset and (
            getattr(kmodel, _ORIG_APPLY_KEY, None) is not None
            or AnimaBlockCompileManager.is_installed(kmodel)
        ):
            if preset_cap is not None:
                keep_block_compile()
            return

        if prev_config is not None:
            self._remove_compile_wrapper(kmodel)

        if preset_cap is not None:
            config = block_compile_config(skip_torch_compile_dict)
        else:
            match preset:
                case "guard_filter_fn":
                    config = dict(backend="inductor", dynamic=False, fullgraph=False, options={"guard_filter_fn": skip_torch_compile_dict})
                case "dynamic":
                    config = dict(backend="inductor", dynamic=True, fullgraph=False, options={"guard_filter_fn": skip_torch_compile_dict})
                case "max-autotune":
                    config = dict(backend="inductor", dynamic=False, fullgraph=False, options={"guard_filter_fn": skip_torch_compile_dict, "coordinate_descent_tuning": True, "max_autotune": True, "triton.cudagraphs": True})
                case "max-autotune-no-cudagraphs":
                    config = dict(backend="inductor", dynamic=True, fullgraph=False, options={"guard_filter_fn": skip_torch_compile_dict, "coordinate_descent_tuning": True, "max_autotune": True})
                case "reduce-overhead":
                    config = dict(backend="inductor", dynamic=False, fullgraph=False, options={"guard_filter_fn": skip_torch_compile_dict, "triton.cudagraphs": True})  # mode="reduce-overhead" as options: torch.compile refuses mode and options together
                case _:
                    logger.error(f"Unknown compile preset {preset!r}\nModel is not compiled...")
                    return

        if preset_cap is not None:
            AnimaBlockCompileManager.install(kmodel, config, on_fallback=compile_fallback)
        else:
            self._wrap_apply_model(kmodel, config)
        setattr(kmodel, _COMPILE_CONFIG_KEY, preset)

        logger.info(f"Model Compiled ({preset})")

    @staticmethod
    def _wrap_apply_model(kmodel: "KModel", compile_config: dict):
        original_apply_model = kmodel.apply_model
        setattr(kmodel, _ORIG_APPLY_KEY, original_apply_model)

        @wraps(original_apply_model)
        def apply_model_with_compile(*args, **kwargs):
            orig_model = get_attr(kmodel, "diffusion_model")
            # The guard filter drops guards on transformer_options: calls with
            # per-generation attention options or patched modules run eager.
            args, kwargs = without_inactive_modifiers(args, kwargs)
            if needs_eager(args, kwargs, orig_model):
                return original_apply_model(*args, **kwargs)

            if not hasattr(kmodel, "_forge_compiled_model"):
                setattr(kmodel, "_forge_compiled_model", torch.compile(orig_model, **fresh_compile_config(compile_config)))

            compiled = getattr(kmodel, "_forge_compiled_model")
            set_attr_raw(kmodel, "diffusion_model", compiled)

            try:
                return original_apply_model(*args, **kwargs)
            finally:
                set_attr_raw(kmodel, "diffusion_model", orig_model)

        kmodel.apply_model = apply_model_with_compile
        setattr(kmodel.apply_model, _COMPILE_WRAPPER_KEY, True)

    @staticmethod
    def _remove_compile_wrapper(kmodel: "KModel"):
        AnimaBlockCompileManager.remove(kmodel)
        if hasattr(kmodel, "_forge_compiled_model"):
            delattr(kmodel, "_forge_compiled_model")

        if (orig := getattr(kmodel, _ORIG_APPLY_KEY, None)) is not None:
            if getattr(kmodel.apply_model, _COMPILE_WRAPPER_KEY, False):
                kmodel.apply_model = orig

        for attr in (_ORIG_APPLY_KEY, _COMPILE_CONFIG_KEY):
            if hasattr(kmodel, attr):
                delattr(kmodel, attr)
