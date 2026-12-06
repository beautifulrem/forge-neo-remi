"""Optional in-process local quantized Qwen3.5 Prompt Upsampler runner.

Split from :mod:`remi.prompt_tools.pup` so checkpoint config inspection,
GGUF/Transformers execution, interrupt checking, and VRAM cleanup stay
isolated from prompt templates and multimodal request formatting.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

from PIL import Image

from remi.prompt_tools.translate import GenerationInterrupted, TranslationError
from remi.ui.sentence import Sentence

log = logging.getLogger(__name__)


def webui_interrupted() -> bool:
    """Whether Interrupt was pressed: ``shared.state.interrupted``, which the generation queue's
    Interrupt (``POST /api/v2/interrupt``, when no job holds it) and ``/sdapi/v1/interrupt`` set.
    False before the WebUI made its state."""

    try:
        from modules import shared
    except Exception:
        return False
    return bool(getattr(getattr(shared, "state", None), "interrupted", False))


# The configs from_pretrained reads in a model folder. A client names the folder (local_model_path),
# and a config there can make transformers run code: a LightGlue config turns trust_remote_code on
# for the config it nests (GHSA-fgcw-684q-jj6r), an auto_map names the folder's own modules, an
# attention implementation names a Hub kernel (GHSA-29pf-2h5f-8g72). A prompt upsampler (a plain
# causal or image-text-to-text model) needs none of it: such a folder is refused before loading.
MODEL_CONFIGS = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json", "generation_config.json")


def asks_for_own_code(data: Any) -> bool:
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("trust_remote_code") is True or "auto_map" in node or node.get("model_type") == "lightglue":
                return True
            for key in ("_attn_implementation_internal", "attn_implementation"):
                if isinstance(node.get(key), str) and "/" in node[key]:
                    return True
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return False


def refuse_own_code(folder: str) -> None:
    for name in MODEL_CONFIGS:
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as file:
                data = json.load(file)
        except RecursionError:
            data = {"auto_map": None}  # nested past what can be checked: refused as one that asks
        except (OSError, ValueError):
            continue  # missing or not JSON: transformers reads nothing from it either
        if asks_for_own_code(data):
            raise TranslationError(Sentence("this model folder asks to run its own code ({{file}}), which the local upsampler does not do", file=name), 422, param="local_model_path")


class LocalQwen35PUPRunner:
    """Optional in-process local quantized Qwen3.5 Prompt Upsampler runner.

    Loads either a GGUF checkpoint (via ``llama_cpp`` when installed) or a local
    HuggingFace / Unsloth quantized directory (via ``transformers``), runs one
    generation call in ``torch.inference_mode()``, and unconditionally unloads
    weights and clears VRAM/MPS cache in a ``finally`` block.

    ``should_stop`` is asked between tokens (default :func:`webui_interrupted`):
    transformers through a stopping criterion, llama-cpp by streaming the
    completion and closing the stream. A run it stopped raises
    :class:`GenerationInterrupted` instead of returning what was written so far.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        n_ctx: int = 4096,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.model_path = os.fspath(model_path)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.n_ctx = int(n_ctx)
        self.should_stop = should_stop or webui_interrupted
        self._warnings: list[str] = []

    @staticmethod
    def release_vram() -> None:
        """Aggressively free GPU/MPS/CPU memory after local PUP execution."""

        gc.collect()
        with contextlib.suppress(Exception):
            from backend import memory_management

            memory_management.soft_empty_cache()
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def _run_gguf(self, system: str, user_text: str, image_uris: Sequence[str]) -> str:
        try:
            from llama_cpp import Llama
        except ImportError as err:
            raise TranslationError(
                Sentence("local GGUF PUP requires 'llama-cpp-python' (or serve the GGUF via llama.cpp server and configure the OpenAI-compatible provider)"),
                502,
            ) from err

        llm = None
        try:
            llm = Llama(model_path=self.model_path, n_ctx=self.n_ctx, n_gpu_layers=-1, verbose=False)
            user_content: Any = user_text
            if image_uris:
                user_content = [{"type": "text", "text": user_text}, *[{"type": "image_url", "image_url": {"url": u}} for u in image_uris]]
            # streamed, so that Interrupt is seen between tokens: closing the stream ends
            # llama.cpp's token loop (a plain call returns only once it has written everything)
            stream = llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user_content}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
            pieces: list[str] = []
            try:
                for chunk in stream:
                    if self.should_stop():
                        raise GenerationInterrupted()
                    choices = chunk.get("choices") or []
                    content = (choices[0].get("delta") or {}).get("content") if choices else None
                    if content:
                        pieces.append(str(content))
            finally:
                close_stream = getattr(stream, "close", None)
                if callable(close_stream):
                    close_stream()
            if self.should_stop():
                raise GenerationInterrupted()
            return "".join(pieces)
        except TranslationError:
            raise
        except Exception as err:
            raise TranslationError(Sentence("local GGUF PUP execution failed: {{error}}", error=err), 502) from err
        finally:
            if llm is not None:
                close_fn = getattr(llm, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
                del llm
            self.release_vram()

    def _run_transformers(self, system: str, user_text: str, pil_images: Sequence[Image.Image]) -> str:
        import torch

        model = None
        processor = None
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

            should_stop = self.should_stop

            class InterruptCriteria(StoppingCriteria):
                """Stops ``generate`` at the next token once Interrupt is pressed."""

                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                    return torch.full((input_ids.shape[0],), bool(should_stop()), device=input_ids.device, dtype=torch.bool)

            self._warnings.clear()
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            dtype = torch.bfloat16 if device != "cpu" else torch.float32
            if pil_images:
                try:
                    from transformers import AutoModelForImageTextToText

                    processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
                    model = AutoModelForImageTextToText.from_pretrained(self.model_path, dtype=dtype, local_files_only=True).to(device).eval()
                except Exception as err:
                    if isinstance(err, MemoryError) or "out of memory" in str(err).lower():
                        raise
                    log.warning(
                        "Multimodal model load failed for %s; falling back to text-only CausalLM (reference images ignored): %s",
                        self.model_path,
                        err,
                    )
                    self._warnings.append("Local model does not support multimodal inputs; reference images were ignored.")
                    processor = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
                    model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dtype, local_files_only=True).to(device).eval()
            else:
                processor = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=dtype, local_files_only=True).to(device).eval()

            messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
            if hasattr(processor, "apply_chat_template"):
                prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                prompt_text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"

            if pil_images and hasattr(processor, "image_processor"):
                inputs = processor(text=[prompt_text], images=list(pil_images), return_tensors="pt").to(device)
            else:
                inputs = processor(prompt_text, return_tensors="pt").to(device)

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=self.temperature > 0.0,
                    temperature=max(self.temperature, 1e-5),
                    stopping_criteria=StoppingCriteriaList([InterruptCriteria()]),
                )
            if self.should_stop():
                raise GenerationInterrupted()
            prompt_len = int(inputs["input_ids"].shape[-1])
            generated = output_ids[0, prompt_len:]
            decode = getattr(processor, "decode", None) or processor.tokenizer.decode
            return str(decode(generated, skip_special_tokens=True))
        except TranslationError:
            raise
        except Exception as err:
            raise TranslationError(Sentence("local Qwen3.5 PUP execution failed: {{error}}", error=err), 502) from err
        finally:
            if model is not None:
                with contextlib.suppress(Exception):
                    model.to("cpu")
                del model
            if processor is not None:
                del processor
            self.release_vram()

    def generate(self, system: str, user_text: str, *, image_uris: Sequence[str] = (), pil_images: Sequence[Image.Image] = ()) -> str:
        if not os.path.exists(self.model_path):
            raise TranslationError(Sentence("local_model_path does not exist: {{path}}", path=self.model_path), 422, param="local_model_path")
        if os.path.isfile(self.model_path) and self.model_path.lower().endswith(".gguf"):
            return self._run_gguf(system, user_text, image_uris)
        if os.path.isdir(self.model_path):
            refuse_own_code(self.model_path)
            return self._run_transformers(system, user_text, pil_images)
        raise TranslationError(
            Sentence("unsupported local Qwen3.5 PUP checkpoint format: {{path}} (expected .gguf file or HuggingFace model directory)", path=self.model_path),
            422,
            param="local_model_path",
        )
