"""Running one job: the named-value entry points of the generation tabs.

:func:`run_job` runs on the main thread (``modules_forge.main_thread``) under
the generation lock; the worker owns both. Results are saved by the normal
save path inside processing (``on_image_saved`` callbacks, PNG infotext);
the worker only indexes the files for ``/api/v2/files/{id}``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from remi.core import JobContext
from remi.jobs.store import Job
from remi.ui.sentence import Sentence

log = logging.getLogger(__name__)


@dataclass
class JobResult:
    images: list[Any] = field(default_factory=list)
    """PIL images in output order (a grid first, as the gallery showed it)"""
    infotexts: list[str] = field(default_factory=list)
    """the infotext of each image (when known)"""
    info: str | None = None
    """the job's infotext (the first image's)"""
    files: list[str] = field(default_factory=list)
    """other output files (videos) by path"""
    roles: list[str | None] = field(default_factory=list)
    """per image: ``"grid"``, ``"extra"`` (e.g. ControlNet's detected maps) or None (an image of the batch)"""
    warnings: list[dict[str, Any]] = field(default_factory=list)
    """notes the processing left (``p.comment()``, e.g. a feature skipped on
    this device), as job warnings ``{"message", "values"}``"""


Executor = Callable[[Job, JobContext], JobResult]

def run_job(job: Job, ctx: JobContext) -> JobResult:
    """Generate ``job`` with the WebUI's processing (txt2img, img2img or
    extras); raises ``remi.ui.ValidationError`` for bad values."""

    if job.tab == "txt2img":
        inner, said = collect_comments(ctx)
        try:
            if source := job.meta.get("upscale_from"):
                # the source first: a job whose source went away fails without loading the WebUI's txt2img
                image = upscale_source(inner, source)
                from modules.txt2img import run_txt2img_upscale

                return _from_processed(run_txt2img_upscale(job.core, job.scripts, inner, image, _source_infotext(image)), said)
            from modules.txt2img import run_txt2img

            return _from_processed(run_txt2img(job.core, job.scripts, inner), said)
        finally:
            ctx.interrupted = ctx.interrupted or inner.interrupted
    if job.tab == "img2img":
        from modules.img2img import run_img2img

        inner, said = collect_comments(ctx)
        try:
            return _from_processed(run_img2img(job.core, job.scripts, inner), said)
        finally:
            ctx.interrupted = ctx.interrupted or inner.interrupted
    if job.tab == "extras":
        from modules.postprocessing import run_extras_named

        images, info = run_extras_named(job.core, job.scripts, ctx)
        info = (info or "").strip()
        result = JobResult(info=info or None)
        for item in images or []:
            if isinstance(item, str):
                result.files.append(item)
            elif item is not None:
                if not hasattr(item, "save"):  # a video's last frame (numpy)
                    from PIL import Image

                    item = Image.fromarray(item)
                result.images.append(item)
                result.infotexts.append(_image_infotext(item) or info)
        return result
    raise ValueError(f"unknown tab {job.tab!r}")


def upscale_source(ctx: JobContext, file_id: str) -> Any:
    """The image a Hires. fix-only run (``upscale_from``) starts from."""

    from remi.ui import Image, ParamError, ValidationError

    if ctx.resolve_upload is None:
        raise ValidationError([ParamError("no file store to read the image from", param="upscale_from")])
    try:
        return ctx.resolve_upload(Image("upscale_from"), file_id)
    except ParamError as error:
        raise ValidationError([ParamError(error.message, param="upscale_from")]) from None


def _source_infotext(image: Any) -> str | None:
    """The generation parameters stored in an image (PNG text, EXIF, ...)."""

    from modules.images import read_info_from_image

    try:
        infotext, _ = read_info_from_image(image)
    except Exception:
        return _image_infotext(image)
    return infotext if isinstance(infotext, str) else None


def _image_infotext(image: Any) -> str | None:
    value = (getattr(image, "info", None) or {}).get("parameters")
    return value if isinstance(value, str) else None


def _as_image(image: Any) -> Any:
    """A PIL image; extra images may be numpy arrays (ControlNet's detected maps)."""

    if image is not None and not hasattr(image, "save"):
        from PIL import Image

        return Image.fromarray(image)
    return image


def collect_comments(ctx: JobContext) -> tuple[JobContext, dict[Any, int]]:
    """``ctx`` with a comments dict of the runner's own for the processing
    object (``JobContext.extra`` becomes attributes of ``p``), and that dict.
    ``p.comment(text)`` stores ``text`` as a key, a ``Sentence`` with its
    template, while ``Processed.comments`` keeps only the joined English.
    The dict is set when ``p`` has been built, before processing: every
    ``p.comment()`` comes from processing (samplers, LoRA, scripts'
    ``process`` hooks)."""

    said: dict[Any, int] = {}
    return replace(ctx, extra={**ctx.extra, "comments": said}), said


def _from_processed(processed: Any, said: Iterable[Any] = ()) -> JobResult:
    main = list(getattr(processed, "images", None) or [])
    first = getattr(processed, "index_of_first_image", 0)
    first = first if isinstance(first, int) else 0
    pairs = [(image, "grid" if index < first else None) for index, image in enumerate(main)]
    pairs += [(image, "extra") for image in getattr(processed, "extra_images", None) or []]
    pairs = [(_as_image(image), role) for image, role in pairs if image is not None]
    images = [image for image, _ in pairs]
    infotexts = [text for text in getattr(processed, "infotexts", None) or [] if isinstance(text, str)]
    raw_info = infotexts[0] if infotexts else getattr(processed, "info", None)
    info = raw_info if isinstance(raw_info, str) else None
    texts = [infotexts[index] if index < len(infotexts) else (_image_infotext(image) or info or "") for index, image in enumerate(images)]
    video = getattr(processed, "video_path", None)
    files = [video] if isinstance(video, str) and video else []
    return JobResult(images=images, infotexts=texts, info=info, files=files, roles=[role for _, role in pairs], warnings=comment_notes([*said, *_lines(getattr(processed, "comments", None))]))


def _lines(comments: Any) -> list[Any]:
    return comments.splitlines() if isinstance(comments, str) else list(comments or [])


def comment_notes(comments: Any) -> list[dict[str, Any]]:
    """The notes the processing left (``p.comment()``; the old UI showed
    them under the image) as job warnings, each English text once: a
    ``Sentence`` with values as its template and values (the UI translates
    it), any other text as ``{{note}}`` (the UI translates it when a catalog
    has it verbatim). ``comments``: ``Processed.comments`` (one per line) or
    the comments themselves. Plain values only: the warnings are stored and
    cross the worker boundary."""

    notes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for comment in _lines(comments):
        text = str(comment).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        if isinstance(comment, Sentence) and comment.params:
            notes.append({"message": comment.template, "values": {name: list(value) if isinstance(value, list) else value for name, value in comment.params.items()}})
        else:
            notes.append({"message": "{{note}}", "values": {"note": text}})
    return notes


def run_on_main_thread(func: Callable[..., Any], *args: Any) -> Any:
    """Run ``func`` on the WebUI main thread and return its result or raise
    its exception (``main_thread`` itself swallows exceptions)."""

    from modules_forge import main_thread

    box: dict[str, Any] = {}

    def call() -> None:
        try:
            box["result"] = func(*args)
        except BaseException as error:  # re-raised on the worker
            box["error"] = error

    main_thread.run_and_wait_result(call)
    if "error" in box:
        raise box["error"]
    return box.get("result")


def run_inline(func: Callable[..., Any], *args: Any) -> Any:
    """Dispatch on the calling thread (tests, API-only tools)."""

    return func(*args)


def register_result_outputs(files: Any, job_id: str, tab: str, result: JobResult, *, log_errors: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Index a :class:`JobResult`'s images and extra files in ``files``; returns ``(outputs, file_ids)``."""

    outputs: list[dict[str, Any]] = []
    file_ids: list[str] = []
    for index, image in enumerate(result.images):
        infotext = result.infotexts[index] if index < len(result.infotexts) else result.info
        try:
            saved = getattr(image, "already_saved_as", None)
            if saved and os.path.isfile(saved):
                record = files.register_output(saved, job_id=job_id, tab=tab, infotext=infotext, width=image.width, height=image.height)
            else:
                record = files.save_output_image(image, infotext, job_id=job_id, tab=tab)
        except Exception:
            if not log_errors:
                raise
            log.exception("registering an output of job %s", job_id)
            continue
        role = result.roles[index] if index < len(result.roles) else None
        file_ids.append(record.id)
        outputs.append({"id": record.id, "kind": "image", "width": record.width, "height": record.height, "infotext": infotext, **({"role": role} if role else {})})
    for path in result.files:
        try:
            record = files.register_output(path, job_id=job_id, tab=tab, infotext=result.info)
        except Exception:
            if not log_errors:
                raise
            log.exception("registering a file output of job %s", job_id)
            continue
        file_ids.append(record.id)
        outputs.append({"id": record.id, "kind": "video" if record.mime.startswith("video/") else "file", "infotext": result.info})
    return outputs, file_ids
