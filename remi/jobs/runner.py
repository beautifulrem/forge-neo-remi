"""Running one job: the named-value entry points of the generation tabs.

:func:`run_job` runs on the main thread (``modules_forge.main_thread``) under
the generation lock; the worker owns both. Results are saved by the normal
save path inside processing (``on_image_saved`` callbacks, PNG infotext);
the worker only indexes the files for ``/api/v2/files/{id}``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import remi.jobs.texts as texts
from remi.core import JobContext
from remi.files import OutputIndexError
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

                processed = run_txt2img_upscale(job.core, job.scripts, inner, image, _source_infotext(image))
            else:
                from modules.txt2img import run_txt2img

                processed = run_txt2img(job.core, job.scripts, inner)
            return _from_processed(
                processed,
                said,
                interrupted=ctx.interrupted or inner.interrupted,
                skipped=ctx.skipped or inner.skipped,
            )
        finally:
            ctx.interrupted = ctx.interrupted or inner.interrupted
            ctx.skipped = ctx.skipped or inner.skipped
    if job.tab == "img2img":
        from modules.img2img import run_img2img

        inner, said = collect_comments(ctx)
        try:
            processed = run_img2img(job.core, job.scripts, inner)
            return _from_processed(
                processed,
                said,
                interrupted=ctx.interrupted or inner.interrupted,
                skipped=ctx.skipped or inner.skipped,
            )
        finally:
            ctx.interrupted = ctx.interrupted or inner.interrupted
            ctx.skipped = ctx.skipped or inner.skipped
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


@dataclass(frozen=True)
class _ResultItem:
    image: Any
    role: str | None
    text: str
    meta: Any = None


def _align_image_meta(main: list[Any], raw_meta: list[Any]) -> list[Any | None]:
    """Align ``processed.image_meta`` entries with ``processed.images``.

    Uses positional matching only when lengths match and every metadata entry
    that carries an image reference still refers to the same image object at
    that index. Otherwise (e.g. after a script prepends a grid or mutates
    ``processed.images`` without updating ``image_meta``), matches strictly by
    image object identity and returns ``None`` for unmatched images rather than
    trusting stale positions.
    """

    if not raw_meta:
        return [None] * len(main)

    if len(raw_meta) == len(main) and all(
        getattr(meta, "image", None) is None or getattr(meta, "image", None) is img
        for meta, img in zip(raw_meta, main, strict=True)
    ):
        return list(raw_meta)

    by_identity: dict[int, list[Any]] = {}
    for meta in raw_meta:
        img_ref = getattr(meta, "image", None)
        if img_ref is not None:
            by_identity.setdefault(id(img_ref), []).append(meta)

    aligned: list[Any | None] = []
    for img in main:
        bucket = by_identity.get(id(img)) if img is not None else None
        aligned.append(bucket.pop(0) if bucket else None)
    return aligned


def _filter_incomplete(
    processed: Any,
    items: list[_ResultItem],
    info: str | None,
    *,
    interrupted: bool,
    skipped: bool,
) -> tuple[list[_ResultItem], str | None]:
    """Drop unfinished sample groups when ``save_incomplete_images`` is false,
    and rebuild or omit any stale upstream grid whose group lost samples."""

    unfinished_groups = {
        item.meta.sample_group
        for item in items
        if item.meta is not None and item.meta.kind != "grid" and item.meta.sample_group is not None and not item.meta.complete
    }

    def _is_unfinished(item: _ResultItem) -> bool:
        meta = item.meta
        if meta is None or meta.kind == "grid":
            return False
        if not meta.complete:
            return True
        return meta.sample_group is not None and meta.sample_group in unfinished_groups

    if not any(item.meta is not None and not item.meta.complete for item in items):
        return items, info

    from remi.setting_values import setting

    if setting("save_incomplete_images", False):
        return items, info

    affected_grid_groups = {item.meta.grid_group for item in items if item.meta is not None and not item.meta.complete}

    grid_only_if_multiple = bool(setting("grid_only_if_multiple", True))
    enable_pnginfo = bool(setting("enable_pnginfo", True))
    retained_by_group: dict[Any, list[_ResultItem]] = {group: [] for group in affected_grid_groups}
    for item in items:
        if item.meta is not None and item.meta.grid_group in affected_grid_groups and item.meta.kind != "grid" and not _is_unfinished(item):
            retained_by_group[item.meta.grid_group].append(item)

    rebuilt_groups: set[Any] = set()
    surviving: list[_ResultItem] = []
    for item in items:
        if _is_unfinished(item):
            continue
        meta = item.meta
        if item.role == "grid":
            if meta is None:
                continue
            if meta.grid_group in affected_grid_groups:
                if meta.grid_group in rebuilt_groups:
                    continue
                rebuilt_groups.add(meta.grid_group)
                if not getattr(meta, "rebuildable", True):
                    continue
                retained = retained_by_group[meta.grid_group]
                if len(retained) >= 2 or (not grid_only_if_multiple and len(retained) == 1):
                    from modules.images import image_grid

                    raw_batch_size = getattr(meta, "batch_size", None) or getattr(processed, "batch_size", 1)
                    batch_size = raw_batch_size if isinstance(raw_batch_size, int) and raw_batch_size > 0 else 1
                    grid = image_grid([entry.image for entry in retained], batch_size)
                    grid_text = retained[0].text or item.text or info or ""
                    if enable_pnginfo and grid_text:
                        grid.info["parameters"] = grid_text
                    surviving.append(_ResultItem(grid, "grid", grid_text, meta))
                continue
        surviving.append(item)

    surviving_info = surviving[0].text if surviving and surviving[0].text else info
    return surviving, surviving_info


def _from_processed(
    processed: Any,
    said: Iterable[Any] = (),
    *,
    interrupted: bool = False,
    skipped: bool = False,
) -> JobResult:
    main = list(getattr(processed, "images", None) or [])
    raw_meta = list(getattr(processed, "image_meta", None) or [])
    aligned_meta = _align_image_meta(main, raw_meta)
    first = getattr(processed, "index_of_first_image", 0)
    first = first if isinstance(first, int) else 0
    raw_infotexts = list(getattr(processed, "infotexts", None) or [])
    infotexts = [text for text in raw_infotexts if isinstance(text, str)]
    raw_info = infotexts[0] if infotexts else getattr(processed, "info", None)
    info = raw_info if isinstance(raw_info, str) else None

    items: list[_ResultItem] = []
    for index, image in enumerate(main):
        if image is None:
            continue
        converted = _as_image(image)
        meta = aligned_meta[index]
        role = "grid" if (meta.kind == "grid" if meta is not None else index < first) else None
        if meta is not None and isinstance(meta.infotext, str):
            text = meta.infotext
        elif index < len(raw_infotexts) and isinstance(raw_infotexts[index], str):
            text = raw_infotexts[index]
        else:
            text = _image_infotext(converted) or info or ""
        items.append(_ResultItem(converted, role, text, meta))

    extra_offset = len(items)
    for extra_index, image in enumerate(getattr(processed, "extra_images", None) or []):
        if image is None:
            continue
        converted = _as_image(image)
        text_index = extra_offset + extra_index
        text = infotexts[text_index] if text_index < len(infotexts) else (_image_infotext(converted) or info or "")
        items.append(_ResultItem(converted, "extra", text, None))

    items, info = _filter_incomplete(processed, items, info, interrupted=interrupted, skipped=skipped)
    video = getattr(processed, "video_path", None)
    files = [video] if isinstance(video, str) and video else []
    return JobResult(
        images=[item.image for item in items],
        infotexts=[item.text for item in items],
        info=info,
        files=files,
        roles=[item.role for item in items],
        warnings=comment_notes([*said, *_lines(getattr(processed, "comments", None))]),
    )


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


@dataclass
class RegisteredOutputs:
    """What :func:`register_result_outputs` managed to store and index.

    ``expected``: the outputs the job's result is about — its files and its
    non-grid/non-extra images (when a result has only auxiliaries there is no
    missing main to report; their failures warn but never fail the job)."""

    outputs: list[dict[str, Any]] = field(default_factory=list)
    expected: int = 0
    write_failures: int = 0
    index_failures: int = 0

    @property
    def incomplete(self) -> bool:
        return bool(self.write_failures or self.index_failures)

    @property
    def error(self) -> str | None:
        """The text a job with no surviving expected output ends with."""
        if self.expected and not any(not output.get("role") for output in self.outputs):
            return texts.OUTPUT_INDEX_FAILED if self.index_failures and not self.write_failures else texts.OUTPUT_SAVE_FAILED
        return None

    def notes(self) -> list[dict[str, Any]]:
        """A job warning per failure category (fixed catalog keys, no paths)."""
        notes = []
        if self.write_failures:
            notes.append({"message": texts.OUTPUT_WRITE_FAILED, "values": {}})
        if self.index_failures:
            notes.append({"message": texts.OUTPUT_INDEX_LOST, "values": {}})
        return notes


def storage_partial(notes: Any) -> bool:
    """Whether a warnings sequence recorded a storage problem (an output not
    written, or written but never indexed): the run completed, but what it
    persisted is partial — such a result neither repeats a forever job nor
    stands as a pipeline cache entry."""

    if not isinstance(notes, (list, tuple)):
        return False
    return any(isinstance(note, Mapping) and note.get("message") in (texts.OUTPUT_WRITE_FAILED, texts.OUTPUT_INDEX_LOST) for note in notes)


def _role_of(result: JobResult, index: int) -> str | None:
    return result.roles[index] if index < len(result.roles) else None


def _index_saved(files: Any, path: str, report: RegisteredOutputs, **fields: Any) -> Any:
    """Index a file that is already on disk (one retry, ``register_output``
    is idempotent per path); a file that is gone counts as a write failure."""

    try:
        try:
            return files.register_output(path, **fields)
        except Exception:
            return files.register_output(path, **fields)
    except Exception:
        if os.path.isfile(path):
            report.index_failures += 1
        else:
            report.write_failures += 1
        log.exception("indexing a saved output of job %s", fields.get("job_id"))
        return None


def _store_image(files: Any, job_id: str, tab: str, image: Any, infotext: str | None, report: RegisteredOutputs) -> Any:
    saved = getattr(image, "already_saved_as", None)
    if saved and os.path.isfile(saved):
        return _index_saved(files, saved, report, job_id=job_id, tab=tab, infotext=infotext, width=image.width, height=image.height)
    if saved:
        # the save path wrote it but the file is gone: warn, then keep the real
        # in-memory image by writing it as an unsaved output (no re-run)
        report.write_failures += 1
        log.error("the file the save path wrote for job %s is gone: %s", job_id, saved)
    try:
        return files.save_output_image(image, infotext, job_id=job_id, tab=tab)
    except OutputIndexError as error:
        # the PNG is on disk: retry only the index on that path, once
        try:
            return files.register_output(error.path, job_id=job_id, tab=tab, infotext=infotext, width=image.width, height=image.height)
        except Exception:
            report.index_failures += 1
            log.exception("indexing a saved output of job %s", job_id)
            return None
    except Exception:
        report.write_failures += 1
        log.exception("saving an output of job %s", job_id)
        return None


def register_result_outputs(files: Any, job_id: str, tab: str, result: JobResult) -> RegisteredOutputs:
    """Save and index a :class:`JobResult`'s images and extra files in ``files``.

    Storage problems do not raise: each output gets one save, ``register_output``
    on its path retried once, and the report counts *write* failures (nothing on
    disk) and *index* failures (written but not indexed — a folder scan can still
    pick the file up)."""

    report = RegisteredOutputs(expected=len(result.files) + sum(1 for index in range(len(result.images)) if not _role_of(result, index)))
    for index, image in enumerate(result.images):
        infotext = result.infotexts[index] if index < len(result.infotexts) else result.info
        record = _store_image(files, job_id, tab, image, infotext, report)
        if record is None:
            continue
        role = _role_of(result, index)
        report.outputs.append({"id": record.id, "kind": "image", "width": record.width, "height": record.height, "infotext": infotext, **({"role": role} if role else {})})
    for path in result.files:
        record = _index_saved(files, path, report, job_id=job_id, tab=tab, infotext=result.info)
        if record is None:
            continue
        report.outputs.append({"id": record.id, "kind": "video" if record.mime.startswith("video/") else "file", "infotext": result.info})
    return report
