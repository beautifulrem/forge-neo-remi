from __future__ import annotations

import glob
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

import modules.processing as processing
import modules.scripts
import modules.shared as shared
from modules import images
from modules.infotext_utils import (
    create_override_settings_dict,
    parse_generation_parameters,
)
from modules.processing import (
    Processed,
    StableDiffusionProcessingImg2Img,
    process_images,
)
from modules.sd_models import get_closet_checkpoint_match, model_data
from modules.shared import opts, state
from remi.core.forms import resolution_step, snap_resolution
from remi.ui.nodes import mask_channel

if TYPE_CHECKING:
    from remi.core import JobContext

BATCH_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".avif")


def _batch_name(image, index: int) -> Path:
    """The path naming a batch input: its file, or an uploaded image's file name."""

    if isinstance(image, Image.Image):
        return Path(getattr(image, "filename", "") or f"image-{index:05}.png")
    return Path(image)


def process_batch(p: StableDiffusionProcessingImg2Img, input, output_dir, inpaint_mask_dir, args, to_scale=False, scale_by=1.0, use_png_info=False, png_info_props=None, png_info_dir=None):
    """``input``: a directory, or a list of uploads (PIL images, paths, or
    Gradio's named temp files)."""

    output_dir = output_dir.strip()
    processing.fix_seed(p)
    step = resolution_step()

    if isinstance(input, str):
        batch_images = list(shared.walk_files(input, allowed_extensions=BATCH_EXTENSIONS))
    else:
        batch_images = [x if isinstance(x, Image.Image) else os.path.abspath(getattr(x, "name", x)) for x in input]

    is_inpaint_batch = False
    if inpaint_mask_dir:
        inpaint_masks = shared.listfiles(inpaint_mask_dir)
        is_inpaint_batch = bool(inpaint_masks)

        if is_inpaint_batch:
            print(f"\nInpaint batch is enabled. {len(inpaint_masks)} masks found.")

    print(f"Will process {len(batch_images)} images, creating {p.n_iter * p.batch_size} new images for each.")

    state.job_count = len(batch_images) * p.n_iter

    # extract "default" params to use in case getting png info fails
    prompt = p.prompt
    negative_prompt = p.negative_prompt
    seed = p.seed
    cfg_scale = p.cfg_scale
    sampler_name = p.sampler_name
    steps = p.steps
    width = p.width
    height = p.height
    override_settings = p.override_settings
    sd_model_checkpoint_override = get_closet_checkpoint_match(override_settings.get("sd_model_checkpoint", None))
    batch_results = None
    discard_further_results = False
    for i, image in enumerate(batch_images):
        state.job = f"{i+1} out of {len(batch_images)}"
        if state.skipped:
            state.skipped = False

        if state.interrupted or state.stopping_generation:
            break

        owned_images: list[Image.Image] = []
        try:
            try:
                if isinstance(image, Image.Image):
                    img = image
                else:
                    img = images.read(image)
                    owned_images.append(img)
            except UnidentifiedImageError as e:
                print(e)
                continue
            # Use the EXIF orientation of photos taken by smartphones.
            transposed = ImageOps.exif_transpose(img)
            if transposed is not img:
                owned_images.append(transposed)
                img = transposed

            if to_scale:
                p.width = snap_resolution(img.width * scale_by)
                p.height = snap_resolution(img.height * scale_by)
            else:
                p.width = width
                p.height = height

            _w, _h = img.size
            if p.resize_mode < 4 and not (_w % step == 0 and _h % step == 0):
                resized = images.resize_image(1, img, snap_resolution(_w), snap_resolution(_h))
                if resized is not img:
                    owned_images.append(resized)
                img = resized

            p.init_images = [img] * p.batch_size

            image_path = _batch_name(image, i)
            if is_inpaint_batch:
                # try to find corresponding mask for an image using simple filename matching
                if len(inpaint_masks) == 1:
                    mask_image_path = inpaint_masks[0]
                else:
                    # try to find corresponding mask for an image using simple filename matching
                    mask_image_dir = Path(inpaint_mask_dir)
                    masks_found = list(mask_image_dir.glob(f"{glob.escape(image_path.stem)}.*"))

                    if len(masks_found) == 0:
                        print(f"Warning: mask is not found for {image_path} in {mask_image_dir}. Skipping it.")
                        continue

                    # it should contain only 1 matching mask
                    # otherwise user has many masks with the same name but different extensions
                    mask_image_path = masks_found[0]

                mask_image = images.read(mask_image_path)
                owned_images.append(mask_image)
                p.image_mask = mask_image

            if use_png_info:
                try:
                    info_img = img
                    if png_info_dir:
                        info_img_path = os.path.join(png_info_dir, image_path.name)
                        info_img = images.read(info_img_path)
                        owned_images.append(info_img)
                    geninfo, _ = images.read_info_from_image(info_img)
                    parsed_parameters = parse_generation_parameters(geninfo, infotext_styles="Ignore")
                    parsed_parameters = {k: v for k, v in parsed_parameters.items() if k in (png_info_props or [])}
                except Exception:
                    parsed_parameters = {}

                if "Filename" in (png_info_props or []):
                    filename = image_path.stem
                    parsed_parameters["Filename"] = filename.replace("(", "\\(").replace(")", "\\)")

                p.prompt = "".join(
                    [
                        prompt,
                        (" " + parsed_parameters["Prompt"] if "Prompt" in parsed_parameters else ""),
                        (" " + parsed_parameters["Filename"] if "Filename" in parsed_parameters else ""),
                    ]
                )
                p.negative_prompt = negative_prompt + (" " + parsed_parameters["Negative prompt"] if "Negative prompt" in parsed_parameters else "")
                p.seed = int(parsed_parameters.get("Seed", seed))
                p.cfg_scale = float(parsed_parameters.get("CFG scale", cfg_scale))
                p.sampler_name = parsed_parameters.get("Sampler", sampler_name)
                p.steps = int(parsed_parameters.get("Steps", steps))

                model_info = get_closet_checkpoint_match(parsed_parameters.get("Model hash", None))
                if model_info is not None:
                    p.override_settings["sd_model_checkpoint"] = model_info.name
                elif sd_model_checkpoint_override:
                    p.override_settings["sd_model_checkpoint"] = sd_model_checkpoint_override.name
                else:
                    p.override_settings.pop("sd_model_checkpoint", None)

            if output_dir:
                p.outpath_samples = output_dir
                p.override_settings["save_to_dirs"] = False

            if opts.img2img_batch_use_original_name:
                filename_pattern = f"{image_path.stem}-[generation_number]" if p.n_iter > 1 or p.batch_size > 1 else f"{image_path.stem}"
                p.override_settings["samples_filename_pattern"] = filename_pattern

            proc = modules.scripts.scripts_img2img.run(p, *args)

            if proc is None:
                proc = process_images(p)

            if not discard_further_results and proc:
                if batch_results:
                    batch_results.image_meta = processing.ensure_image_meta(batch_results)
                    batch_results.images.extend(proc.images)
                    batch_results.infotexts.extend(proc.infotexts)
                    batch_results.image_meta.extend(processing.ensure_image_meta(proc))
                else:
                    batch_results = proc

                if 0 <= shared.opts.img2img_batch_show_results_limit < len(batch_results.images):
                    discard_further_results = True
                    limit = int(shared.opts.img2img_batch_show_results_limit)
                    # A limit can keep the grid while hiding all of its unfinished members.
                    metadata = processing.ensure_image_meta(batch_results)
                    incomplete = {item.grid_group for item in metadata if not item.complete}
                    batch_results.image_meta = [
                        replace(item, complete=False) if item.kind == "grid" and item.grid_group in incomplete else item
                        for item in metadata[:limit]
                    ]
                    batch_results.images = batch_results.images[:limit]
                    batch_results.infotexts = batch_results.infotexts[:limit]
        finally:
            for handle in owned_images:
                try:
                    handle.close()
                except Exception:
                    pass

    return batch_results


def _rgba(image: Image.Image) -> Image.Image:
    return image if image.mode == "RGBA" else image.convert("RGBA")


def _fit(layer: Image.Image | None, size: tuple[int, int]) -> Image.Image | None:
    """A layer at the image's size: the editor paints at the image's own size,
    API clients (and uploaded masks) may not.

    A layer of another size is stretched over the whole image, whatever its
    aspect ratio: it is taken to cover the image edge to edge. Upstream
    resized an uploaded mask with the job's resize mode instead (crop / fill
    to the target size), which only lined up when the mask had been made at
    the processing size; stretching keeps a mask drawn over the source image
    (any scale) in place, which is what the canvas and the mask upload field
    produce. A mask of a different aspect ratio is therefore distorted, not
    cropped."""

    if layer is None or layer.size == size:
        return layer
    return layer.resize(size, Image.Resampling.BILINEAR)


def _over(image: Image.Image | None, layer: Image.Image | None) -> Image.Image | None:
    """``layer`` (a color sketch) composited over ``image``."""

    if image is None:
        return layer
    if layer is None:
        return image
    return Image.alpha_composite(_rgba(image), _fit(_rgba(layer), image.size))


def _opaque(mask: Image.Image | None) -> Image.Image | None:
    """An ``L`` mask as the opaque RGBA image the processing expects."""

    if mask is None:
        return None
    return Image.merge("RGBA", (mask, mask, mask, Image.new("L", mask.size, 255)))


def compose_inputs(mode: int, init_img, sketch, mask) -> tuple[Image.Image | None, Image.Image | None]:
    """``(image, mask)`` the processing gets in ``mode`` (an index of
    ``remi.core.forms.IMG2IMG_MODES``) from the canvas layers: the image,
    the color sketch painted over it and the mask (painted over it in
    "Inpaint", the uploaded mask image in "Inpaint upload"). Masks are read
    by ``remi.ui.nodes.mask_channel``: alpha, or luminance when opaque.

    The image is turned upright (EXIF orientation) first: the browser shows
    it upright, so that is the picture the layers were painted on. Layers of
    another size are scaled to the image."""

    image = None
    out_mask = None
    if init_img is not None:
        init_img = images.fix_image(init_img)
    size = init_img.size if init_img is not None else None

    if mode == 0:  # img2img
        image = init_img
    elif mode == 1:  # img2img sketch
        image = _over(init_img, sketch)
    elif mode == 2:  # inpaint: the painted mask
        image = init_img
        out_mask = _opaque(_fit(mask_channel(mask), size) if size else mask_channel(mask))
    elif mode == 3:  # inpaint sketch: the sketch's alpha, dilated
        image = _over(init_img, sketch)
        if sketch is not None:
            out_mask = _rgba(sketch).getchannel("A").convert("L")
            if size:
                out_mask = _fit(out_mask, size)
            short_side = min(out_mask.size)
            dilation_size = int(0.015 * short_side) * 2 + 1
            out_mask = _opaque(out_mask.filter(ImageFilter.MaxFilter(dilation_size)))
    elif mode == 4:  # inpaint upload: the uploaded mask image
        image = init_img
        out_mask = _opaque(_fit(mask_channel(mask), size) if size else mask_channel(mask))

    if out_mask and isinstance(out_mask, Image.Image):
        out_mask = out_mask.point(lambda v: 255 if v > 128 else 0)

    return images.fix_image(image), images.fix_image(out_mask)


def img2img_processing(core: dict[str, Any], script_args, *, user: str | None = None) -> tuple[StableDiffusionProcessingImg2Img, dict[str, Any]]:
    """The processing object for named core processing args (the core form's
    names, choice params as indices, images as PIL) and the full script
    args; also returns the batch settings :func:`run_img2img_processing` needs."""

    override_settings = create_override_settings_dict(core.get("override_settings") or [])

    mode = core["mode"]
    is_batch = mode == 5
    height, width = int(core["height"]), int(core["width"])
    resize_by = core["resize_tab"] == 1
    scale_by = core["scale_by"]
    resize_mode = core["resize_mode"]
    inpaint_full_res = core["inpaint_full_res"]

    image, mask = compose_inputs(mode, core.get("init_img"), core.get("sketch"), core.get("mask_upload") if mode == 4 else core.get("mask"))

    ckpt_info = model_data.forge_loading_parameters.get("checkpoint_info")
    if ckpt_info is not None and "pid" in ckpt_info.filename.lower() and not (resize_by and scale_by == 4.0):
        processing.logger.warning("Resize by 4x is recommended for PiD")

    if resize_by and not is_batch:
        assert image, 'Failed to "Resize by" because no input image is provided'
        assert resize_mode < 4, '"Preserve Aspect Ratio" does not support "Resize by"'
        if mode in (2, 3, 4):
            assert not inpaint_full_res, '"Only masked" does not support "Resize by"'

        width = snap_resolution(image.width * scale_by)
        height = snap_resolution(image.height * scale_by)

    assert 0.0 <= core["denoising_strength"] <= 1.0, "Denoising Strength only supports [0.0, 1.0]"

    p = StableDiffusionProcessingImg2Img(
        outpath_samples=opts.outdir_samples or opts.outdir_img2img_samples,
        outpath_grids=opts.outdir_grids or opts.outdir_img2img_grids,
        prompt=core["prompt"],
        negative_prompt=core["negative_prompt"],
        styles=core["styles"],
        batch_size=core["batch_size"],
        n_iter=core["batch_count"],
        cfg_scale=core["cfg_scale"],
        width=width,
        height=height,
        init_images=[image],
        mask=mask,
        mask_blur=core["mask_blur"],
        inpainting_fill=core["inpainting_fill"],
        resize_mode=resize_mode,
        denoising_strength=core["denoising_strength"],
        image_cfg_scale=core["image_cfg_scale"],
        inpaint_full_res=inpaint_full_res,
        inpaint_full_res_padding=core["inpaint_full_res_padding"],
        inpainting_mask_invert=core["inpainting_mask_invert"],
        override_settings=override_settings,
        distilled_cfg_scale=core["distilled_cfg_scale"],
    )

    p.scripts = modules.scripts.scripts_img2img
    p.script_args = script_args

    p.user = user

    if shared.opts.enable_console_prompts:
        print(f"\nimg2img: {core['prompt']}", file=shared.progress_print_out)

    batch = {key: core.get(key) for key in ("batch_source", "batch_upload", "batch_input_dir", "batch_output_dir", "batch_inpaint_mask_dir", "batch_use_png_info", "batch_png_info_props", "batch_png_info_dir")}
    batch.update(is_batch=is_batch, to_scale=resize_by, scale_by=scale_by)
    return p, batch


def run_img2img_processing(p: StableDiffusionProcessingImg2Img, batch: dict[str, Any]) -> Processed:
    if not batch["is_batch"]:
        from remi.core.job import run_processing

        return run_processing(p, modules.scripts.scripts_img2img)
    args = p.script_args
    with closing(p):
        common = dict(to_scale=batch["to_scale"], scale_by=batch["scale_by"], use_png_info=batch["batch_use_png_info"], png_info_props=batch["batch_png_info_props"])
        if batch["batch_source"] == "upload":
            assert isinstance(batch["batch_upload"], list) and batch["batch_upload"], "no images uploaded for the batch"
            png_info_dir = batch["batch_png_info_dir"] if not shared.cmd_opts.hide_ui_dir_config else ""
            processed = process_batch(p, batch["batch_upload"], "", "", args, png_info_dir=png_info_dir, **common)
        else:  # "from dir"
            assert not shared.cmd_opts.hide_ui_dir_config, "Launched with --hide-ui-dir-config, batch img2img disabled"
            processed = process_batch(p, batch["batch_input_dir"], batch["batch_output_dir"], batch["batch_inpaint_mask_dir"], args, png_info_dir=batch["batch_png_info_dir"], **common)
        if processed is None:
            processed = Processed(p, [], p.seed, "")
    if shared.total_tqdm is not None:
        shared.total_tqdm.clear()
    return processed


def prepare_img2img(core: dict | None, scripts: dict | None = None, job: JobContext | None = None) -> tuple[StableDiffusionProcessingImg2Img, dict[str, Any]]:
    """Validate named request values (``core``: the img2img form with upload
    ids, ``scripts``: ``{script_id: {param: value}}``) and build the
    processing object. Raises ``remi.ui.ValidationError``."""

    from remi.core import JobContext
    from remi.core.job import apply_job_extra
    from remi.core.tabs import processing_args

    job = job or JobContext()
    core_args, script_args = processing_args("img2img", core, scripts, job.context())
    p, batch = img2img_processing(core_args, script_args, user=job.user)
    return apply_job_extra(p, job), batch


def run_img2img(core: dict | None, scripts: dict | None = None, job: JobContext | None = None) -> Processed:
    """Generate from named values; returns the ``Processed`` result. Runs in
    the calling thread, which must be the only one generating (the jobs
    worker runs jobs one at a time on the main thread); ``shared.state`` and
    the progress registry are set up for ``job`` here."""

    from remi.core import JobContext
    from remi.core.job import run_with_job

    job = job or JobContext()
    p, batch = prepare_img2img(core, scripts, job)
    return run_with_job(job, lambda: run_img2img_processing(p, batch), log_stdout=True)
