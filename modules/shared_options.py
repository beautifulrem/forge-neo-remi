import os

from backend.nn import krea2_edit
from backend.text_processing import emphasis as sd_emphasis
from modules import localization, shared, shared_items, util
from modules.options import OptionDiv, OptionInfo, OptionMarkdown, OptionRow, categories, options_section
from modules.paths_internal import data_path, default_output_dir
from modules.shared_cmd_options import cmd_opts
from modules_forge import presets as forge_presets
from modules_forge import shared_options as forge_shared_options
from remi import ui

options_templates = {}
hide_dirs = shared.hide_dirs

restricted_opts = {
    "clean_temp_dir_at_start",
    "directories_filename_pattern",
    "grid_zip_filename_pattern",
    "outdir_extras_samples",
    "outdir_grids",
    "outdir_img2img_samples",
    "outdir_init_images",
    "outdir_samples",
    "outdir_save",
    "outdir_txt2img_grids",
    "outdir_txt2img_samples",
    "queue_completion_action",
    "samples_filename_pattern",
    "save_images_add_number",
    "save_images_replace_action",
    "temp_dir",
}

for _cat_id, _cat_label in (
    ("saving", "Saving"),
    ("sd", "Stable Diffusion"),
    ("ui", "User Interface"),
    ("presets", "Presets"),
    ("system", "System"),
    ("postprocessing", "Postprocessing"),
    ("svdq", "Nunchaku"),
):
    categories.register_category(_cat_id, _cat_label)

_IMG_FORMATS = ("jpg", "jpeg", "png", "webp", "jxl", "avif", "heif")
_WIKI_FN = ("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory")
_REF_EDIT = "enable Edit ; disable img2img"
_REF_PIN = "pin to <b>Quicksettings</b> is recommended if changed often"
_REF_LORA = "requires specfic Edit LoRA"
_TEXT_SINGLE = {"lines": 1, "max_lines": 1}
_TEXT_TEMPLATE = {"lines": 3, "max_lines": 6, "placeholder": "<Prompt Start>"}


def _out(sub):
    return util.truncate_path(os.path.join(default_output_dir, sub))


def _opt(default, label, component=None, args=None, *, info=None, link=None, choice_info=None, reload=False, restart=False, **kw):
    item = OptionInfo(default, label, component, args, **kw)
    if info is not None:
        for entry in (info,) if isinstance(info, str) else info:
            item.info(*(entry if isinstance(entry, tuple) else (entry,)))
    if link is not None:
        item.link(*link)
    if choice_info is not None:
        item.choice_info(choice_info)
    if reload:
        item.needs_reload_ui()
    if restart:
        item.needs_restart()
    return item


def _slider(default, label, lo, hi, step, *, extra=None, **kw):
    return _opt(default, label, ui.Slider, {"minimum": lo, "maximum": hi, "step": step, **(extra or {})}, **kw)


def _choice(default, label, choices, *, radio=False, extra=None, **kw):
    base = {"style": "radio", **(extra or {})} if radio else dict(extra or {})
    args = (lambda: {**base, "choices": choices()}) if callable(choices) else {**base, "choices": choices}
    return _opt(default, label, ui.Choice, args, **kw)


def _multi(default, label, choices, *, checkboxes=False, **kw):
    base = {"style": "checkboxes"} if checkboxes else {}
    args = (lambda: {**base, "choices": choices()}) if callable(choices) else {**base, "choices": choices}
    return _opt(default, label, ui.MultiChoice, args, **kw)


def _num(default, label, *, args=None, **kw):
    return _opt(default, label, ui.Number, args, **kw)


def _color(default, label):
    return _opt(default, label, ui.Color, {})


def _dir(default, label, **kw):
    return _opt(default, label, args=hide_dirs, **kw)


def _ref(default, label, first_info=_REF_EDIT, *, extra_info=(), choices=None):
    infos = [first_info, _REF_PIN, *extra_info]
    if choices is not None:
        return _choice(default, label, choices, info=infos)
    return _opt(default, label, info=infos)


def _sec(section, entries):
    options_templates.update(options_section(section, entries))


_sec(
    ("saving-images", "Saving Images/Grids", "saving"),
    {
        "samples_save": _opt(True, "Automatically save every generated image", info='if disabled, images will needed to be manually saved via the "Save Image" button'),
        "samples_format": _choice("png", "Image Format", _IMG_FORMATS, info=('"webp" is recommended if supported', "some format may not be shown in the Gallery")),
        "samples_filename_pattern": _dir("", "Filename pattern for saving images", link=_WIKI_FN),
        "save_images_add_number": _dir(True, "Append an ascending number to the filename"),
        "save_images_replace_action": _choice("Override", "Behavior when saving image to an existing filename", ("Override", "Number Suffix"), radio=True, extra=hide_dirs),
        "grid_save": _opt(True, "Automatically save every generated image grid", info="<b>e.g.</b> for <b>X/Y/Z Plot</b>"),
        "grid_format": _choice("jpg", "Image Format for Grids", _IMG_FORMATS),
        "grid_extended_filename": _opt(False, "Append extended info (seed, prompt, etc.) to the filename when saving grids"),
        "grid_only_if_multiple": _opt(True, "Do not save grids that contain only one image"),
        "grid_prevent_empty_spots": _opt(True, "Prevent empty gaps within a grid"),
        "grid_zip_filename_pattern": _dir("", "Filename pattern for saving .zip archives", link=_WIKI_FN),
        "n_rows": _slider(-1, "Grid Row Count", -1, 16, 1, info="-1 for autodetect; 0 for the same as batch size"),
        "grid_text_active_color": _color("#000000", "Text Color for image grids"),
        "grid_text_inactive_color": _color("#999999", "Inactive Text Color for image grids"),
        "grid_background_color": _color("#ffffff", "Background Color for image grids"),
        "save_init_img": _opt(False, "Save a copy of the init image before img2img"),
        "save_images_before_face_restoration": _opt(False, "Save a copy of the image before face restoration"),
        "save_images_before_highres_fix": _opt(False, "Save a copy of the image before Hires. fix"),
        "save_images_before_color_correction": _opt(False, "Save a copy of the image before color correction"),
        "save_mask": _opt(False, "For inpainting, save a copy of the greyscale mask"),
        "save_mask_composite": _opt(False, "For inpainting, save the masked composite"),
        "jpeg_quality": _slider(85, "JPEG Quality", 1, 100, 1),
        "webp_lossless": _opt(False, "Lossless WebP"),
        "alpha_threshold": _slider(16, "Alpha Threshold", 0, 255, 1, info="alpha below this value is considered fully transparent"),
        "export_for_4chan": _opt(True, "Save copies of large images as JPG", info="if the following limits are met"),
        "img_downscale_threshold": _num(4.0, "File Size limit for the above option", info="in MB"),
        "target_side_length": _num(4096, "Width/Height limit for the above option", info="in pixels"),
        "img_max_size_mp": _num(100, "Maximum Grid Size", info="in megapixels; only affect <b>X/Y/Z Plot</b>"),
        "use_original_name_batch": _opt(True, "During batch process in Extras tab, use the input filename for output filename"),
        "save_write_log_csv": _opt(True, 'Write the generation parameters to a log.csv when saving images using the "Save" button'),
        "temp_dir": _opt(util.truncate_path(os.path.join(data_path, "tmp")), "Directory for temporary images; leave empty to use the system TEMP folder", info="only used for intermediate/interrupted images"),
        "clean_temp_dir_at_start": _opt(True, "Clean up the temporary directory above when starting webui", info="only when the directory is not the system TEMP"),
        "save_incomplete_images": _opt(False, "Save Interrupted Images"),
        "notification_audio": _opt(True, "Play a notification sound after image generation", info='a "notification.mp3" file is required in the data folder', reload=True),
        "notification_volume": _slider(100, "Notification Volume", 0, 100, 1),
    },
)

_sec(
    ("saving-videos", "Saving Videos", "saving"),
    {
        "video_save_frames": _opt(False, "Save intermediate frames when generating video"),
        "video_player_auto": _opt(True, "Play the generated video when done"),
        "video_player_loop": _opt(False, "Make the video player loop the playback"),
        "video_explanation": OptionMarkdown("\nParameters for encoding videos in **H.264** using **FFmpeg**\n\nRefer to the [Wiki](https://trac.ffmpeg.org/wiki/Encode/H.264) for what these parameters mean\n                "),
        "video_crf": _slider(16, "CRF", 0, 51, 1),
        "video_preset": _choice("fast", "Preset", ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")),
        "video_profile": _choice("main", "Profile", ("baseline", "main", "high")),
        "video_container": _choice("mp4", "Extension", ("mp4", "mkv"), radio=True),
    },
)

_sec(
    ("saving-paths", "Paths for Saving", "saving"),
    {
        "outdir_samples": _dir("", "Output Directory", info="override the following <b>five</b> settings below"),
        "outdir_txt2img_samples": _dir(_out("txt2img-images"), "Output Directory for txt2img Images"),
        "outdir_hires_samples": _dir("", "Output Directory for Hires. fix Images", info="if empty, save in the txt2img folder above"),
        "outdir_img2img_samples": _dir(_out("img2img-images"), "Output Directory for img2img Images"),
        "outdir_extras_samples": _dir(_out("extras-images"), "Output Directory for Extras Images"),
        "outdir_videos": _dir(_out("videos"), "Output Directory for Videos"),
        "div00": OptionDiv(),
        "outdir_grids": _dir("", "Output Directory for Grids", info="override the following <b>two</b> settings below"),
        "outdir_txt2img_grids": _dir(_out("txt2img-grids"), "Output Directory for txt2img Grids"),
        "outdir_img2img_grids": _dir(_out("img2img-grids"), "Output Directory for img2img Grids"),
        "div01": OptionDiv(),
        "outdir_save": _dir(_out("images"), 'Directory for manually saving images via the "Save" button'),
        "outdir_init_images": _dir(_out("init-images"), "Directory for saving img2img init images if enabled"),
    },
)

_sec(
    ("saving-to-dirs", "Saving to Subdirectory", "saving"),
    {
        "save_to_dirs": _opt(True, "Save Images to Subdirectory"),
        "grid_save_to_dirs": _opt(True, "Save Grids to Subdirectory"),
        "use_save_to_dirs_for_ui": _opt(False, 'Save to subdirectory when manually saving images via the "Save" button'),
        "directories_filename_pattern": _dir("[date]", "Folder name pattern for subdirectories", link=_WIKI_FN),
        "directories_max_prompt_words": _slider(8, "Max length of prompts for the [prompt_words] pattern", 1, 32, 1, extra=hide_dirs),
    },
)

_sec(
    ("upscaling", "Upscaling", "postprocessing"),
    {
        "ESRGAN_tile": _slider(256, "Tile Size for Upscalers", 0, 512, 16, info="0 = no tiling"),
        "ESRGAN_tile_overlap": _slider(16, "Tile Overlap for Upscalers", 0, 64, 4, info="low values = visible seam"),
        "composite_tiles_on_gpu": _opt(False, "Composite the Tiles on GPU", info="improve performance and resource utilization"),
        "upscaler_for_img2img": _choice("None", "Upscaler for img2img", lambda: [x.name for x in shared.sd_upscalers], info="for resizing the input image if the image resolution is smaller than the generation resolution"),
        "upscaling_max_images_in_cache": _slider(4, "Number of upscaled images to cache", 0, 8, 1),
        "set_scale_by_when_changing_upscaler": _opt(True, 'Automatically set the "Scale by" factor based on the name of the selected Upscaler'),
        "prefer_fp16_upscalers": _opt(False, "Prefer to load Upscaler in half precision", info="increase speed; reduce quality; will try <b>fp16</b>, then <b>bf16</b>, then fall back to <b>fp32</b> if not supported", restart=True),
    },
)

_sec(
    ("face-restoration", "Face Restoration", "postprocessing"),
    {
        "face_restoration": _opt(False, "Restore Faces", infotext="Face restoration", info="after each generation, process the face(s) with a 3rd-party model"),
        "face_restoration_model": _choice("CodeFormer", "Face Restoration Model", lambda: [x.name() for x in shared.face_restorers], radio=True),
        "code_former_weight": _slider(0.5, "CodeFormer Strength", 0, 1, 0.05, info="0 = max effect; 1 = min effect"),
        "face_restoration_unload": _opt(False, "Move the model to CPU after restoration"),
    },
)

_sec(
    ("system", "System", "system"),
    {
        "setting_allocated_vram": _slider(1.0, "GPU Weights", 0.0, 1.0, 0.05, info=("amount of VRAM that Forge can access", "in % of total vram")),
        "res_step": _choice(64, "Resolution Step", (8, 16, 32, 64, 128, 256), radio=True, info='"64" is recommended to prevent compatibility issues', restart=True),
        "auto_launch_browser": _choice(
            "Disable",
            "Launch the webui in browser on startup",
            ("Disable", "Local", "Remote"),
            radio=True,
            info="Disable = only with <b>--autolaunch</b>; Local = only when the server is not reachable from other machines (no <b>--listen</b>, <b>--server-name</b> or <b>--ngrok</b>); Remote = always automatically start",
        ),
        "enable_console_prompts": _opt(False, "Print the generation prompts to console"),
        "samples_log_stdout": _opt(False, "Print the generation infotxt to console"),
        "show_warnings": _opt(False, "Show warnings in console", reload=True),
        "memmon_poll_rate": _slider(5, "VRAM usage polls per second during generation", 0, 50, 1, info="0 = disable"),
        "multiple_tqdm": _opt(True, "Add an additional progress bar to the console to show the total progress of an entire job"),
        "enable_upscale_progressbar": _opt(True, "Show a progress bar in the console for tiled upscaling"),
        "list_hidden_files": _opt(True, "List the models/files under hidden directories", info='directory is hidden if its name starts with "."'),
        "dump_stacks_on_signal": _opt(False, "Print the stack trace before terminating the webui via Ctrl + C"),
        "confirm_leave": _opt(False, "Show a browser confirmation before leaving the page"),
    },
)

_sec(
    ("profiler", "Profiler", "system"),
    {
        "profiling_explanation": OptionMarkdown(
            "\nThese settings allow you to enable PyTorch profiler during generation.\n\n"
            "Profiling allows you to see which code uses how much of the computer's resources.\n"
            "Each generation writes its own profile to one file, overwriting previous ones.\n"
            "The file can be viewed in Chrome (`chrome://tracing`) or on the [Perfetto](https://ui.perfetto.dev/) website.\n\n"
            "**Warning:** Writing profile can take up to 30 seconds, and the file itself can be around 500MB in size.\n                "
        ),
        "profiling_enable": _opt(False, "Enable Profiling"),
        "profiling_activities": _multi(["CPU"], "Activities", ["CPU", "CUDA"], checkboxes=True),
        "profiling_record_shapes": _opt(True, "Record Shapes"),
        "profiling_profile_memory": _opt(True, "Profile Memory"),
        "profiling_with_stack": _opt(True, "Include Python Stack"),
        "profiling_filename": _opt("trace.json", "Profile Filename"),
    },
)

_sec(
    ("API", "API", "system"),
    {
        "api_enable_requests": _opt(True, 'Allow "http://" and "https://" URLs as input images', restrict_api=True),
        "api_forbid_local_requests": _opt(True, "Forbid URLs to local resources", restrict_api=True),
        "api_useragent": _opt("", "User Agent for Requests", restrict_api=True),
    },
)

# The Queue page's settings keep the Agent Scheduler's keys, so saved values carry over (remi/jobs/queue.py).
_sec(
    ("queue", "Queue", "system"),
    {
        "queue_history_retention_days": _choice("Keep forever", "Delete finished jobs from the history after", ("1 day", "3 days", "7 days", "14 days", "30 days", "90 days", "Keep forever"), info="starred jobs are kept; their images stay in the gallery"),
        "queue_automatic_requeue_failed_task": _opt(False, "Queue failed jobs again", info="at the end of the queue, up to 3 attempts in all; cancelled and interrupted jobs are not retried"),
        "queue_completion_action": _choice(
            "Do nothing",
            "When the queue is done",
            (("Do nothing", "Do nothing"), ("Stop the WebUI", "Stop webui"), ("Sleep", "Sleep"), ("Hibernate", "Hibernate"), ("Restart the computer", "Restart"), ("Shut down the computer", "Shut down")),
            restrict_api=True,
            info='once, after the last queued job finished (then it is "Do nothing" again); Sleep, Hibernate, Restart and Shut down act on this computer',
        ),
    },
)

_sec(
    ("sd", "Stable Diffusion", "sd"),
    {
        "sd_model_checkpoint": _opt("", "(Managed by Forge)", ui.State, infotext="Model"),
        "sd_unet": _choice("Automatic", "SD UNet", shared_items.sd_unet_items, refresh=shared_items.refresh_unet_list),
        "emphasis": _choice("Original", "Emphasis Mode", lambda: [x.name for x in sd_emphasis.options], radio=True, infotext="Emphasis", info=("pay (more:1.1) or (less:0.9) attention to prompts", tuple(sd_emphasis.get_options_descriptions()))),
        "scaling_factor": _slider(1.0, "Epsilon Scaling", 1.0, 1.05, 0.005, infotext="eps_scaling_factor", info="1.0 = disabled; higher = more detail", link=("PR", "https://github.com/comfyanonymous/ComfyUI/pull/10132")),
        "CLIP_stop_at_last_layers": _slider(2, "Clip Skip", 1, 12, 1, infotext="Clip skip", link=("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#clip-skip"), info="1 = disable, 2 = skip one layer, etc."),
        "comma_padding_backtrack": _slider(16, "Token Wrap Length", 0, 74, 1, info="for prompts shorter than the threshold, move them to the next chunk of 75 tokens if they do not fit inside the current chunk"),
        "tiling": _opt(False, "Tiling", infotext="Tiling", info="produce a tileable image"),
        "randn_source": _choice("CPU", "Random Number Generator", ("CPU", "GPU", "NV"), radio=True, infotext="RNG", info="use <b>CPU</b> for the maximum recreatability across different systems"),
        "divxl": OptionDiv(),
        "sdxl_01": OptionRow(),
        "sdxl_crop_top": _opt(0, "[SDXL] Crop-Top Coordinate"),
        "sdxl_crop_left": _opt(0, "[SDXL] Crop-Left Coordinate"),
        "sdxl_00": OptionRow(),
        "sdxl_11": OptionRow(),
        "sdxl_refiner_low_aesthetic_score": _num(2.5, "[SDXL] Low Aesthetic Score"),
        "sdxl_refiner_high_aesthetic_score": _num(6.0, "[SDXL] High Aesthetic Score"),
        "sdxl_10": OptionRow(),
        "sdxl_zero_neg": _opt(False, "[SDXL] Zero out the conditioning when negative prompt is empty", info="old behavior ; causes NaN when using SageAttention", reload=True),
        "divslg": OptionDiv(),
        "slg_enable": _opt(True, "[Moss-Image] Enable Skip Layer Guidance", infotext="Skip Layer Guidance", info="the official document recommends skipping uncond for layer 22, optionally 24 and 26"),
        "slg_single_layers": _opt("22", "Layers to Skip", ui.Text, {**_TEXT_SINGLE, "placeholder": "22, 24, 26"}, infotext="SLG Single Layers", info="comma-separated block indices"),
        "slg_1": OptionRow(),
        "slg_start_percent": _num(0.0, "Start Percent", infotext="SLG Start Percent"),
        "slg_end_percent": _num(0.5, "End Percent", infotext="SLG End Percent"),
        "slg_0": OptionRow(),
        "sd3_slg_enable": _opt(True, "[SD 3.5 Medium] Enable Skip Layer Guidance", infotext="SD3 SLG", info="Stability's recommended sampling for SD 3.5 Medium: skip blocks 7-9 in an extra conditional pass early on; needs CFG above 1"),
        "sd3_slg_layers": _opt("7, 8, 9", "Layers to Skip", ui.Text, {**_TEXT_SINGLE, "placeholder": "7, 8, 9"}, infotext="SD3 SLG Layers", info="comma-separated joint block indices"),
        "sd3_slg_1": OptionRow(),
        "sd3_slg_scale": _num(2.5, "Scale", infotext="SD3 SLG Scale"),
        "sd3_slg_start_percent": _num(0.01, "Start Percent", infotext="SD3 SLG Start"),
        "sd3_slg_end_percent": _num(0.20, "End Percent", infotext="SD3 SLG End"),
        "sd3_slg_0": OptionRow(),
        "divlumina": OptionDiv(),
        "neta_template_positive": _opt("You are an assistant designed to generate anime images with the highest degree of image-text alignment based on danbooru tags. <Prompt Start>", "[Lumina] Positive Template", ui.Text, _TEXT_TEMPLATE),
        "neta_template_negative": _opt("You are an assistant designed to generate low-quality images based on textual prompts. <Prompt Start>", "[Lumina] Negative Template", ui.Text, _TEXT_TEMPLATE),
        "anima_semantic_negative": _opt(False, "[Anima 3.8B] Semantic connector for the negative prompt", info="off: the negative prompt uses only Anima's own text encoder, as in the model's reference workflow"),
        "divmisc": OptionDiv(),
        "reference_max_side": _slider(1024, "Maximum Side Length for Reference Images", 0, 2048, 256, info=("applies to reference images from img2img and ImageStitch", "set to 0 for no limit")),
        "klein_do_reference": _ref(True, "[Klein] Enable Reference"),
        "qwen21_do_reference": _ref(True, "[Qwen 2.1] Enable Reference"),
        "qwen_edit_ref_timestep": OptionInfo("Auto", "[Qwen-Image-Edit] Reference Timestep", ui.Choice, {"choices": ("Auto", "Noisy (2509)", "Zero (2511)")}).info("the timestep the reference images are embedded at ; Auto = Zero for Qwen-Image-Edit-2511 (detected by its marker key or 2511 in the file name), Noisy otherwise").info("set Zero for a 2511 merge detected as Noisy"),
        "qwen_edit_prompt_format": OptionInfo("Auto", "[Qwen-Image-Edit] Prompt Format", ui.Choice, {"choices": ("Auto", "Picture N (2509, 2511)", "Single image (Qwen-Image-Edit)")}).info("how the reference images are labelled in the prompt ; Auto = Single image for the first Qwen-Image-Edit (detected by its file name) given one image, Picture N otherwise").info('Picture N is QwenImageEditPlusPipeline\'s "Picture 1: ..." format'),
        "qwen_shift": OptionInfo(1.15, "[Qwen-Image] Shift", ui.Slider, {"minimum": 0.05, "maximum": 3.0, "step": 0.01}, infotext="Qwen shift").info("μ of the flow schedule of Qwen-Image and Qwen-Image-Edit (as ComfyUI's model sampling: the sigmas shifted by e^μ) ; 1.15 by default (e^1.15 ≈ 3.16, about ModelSamplingAuraFlow's shift 3 and the Lightning LoRAs' schedule, μ = ln 3 ≈ 1.10)"),
        "anima_do_reference": _ref(False, "[Anima] Enable Reference", extra_info=(_REF_LORA,)),
        "krea2_do_reference": _ref(False, "[Krea2] Enable Reference", extra_info=(_REF_LORA,)),
        "krea2_ref_boost": _slider(1.0, "[Krea2] Reference Boost", 0.0, 8.0, 0.05, infotext="Krea2 ref boost", info=("the last reference image (the subject); multiplies the image's attention to it; 1 = off", "Identity Edit V2: 2 ; General Edit V2: 4")),
        "krea2_ref_boost_first": _slider(1.0, "[Krea2] Reference Boost (first image)", 0.0, 8.0, 0.05, infotext="Krea2 ref boost first", info="the earlier reference images (the scene) when there are two or more; 1 = off"),
        "krea2_ref_position": _choice("aligned", "[Krea2] Reference Placement", krea2_edit.REF_POSITIONS, infotext="Krea2 ref position", info="the last reference image; aligned = pinned onto the output layout (trained) ; beside = next to the canvas, restaged more freely ; bag of features = experimental"),
        "krea2_ref_position_first": _choice("aligned", "[Krea2] Reference Placement (first image)", krea2_edit.REF_POSITIONS, infotext="Krea2 ref position first", info="the earlier reference images; to add a person to a scene: scene aligned, person beside"),
        "krea2_ref_fit": _choice("fit", "[Krea2] Reference Fit", krea2_edit.FIT_MODES, infotext="Krea2 ref fit", info="a reference of another aspect ratio: fit = resampled to the output's grid, no crop (Edit V2) ; crop = cropped to the output's aspect ratio (Edit v1 / v1.1)"),
        "krea2_grounding_px": _slider(768, "[Krea2] Grounding Size", 0, 2048, 64, infotext="Krea2 grounding px", info="longest side of the reference images the text encoder sees; 0 = as is"),
        "moss_do_reference": _ref("Disable", "[Moss-Image] Reference Method", choices=("Disable", "ai-toolkit", "Moss-Image-Edit", "Vision Only"), extra_info=(_REF_LORA, "ai-toolkit: Qwen3.5 vision + VAE ref latents (Edit-HQ v3/v5) ; Moss-Image-Edit: VAE ref latents only (works with smaller encoders) ; Vision Only: Qwen3.5 vision without VAE latents (CharRef)")),
        "moss_vision_size": _slider(384, "[Moss-Image] Vision Size", 256, 1024, 64, infotext="Moss vision size", info="longest side of reference images passed to Qwen3.5-9B vision (384 = Edit-HQ v3 / ai-toolkit default ; 512 = Edit-HQ v5 / CharRef)"),
        "moss_ref_strength": _slider(1.0, "[Moss-Image] Reference Strength", 0.0, 4.0, 0.05, infotext="Moss ref strength", info="multiplies video->reference attention logits (1.0 = neutral fast path ; < 1 looser layout ; > 1 stronger identity/reference lock)"),
        "moss_kv_cache": _opt(True, "[Moss-Image] Cache Reference KV", infotext="Moss ref KV cache", info="precompute reference K/V once per generation (fast); turn off for full joint self-attention when an Edit/CharRef LoRA requires it"),
        "moss_negative_vision": _opt(False, "[Moss-Image] Pass Vision to Negative Prompt", infotext="Moss negative vision", info="at CFG > 1 with vision-enabled reference modes, also pass reference images to the negative prompt so CFG steers the edit delta rather than pushing away from the subject"),
        "flux3_do_reference": _ref(True, "[FLUX.3] Enable Reference", "enable Edit / multi-reference ; disable img2img"),
        "fibo_do_reference": _ref(True, "[Fibo 2.0] Enable Reference", "enable Edit (up to 5 images) ; disable img2img"),
        "fibo1_do_reference": _opt(True, "[FIBO Edit] Enable Reference", info=("Fibo-Edit 1.0 / 1.5: enable Edit (1.0: one image, 1.5: up to 4) ; disable img2img", "FIBO and Fibo-lite never take references", _REF_PIN)),
        "zimage_do_reference": _opt(True, "[Z-Image] Enable Reference", info=("Z-Image-Omni / Edit: enable Edit (up to 4 images) ; disable img2img", "Turbo and Base never take references", _REF_PIN)),
        "reference_explanation": OptionMarkdown("**Note:** Remember to change the setting before txt2img to clear the references"),
    },
)

_sec(
    ("vae", "VAE", "sd"),
    {
        "sd_vae_explanation": OptionMarkdown(
            "\nVAE (Variational AutoEncoder) is a neural network that transforms a standard RGB (Red/Green/Blue)\n"
            "image to and from latent space representation. Latent space is what Stable Diffusion works on during generation. For txt2img, VAE is used\n"
            "to create the resulting image after the sampling is finished. For img2img, VAE is additionally used to process user's input image before the sampling.\n                "
        ),
        "sd_vae": _choice("Automatic", "SD VAE", ("Automatic",), extra={"interactive": False}),
        "sd_vae_encode_method": _choice("Full", "VAE for Encoding", ("Full", "TAESD"), radio=True, infotext="VAE Encoder", info="method to encode image to latent (img2img / Hires. fix / inpaint)"),
        "sd_vae_decode_method": _choice("Full", "VAE for Decoding", ("Full", "TAESD"), radio=True, infotext="VAE Decoder", info="method to decode latent to image"),
    },
)

_sec(
    ("txt2img", "txt2img", "sd"),
    {
        "txt2img_upscale_single_batch": _opt(True, "When using the [✨] button, lock the Batch Count and Batch Size to 1 regardless of the UI values"),
        "txt2img_upscale_same_seed": _opt(True, "When using the [✨] button, pass the Seed of the input image instead of the UI value"),
        "hires_button_gallery_insert": _opt(False, "When using the [✨] button, insert the upscaled image to the gallery", info="otherwise replace the selected image in the gallery"),
        "hires_insert_index": _opt(True, "When the above option is enabled, automatically select the upscaled image", info="otherwise select the original image"),
        "use_old_hires_fix_width_height": _opt(False, "For Hires. Fix, use Width/Height sliders to set the final resolution", info="disable <b>Upscale by</b> / <b>Resize to</b>"),
        "hires_fix_use_firstpass_conds": _opt(False, "For Hires. Fix, calculate conds of Hires. pass using Extra Networks of the normal pass", info="<b>i.e.</b> do not reload LoRA for the Hires. pass"),
    },
)

_sec(
    ("img2img", "img2img", "sd"),
    {
        "inpainting_mask_weight": _slider(1.0, "Inpainting Conditioning Mask Strength", 0.0, 1.0, 0.05, infotext="Conditional mask weight"),
        "initial_noise_multiplier": _slider(1.0, "Noise Multiplier for img2img", 0.0, 1.5, 0.05, infotext="Noise multiplier"),
        "img2img_extra_noise": _slider(0.0, "Extra Noise Multiplier for img2img and Hires. fix", 0.0, 1.0, 0.05, infotext="Extra noise", info="0 = disabled; higher = more details in generation"),
        "img2img_color_correction": _opt(False, "Apply color correction to img2img results to match original colors"),
        "img2img_fix_steps": _opt(False, "During img2img, do exactly the number of Steps the slider specifies", info="otherwise, only process <b>Sampling steps</b> x <b>Denoising strength</b> steps"),
        "img2img_background_color": _color("#808080", "For img2img, fill the transparent parts of the input image with this color"),
        "return_mask": _opt(False, "For inpainting, append the greyscale mask to results"),
        "return_mask_composite": _opt(False, "For inpainting, append the masked composite to results"),
        "img2img_batch_show_results_limit": _slider(32, "Show the first N batch of img2img results in UI", -1, 256, 1, info="0 = disable; -1 = show all; too many images causes severe lag"),
        "overlay_inpaint": _opt(True, "For inpainting, overlay the resulting image back onto the original image", info='when using the "Only masked" option'),
        "img2img_autosize": _opt(False, "Automatically update the Width and Height when uploading image to img2img input"),
        "img2img_batch_use_original_name": _opt(False, "In img2img Batch, use the input filenames when saving", info="<b>Warning:</b> may override existing files"),
        "img2img_inpaint_precise_mask": _opt(False, 'Process the "Mask blur" in fp32 instead of uint8 precision', info='improve inpainting blending result and reduce masking artifacts ; may break functionalities that access the "overlay_images"'),
    },
)

_sec(
    ("optimizations", "Optimizations", "sd"),
    {
        "batch_cond_uncond": _opt(True, "Batch Cond/Uncond", info=("do both positive and negative denoising in the same batch ; increase speed & VRAM usage", "less effective on macOS")),
        "persistent_cond_cache": _opt(True, "Persistent Cond Cache", info="do not re-encode prompts if only the Seed changes ; <b>Note:</b> may cause certain Infotext to be missing"),
        "skip_early_cond": _slider(0.0, "Ignore Negative Prompt during Early Steps", 0.0, 1.0, 0.05, infotext="Skip Early CFG", info="in percentage of total steps; 0 = disable; higher = faster"),
        "s_min_uncond": _slider(0.0, "Skip Negative Prompt during Later Steps", 0.0, 8.0, 0.05, info='in "sigma"; 0 = disable; higher = faster'),
        "s_min_uncond_all": _opt(False, "For the above option, skip every step", infotext="NGMS all steps", info="otherwise, only skip every other step"),
        "div_tome": OptionDiv(),
        "token_merging_explanation": OptionMarkdown('\n**Token Merging** speeds up the diffusion process by fusing "redundant" tokens together, but also reduces quality as a result.\n([GitHub](https://github.com/dbolya/tomesd))\n\n**Note:** Has no effect on SDXL when Max Downsample is set to 1\n                '),
        "token_merging_ratio": _slider(0.0, "Token Merging Ratio", 0.0, 0.9, 0.05, infotext="Token merging ratio", info="0 = disable; higher = faster"),
        "token_merging_ratio_img2img": _slider(0.0, "Token Merging Ratio for img2img", 0.0, 0.9, 0.05, info="overrides base ratio if non-zero"),
        "token_merging_ratio_hr": _slider(0.0, "Token Merging Ratio for Hires. fix", 0.0, 0.9, 0.05, infotext="Token merging ratio hr", info="overrides base ratio if non-zero"),
        "token_merging_stride": _slider(2, "Token Merging - Stride", 1, 8, 1, info="higher = faster"),
        "token_merging_downsample": _slider(1, "Token Merging - Max Downsample", 1, 4, 1, info="higher = faster"),
        "token_merging_no_rand": _opt(False, "Token Merging - No Random", info="reduce randomness by always fusing the same regions"),
    },
)

_sec(
    ("extra_networks", "Extra Networks", "sd"),
    {
        "extra_networks_hidden_models": _choice("When searched", "Show the Extra Networks in hidden directories", ("Always", "When searched", "Never"), radio=True, info='"When searched" option will only show the item when the search string contains 4 characters or more'),
        "extra_networks_default_multiplier": _slider(1.0, "Default Weight for Extra Networks", 0.0, 2.0, 0.05),
        "extra_networks_card_order_field": _choice("Path", "Default sorting method for Extra Networks cards", ("Path", "Name", "Date Created", "Date Modified"), reload=True),
        "extra_networks_card_order": _choice("Ascending", "Default sorting order for Extra Networks cards", ("Ascending", "Descending"), radio=True, reload=True),
        "extra_networks_add_text_separator": _opt(" ", "Extra Networks Separator", info="additional text to insert before the Extra Networks syntax"),
        "ui_extra_networks_tab_reorder": _opt("", "Extra Networks Tab Order", info='tab names separated by "," character; empty = default', reload=True),
        "extra_dirs_div": OptionDiv(),
        "extra_networks_show_hidden_directories": _opt(True, "Show Dir buttons of hidden directories", info='directory is hidden if its name starts with "."'),
    },
)

_sec(
    ("refiner", "Refiner", "sd"),
    {
        "show_refiner": _opt(True, "Display the Refiner Accordion", info="Refiner swaps the model in the middle of generation; useful for Wan 2.2 <b>High Noise</b> to <b>Low Noise</b> switching", reload=True),
        "refiner_fast_sd": _opt(False, 'Reload "state_dict" Only', info="EXPERIMENTAL", reload=True),
        "refiner_use_steps": _opt(False, 'Switch based on "steps" instead', info='by default, Refiner swaps the model based on "sigmas" to match <a href="https://www.reddit.com/r/StableDiffusion/comments/1n3qns1/wan_22_how_many_highsteps_are_needed_a_simple/">Wan 2.2</a> \'s behavior'),
    },
)

_sec(
    ("ui_prompt_editing", "Prompt Editing", "ui"),
    {
        "keyedit_precision_attention": _slider(0.1, "Precision for (attention:1.1) when editing the prompt with Ctrl + Up/Down", 0.05, 0.25, 0.05),
        "keyedit_precision_extra": _slider(0.05, "Precision for <lora:0.9> when editing the prompt with Ctrl + Up/Down", 0.05, 0.25, 0.05),
        "keyedit_delimiters": _opt(r".,\/!?%^*;:{}=`~() ", "RegEx Delimiters when editing the prompt with Ctrl + Up/Down"),
        "keyedit_delimiters_whitespace": _multi(["Tab", "Carriage Return", "Line Feed"], "Whitespace Delimiters when editing the prompt with Ctrl + Up/Down", ("Tab", "Carriage Return", "Line Feed"), checkboxes=True),
        "keyedit_move": _opt(True, "Alt + Left/Right moves prompt chunks"),
        "disable_token_counters": _opt(False, "Disable Token Counter"),
        "include_styles_into_token_counters": _opt(True, "Include enabled Styles in Token Count"),
    },
)

_sec(
    ("ui_gallery", "Gallery", "ui"),
    {
        "return_grid": _opt(True, "Show Grids in gallery", info="<b>e.g.</b> for <b>X/Y/Z Plot</b>"),
        "js_modal_lightbox": _opt(True, 'Enable "Lightbox"', info="Full Page Image Viewer"),
        "js_modal_lightbox_initially_zoomed": _opt(True, "[Lightbox]: show images zoomed in by default"),
        "js_modal_lightbox_gamepad": _opt(False, "[Lightbox]: navigate with gamepad"),
        "js_modal_lightbox_gamepad_repeat": _opt(250, "[Lightbox]: gamepad repeat period", info="in ms"),
        "sd_webui_modal_lightbox_icon_opacity": _slider(1.0, "[Lightbox]: control icon unfocused opacity", 0.0, 1.0, 0.05, info="for mouse only"),
        "sd_webui_modal_lightbox_toolbar_opacity": _slider(0.9, "[Lightbox]: tool bar opacity", 0.0, 1.0, 0.05, info="for mouse only"),
    },
)

_sec(
    ("ui_alternatives", "UI Alternatives", "ui"),
    {
        "show_rescale_cfg": _opt(False, "Display the Rescale CFG Slider", info="feature for v-pred checkpoints", reload=True),
        "show_mahiro": _opt(False, "Display the MaHiRo Toggle", info='see <a href="https://huggingface.co/spaces/yoinked/blue-arxiv">blue-arxiv</a> - <b>id:</b> <ins>2024-1208.1</ins>', reload=True),
        "paste_safe_guard": _opt(False, 'Disable the "Read generation parameters" button (↙️) when negative prompt is not empty'),
        "ctrl_enter_interrupt": _opt(False, "Revert [Ctrl + Enter] to only interrupt the generation", info='the current "intended" behavior is to interrupt the current generation then immediately start a new one'),
        "forbidden_knowledge": _opt(False, "Forbidden Knowledge", info='replace "<b>DPM++ 2s a RF</b>" with "<b>Flux Realistic</b>"', restart=True),
        "xyz_use_cost": _opt(True, "Enable the cost system for X/Y/Z Plot", info="swap expensive axis (e.g. Checkpoint) the least number of times ; may generate images out of the order specified in the UI", restart=True),
        "div_classic": OptionDiv(),
        "dimensions_and_batch_together": _opt(True, "Show Width/Height and Batch sliders in same row", reload=True),
        "sd_checkpoint_dropdown_use_short": _opt(False, "Show filenames without folder in the Checkpoint dropdown", info="if disabled, models under subdirectories will be listed like sdxl/anime.safetensors", reload=True),
        "sd_modules_dropdown_use_short": _opt(True, "Show filenames without folder in the VAE / Text Encoder dropdown", info="if disabled, modules under subdirectories will be listed like sdxl/clip-l-anime.safetensors", reload=True),
        "hires_fix_show_sampler": _opt(False, "[Hires. fix]: Show checkpoint, sampler, scheduler, and cfg options", reload=True),
        "hires_fix_show_prompts": _opt(False, "[Hires. fix]: Show prompt and negative prompt textboxes", reload=True),
        "interrupt_after_current": _opt(False, "Don't Interrupt in the middle", info="when using the Interrupt button, if generating more than one image, stop after the current generation of an image has finished instead of immediately"),
    },
)

_sec(
    ("ui", "User Interface", "ui"),
    {
        "localization": _choice("None", "Localization", lambda: ["None", *localization.localizations.keys()], refresh=lambda: localization.list_localizations(cmd_opts.localizations_dir), reload=True),
        "quicksettings_list": _multi([], "Quicksettings List", lambda: sorted(key for (key, opt) in shared.opts.data_labels.items() if type(opt) is OptionInfo), info="settings that appear at the top of the page <b>instead of</b> in the Settings tab", reload=True),
        "ui_tab_order": _multi([], "UI Tab Order", lambda: list(shared.tab_names), reload=True),
        "hidden_tabs": _multi([], "Hide UI Tabs", lambda: list(shared.tab_names), reload=True),
        "ui_reorder_list": _multi([], "Parameter order for txt2img / img2img", lambda: list(shared_items.ui_reorder_categories()), info="selected items appear first", reload=True),
        "show_progress_in_title": _opt(True, "Show generation progress in window title"),
        "send_seed": _opt(True, 'Send the Seed information when using the "Send to" buttons'),
        "send_cfg": _opt(True, 'Send the CFG information when using the "Send to" buttons'),
        "send_size": _opt(True, 'Send the Resolution information when using the "Send to" buttons'),
        "allow_i2i_send_info": _opt(False, 'Send the Parameters too when using the "Send to" buttons in img2img tab', info="otherwise only the image is sent"),
    },
)

_sec(
    ("infotext", "Infotext", "ui"),
    {
        "infotext_explanation": OptionMarkdown("Infotext is what the webui calls the text that contains generation parameters, and can be used to generate the same image again."),
        "enable_pnginfo": _opt(True, "Write infotext to metadata of generated images"),
        "save_txt": _opt(False, "Write infotext to a text file next to every generated image"),
        "add_model_name_to_info": _opt(True, "Add model name to infotext"),
        "add_model_hash_to_info": _opt(True, "Add model hash to infotext"),
        "add_user_name_to_info": _opt(False, "Add user name to infotext when authenticated"),
        "add_version_to_infotext": _opt(True, "Add webui version to infotext"),
        "disable_weights_auto_swap": _opt(True, "Ignore the Checkpoint when reading infotext"),
        "disable_modules_auto_swap": _opt(True, "Ignore the VAE / Text Encoder when reading infotext"),
        "strip_whitespaces": _opt(True, "Remove leading and trailing whitespaces from the prompts"),
        "infotext_skip_pasting": _multi([], "Ignore fields when reading infotext", shared_items.get_infotext_names),
        "infotext_styles": _choice(
            "Apply if any",
            "Infer Styles when reading infotext",
            ("Ignore", "Apply", "Apply if any", "Discard"),
            radio=True,
            info=(
                (
                    "Ignore: keep prompt and styles dropdown as it is",
                    "Apply: remove style text from prompt; always replace styles dropdown value with found styles (even if none was found)",
                    "Apply if any: remove style text from prompt; if any styles are found in prompt, put them into styles dropdown, otherwise keep it as it is",
                    "Discard: remove style text from prompt, keep styles dropdown as it is",
                ),
            ),
        ),
    },
)

_sec(
    ("preview", "Live Previews", "ui"),
    {
        "show_progressbar": _opt(True, "Show Progress Bar"),
        "live_previews_enable": _opt(True, "Show live previews of images during sampling"),
        "live_previews_image_format": _choice("jpeg", "Live Preview Format", ("jpeg", "png", "webp"), radio=True),
        "show_progress_grid": _opt(True, "Show previews of all images in a batch as a grid"),
        "show_progress_type": _choice(
            "RGB",
            "Live Preview Method",
            ("Approx NN", "RGB", "TAESD"),
            radio=True,
            info="<b>Approx NN</b> and <b>TAESD</b> will download additional model",
            choice_info={"Approx NN": "legacy preview method", "RGB": "fast but low quality preview method", "TAESD": "high quality preview method"},
        ),
        "live_preview_fast_interrupt": _opt(False, "Return image with the selected preview method on interruption", info="speed up interruption"),
        "js_live_preview_in_modal_lightbox": _opt(False, "Show the live previews in full page image viewer"),
        "use_live_previews_percent": _opt(False, "Use a percentage-based live preview interval"),
        "show_progress_every_n_steps": _slider(1, "Generate live preview every N step", -1, 32, 1, info="-1 = only after completion of a batch"),
        "show_progress_every_n_percent": _slider(0.1, "Generate live preview every N percent", 0.0, 1.0, 0.05, info="1.0 = only after completion of a batch"),
        "prevent_screen_sleep_during_generation": _opt(True, "Force the screen to stay awake during generation"),
    },
)

_sec(
    ("sampler-params", "Sampler Parameters", "sd"),
    {
        "hide_samplers": _multi([], "Hide Samplers", lambda: [x.name for x in shared_items.list_samplers()], reload=True),
        "hide_schedulers": _multi([], "Hide Schedulers", shared_items.list_schedulers, restart=True),
        "anima_speed_switch_sigma": _slider(
            0.0,
            "[Anima SPEED] Switch sigma",
            0.0,
            0.9,
            0.01,
            infotext="SPEED switch sigma",
            info=(
                "sigma at which <b>Anima SPEED</b> switches from the half-resolution stage to full resolution",
                "0 = automatic (δ-optimal; ≈0.69 at 1024², ≈0.75 at 832×1216); lower = more half-resolution steps, faster but less faithful; values below 0.5 count as 0.5",
            ),
        ),
    },
)

_sec(
    ("sampler-params", "Sampler Parameters", "sd") if cmd_opts.adv_samplers else (None, "Sampler Parameters"),
    {
        "eta_ddim": _slider(0.0, "Eta for DDIM", 0.0, 1.0, 0.01, infotext="Eta DDIM"),
        "eta_ancestral": _slider(1.0, "Eta for k-diffusion samplers", 0.0, 1.0, 0.01, infotext="Eta"),
        "ddim_discretize": _choice("uniform", "img2img DDIM discretize", ("uniform", "quad"), radio=True),
        "s_churn": _slider(0.0, "sigma churn", 0.0, 100.0, 0.01, infotext="Sigma churn"),
        "s_tmin": _slider(0.0, "sigma tmin", 0.0, 10.0, 0.01, infotext="Sigma tmin"),
        "s_tmax": _slider(0.0, "sigma tmax", 0.0, 999.0, 0.01, infotext="Sigma tmax"),
        "s_noise": _slider(1.0, "sigma noise", 0.0, 1.1, 0.001, infotext="Sigma noise"),
        "sigma_min": _num(0.0, "sigma min", infotext="Schedule min sigma"),
        "sigma_max": _num(0.0, "sigma max", infotext="Schedule max sigma"),
        "rho": _num(0.0, "rho", infotext="Schedule rho"),
        "eta_noise_seed_delta": _num(0, "Eta noise seed delta", args={"precision": 0}, infotext="ENSD"),
        "always_discard_next_to_last_sigma": _opt(False, "Always discard next-to-last sigma", infotext="Discard penultimate sigma"),
        "sgm_noise_multiplier": _opt(False, "SGM noise multiplier", infotext="SGM noise multiplier"),
        "sd_noise_schedule": _choice("Default", "Noise schedule for sampling", ("Default", "Zero Terminal SNR"), radio=True, infotext="Noise Schedule"),
        "beta_dist_alpha": _slider(0.6, "Beta scheduler - alpha", 0.01, 2.0, 0.01, infotext="Beta scheduler alpha"),
        "beta_dist_beta": _slider(0.6, "Beta scheduler - beta", 0.01, 2.0, 0.01, infotext="Beta scheduler beta"),
        "use_dynamic_shifting": _opt(False, "use_dynamic_shifting"),
        "invert_sigmas": _opt(False, "invert_sigmas"),
        "use_karras_sigmas": _opt(False, "use_karras_sigmas"),
        "use_exponential_sigmas": _opt(False, "use_exponential_sigmas"),
        "use_beta_sigmas": _opt(False, "use_beta_sigmas"),
        "stochastic_sampling": _opt(False, "stochastic_sampling"),
    },
)

_pp_names = lambda: [x.name for x in shared_items.postprocessing_scripts()]  # noqa: E731
_sec(
    ("postprocessing", "Postprocessing", "postprocessing"),
    {
        "postprocessing_enable_in_main_ui": _multi([], "Enable Postprocessing operations in txt2img and img2img", _pp_names, reload=True),
        "postprocessing_disable_in_extras": _multi([], "Disable Postprocessing operations in Extras tab", _pp_names),
        "postprocessing_operation_order": _multi([], "Order of Postprocessing operations", _pp_names),
    },
)

_sec(
    (None, "Hidden Options"),
    {
        "disabled_extensions": _opt([], "Disable these extensions"),
        "disable_all_extensions": _choice("none", "Disable all extensions", ("none", "extra", "all"), radio=True),
        "restore_config_state_file": _opt("", 'Config state file to restore from, under "config-states/" folder'),
        "sd_checkpoint_hash": _opt("", "SHA256 hash of the current checkpoint"),
    },
)

_sec(
    ("svdq", "Nunchaku", "svdq"),
    {
        "svdq_cpu_offload": _opt(True, "CPU Offload", info="recommended if the VRAM is less than 16 GB"),
        "svdq_repeatable": _choice(
            "Auto",
            "Repeatable results",
            ["Auto", "On", "Off"],
            radio=True,
            info="the same seed gives the same image; Nunchaku's kernels otherwise sum the low-rank branch in a different order every run; Auto: Qwen-Image and Z-Image repeat, Flux repeats on Nunchaku's Python transformer where that is faster (CPU Offload with Use Pinned Memory) and keeps its C++ engine elsewhere; On: Flux always repeats, 12 to 30% slower per step elsewhere; the infotext names the engine",
        ),
        "svdq_flux_exp": OptionMarkdown("**Flux**"),
        "svdq_cache_threshold": _slider(0.0, "Cache Threshold", 0.0, 1.0, 0.01, info="increasing the value enhances speed at the cost of quality; a typical value is 0.12; setting it to 0 disables the effect"),
        "svdq_attention": _choice("nunchaku-fp16", "Attention", ["nunchaku-fp16", "flashattn2"], radio=True, info="RTX 20s GPUs can only use nunchaku-fp16"),
        "svdq_qwen_exp": OptionMarkdown("**Qwen**"),
        "svdq_use_pin_memory": _opt(False, "Use Pinned Memory", info="improve load speed at the cost of higher RAM usage"),
        "svdq_num_blocks_on_gpu": _slider(1, "Blocks on GPU", 1, 60, 1, info="higher = more VRAM usage ; lower = more RAM usage"),
    },
)

forge_shared_options.register(options_templates, options_section, OptionInfo)
forge_presets.register(options_templates)
