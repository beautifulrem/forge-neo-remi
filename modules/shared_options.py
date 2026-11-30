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
    "temp_dir",
}

categories.register_category("saving", "Saving")
categories.register_category("sd", "Stable Diffusion")
categories.register_category("ui", "User Interface")
categories.register_category("presets", "Presets")
categories.register_category("system", "System")
categories.register_category("postprocessing", "Postprocessing")
categories.register_category("svdq", "Nunchaku")

options_templates.update(
    options_section(
        ("saving-images", "Saving Images/Grids", "saving"),
        {
            "samples_save": OptionInfo(True, "Automatically save every generated image").info('if disabled, images will needed to be manually saved via the "Save Image" button'),
            "samples_format": OptionInfo("png", "Image Format", ui.Choice, {"choices": ("jpg", "jpeg", "png", "webp", "jxl", "avif", "heif")}).info('"webp" is recommended if supported').info("some format may not be shown in the Gallery"),
            "samples_filename_pattern": OptionInfo("", "Filename pattern for saving images", component_args=hide_dirs).link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory"),
            "save_images_add_number": OptionInfo(True, "Append an ascending number to the filename", component_args=hide_dirs),
            "save_images_replace_action": OptionInfo("Override", "Behavior when saving image to an existing filename", ui.Choice, {"style": "radio", "choices": ("Override", "Number Suffix"), **hide_dirs}),
            "grid_save": OptionInfo(True, "Automatically save every generated image grid").info("<b>e.g.</b> for <b>X/Y/Z Plot</b>"),
            "grid_format": OptionInfo("jpg", "Image Format for Grids", ui.Choice, {"choices": ("jpg", "jpeg", "png", "webp", "jxl", "avif", "heif")}),
            "grid_extended_filename": OptionInfo(False, "Append extended info (seed, prompt, etc.) to the filename when saving grids"),
            "grid_only_if_multiple": OptionInfo(True, "Do not save grids that contain only one image"),
            "grid_prevent_empty_spots": OptionInfo(True, "Prevent empty gaps within a grid"),
            "grid_zip_filename_pattern": OptionInfo("", "Filename pattern for saving .zip archives", component_args=hide_dirs).link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory"),
            "n_rows": OptionInfo(-1, "Grid Row Count", ui.Slider, {"minimum": -1, "maximum": 16, "step": 1}).info("-1 for autodetect; 0 for the same as batch size"),
            "grid_text_active_color": OptionInfo("#000000", "Text Color for image grids", ui.Color, {}),
            "grid_text_inactive_color": OptionInfo("#999999", "Inactive Text Color for image grids", ui.Color, {}),
            "grid_background_color": OptionInfo("#ffffff", "Background Color for image grids", ui.Color, {}),
            "save_init_img": OptionInfo(False, "Save a copy of the init image before img2img"),
            "save_images_before_face_restoration": OptionInfo(False, "Save a copy of the image before face restoration"),
            "save_images_before_highres_fix": OptionInfo(False, "Save a copy of the image before Hires. fix"),
            "save_images_before_color_correction": OptionInfo(False, "Save a copy of the image before color correction"),
            "save_mask": OptionInfo(False, "For inpainting, save a copy of the greyscale mask"),
            "save_mask_composite": OptionInfo(False, "For inpainting, save the masked composite"),
            "jpeg_quality": OptionInfo(85, "JPEG Quality", ui.Slider, {"minimum": 1, "maximum": 100, "step": 1}),
            "webp_lossless": OptionInfo(False, "Lossless WebP"),
            "alpha_threshold": OptionInfo(16, "Alpha Threshold", ui.Slider, {"minimum": 0, "maximum": 255, "step": 1}).info("alpha below this value is considered fully transparent"),
            "export_for_4chan": OptionInfo(True, "Save copies of large images as JPG").info("if the following limits are met"),
            "img_downscale_threshold": OptionInfo(4.0, "File Size limit for the above option", ui.Number).info("in MB"),
            "target_side_length": OptionInfo(4096, "Width/Height limit for the above option", ui.Number).info("in pixels"),
            "img_max_size_mp": OptionInfo(100, "Maximum Grid Size", ui.Number).info("in megapixels; only affect <b>X/Y/Z Plot</b>"),
            "use_original_name_batch": OptionInfo(True, "During batch process in Extras tab, use the input filename for output filename"),
            "save_write_log_csv": OptionInfo(True, 'Write the generation parameters to a log.csv when saving images using the "Save" button'),
            "temp_dir": OptionInfo(util.truncate_path(os.path.join(data_path, "tmp")), "Directory for temporary images; leave empty to use the system TEMP folder").info("only used for intermediate/interrupted images"),
            "clean_temp_dir_at_start": OptionInfo(True, "Clean up the temporary directory above when starting webui").info("only when the directory is not the system TEMP"),
            "save_incomplete_images": OptionInfo(False, "Save Interrupted Images"),
            "notification_audio": OptionInfo(True, "Play a notification sound after image generation").info('a "notification.mp3" file is required in the data folder').needs_reload_ui(),
            "notification_volume": OptionInfo(100, "Notification Volume", ui.Slider, {"minimum": 0, "maximum": 100, "step": 1}),
        },
    )
)

options_templates.update(
    options_section(
        ("saving-videos", "Saving Videos", "saving"),
        {
            "video_save_frames": OptionInfo(False, "Save intermediate frames when generating video"),
            "video_player_auto": OptionInfo(True, "Play the generated video when done"),
            "video_player_loop": OptionInfo(False, "Make the video player loop the playback"),
            "video_explanation": OptionMarkdown("""
Parameters for encoding videos in **H.264** using **FFmpeg**

Refer to the [Wiki](https://trac.ffmpeg.org/wiki/Encode/H.264) for what these parameters mean
                """),
            "video_crf": OptionInfo(16, "CRF", ui.Slider, {"minimum": 0, "maximum": 51, "step": 1}),
            "video_preset": OptionInfo("fast", "Preset", ui.Choice, {"choices": ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")}),
            "video_profile": OptionInfo("main", "Profile", ui.Choice, {"choices": ("baseline", "main", "high")}),
            "video_container": OptionInfo("mp4", "Extension", ui.Choice, {"style": "radio", "choices": ("mp4", "mkv")}),
        },
    )
)

options_templates.update(
    options_section(
        ("saving-paths", "Paths for Saving", "saving"),
        {
            "outdir_samples": OptionInfo("", "Output Directory", component_args=hide_dirs).info("override the following <b>five</b> settings below"),
            "outdir_txt2img_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "txt2img-images")), "Output Directory for txt2img Images", component_args=hide_dirs),
            "outdir_hires_samples": OptionInfo("", "Output Directory for Hires. fix Images", component_args=hide_dirs).info("if empty, save in the txt2img folder above"),
            "outdir_img2img_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "img2img-images")), "Output Directory for img2img Images", component_args=hide_dirs),
            "outdir_extras_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "extras-images")), "Output Directory for Extras Images", component_args=hide_dirs),
            "outdir_videos": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "videos")), "Output Directory for Videos", component_args=hide_dirs),
            "div00": OptionDiv(),
            "outdir_grids": OptionInfo("", "Output Directory for Grids", component_args=hide_dirs).info("override the following <b>two</b> settings below"),
            "outdir_txt2img_grids": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "txt2img-grids")), "Output Directory for txt2img Grids", component_args=hide_dirs),
            "outdir_img2img_grids": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "img2img-grids")), "Output Directory for img2img Grids", component_args=hide_dirs),
            "div01": OptionDiv(),
            "outdir_save": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "images")), 'Directory for manually saving images via the "Save" button', component_args=hide_dirs),
            "outdir_init_images": OptionInfo(util.truncate_path(os.path.join(default_output_dir, "init-images")), "Directory for saving img2img init images if enabled", component_args=hide_dirs),
        },
    )
)

options_templates.update(
    options_section(
        ("saving-to-dirs", "Saving to Subdirectory", "saving"),
        {
            "save_to_dirs": OptionInfo(True, "Save Images to Subdirectory"),
            "grid_save_to_dirs": OptionInfo(True, "Save Grids to Subdirectory"),
            "use_save_to_dirs_for_ui": OptionInfo(False, 'Save to subdirectory when manually saving images via the "Save" button'),
            "directories_filename_pattern": OptionInfo("[date]", "Folder name pattern for subdirectories", component_args=hide_dirs).link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory"),
            "directories_max_prompt_words": OptionInfo(8, "Max length of prompts for the [prompt_words] pattern", ui.Slider, {"minimum": 1, "maximum": 32, "step": 1, **hide_dirs}),
        },
    )
)

options_templates.update(
    options_section(
        ("upscaling", "Upscaling", "postprocessing"),
        {
            "ESRGAN_tile": OptionInfo(256, "Tile Size for Upscalers", ui.Slider, {"minimum": 0, "maximum": 512, "step": 16}).info("0 = no tiling"),
            "ESRGAN_tile_overlap": OptionInfo(16, "Tile Overlap for Upscalers", ui.Slider, {"minimum": 0, "maximum": 64, "step": 4}).info("low values = visible seam"),
            "composite_tiles_on_gpu": OptionInfo(False, "Composite the Tiles on GPU").info("improve performance and resource utilization"),
            "upscaler_for_img2img": OptionInfo("None", "Upscaler for img2img", ui.Choice, lambda: {"choices": [x.name for x in shared.sd_upscalers]}).info("for resizing the input image if the image resolution is smaller than the generation resolution"),
            "upscaling_max_images_in_cache": OptionInfo(4, "Number of upscaled images to cache", ui.Slider, {"minimum": 0, "maximum": 8, "step": 1}),
            "set_scale_by_when_changing_upscaler": OptionInfo(True, 'Automatically set the "Scale by" factor based on the name of the selected Upscaler'),
            "prefer_fp16_upscalers": OptionInfo(False, "Prefer to load Upscaler in half precision").info("increase speed; reduce quality; will try <b>fp16</b>, then <b>bf16</b>, then fall back to <b>fp32</b> if not supported").needs_restart(),
        },
    )
)

options_templates.update(
    options_section(
        ("face-restoration", "Face Restoration", "postprocessing"),
        {
            "face_restoration": OptionInfo(False, "Restore Faces", infotext="Face restoration").info("after each generation, process the face(s) with a 3rd-party model"),
            "face_restoration_model": OptionInfo("CodeFormer", "Face Restoration Model", ui.Choice, lambda: {"style": "radio", "choices": [x.name() for x in shared.face_restorers]}),
            "code_former_weight": OptionInfo(0.5, "CodeFormer Strength", ui.Slider, {"minimum": 0, "maximum": 1, "step": 0.05}).info("0 = max effect; 1 = min effect"),
            "face_restoration_unload": OptionInfo(False, "Move the model to CPU after restoration"),
        },
    )
)

options_templates.update(
    options_section(
        ("system", "System", "system"),
        {
            "setting_allocated_vram": OptionInfo(1.0, "GPU Weights", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}).info("amount of VRAM that Forge can access").info("in % of total vram"),
            "res_step": OptionInfo(64, "Resolution Step", ui.Choice, {"style": "radio", "choices": (8, 16, 32, 64, 128, 256)}).info('"64" is recommended to prevent compatibility issues').needs_restart(),
            "auto_launch_browser": OptionInfo("Disable", "Launch the webui in browser on startup", ui.Choice, {"style": "radio", "choices": ("Disable", "Local", "Remote")}).info("Disable = only with <b>--autolaunch</b>; Local = only when the server is not reachable from other machines (no <b>--listen</b>, <b>--server-name</b> or <b>--ngrok</b>); Remote = always automatically start"),
            "enable_console_prompts": OptionInfo(False, "Print the generation prompts to console"),
            "samples_log_stdout": OptionInfo(False, "Print the generation infotxt to console"),
            "show_warnings": OptionInfo(False, "Show warnings in console").needs_reload_ui(),
            "memmon_poll_rate": OptionInfo(5, "VRAM usage polls per second during generation", ui.Slider, {"minimum": 0, "maximum": 50, "step": 1}).info("0 = disable"),
            "multiple_tqdm": OptionInfo(True, "Add an additional progress bar to the console to show the total progress of an entire job"),
            "enable_upscale_progressbar": OptionInfo(True, "Show a progress bar in the console for tiled upscaling"),
            "list_hidden_files": OptionInfo(True, "List the models/files under hidden directories").info('directory is hidden if its name starts with "."'),
            "dump_stacks_on_signal": OptionInfo(False, "Print the stack trace before terminating the webui via Ctrl + C"),
            "confirm_leave": OptionInfo(False, "Show a browser confirmation before leaving the page"),
        },
    )
)

options_templates.update(
    options_section(
        ("profiler", "Profiler", "system"),
        {
            "profiling_explanation": OptionMarkdown("""
These settings allow you to enable PyTorch profiler during generation.

Profiling allows you to see which code uses how much of the computer's resources.
Each generation writes its own profile to one file, overwriting previous ones.
The file can be viewed in Chrome (`chrome://tracing`) or on the [Perfetto](https://ui.perfetto.dev/) website.

**Warning:** Writing profile can take up to 30 seconds, and the file itself can be around 500MB in size.
                """),
            "profiling_enable": OptionInfo(False, "Enable Profiling"),
            "profiling_activities": OptionInfo(["CPU"], "Activities", ui.MultiChoice, {"style": "checkboxes", "choices": ["CPU", "CUDA"]}),
            "profiling_record_shapes": OptionInfo(True, "Record Shapes"),
            "profiling_profile_memory": OptionInfo(True, "Profile Memory"),
            "profiling_with_stack": OptionInfo(True, "Include Python Stack"),
            "profiling_filename": OptionInfo("trace.json", "Profile Filename"),
        },
    )
)

options_templates.update(
    options_section(
        ("API", "API", "system"),
        {
            "api_enable_requests": OptionInfo(True, 'Allow "http://" and "https://" URLs as input images', restrict_api=True),
            "api_forbid_local_requests": OptionInfo(True, "Forbid URLs to local resources", restrict_api=True),
            "api_useragent": OptionInfo("", "User Agent for Requests", restrict_api=True),
        },
    )
)

# The Queue page's settings keep the Agent Scheduler's keys, so saved values carry over (remi/jobs/queue.py).
options_templates.update(
    options_section(
        ("queue", "Queue", "system"),
        {
            "queue_history_retention_days": OptionInfo("Keep forever", "Delete finished jobs from the history after", ui.Choice, {"choices": ("1 day", "3 days", "7 days", "14 days", "30 days", "90 days", "Keep forever")}).info("starred jobs are kept; their images stay in the gallery"),
            "queue_automatic_requeue_failed_task": OptionInfo(False, "Queue failed jobs again").info("at the end of the queue, up to 3 attempts in all; cancelled and interrupted jobs are not retried"),
            "queue_completion_action": OptionInfo("Do nothing", "When the queue is done", ui.Choice, {"choices": (("Do nothing", "Do nothing"), ("Stop the WebUI", "Stop webui"), ("Sleep", "Sleep"), ("Hibernate", "Hibernate"), ("Restart the computer", "Restart"), ("Shut down the computer", "Shut down"))}, restrict_api=True).info(
                "once, after the last queued job finished (then it is \"Do nothing\" again); Sleep, Hibernate, Restart and Shut down act on this computer"
            ),
        },
    )
)

options_templates.update(
    options_section(
        ("sd", "Stable Diffusion", "sd"),
        {
            "sd_model_checkpoint": OptionInfo("", "(Managed by Forge)", ui.State, infotext="Model"),
            "sd_unet": OptionInfo("Automatic", "SD UNet", ui.Choice, lambda: {"choices": shared_items.sd_unet_items()}, refresh=shared_items.refresh_unet_list),
            "emphasis": OptionInfo("Original", "Emphasis Mode", ui.Choice, lambda: {"style": "radio", "choices": [x.name for x in sd_emphasis.options]}, infotext="Emphasis").info("pay (more:1.1) or (less:0.9) attention to prompts").info(*sd_emphasis.get_options_descriptions()),
            "scaling_factor": OptionInfo(1.0, "Epsilon Scaling", ui.Slider, {"minimum": 1.0, "maximum": 1.05, "step": 0.005}, infotext="eps_scaling_factor").info("1.0 = disabled; higher = more detail").link("PR", "https://github.com/comfyanonymous/ComfyUI/pull/10132"),
            "CLIP_stop_at_last_layers": OptionInfo(2, "Clip Skip", ui.Slider, {"minimum": 1, "maximum": 12, "step": 1}, infotext="Clip skip").link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#clip-skip").info("1 = disable, 2 = skip one layer, etc."),
            "comma_padding_backtrack": OptionInfo(16, "Token Wrap Length", ui.Slider, {"minimum": 0, "maximum": 74, "step": 1}).info("for prompts shorter than the threshold, move them to the next chunk of 75 tokens if they do not fit inside the current chunk"),
            "tiling": OptionInfo(False, "Tiling", infotext="Tiling").info("produce a tileable image"),
            "randn_source": OptionInfo("CPU", "Random Number Generator", ui.Choice, {"style": "radio", "choices": ("CPU", "GPU", "NV")}, infotext="RNG").info("use <b>CPU</b> for the maximum recreatability across different systems"),
            "divxl": OptionDiv(),
            "sdxl_01": OptionRow(),
            "sdxl_crop_top": OptionInfo(0, "[SDXL] Crop-Top Coordinate"),
            "sdxl_crop_left": OptionInfo(0, "[SDXL] Crop-Left Coordinate"),
            "sdxl_00": OptionRow(),
            "sdxl_11": OptionRow(),
            "sdxl_refiner_low_aesthetic_score": OptionInfo(2.5, "[SDXL] Low Aesthetic Score", ui.Number),
            "sdxl_refiner_high_aesthetic_score": OptionInfo(6.0, "[SDXL] High Aesthetic Score", ui.Number),
            "sdxl_10": OptionRow(),
            "sdxl_zero_neg": OptionInfo(False, "[SDXL] Zero out the conditioning when negative prompt is empty").info("old behavior ; causes NaN when using SageAttention").needs_reload_ui(),
            "divslg": OptionDiv(),
            "slg_enable": OptionInfo(True, "[Moss-Image] Enable Skip Layer Guidance", infotext="Skip Layer Guidance").info("the official document recommends skipping uncond for layer 22, optionally 24 and 26"),
            "slg_single_layers": OptionInfo("22", "Layers to Skip", ui.Text, {"lines": 1, "max_lines": 1, "placeholder": "22, 24, 26"}, infotext="SLG Single Layers").info("comma-separated block indices"),
            "slg_1": OptionRow(),
            "slg_start_percent": OptionInfo(0.0, "Start Percent", ui.Number, infotext="SLG Start Percent"),
            "slg_end_percent": OptionInfo(0.5, "End Percent", ui.Number, infotext="SLG End Percent"),
            "slg_0": OptionRow(),
            "sd3_slg_enable": OptionInfo(True, "[SD 3.5 Medium] Enable Skip Layer Guidance", infotext="SD3 SLG").info("Stability's recommended sampling for SD 3.5 Medium: skip blocks 7-9 in an extra conditional pass early on; needs CFG above 1"),
            "sd3_slg_layers": OptionInfo("7, 8, 9", "Layers to Skip", ui.Text, {"lines": 1, "max_lines": 1, "placeholder": "7, 8, 9"}, infotext="SD3 SLG Layers").info("comma-separated joint block indices"),
            "sd3_slg_1": OptionRow(),
            "sd3_slg_scale": OptionInfo(2.5, "Scale", ui.Number, infotext="SD3 SLG Scale"),
            "sd3_slg_start_percent": OptionInfo(0.01, "Start Percent", ui.Number, infotext="SD3 SLG Start"),
            "sd3_slg_end_percent": OptionInfo(0.20, "End Percent", ui.Number, infotext="SD3 SLG End"),
            "sd3_slg_0": OptionRow(),
            "divlumina": OptionDiv(),
            "neta_template_positive": OptionInfo(
                "You are an assistant designed to generate anime images with the highest degree of image-text alignment based on danbooru tags. <Prompt Start>",
                "[Lumina] Positive Template",
                ui.Text,
                {"lines": 3, "max_lines": 6, "placeholder": "<Prompt Start>"},
            ),
            "neta_template_negative": OptionInfo(
                "You are an assistant designed to generate low-quality images based on textual prompts. <Prompt Start>",
                "[Lumina] Negative Template",
                ui.Text,
                {"lines": 3, "max_lines": 6, "placeholder": "<Prompt Start>"},
            ),
            "anima_semantic_negative": OptionInfo(False, "[Anima 3.8B] Semantic connector for the negative prompt").info("off: the negative prompt uses only Anima's own text encoder, as in the model's reference workflow"),
            "divmisc": OptionDiv(),
            "reference_max_side": OptionInfo(1024, "Maximum Side Length for Reference Images", ui.Slider, {"minimum": 0, "maximum": 2048, "step": 256}).info("applies to reference images from img2img and ImageStitch").info("set to 0 for no limit"),
            "klein_do_reference": OptionInfo(True, "[Klein] Enable Reference").info("enable Edit ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often"),
            "qwen21_do_reference": OptionInfo(True, "[Qwen 2.1] Enable Reference").info("enable Edit ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often"),
            "qwen_edit_ref_timestep": OptionInfo("Auto", "[Qwen-Image-Edit] Reference Timestep", ui.Choice, {"choices": ("Auto", "Noisy (2509)", "Zero (2511)")}).info("the timestep the reference images are embedded at ; Auto = Zero for Qwen-Image-Edit-2511 (detected by its marker key or 2511 in the file name), Noisy otherwise").info("set Zero for a 2511 merge detected as Noisy"),
            "qwen_edit_prompt_format": OptionInfo("Auto", "[Qwen-Image-Edit] Prompt Format", ui.Choice, {"choices": ("Auto", "Picture N (2509, 2511)", "Single image (Qwen-Image-Edit)")}).info("how the reference images are labelled in the prompt ; Auto = Single image for the first Qwen-Image-Edit (detected by its file name) given one image, Picture N otherwise").info("Picture N is QwenImageEditPlusPipeline's \"Picture 1: ...\" format"),
            "qwen_shift": OptionInfo(1.15, "[Qwen-Image] Shift", ui.Slider, {"minimum": 0.05, "maximum": 3.0, "step": 0.01}, infotext="Qwen shift").info("μ of the flow schedule of Qwen-Image and Qwen-Image-Edit (as ComfyUI's model sampling: the sigmas shifted by e^μ) ; 1.15 by default (e^1.15 ≈ 3.16, about ModelSamplingAuraFlow's shift 3 and the Lightning LoRAs' schedule, μ = ln 3 ≈ 1.10)"),
            "anima_do_reference": OptionInfo(False, "[Anima] Enable Reference").info("enable Edit ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often").info("requires specfic Edit LoRA"),
            "krea2_do_reference": OptionInfo(False, "[Krea2] Enable Reference").info("enable Edit ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often").info("requires specfic Edit LoRA"),
            "krea2_ref_boost": OptionInfo(1.0, "[Krea2] Reference Boost", ui.Slider, {"minimum": 0.0, "maximum": 8.0, "step": 0.05}, infotext="Krea2 ref boost").info("the last reference image (the subject); multiplies the image's attention to it; 1 = off").info("Identity Edit V2: 2 ; General Edit V2: 4"),
            "krea2_ref_boost_first": OptionInfo(1.0, "[Krea2] Reference Boost (first image)", ui.Slider, {"minimum": 0.0, "maximum": 8.0, "step": 0.05}, infotext="Krea2 ref boost first").info("the earlier reference images (the scene) when there are two or more; 1 = off"),
            "krea2_ref_position": OptionInfo("aligned", "[Krea2] Reference Placement", ui.Choice, {"choices": krea2_edit.REF_POSITIONS}, infotext="Krea2 ref position").info("the last reference image; aligned = pinned onto the output layout (trained) ; beside = next to the canvas, restaged more freely ; bag of features = experimental"),
            "krea2_ref_position_first": OptionInfo("aligned", "[Krea2] Reference Placement (first image)", ui.Choice, {"choices": krea2_edit.REF_POSITIONS}, infotext="Krea2 ref position first").info("the earlier reference images; to add a person to a scene: scene aligned, person beside"),
            "krea2_ref_fit": OptionInfo("fit", "[Krea2] Reference Fit", ui.Choice, {"choices": krea2_edit.FIT_MODES}, infotext="Krea2 ref fit").info("a reference of another aspect ratio: fit = resampled to the output's grid, no crop (Edit V2) ; crop = cropped to the output's aspect ratio (Edit v1 / v1.1)"),
            "krea2_grounding_px": OptionInfo(768, "[Krea2] Grounding Size", ui.Slider, {"minimum": 0, "maximum": 2048, "step": 64}, infotext="Krea2 grounding px").info("longest side of the reference images the text encoder sees; 0 = as is"),
            "moss_do_reference": OptionInfo("Disable", "[Moss-Image] Reference Method", ui.Choice, {"choices": ("Disable", "ai-toolkit", "Moss-Image-Edit")}).info("enable Edit ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often").info("requires specfic Edit LoRA"),
            "flux3_do_reference": OptionInfo(True, "[FLUX.3] Enable Reference").info("enable Edit / multi-reference ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often"),
            "fibo_do_reference": OptionInfo(True, "[Fibo 2.0] Enable Reference").info("enable Edit (up to 5 images) ; disable img2img").info("pin to <b>Quicksettings</b> is recommended if changed often"),
            "fibo1_do_reference": OptionInfo(True, "[FIBO Edit] Enable Reference").info("Fibo-Edit 1.0 / 1.5: enable Edit (1.0: one image, 1.5: up to 4) ; disable img2img").info("FIBO and Fibo-lite never take references").info("pin to <b>Quicksettings</b> is recommended if changed often"),
            "zimage_do_reference": OptionInfo(True, "[Z-Image] Enable Reference").info("Z-Image-Omni / Edit: enable Edit (up to 4 images) ; disable img2img").info("Turbo and Base never take references").info("pin to <b>Quicksettings</b> is recommended if changed often"),
            "reference_explanation": OptionMarkdown("**Note:** Remember to change the setting before txt2img to clear the references"),
        },
    )
)

options_templates.update(
    options_section(
        ("vae", "VAE", "sd"),
        {
            "sd_vae_explanation": OptionMarkdown("""
VAE (Variational AutoEncoder) is a neural network that transforms a standard RGB (Red/Green/Blue)
image to and from latent space representation. Latent space is what Stable Diffusion works on during generation. For txt2img, VAE is used
to create the resulting image after the sampling is finished. For img2img, VAE is additionally used to process user's input image before the sampling.
                """),
            "sd_vae": OptionInfo("Automatic", "SD VAE", ui.Choice, {"choices": ("Automatic",), "interactive": False}),
            "sd_vae_encode_method": OptionInfo("Full", "VAE for Encoding", ui.Choice, {"style": "radio", "choices": ("Full", "TAESD")}, infotext="VAE Encoder").info("method to encode image to latent (img2img / Hires. fix / inpaint)"),
            "sd_vae_decode_method": OptionInfo("Full", "VAE for Decoding", ui.Choice, {"style": "radio", "choices": ("Full", "TAESD")}, infotext="VAE Decoder").info("method to decode latent to image"),
        },
    )
)

options_templates.update(
    options_section(
        ("txt2img", "txt2img", "sd"),
        {
            "txt2img_upscale_single_batch": OptionInfo(True, "When using the [✨] button, lock the Batch Count and Batch Size to 1 regardless of the UI values"),
            "txt2img_upscale_same_seed": OptionInfo(True, "When using the [✨] button, pass the Seed of the input image instead of the UI value"),
            "hires_button_gallery_insert": OptionInfo(False, "When using the [✨] button, insert the upscaled image to the gallery").info("otherwise replace the selected image in the gallery"),
            "hires_insert_index": OptionInfo(True, "When the above option is enabled, automatically select the upscaled image").info("otherwise select the original image"),
            "use_old_hires_fix_width_height": OptionInfo(False, "For Hires. Fix, use Width/Height sliders to set the final resolution").info("disable <b>Upscale by</b> / <b>Resize to</b>"),
            "hires_fix_use_firstpass_conds": OptionInfo(False, "For Hires. Fix, calculate conds of Hires. pass using Extra Networks of the normal pass").info("<b>i.e.</b> do not reload LoRA for the Hires. pass"),
        },
    )
)

options_templates.update(
    options_section(
        ("img2img", "img2img", "sd"),
        {
            "inpainting_mask_weight": OptionInfo(1.0, "Inpainting Conditioning Mask Strength", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}, infotext="Conditional mask weight"),
            "initial_noise_multiplier": OptionInfo(1.0, "Noise Multiplier for img2img", ui.Slider, {"minimum": 0.0, "maximum": 1.5, "step": 0.05}, infotext="Noise multiplier"),
            "img2img_extra_noise": OptionInfo(0.0, "Extra Noise Multiplier for img2img and Hires. fix", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}, infotext="Extra noise").info("0 = disabled; higher = more details in generation"),
            "img2img_color_correction": OptionInfo(False, "Apply color correction to img2img results to match original colors"),
            "img2img_fix_steps": OptionInfo(False, "During img2img, do exactly the number of Steps the slider specifies").info("otherwise, only process <b>Sampling steps</b> x <b>Denoising strength</b> steps"),
            "img2img_background_color": OptionInfo("#808080", "For img2img, fill the transparent parts of the input image with this color", ui.Color, {}),
            "return_mask": OptionInfo(False, "For inpainting, append the greyscale mask to results"),
            "return_mask_composite": OptionInfo(False, "For inpainting, append the masked composite to results"),
            "img2img_batch_show_results_limit": OptionInfo(32, "Show the first N batch of img2img results in UI", ui.Slider, {"minimum": -1, "maximum": 256, "step": 1}).info("0 = disable; -1 = show all; too many images causes severe lag"),
            "overlay_inpaint": OptionInfo(True, "For inpainting, overlay the resulting image back onto the original image").info('when using the "Only masked" option'),
            "img2img_autosize": OptionInfo(False, "Automatically update the Width and Height when uploading image to img2img input"),
            "img2img_batch_use_original_name": OptionInfo(False, "In img2img Batch, use the input filenames when saving").info("<b>Warning:</b> may override existing files"),
            "img2img_inpaint_precise_mask": OptionInfo(False, 'Process the "Mask blur" in fp32 instead of uint8 precision').info('improve inpainting blending result and reduce masking artifacts ; may break functionalities that access the "overlay_images"'),
        },
    )
)

options_templates.update(
    options_section(
        ("optimizations", "Optimizations", "sd"),
        {
            "batch_cond_uncond": OptionInfo(True, "Batch Cond/Uncond").info("do both positive and negative denoising in the same batch ; increase speed & VRAM usage").info("less effective on macOS"),
            "persistent_cond_cache": OptionInfo(True, "Persistent Cond Cache").info("do not re-encode prompts if only the Seed changes ; <b>Note:</b> may cause certain Infotext to be missing"),
            "skip_early_cond": OptionInfo(0.0, "Ignore Negative Prompt during Early Steps", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}, infotext="Skip Early CFG").info("in percentage of total steps; 0 = disable; higher = faster"),
            "s_min_uncond": OptionInfo(0.0, "Skip Negative Prompt during Later Steps", ui.Slider, {"minimum": 0.0, "maximum": 8.0, "step": 0.05}).info('in "sigma"; 0 = disable; higher = faster'),
            "s_min_uncond_all": OptionInfo(False, "For the above option, skip every step", infotext="NGMS all steps").info("otherwise, only skip every other step"),
            "div_tome": OptionDiv(),
            "token_merging_explanation": OptionMarkdown("""
**Token Merging** speeds up the diffusion process by fusing "redundant" tokens together, but also reduces quality as a result.
([GitHub](https://github.com/dbolya/tomesd))

**Note:** Has no effect on SDXL when Max Downsample is set to 1
                """),
            "token_merging_ratio": OptionInfo(0.0, "Token Merging Ratio", ui.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.05}, infotext="Token merging ratio").info("0 = disable; higher = faster"),
            "token_merging_ratio_img2img": OptionInfo(0.0, "Token Merging Ratio for img2img", ui.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.05}).info("overrides base ratio if non-zero"),
            "token_merging_ratio_hr": OptionInfo(0.0, "Token Merging Ratio for Hires. fix", ui.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.05}, infotext="Token merging ratio hr").info("overrides base ratio if non-zero"),
            "token_merging_stride": OptionInfo(2, "Token Merging - Stride", ui.Slider, {"minimum": 1, "maximum": 8, "step": 1}).info("higher = faster"),
            "token_merging_downsample": OptionInfo(1, "Token Merging - Max Downsample", ui.Slider, {"minimum": 1, "maximum": 4, "step": 1}).info("higher = faster"),
            "token_merging_no_rand": OptionInfo(False, "Token Merging - No Random").info("reduce randomness by always fusing the same regions"),
        },
    )
)


options_templates.update(
    options_section(
        ("extra_networks", "Extra Networks", "sd"),
        {
            "extra_networks_hidden_models": OptionInfo("When searched", "Show the Extra Networks in hidden directories", ui.Choice, {"style": "radio", "choices": ("Always", "When searched", "Never")}).info('"When searched" option will only show the item when the search string contains 4 characters or more'),
            "extra_networks_default_multiplier": OptionInfo(1.0, "Default Weight for Extra Networks", ui.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.05}),
            "extra_networks_card_order_field": OptionInfo("Path", "Default sorting method for Extra Networks cards", ui.Choice, {"choices": ("Path", "Name", "Date Created", "Date Modified")}).needs_reload_ui(),
            "extra_networks_card_order": OptionInfo("Ascending", "Default sorting order for Extra Networks cards", ui.Choice, {"style": "radio", "choices": ("Ascending", "Descending")}).needs_reload_ui(),
            "extra_networks_add_text_separator": OptionInfo(" ", "Extra Networks Separator").info("additional text to insert before the Extra Networks syntax"),
            "ui_extra_networks_tab_reorder": OptionInfo("", "Extra Networks Tab Order").info('tab names separated by "," character; empty = default').needs_reload_ui(),
            "extra_dirs_div": OptionDiv(),
            "extra_networks_show_hidden_directories": OptionInfo(True, "Show Dir buttons of hidden directories").info('directory is hidden if its name starts with "."'),
        },
    )
)

options_templates.update(
    options_section(
        ("refiner", "Refiner", "sd"),
        {
            "show_refiner": OptionInfo(True, "Display the Refiner Accordion").info("Refiner swaps the model in the middle of generation; useful for Wan 2.2 <b>High Noise</b> to <b>Low Noise</b> switching").needs_reload_ui(),
            "refiner_fast_sd": OptionInfo(False, 'Reload "state_dict" Only').info("EXPERIMENTAL").needs_reload_ui(),
            "refiner_use_steps": OptionInfo(False, 'Switch based on "steps" instead').info('by default, Refiner swaps the model based on "sigmas" to match <a href="https://www.reddit.com/r/StableDiffusion/comments/1n3qns1/wan_22_how_many_highsteps_are_needed_a_simple/">Wan 2.2</a> \'s behavior'),
        },
    )
)

options_templates.update(
    options_section(
        ("ui_prompt_editing", "Prompt Editing", "ui"),
        {
            "keyedit_precision_attention": OptionInfo(0.1, "Precision for (attention:1.1) when editing the prompt with Ctrl + Up/Down", ui.Slider, {"minimum": 0.05, "maximum": 0.25, "step": 0.05}),
            "keyedit_precision_extra": OptionInfo(0.05, "Precision for <lora:0.9> when editing the prompt with Ctrl + Up/Down", ui.Slider, {"minimum": 0.05, "maximum": 0.25, "step": 0.05}),
            "keyedit_delimiters": OptionInfo(r".,\/!?%^*;:{}=`~() ", "RegEx Delimiters when editing the prompt with Ctrl + Up/Down"),
            "keyedit_delimiters_whitespace": OptionInfo(["Tab", "Carriage Return", "Line Feed"], "Whitespace Delimiters when editing the prompt with Ctrl + Up/Down", ui.MultiChoice, {"style": "checkboxes", "choices": ("Tab", "Carriage Return", "Line Feed")}),
            "keyedit_move": OptionInfo(True, "Alt + Left/Right moves prompt chunks"),
            "disable_token_counters": OptionInfo(False, "Disable Token Counter"),
            "include_styles_into_token_counters": OptionInfo(True, "Include enabled Styles in Token Count"),
        },
    )
)

options_templates.update(
    options_section(
        ("ui_gallery", "Gallery", "ui"),
        {
            "return_grid": OptionInfo(True, "Show Grids in gallery").info("<b>e.g.</b> for <b>X/Y/Z Plot</b>"),
            "js_modal_lightbox": OptionInfo(True, 'Enable "Lightbox"').info("Full Page Image Viewer"),
            "js_modal_lightbox_initially_zoomed": OptionInfo(True, "[Lightbox]: show images zoomed in by default"),
            "js_modal_lightbox_gamepad": OptionInfo(False, "[Lightbox]: navigate with gamepad"),
            "js_modal_lightbox_gamepad_repeat": OptionInfo(250, "[Lightbox]: gamepad repeat period").info("in ms"),
            "sd_webui_modal_lightbox_icon_opacity": OptionInfo(1.0, "[Lightbox]: control icon unfocused opacity", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}).info("for mouse only"),
            "sd_webui_modal_lightbox_toolbar_opacity": OptionInfo(0.9, "[Lightbox]: tool bar opacity", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}).info("for mouse only"),
        },
    )
)

options_templates.update(
    options_section(
        ("ui_alternatives", "UI Alternatives", "ui"),
        {
            "show_rescale_cfg": OptionInfo(False, "Display the Rescale CFG Slider").info("feature for v-pred checkpoints").needs_reload_ui(),
            "show_mahiro": OptionInfo(False, "Display the MaHiRo Toggle").info('see <a href="https://huggingface.co/spaces/yoinked/blue-arxiv">blue-arxiv</a> - <b>id:</b> <ins>2024-1208.1</ins>').needs_reload_ui(),
            "paste_safe_guard": OptionInfo(False, 'Disable the "Read generation parameters" button (↙️) when negative prompt is not empty'),
            "ctrl_enter_interrupt": OptionInfo(False, "Revert [Ctrl + Enter] to only interrupt the generation").info('the current "intended" behavior is to interrupt the current generation then immediately start a new one'),
            "forbidden_knowledge": OptionInfo(False, "Forbidden Knowledge").info('replace "<b>DPM++ 2s a RF</b>" with "<b>Flux Realistic</b>"').needs_restart(),
            "xyz_use_cost": OptionInfo(True, "Enable the cost system for X/Y/Z Plot").info("swap expensive axis (e.g. Checkpoint) the least number of times ; may generate images out of the order specified in the UI").needs_restart(),
            "div_classic": OptionDiv(),
            "dimensions_and_batch_together": OptionInfo(True, "Show Width/Height and Batch sliders in same row").needs_reload_ui(),
            "sd_checkpoint_dropdown_use_short": OptionInfo(False, "Show filenames without folder in the Checkpoint dropdown").info("if disabled, models under subdirectories will be listed like sdxl/anime.safetensors").needs_reload_ui(),
            "sd_modules_dropdown_use_short": OptionInfo(True, "Show filenames without folder in the VAE / Text Encoder dropdown").info("if disabled, modules under subdirectories will be listed like sdxl/clip-l-anime.safetensors").needs_reload_ui(),
            "hires_fix_show_sampler": OptionInfo(False, "[Hires. fix]: Show checkpoint, sampler, scheduler, and cfg options").needs_reload_ui(),
            "hires_fix_show_prompts": OptionInfo(False, "[Hires. fix]: Show prompt and negative prompt textboxes").needs_reload_ui(),
            "interrupt_after_current": OptionInfo(False, "Don't Interrupt in the middle").info("when using the Interrupt button, if generating more than one image, stop after the current generation of an image has finished instead of immediately"),
        },
    )
)

options_templates.update(
    options_section(
        ("ui", "User Interface", "ui"),
        {
            "localization": OptionInfo("None", "Localization", ui.Choice, lambda: {"choices": ["None", *localization.localizations.keys()]}, refresh=lambda: localization.list_localizations(cmd_opts.localizations_dir)).needs_reload_ui(),
            "quicksettings_list": OptionInfo([], "Quicksettings List", ui.MultiChoice, lambda: {"choices": sorted(key for (key, opt) in shared.opts.data_labels.items() if type(opt) is OptionInfo)}).info("settings that appear at the top of the page <b>instead of</b> in the Settings tab").needs_reload_ui(),
            "ui_tab_order": OptionInfo([], "UI Tab Order", ui.MultiChoice, lambda: {"choices": list(shared.tab_names)}).needs_reload_ui(),
            "hidden_tabs": OptionInfo([], "Hide UI Tabs", ui.MultiChoice, lambda: {"choices": list(shared.tab_names)}).needs_reload_ui(),
            "ui_reorder_list": OptionInfo([], "Parameter order for txt2img / img2img", ui.MultiChoice, lambda: {"choices": list(shared_items.ui_reorder_categories())}).info("selected items appear first").needs_reload_ui(),
            "show_progress_in_title": OptionInfo(True, "Show generation progress in window title"),
            "send_seed": OptionInfo(True, 'Send the Seed information when using the "Send to" buttons'),
            "send_cfg": OptionInfo(True, 'Send the CFG information when using the "Send to" buttons'),
            "send_size": OptionInfo(True, 'Send the Resolution information when using the "Send to" buttons'),
            "allow_i2i_send_info": OptionInfo(False, 'Send the Parameters too when using the "Send to" buttons in img2img tab').info("otherwise only the image is sent"),
        },
    )
)

options_templates.update(
    options_section(
        ("infotext", "Infotext", "ui"),
        {
            "infotext_explanation": OptionMarkdown("Infotext is what the webui calls the text that contains generation parameters, and can be used to generate the same image again."),
            "enable_pnginfo": OptionInfo(True, "Write infotext to metadata of generated images"),
            "save_txt": OptionInfo(False, "Write infotext to a text file next to every generated image"),
            "add_model_name_to_info": OptionInfo(True, "Add model name to infotext"),
            "add_model_hash_to_info": OptionInfo(True, "Add model hash to infotext"),
            "add_user_name_to_info": OptionInfo(False, "Add user name to infotext when authenticated"),
            "add_version_to_infotext": OptionInfo(True, "Add webui version to infotext"),
            "disable_weights_auto_swap": OptionInfo(True, "Ignore the Checkpoint when reading infotext"),
            "disable_modules_auto_swap": OptionInfo(True, "Ignore the VAE / Text Encoder when reading infotext"),
            "strip_whitespaces": OptionInfo(True, "Remove leading and trailing whitespaces from the prompts"),
            "infotext_skip_pasting": OptionInfo([], "Ignore fields when reading infotext", ui.MultiChoice, lambda: {"choices": shared_items.get_infotext_names()}),
            "infotext_styles": OptionInfo("Apply if any", "Infer Styles when reading infotext", ui.Choice, {"style": "radio", "choices": ("Ignore", "Apply", "Apply if any", "Discard")}).info(
                "Ignore: keep prompt and styles dropdown as it is",
                "Apply: remove style text from prompt; always replace styles dropdown value with found styles (even if none was found)",
                "Apply if any: remove style text from prompt; if any styles are found in prompt, put them into styles dropdown, otherwise keep it as it is",
                "Discard: remove style text from prompt, keep styles dropdown as it is",
            ),
        },
    )
)

options_templates.update(
    options_section(
        ("preview", "Live Previews", "ui"),
        {
            "show_progressbar": OptionInfo(True, "Show Progress Bar"),
            "live_previews_enable": OptionInfo(True, "Show live previews of images during sampling"),
            "live_previews_image_format": OptionInfo("jpeg", "Live Preview Format", ui.Choice, {"style": "radio", "choices": ("jpeg", "png", "webp")}),
            "show_progress_grid": OptionInfo(True, "Show previews of all images in a batch as a grid"),
            "show_progress_type": OptionInfo("RGB", "Live Preview Method", ui.Choice, {"style": "radio", "choices": ("Approx NN", "RGB", "TAESD")}).info("<b>Approx NN</b> and <b>TAESD</b> will download additional model").choice_info({"Approx NN": "legacy preview method", "RGB": "fast but low quality preview method", "TAESD": "high quality preview method"}),
            "live_preview_fast_interrupt": OptionInfo(False, "Return image with the selected preview method on interruption").info("speed up interruption"),
            "js_live_preview_in_modal_lightbox": OptionInfo(False, "Show the live previews in full page image viewer"),
            "show_progress_every_n_steps": OptionInfo(1, "Generate live preview every N step", ui.Slider, {"minimum": -1, "maximum": 32, "step": 1}).info("-1 = only after completion of a batch"),
            "prevent_screen_sleep_during_generation": OptionInfo(True, "Force the screen to stay awake during generation"),
        },
    )
)

options_templates.update(
    options_section(
        ("sampler-params", "Sampler Parameters", "sd"),
        {
            "hide_samplers": OptionInfo([], "Hide Samplers", ui.MultiChoice, lambda: {"choices": [x.name for x in shared_items.list_samplers()]}).needs_reload_ui(),
            "hide_schedulers": OptionInfo([], "Hide Schedulers", ui.MultiChoice, lambda: {"choices": shared_items.list_schedulers()}).needs_restart(),
            "anima_speed_switch_sigma": OptionInfo(0.0, "[Anima SPEED] Switch sigma", ui.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.01}, infotext="SPEED switch sigma").info("sigma at which <b>Anima SPEED</b> switches from the half-resolution stage to full resolution").info("0 = automatic (δ-optimal; ≈0.69 at 1024², ≈0.75 at 832×1216); lower = more half-resolution steps, faster but less faithful; values below 0.5 count as 0.5"),
        },
    )
)

options_templates.update(
    options_section(
        ("sampler-params", "Sampler Parameters", "sd") if cmd_opts.adv_samplers else (None, "Sampler Parameters"),
        {
            "eta_ddim": OptionInfo(0.0, "Eta for DDIM", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext="Eta DDIM"),
            "eta_ancestral": OptionInfo(1.0, "Eta for k-diffusion samplers", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext="Eta"),
            "ddim_discretize": OptionInfo("uniform", "img2img DDIM discretize", ui.Choice, {"style": "radio", "choices": ("uniform", "quad")}),
            "s_churn": OptionInfo(0.0, "sigma churn", ui.Slider, {"minimum": 0.0, "maximum": 100.0, "step": 0.01}, infotext="Sigma churn"),
            "s_tmin": OptionInfo(0.0, "sigma tmin", ui.Slider, {"minimum": 0.0, "maximum": 10.0, "step": 0.01}, infotext="Sigma tmin"),
            "s_tmax": OptionInfo(0.0, "sigma tmax", ui.Slider, {"minimum": 0.0, "maximum": 999.0, "step": 0.01}, infotext="Sigma tmax"),
            "s_noise": OptionInfo(1.0, "sigma noise", ui.Slider, {"minimum": 0.0, "maximum": 1.1, "step": 0.001}, infotext="Sigma noise"),
            "sigma_min": OptionInfo(0.0, "sigma min", ui.Number, infotext="Schedule min sigma"),
            "sigma_max": OptionInfo(0.0, "sigma max", ui.Number, infotext="Schedule max sigma"),
            "rho": OptionInfo(0.0, "rho", ui.Number, infotext="Schedule rho"),
            "eta_noise_seed_delta": OptionInfo(0, "Eta noise seed delta", ui.Number, {"precision": 0}, infotext="ENSD"),
            "always_discard_next_to_last_sigma": OptionInfo(False, "Always discard next-to-last sigma", infotext="Discard penultimate sigma"),
            "sgm_noise_multiplier": OptionInfo(False, "SGM noise multiplier", infotext="SGM noise multiplier"),
            "sd_noise_schedule": OptionInfo("Default", "Noise schedule for sampling", ui.Choice, {"style": "radio", "choices": ("Default", "Zero Terminal SNR")}, infotext="Noise Schedule"),
            "beta_dist_alpha": OptionInfo(0.6, "Beta scheduler - alpha", ui.Slider, {"minimum": 0.01, "maximum": 2.0, "step": 0.01}, infotext="Beta scheduler alpha"),
            "beta_dist_beta": OptionInfo(0.6, "Beta scheduler - beta", ui.Slider, {"minimum": 0.01, "maximum": 2.0, "step": 0.01}, infotext="Beta scheduler beta"),
            "use_dynamic_shifting": OptionInfo(False, "use_dynamic_shifting"),
            "invert_sigmas": OptionInfo(False, "invert_sigmas"),
            "use_karras_sigmas": OptionInfo(False, "use_karras_sigmas"),
            "use_exponential_sigmas": OptionInfo(False, "use_exponential_sigmas"),
            "use_beta_sigmas": OptionInfo(False, "use_beta_sigmas"),
            "stochastic_sampling": OptionInfo(False, "stochastic_sampling"),
        },
    )
)

options_templates.update(
    options_section(
        ("postprocessing", "Postprocessing", "postprocessing"),
        {
            "postprocessing_enable_in_main_ui": OptionInfo([], "Enable Postprocessing operations in txt2img and img2img", ui.MultiChoice, lambda: {"choices": [x.name for x in shared_items.postprocessing_scripts()]}).needs_reload_ui(),
            "postprocessing_disable_in_extras": OptionInfo([], "Disable Postprocessing operations in Extras tab", ui.MultiChoice, lambda: {"choices": [x.name for x in shared_items.postprocessing_scripts()]}),
            "postprocessing_operation_order": OptionInfo([], "Order of Postprocessing operations", ui.MultiChoice, lambda: {"choices": [x.name for x in shared_items.postprocessing_scripts()]}),
        },
    )
)

options_templates.update(
    options_section(
        (None, "Hidden Options"),
        {
            "disabled_extensions": OptionInfo([], "Disable these extensions"),
            "disable_all_extensions": OptionInfo("none", "Disable all extensions", ui.Choice, {"style": "radio", "choices": ("none", "extra", "all")}),
            "restore_config_state_file": OptionInfo("", 'Config state file to restore from, under "config-states/" folder'),
            "sd_checkpoint_hash": OptionInfo("", "SHA256 hash of the current checkpoint"),
        },
    )
)

options_templates.update(
    options_section(
        ("svdq", "Nunchaku", "svdq"),
        {
            "svdq_cpu_offload": OptionInfo(True, "CPU Offload").info("recommended if the VRAM is less than 16 GB"),
            "svdq_repeatable": OptionInfo("Auto", "Repeatable results", ui.Choice, {"style": "radio", "choices": ["Auto", "On", "Off"]}).info("the same seed gives the same image; Nunchaku's kernels otherwise sum the low-rank branch in a different order every run; Auto: Qwen-Image and Z-Image repeat, Flux repeats on Nunchaku's Python transformer where that is faster (CPU Offload with Use Pinned Memory) and keeps its C++ engine elsewhere; On: Flux always repeats, 12 to 30% slower per step elsewhere; the infotext names the engine"),
            "svdq_flux_exp": OptionMarkdown("**Flux**"),
            "svdq_cache_threshold": OptionInfo(0.0, "Cache Threshold", ui.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}).info("increasing the value enhances speed at the cost of quality; a typical value is 0.12; setting it to 0 disables the effect"),
            "svdq_attention": OptionInfo("nunchaku-fp16", "Attention", ui.Choice, {"style": "radio", "choices": ["nunchaku-fp16", "flashattn2"]}).info("RTX 20s GPUs can only use nunchaku-fp16"),
            "svdq_qwen_exp": OptionMarkdown("**Qwen**"),
            "svdq_use_pin_memory": OptionInfo(False, "Use Pinned Memory").info("improve load speed at the cost of higher RAM usage"),
            "svdq_num_blocks_on_gpu": OptionInfo(1, "Blocks on GPU", ui.Slider, {"minimum": 1, "maximum": 60, "step": 1}).info("higher = more VRAM usage ; lower = more RAM usage"),
        },
    )
)

forge_shared_options.register(options_templates, options_section, OptionInfo)
forge_presets.register(options_templates)
