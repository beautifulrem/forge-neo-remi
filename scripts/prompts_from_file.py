import copy
import shlex

import modules.scripts as scripts
from modules import errors, sd_models, sd_samplers, shared
from modules.processing import Processed, ensure_image_meta, fix_seed, process_images
from modules.shared import state
from remi import ui


def process_model_tag(tag):
    info = sd_models.get_closet_checkpoint_match(tag)
    assert info is not None, f"Unknown checkpoint: {tag}"
    return info.name


def process_string_tag(tag):
    return tag


def process_int_tag(tag):
    return int(tag)


def process_float_tag(tag):
    return float(tag)


def process_boolean_tag(tag):
    return True if (tag == "true") else False


prompt_tags = {
    "sd_model": process_model_tag,
    "outpath_samples": process_string_tag,
    "outpath_grids": process_string_tag,
    "prompt_for_display": process_string_tag,
    "prompt": process_string_tag,
    "negative_prompt": process_string_tag,
    "styles": process_string_tag,
    "seed": process_int_tag,
    "subseed_strength": process_float_tag,
    "subseed": process_int_tag,
    "seed_resize_from_h": process_int_tag,
    "seed_resize_from_w": process_int_tag,
    "sampler_index": process_int_tag,
    "sampler_name": process_string_tag,
    "batch_size": process_int_tag,
    "n_iter": process_int_tag,
    "steps": process_int_tag,
    "cfg_scale": process_float_tag,
    "width": process_int_tag,
    "height": process_int_tag,
    "restore_faces": process_boolean_tag,
    "tiling": process_boolean_tag,
    "do_not_save_samples": process_boolean_tag,
    "do_not_save_grid": process_boolean_tag,
}


_OUTPATH_OPTION_KEYS = {
    "outpath_samples": (
        "outdir_samples",
        "outdir_txt2img_samples",
        "outdir_img2img_samples",
        "outdir_hires_samples",
    ),
    "outpath_grids": (
        "outdir_grids",
        "outdir_txt2img_grids",
        "outdir_img2img_grids",
    ),
}


class OutpathOverrideRestricted(ValueError):
    pass


def _is_outpath_override_disallowed(tag: str, p=None) -> bool:
    option_keys = _OUTPATH_OPTION_KEYS.get(tag)
    if not option_keys:
        return False
    if p is not None and getattr(p, "is_api", False):
        return True
    cmd_opts = shared.cmd_opts
    if getattr(cmd_opts, "hide_ui_dir_config", False):
        return True
    if getattr(cmd_opts, "freeze_settings", False):
        return True
    frozen_sections = getattr(cmd_opts, "freeze_settings_in_sections", None)
    if frozen_sections and "saving-paths" in [item.strip() for item in frozen_sections.split(",")]:
        return True
    frozen_keys = getattr(cmd_opts, "freeze_specific_settings", None)
    if frozen_keys:
        frozen_set = {item.strip() for item in frozen_keys.split(",")}
        if any(key in frozen_set for key in option_keys):
            return True
    opts = getattr(shared, "opts", None)
    if opts is not None and getattr(opts, "data_labels", None):
        from remi.setting_values import frozen_reason

        if any(key in opts.data_labels and frozen_reason(opts, key, cmd_opts) is not None for key in option_keys):
            return True
    return False


def cmdargs(line, p=None):
    args = shlex.split(line)
    pos = 0
    res = {}

    while pos < len(args):
        arg = args[pos]

        assert arg.startswith("--"), f'must start with "--": {arg}'
        assert pos + 1 < len(args), f"missing argument for command line option {arg}"

        tag = arg[2:]

        if tag == "prompt" or tag == "negative_prompt":
            pos += 1
            prompt = args[pos]
            pos += 1
            while pos < len(args) and not args[pos].startswith("--"):
                prompt += " "
                prompt += args[pos]
                pos += 1
            res[tag] = prompt
            continue

        func = prompt_tags.get(tag, None)
        assert func, f"unknown commandline option: {arg}"

        if tag in _OUTPATH_OPTION_KEYS and _is_outpath_override_disallowed(tag, p):
            raise OutpathOverrideRestricted(f"not possible to set '{tag}' because output directory overrides are restricted")

        val = args[pos + 1]
        if tag == "sampler_name":
            val = sd_samplers.samplers_map.get(val.lower(), None)

        res[tag] = func(val)

        pos += 2

    return res


def prompt_text(value) -> str:
    """The prompt list (the ``text-file`` widget's value: a string)."""

    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("expected text")
    return value


class PromptsFromTexts(scripts.Script):
    def title(self):
        return "Prompts from File or Textbox"

    def params(self, is_img2img):
        return ui.Column(
            ui.Toggle("checkbox_iterate", False, label="Iterate seed every line"),
            ui.Toggle("checkbox_iterate_batch", False, label="Use same random seed for all lines"),
            ui.Choice("prompt_position", ("start", "end"), "start", style="radio", label="Insert prompts at the"),
            # A text area that also loads a file of any type, as the old upload did (read in the browser as UTF-8, each line stripped)
            ui.Custom(
                "prompt_txt",
                "text-file",
                "",
                props={"lines": 2, "max_lines": 20},
                label="List of prompt inputs",
                validate=prompt_text,
            ),
        )

    def run(self, p, checkbox_iterate: bool, checkbox_iterate_batch: bool, prompt_position: str, prompt_txt: str):
        lines = [x for x in (x.strip() for x in prompt_txt.splitlines()) if x]

        p.do_not_save_grid = True

        job_count = 0
        jobs = []

        for line in lines:
            if "--" in line:
                try:
                    args = cmdargs(line, p=p)
                except OutpathOverrideRestricted:
                    errors.report(f'Rejected restricted line "{line}"', exc_info=True)
                    continue
                except Exception:
                    errors.report(f'Error parsing line "{line}"', exc_info=True)
                    args = {"prompt": line}
            else:
                args = {"prompt": line}

            job_count += args.get("n_iter", p.n_iter)

            jobs.append(args)

        print(f"Processing {len(lines)} lines in {job_count} jobs")
        if (checkbox_iterate or checkbox_iterate_batch) and p.seed == -1:
            fix_seed(p)

        state.job_count = job_count

        images = []
        image_meta = []
        all_prompts = []
        all_negative_prompts = []
        all_seeds = []
        all_subseeds = []
        infotexts = []
        for args in jobs:
            if state.interrupted or state.stopping_generation:
                break
            state.job = f"{state.job_no + 1} out of {state.job_count}"

            copy_p = copy.copy(p)
            copy_p.override_settings = dict(p.override_settings)
            for k, v in args.items():
                if k == "sd_model":
                    copy_p.override_settings["sd_model_checkpoint"] = v
                elif k == "styles" and isinstance(v, str):
                    copy_p.styles = [s.strip() for s in v.split(",") if s.strip()]
                elif k in _OUTPATH_OPTION_KEYS and _is_outpath_override_disallowed(k, p):
                    continue
                else:
                    setattr(copy_p, k, v)

            if args.get("prompt") and p.prompt:
                if prompt_position == "start":
                    copy_p.prompt = f'{args.get("prompt")} {p.prompt}'
                else:
                    copy_p.prompt = f'{p.prompt} {args.get("prompt")}'

            if args.get("negative_prompt") and p.negative_prompt:
                if prompt_position == "start":
                    copy_p.negative_prompt = f'{args.get("negative_prompt")} {p.negative_prompt}'
                else:
                    copy_p.negative_prompt = f'{p.negative_prompt} {args.get("negative_prompt")}'

            proc = process_images(copy_p)
            images += proc.images
            image_meta.extend(ensure_image_meta(proc))

            if checkbox_iterate:
                p.seed = p.seed + (p.batch_size * p.n_iter)

            all_prompts += proc.all_prompts
            all_negative_prompts += proc.all_negative_prompts
            all_seeds += proc.all_seeds
            all_subseeds += proc.all_subseeds
            infotexts += proc.infotexts

        info = infotexts[0] if infotexts else ""
        seed = all_seeds[0] if all_seeds else p.seed
        subseed = all_subseeds[0] if all_subseeds else p.subseed

        return Processed(p, images, seed, info, subseed=subseed, all_prompts=all_prompts, all_negative_prompts=all_negative_prompts, all_seeds=all_seeds, all_subseeds=all_subseeds, infotexts=infotexts, image_meta=image_meta)
