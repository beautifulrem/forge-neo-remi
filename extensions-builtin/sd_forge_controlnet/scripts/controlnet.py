import os.path
from typing import Optional

import cv2
import numpy as np
import torch
from lib_controlnet import external_code, flux_tools, global_state, unit_actions
from lib_controlnet.api import controlnet_api
from lib_controlnet.enums import HiResFixOption
from lib_controlnet.external_code import ControlNetUnit
from lib_controlnet.infotext import Infotext
from lib_controlnet.logging import logger
from lib_controlnet.unit_param import ControlNetUnitParam, catalog
from lib_controlnet.utils import (
    align_dim_latent,
    crop_and_resize_image,
    judge_image_type,
    prepare_mask,
    set_numpy_seed,
)
from PIL import Image
from tqdm import tqdm

import modules.scripts as scripts
import modules.util as util
from backend.nn.cnets.control_types import convert_control_type
from backend.nn.dit_control_patch import restore_init_image_reference
from modules import images, masking, script_callbacks, shared
from modules.processing import (
    StableDiffusionProcessing,
    StableDiffusionProcessingImg2Img,
    StableDiffusionProcessingTxt2Img,
    sRound,
)
from modules_forge.shared import try_load_supported_control_model
from modules_forge.supported_controlnet import ControlModelPatcher
from modules_forge.utils import HWC3, numpy_to_pytorch
from remi import ui
from remi.core.model_refresh import on_models_refresh

global_state.update_controlnet_filenames()

# the model refreshes (POST /api/v2/models/refresh, Networks "refresh all") rescan models/ControlNet too
on_models_refresh("controlnet", global_state.update_controlnet_filenames)


def unit_skipped_note(index: int, error: BaseException) -> ui.Sentence:
    """The job warning of a unit that did not run: its number (as the UI counts, from 1) and why
    (the error's own ``Sentence`` when it has one, so the UI translates it)."""

    reason = error.args[0] if error.args and isinstance(error.args[0], ui.Sentence) else (str(error) or type(error).__name__)
    return ui.Sentence("ControlNet unit {{unit}} did not run: {{reason}}", unit=index + 1, reason=reason)


def unit_count() -> int:
    """``control_net_unit_count`` (1-5; read when the layouts are built)."""

    try:
        return min(max(int(shared.opts.data.get("control_net_unit_count", 3)), 1), 5)
    except (TypeError, ValueError):
        return 3


class ControlNetCachedParameters:
    def __init__(self):
        self.preprocessor = None
        self.model = None
        self.control_cond = None
        self.control_cond_for_hr_fix = None
        self.control_mask = None
        self.control_mask_for_hr_fix = None
        self.from_init_image = False  # the unit had no image: it got the img2img image (and mask)


# The units that patched the text encoder for the prompts last encoded (see process_batch)
_text_patches: tuple = ()


class ControlNetForForgeOfficial(scripts.Script):
    sorting_priority = 10

    def title(self):
        return "ControlNet"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def params(self, is_img2img):
        """One ``controlnet-unit`` param per unit (each one processing
        argument, the ``ControlNetUnit`` the old ``gr.State`` held), then,
        in img2img, the ControlNet batch input directory."""

        count = self.units_built = unit_count()
        titles = [f"ControlNet Unit {i + 1}" for i in range(count)]
        paste = bool(shared.opts.data.get("control_net_sync_field_args", True))
        units = [ControlNetUnitParam(f"unit_{i}", i, is_img2img=is_img2img, tab_titles=titles, paste=paste, label="") for i in range(count)]
        batch_dir = None
        if is_img2img:
            batch_dir = ui.Text(
                "batch_input_dir",
                "",
                label="Controlnet input directory",
                placeholder="Leave empty to use input directory",
                info="Batch: the control image of each input image is the file of the same name in this directory (else the next file).",
                hidden=bool(shared.cmd_opts.hide_ui_dir_config),
                visible_if=ui.param("core.mode", eq="Batch"),
            )
        return ui.Section("ControlNet Integrated", ui.Tabs(*[ui.Tab(title, unit) for title, unit in zip(titles, units)]), batch_dir, open=False)

    def _unit(self, ctx: ui.ActionContext, values: dict):
        """``(index, canonical value)`` of the unit an action is for."""

        index = unit_actions.unit_index(ctx, unit_count())
        node = ControlNetUnitParam(f"unit_{index}", index, is_img2img=ctx.tab == "img2img", tab_titles=[])
        try:
            value = node.coerce(values.get(node.name, node.default), ui.Context())
        except ui.ParamError as error:
            raise ui.ValidationError([ui.ParamError(str(error), owner=ctx.owner or None, param=node.name)]) from None
        return index, value

    @ui.action("refresh_models")
    def refresh_models(self, ctx, values):
        global_state.update_controlnet_filenames()
        return {"__outputs__": {"catalog": catalog()}}

    @ui.action("preview", gpu=True)
    def preview(self, ctx, values):
        index, value = self._unit(ctx, values)
        return unit_actions.run_preview(ctx, index, value)

    @ui.action("render_pose")
    def render_pose(self, ctx, values):
        return unit_actions.render_pose(ctx, unit_actions.unit_index(ctx, unit_count()))

    @ui.action("region_canvas")
    def region_canvas(self, ctx, values):
        return unit_actions.make_region_canvas(ctx, unit_actions.unit_index(ctx, unit_count()))

    def split_args(self, args) -> tuple[list, str]:
        """``(units, batch input directory)`` of the script's arguments: one
        slot per unit (``ControlNetUnit``, or an API unit dict), then, in
        img2img, the directory. Extra arguments are ignored, as before."""

        count = getattr(self, "units_built", None) or unit_count()
        batch_dir = args[count] if len(args) > count and isinstance(args[count], str) else ""
        return list(args[:count]), batch_dir

    def get_enabled_units(self, args):
        # Parse dict from API calls; anything else in a unit slot is not a unit
        units = [ControlNetUnit.from_dict(unit) if isinstance(unit, dict) else unit for unit in self.split_args(args)[0] if isinstance(unit, (dict, ControlNetUnit))]
        enabled_units = [x for x in units if x.enabled]
        return enabled_units

    def processed_units(self, args):
        """The enabled units as process() checked them (defaults filled in), else parsed from args."""
        units = getattr(self, "current_units", None)
        return units if units is not None else self.get_enabled_units(args)

    def get_batch_input_dir(self, args) -> str:
        """The img2img "Controlnet input directory" argument; "" when absent,
        or when the WebUI hides directory settings (--hide-ui-dir-config:
        then no request may point ControlNet at a server directory)."""

        return "" if shared.cmd_opts.hide_ui_dir_config else self.split_args(args)[1]

    @staticmethod
    def try_crop_image_with_a1111_mask(p: StableDiffusionProcessing, unit: ControlNetUnit, input_image: np.ndarray, resize_mode: external_code.ResizeMode, preprocessor, *, _is_mask: bool = False) -> np.ndarray:
        a1111_mask_image: Optional[Image.Image] = getattr(p, "image_mask", None)
        is_only_masked_inpaint = issubclass(type(p), StableDiffusionProcessingImg2Img) and p.inpaint_full_res and a1111_mask_image is not None
        if preprocessor.corp_image_with_a1111_mask_when_in_img2img_inpaint_tab and is_only_masked_inpaint:
            logger.info(f"Cropping input {'mask' if _is_mask else 'image'} based on WebUI mask")
            input_image = [input_image[:, :, i] for i in range(input_image.shape[2])]
            input_image = [Image.fromarray(x) for x in input_image]

            mask = prepare_mask(a1111_mask_image, p)

            crop_region = masking.get_crop_region(np.array(mask), p.inpaint_full_res_padding)
            crop_region = masking.expand_crop_region(crop_region, p.width, p.height, mask.width, mask.height)

            input_image = [images.resize_image(resize_mode.int_value(), i, mask.width, mask.height) for i in input_image]

            input_image = [x.crop(crop_region) for x in input_image]
            input_image = [images.resize_image(external_code.ResizeMode.OUTER_FIT.int_value(), x, p.width, p.height) for x in input_image]

            input_image = [np.asarray(x)[:, :, 0] for x in input_image]
            input_image = np.stack(input_image, axis=2)
        return input_image

    def get_input_data(self, p, unit: ControlNetUnit, preprocessor, h, w):
        image_list = []
        resize_mode = external_code.resize_mode_from_value(unit.resize_mode)

        a1111_i2i_image = getattr(p, "init_images", [None])[0]
        a1111_i2i_mask = getattr(p, "image_mask", None)

        using_a1111_data = False

        if isinstance(unit.image, dict):  # backwards compatibility
            unit_image = unit.image.get("image", None)
            unit_mask_image = unit.image.get("mask", None)
        else:
            unit_image = unit.image
            unit_mask_image = unit.mask_image

        unit_image_fg = unit.image_fg[:, :, 3] if unit.image_fg is not None else None
        unit_mask_image_fg = unit.mask_image_fg[:, :, 3] if unit.mask_image_fg is not None else None

        image: np.ndarray = None

        # ---------------- BATCH DIR OVERRIDE ----------------
        batch_dir: os.PathLike = (getattr(self, "batch_input_dir", "") or "").strip()
        src_path: os.PathLike = (getattr(a1111_i2i_image, "filename", "") or "").strip()

        if batch_dir and os.path.isdir(batch_dir):
            matched_path: os.PathLike = None
            i = 0

            control_files = list(
                util.walk_files(
                    batch_dir,
                    allowed_extensions=(".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".avif"),
                )
            )

            if os.path.isfile(src_path):
                src_stem = os.path.splitext(os.path.basename(src_path))[0]
                for fp in control_files:
                    if os.path.splitext(os.path.basename(fp))[0] == src_stem:
                        matched_path = fp
                        break

            if not matched_path and control_files:
                if not hasattr(p, "_cnet_batch_dir_idx"):
                    p._cnet_batch_dir_idx = {}

                i = p._cnet_batch_dir_idx.pop(unit._idx, 0)
                p._cnet_batch_dir_idx[unit._idx] = i + 1

                matched_path = control_files[i % len(control_files)]

            if matched_path:
                try:
                    img = Image.open(matched_path)
                    image = HWC3(np.asarray(img))
                    logger.info(f"[Batch Dir] (unit={unit._idx}, idx={i}) {os.path.basename(src_path)} <- {os.path.basename(matched_path)}")
                    using_a1111_data = False
                except Exception as e:
                    logger.error(f'[Batch Dir] Failed to load "{matched_path}"\n{e}')
                    image = None

        # ---------------- Original Logics (if no batch dir) ----------------
        if image is None:
            if unit.use_preview_as_input and unit.generated_image is not None:
                image = unit.generated_image
            elif unit.image is None:
                resize_mode = external_code.resize_mode_from_value(p.resize_mode)
                image = HWC3(np.asarray(a1111_i2i_image))
                using_a1111_data = True
            elif unit_image_fg is not None and (unit_image < 5).all() and (unit_image_fg > 5).any():  # an all-black image without a foreground raised
                image = unit_image_fg
            else:
                image = unit_image

        if not isinstance(image, np.ndarray):
            raise ValueError("controlnet is enabled but no input image is given")

        image = HWC3(image)

        if using_a1111_data:
            mask = HWC3(np.asarray(a1111_i2i_mask)) if a1111_i2i_mask is not None else None
        elif unit_mask_image_fg is not None and (unit_mask_image_fg > 5).any():
            mask = unit_mask_image_fg
        elif unit_mask_image is not None and (unit_mask_image > 5).any():
            mask = unit_mask_image
        elif unit_image_fg is not None and (unit_image_fg > 5).any():
            mask = unit_image_fg
        else:
            mask = None

        image = self.try_crop_image_with_a1111_mask(p, unit, image, resize_mode, preprocessor)

        if mask is not None:
            mask = cv2.resize(HWC3(mask), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = self.try_crop_image_with_a1111_mask(p, unit, mask, resize_mode, preprocessor, _is_mask=True)

        image_list = [[image, mask]]
        self._input_from_init = using_a1111_data

        if resize_mode == external_code.ResizeMode.OUTER_FIT and preprocessor.expand_mask_when_resize_and_fill:
            new_image_list = []
            for input_image, input_mask in image_list:
                if input_mask is None:
                    input_mask = np.zeros_like(input_image)
                input_mask = crop_and_resize_image(
                    input_mask,
                    external_code.ResizeMode.OUTER_FIT,
                    h,
                    w,
                    fill_border_with_255=True,
                )
                input_image = crop_and_resize_image(
                    input_image,
                    external_code.ResizeMode.OUTER_FIT,
                    h,
                    w,
                    fill_border_with_255=False,
                )
                new_image_list.append((input_image, input_mask))
            image_list = new_image_list

        return image_list, resize_mode

    @staticmethod
    def get_target_dimensions(p: StableDiffusionProcessing) -> tuple[int, int, int, int]:
        """Returns (h, w, hr_h, hr_w)."""
        h = align_dim_latent(p.height)
        w = align_dim_latent(p.width)

        high_res_fix = isinstance(p, StableDiffusionProcessingTxt2Img) and getattr(p, "enable_hr", False)
        if high_res_fix:
            if p.hr_resize_x == 0 and p.hr_resize_y == 0:
                hr_y = int(p.height * p.hr_scale)
                hr_x = int(p.width * p.hr_scale)
            else:
                # the size the hires pass upscales to (calculate_target_resolution): a side left at 0
                # follows the first pass's aspect ratio, both are snapped to the resolution step
                if p.hr_resize_y == 0:
                    hr_x = p.hr_resize_x
                    hr_y = p.hr_resize_x * (p.height / p.width)
                elif p.hr_resize_x == 0:
                    hr_x = p.hr_resize_y * (p.width / p.height)
                    hr_y = p.hr_resize_y
                else:
                    hr_y, hr_x = p.hr_resize_y, p.hr_resize_x
                hr_y, hr_x = sRound(hr_y), sRound(hr_x)
            hr_y = align_dim_latent(hr_y)
            hr_x = align_dim_latent(hr_x)
        else:
            hr_y = h
            hr_x = w

        return h, w, hr_y, hr_x

    @torch.no_grad()
    def process_unit_after_click_generate(self, p: StableDiffusionProcessing, unit: ControlNetUnit, params: ControlNetCachedParameters, *args, **kwargs):

        h, w, hr_y, hr_x = self.get_target_dimensions(p)

        has_high_res_fix = isinstance(p, StableDiffusionProcessingTxt2Img) and getattr(p, "enable_hr", False)

        if unit.use_preview_as_input:
            unit.module = "None"

        preprocessor = global_state.get_preprocessor(unit.module)

        input_list, resize_mode = self.get_input_data(p, unit, preprocessor, h, w)
        params.from_init_image = bool(getattr(self, "_input_from_init", False))
        preprocessor_outputs = []
        control_masks = []
        preprocessor_output_is_image = False
        preprocessor_output = None

        for input_image, input_mask in tqdm(input_list, disable=(len(input_list) < 2)):
            if unit.pixel_perfect:
                unit.processor_res = external_code.pixel_perfect_resolution(
                    input_image,
                    target_H=h,
                    target_W=w,
                    resize_mode=resize_mode,
                )

            seed = set_numpy_seed(p)
            logger.debug(f"Use numpy seed {seed}.")
            logger.info(f"Using preprocessor: {unit.module}")
            logger.info(f"preprocessor resolution = {unit.processor_res}")

            preprocessor_output = preprocessor(
                input_image=input_image,
                input_mask=input_mask,
                resolution=unit.processor_res,
                slider_1=unit.threshold_a,
                slider_2=unit.threshold_b,
            )

            preprocessor_outputs.append(preprocessor_output)

            preprocessor_output_is_image = judge_image_type(preprocessor_output)

            if input_mask is not None:
                control_masks.append(input_mask)

            if len(input_list) > 1 and not preprocessor_output_is_image:
                logger.info("Batch wise input only support controlnet, control-lora, and t2i adapters!")
                break

        if has_high_res_fix:
            hr_option = HiResFixOption.from_value(unit.hr_option)
        else:
            hr_option = HiResFixOption.BOTH

        alignment_indices = [i % len(preprocessor_outputs) for i in range(p.batch_size)]

        def attach_extra_result_image(img: np.ndarray, is_high_res: bool = False):
            if (is_high_res and not hr_option.high_res_enabled) or (not is_high_res and not hr_option.low_res_enabled) or not unit.save_detected_map:
                return

            if not shared.opts.data.get("control_net_no_detectmap", False):
                p.extra_result_images.append(img)

            if not shared.opts.data.get("control_net_detectmap_autosaving", False):
                return

            if (module := unit.module) == "None":
                return

            detectmap_dir = os.path.join(shared.opts.data.get("control_net_detectedmap_dir", ""), module)
            if not os.path.isabs(detectmap_dir):
                detectmap_dir = os.path.join(p.outpath_samples, detectmap_dir)

            os.makedirs(detectmap_dir, exist_ok=True)
            img = Image.fromarray(np.ascontiguousarray(img.clip(0, 255).astype(np.uint8)).copy())
            images.save_image(img, detectmap_dir, module)

        if preprocessor_output_is_image:
            params.control_cond = []
            params.control_cond_for_hr_fix = []

            for preprocessor_output in preprocessor_outputs:
                control_cond = crop_and_resize_image(preprocessor_output, resize_mode, h, w)
                attach_extra_result_image(external_code.visualize_inpaint_mask(control_cond))
                params.control_cond.append(numpy_to_pytorch(control_cond).movedim(-1, 1))

            params.control_cond = torch.cat(params.control_cond, dim=0)[alignment_indices].contiguous()

            if has_high_res_fix:
                for preprocessor_output in preprocessor_outputs:
                    control_cond_for_hr_fix = crop_and_resize_image(preprocessor_output, resize_mode, hr_y, hr_x)
                    attach_extra_result_image(external_code.visualize_inpaint_mask(control_cond_for_hr_fix), is_high_res=True)
                    params.control_cond_for_hr_fix.append(numpy_to_pytorch(control_cond_for_hr_fix).movedim(-1, 1))
                params.control_cond_for_hr_fix = torch.cat(params.control_cond_for_hr_fix, dim=0)[alignment_indices].contiguous()
            else:
                params.control_cond_for_hr_fix = params.control_cond
        else:
            params.control_cond = preprocessor_output
            params.control_cond_for_hr_fix = preprocessor_output
            attach_extra_result_image(input_image)

        if len(control_masks) > 0:
            params.control_mask = []
            params.control_mask_for_hr_fix = []

            for input_mask in control_masks:
                fill_border = preprocessor.fill_mask_with_one_when_resize_and_fill
                control_mask = crop_and_resize_image(input_mask, resize_mode, h, w, fill_border)
                attach_extra_result_image(control_mask)
                control_mask = numpy_to_pytorch(control_mask).movedim(-1, 1)[:, :1]
                params.control_mask.append(control_mask)

                if has_high_res_fix:
                    control_mask_for_hr_fix = crop_and_resize_image(input_mask, resize_mode, hr_y, hr_x, fill_border)
                    attach_extra_result_image(control_mask_for_hr_fix, is_high_res=True)
                    control_mask_for_hr_fix = numpy_to_pytorch(control_mask_for_hr_fix).movedim(-1, 1)[:, :1]
                    params.control_mask_for_hr_fix.append(control_mask_for_hr_fix)

            params.control_mask = torch.cat(params.control_mask, dim=0)[alignment_indices].contiguous()
            if has_high_res_fix:
                params.control_mask_for_hr_fix = torch.cat(params.control_mask_for_hr_fix, dim=0)[alignment_indices].contiguous()
            else:
                params.control_mask_for_hr_fix = params.control_mask

        if preprocessor.do_not_need_model:
            model_filename = "Not Needed"
            params.model = ControlModelPatcher()
        elif unit.model == "None" and flux_tools.takes_control_unit(p.sd_model):  # Remi: FLUX.1 Depth / Canny take the image itself
            model_filename = flux_tools.MODEL_LABEL
            params.model = flux_tools.FluxConcatControlPatcher()
        else:
            if unit.model == "None":
                raise ValueError(ui.Sentence("select a ControlNet model"))
            model_filename = global_state.get_controlnet_filename(unit.model)
            model = try_load_supported_control_model(model_filename)
            if model is None:
                logger.error(f"Failed to load Control Model: {model_filename}")
                raise ValueError(ui.Sentence("ControlNet model {{model}} is not a control model ControlNet can run", model=repr(unit.model)))
            if global_state.model_is_anima() != model.anima_compatible:
                if global_state.model_is_anima():
                    raise ValueError(ui.Sentence("ControlNet model {{model}} does not fit the loaded checkpoint: Anima takes ControlNet-LLLite or control-LoRA models made for Anima", model=repr(unit.model)))
                raise ValueError(ui.Sentence("ControlNet model {{model}} does not fit the loaded checkpoint: it is made for Anima", model=repr(unit.model)))
            params.model = model

        params.preprocessor = preprocessor

        params.preprocessor.process_after_running_preprocessors(process=p, params=params, **kwargs)
        params.model.process_after_running_preprocessors(process=p, params=params, **kwargs)

        logger.info(f"Current ControlNet {type(params.model).__name__}: {model_filename}")

    @torch.no_grad()
    def process_unit_before_every_sampling(self, p: StableDiffusionProcessing, unit: ControlNetUnit, params: ControlNetCachedParameters, *args, **kwargs):

        is_hr_pass = getattr(p, "is_hr_pass", False)

        has_high_res_fix = isinstance(p, StableDiffusionProcessingTxt2Img) and getattr(p, "enable_hr", False)

        if has_high_res_fix:
            hr_option = HiResFixOption.from_value(unit.hr_option)
        else:
            hr_option = HiResFixOption.BOTH

        if has_high_res_fix and is_hr_pass and (not hr_option.high_res_enabled):
            logger.info("ControlNet Skipped High-res pass.")
            return

        if has_high_res_fix and (not is_hr_pass) and (not hr_option.low_res_enabled):
            logger.info("ControlNet Skipped Low-res pass.")
            return

        if params.model is None:
            return

        if is_hr_pass:
            cond = params.control_cond_for_hr_fix
            mask = params.control_mask_for_hr_fix
        else:
            cond = params.control_cond
            mask = params.control_mask

        kwargs.update(
            dict(
                unit=unit,
                params=params,
                cond_original=cond.clone() if isinstance(cond, torch.Tensor) else cond,
                mask_original=mask.clone() if isinstance(mask, torch.Tensor) else mask,
            )
        )

        params.model.strength = float(unit.weight)
        params.model.start_percent = float(unit.guidance_start)
        params.model.end_percent = float(unit.guidance_end)
        params.model.positive_advanced_weighting = None
        params.model.negative_advanced_weighting = None
        params.model.advanced_frame_weighting = None
        params.model.advanced_sigma_weighting = None

        soft_weighting = {"input": [0.09941396206337118, 0.12050177219802567, 0.14606275417942507, 0.17704576264172736, 0.214600924414215, 0.26012233262329093, 0.3152997971191405, 0.3821815722656249, 0.4632503906249999, 0.561515625, 0.6806249999999999, 0.825], "middle": [0.561515625] if p.sd_model.is_sdxl else [1.0], "output": [0.09941396206337118, 0.12050177219802567, 0.14606275417942507, 0.17704576264172736, 0.214600924414215, 0.26012233262329093, 0.3152997971191405, 0.3821815722656249, 0.4632503906249999, 0.561515625, 0.6806249999999999, 0.825]}

        zero_weighting = {"input": [0.0] * 12, "middle": [0.0], "output": [0.0] * 12}

        if unit.control_mode == external_code.ControlMode.CONTROL.value:
            params.model.positive_advanced_weighting = soft_weighting.copy()
            params.model.negative_advanced_weighting = zero_weighting.copy()

        if unit.control_mode == external_code.ControlMode.PROMPT.value:
            params.model.positive_advanced_weighting = soft_weighting.copy()
            params.model.negative_advanced_weighting = soft_weighting.copy()

        if is_hr_pass and params.preprocessor.use_soft_projection_in_hr_fix:
            params.model.positive_advanced_weighting = soft_weighting.copy()
            params.model.negative_advanced_weighting = soft_weighting.copy()

        cond, mask = params.preprocessor.process_before_every_sampling(p, cond, mask, *args, **kwargs)

        params.model.advanced_mask_weighting = mask

        params.model.process_before_every_sampling(p, cond, mask, *args, **kwargs, control_type=convert_control_type(unit.type_filter))

        logger.info(f"ControlNet Method {params.preprocessor.name} patched.")
        return

    @staticmethod
    def bound_check_params(unit: ControlNetUnit) -> None:
        """
        Checks and corrects negative parameters in ControlNetUnit 'unit'.
        Parameters 'processor_res', 'threshold_a', 'threshold_b' are reset to
        their default values if negative.

        Args:
            unit (ControlNetUnit): The ControlNetUnit instance to check.
        """
        preprocessor = global_state.get_preprocessor(unit.module)

        if unit.processor_res < 0:
            unit.processor_res = int(preprocessor.slider_resolution.slider_kwargs.get("value", 512))

        # the slider's own default, not truncated: reference_only's Style Fidelity is 0.5
        if unit.threshold_a < 0:
            unit.threshold_a = preprocessor.slider_1.slider_kwargs.get("value", 1.0)

        if unit.threshold_b < 0:
            unit.threshold_b = preprocessor.slider_2.slider_kwargs.get("value", 1.0)

        return

    @torch.no_grad()
    def process_unit_after_every_sampling(self, p: StableDiffusionProcessing, unit: ControlNetUnit, params: ControlNetCachedParameters, *args, **kwargs):
        if params.preprocessor is not None:
            params.preprocessor.process_after_every_sampling(p, params, *args, **kwargs)
        if params.model is not None:
            params.model.process_after_every_sampling(p, params, *args, **kwargs)

    @torch.no_grad()
    def process(self, p, *args, **kwargs):
        restore_init_image_reference(getattr(p, "sd_model", None))
        if getattr(p, "control_net_disabled", False):
            return

        self.current_params = {}
        self.batch_input_dir = self.get_batch_input_dir(args) if isinstance(p, StableDiffusionProcessingImg2Img) else ""
        enabled_units = self.get_enabled_units(args)
        Infotext.write_infotext(enabled_units, p)
        # The later hooks read these units, not a fresh parse of args: a unit sent as a dict (the
        # API) is parsed anew on every get_enabled_units call, which drops what bound_check_params
        # filled in (-1 thresholds reached tile_colorfix and reference_only as -1).
        self.current_units = enabled_units
        for i, unit in enumerate(enabled_units):
            unit._idx = i
            params = ControlNetCachedParameters()
            try:
                self.bound_check_params(unit)
                self.process_unit_after_click_generate(p, unit, params, *args, **kwargs)
            except Exception as error:  # noqa: BLE001 - one unit's error skips that unit, said in the job
                # Upstream let it reach modules/scripts.py, which logs a script's process() error to the
                # console only: every later unit was dropped and the job "completed" without control.
                logger.exception(f"ControlNet unit {i + 1} did not run")
                if callable(comment := getattr(p, "comment", None)):
                    comment(unit_skipped_note(i, error))
                if (release := getattr(params.preprocessor, "release", None)) is not None:
                    release()  # a reference preprocessor set up before the error
                params.model = None
                params.preprocessor = None
            self.current_params[i] = params
            if params.model is None:  # it does not run: no infotext entry
                p.extra_generation_params.pop(Infotext.unit_prefix(i), None)
        if getattr(getattr(p, "sd_model", None), "init_image_reference_off", False) and callable(comment := getattr(p, "comment", None)):
            comment(ui.Sentence("Qwen-Image-2.1: the img2img image is not an edit reference while a Fun ControlNet-Union unit runs"))

    @torch.no_grad()
    def process_batch(self, p, *args, **kwargs):
        """Before the prompts are encoded: units whose model changes the text side patch it. The
        prompt cache does not see that, so it is cleared whenever the set of such units changes."""
        global _text_patches
        patched = []
        if not getattr(p, "control_net_disabled", False):
            for i, unit in enumerate(self.processed_units(args)):
                params = (getattr(self, "current_params", None) or {}).get(i)
                if params is not None and params.model is not None:
                    params.model.strength = float(unit.weight)  # set here too: the text side reads it before sampling
                if params is not None and params.model is not None and params.model.process_before_conditioning(p):
                    patched.append(unit.model)
        if tuple(patched) != _text_patches:
            _text_patches = tuple(patched)
            p.clear_prompt_cache()

    @torch.no_grad()
    def process_before_every_sampling(self, p, *args, **kwargs):
        if getattr(p, "control_net_disabled", False):
            return

        current_params = getattr(self, "current_params", None) or {}
        for i, unit in enumerate(self.processed_units(args)):
            if (params := current_params.get(i)) is None or params.model is None:
                continue
            objects = getattr(getattr(p, "sd_model", None), "forge_objects", None)
            unet = getattr(objects, "unet", None)
            try:
                self.process_unit_before_every_sampling(p, unit, params, *args, **kwargs)
            except Exception as error:  # noqa: BLE001 - as in process(): that unit is skipped, said in the job
                # Upstream let it reach modules/scripts.py, which logs it to the console only: the job
                # "completed" without this unit's control and without a word (Qwen-Image-2.1 inpaint_only).
                logger.exception(f"ControlNet unit {i + 1} did not run")
                if objects is not None and unet is not None:
                    objects.unet = unet  # a preprocessor may have swapped in its patched clone before raising
                params.model.process_after_every_sampling(p, params)  # detach what it attached (idempotent)
                if (release := getattr(params.preprocessor, "release", None)) is not None:
                    release()
                current_params[i] = None
                p.extra_generation_params.pop(Infotext.unit_prefix(i), None)
                if callable(comment := getattr(p, "comment", None)):
                    comment(unit_skipped_note(i, error))

    @torch.no_grad()
    def postprocess_batch_list(self, p, pp, *args, **kwargs):
        if getattr(p, "control_net_disabled", False):
            return

        current_params = getattr(self, "current_params", None) or {}
        for i, unit in enumerate(self.processed_units(args)):
            if (params := current_params.get(i)) is None:
                continue
            try:
                self.process_unit_after_every_sampling(p, unit, params, pp, *args, **kwargs)
            except Exception as error:  # noqa: BLE001 - the images stay as sampled; the job says so
                logger.exception(f"ControlNet unit {i + 1} failed after sampling")
                if params.model is not None:
                    params.model.process_after_every_sampling(p, params)
                if callable(comment := getattr(p, "comment", None)):
                    reason = error.args[0] if error.args and isinstance(error.args[0], ui.Sentence) else (str(error) or type(error).__name__)
                    comment(ui.Sentence("ControlNet unit {{unit}} failed after sampling: {{reason}}", unit=i + 1, reason=reason))

    def postprocess(self, p, processed, *args):
        if getattr(p, "control_net_disabled", False):
            return
        self.current_params = {}
        self.current_units = None
        restore_init_image_reference(getattr(p, "sd_model", None))

    def cleanup(self, p, *args, **kwargs):
        restore_init_image_reference(getattr(p, "sd_model", None))
        if getattr(p, "control_net_disabled", False):
            return
        # A generation that raised never reached postprocess_batch_list: a model that patched the
        # model's own modules (Anima ControlNet-LLLite) would keep its control in every later
        # generation. The models' after-sampling hook undoes it and is idempotent.
        # A reference preprocessor's recordings (GPU tensors) are released the same way.
        for params in (getattr(self, "current_params", None) or {}).values():
            if params is None:  # a unit skipped while sampling (process_before_every_sampling)
                continue
            if params.model is not None:
                params.model.process_after_every_sampling(p, params)
            if (release := getattr(params.preprocessor, "release", None)) is not None:
                release()
        self.current_params = {}
        self.current_units = None


def on_ui_settings():
    section = ("control_net", "ControlNet")
    category_id = "sd"

    shared.opts.add_option(
        "control_net_models_path",
        shared.OptionInfo(
            "",
            "Extra Path to look for ControlNet Models",
            section=section,
            category_id=category_id,
        ).info("e.g. training output directory"),
    )
    shared.opts.add_option(
        "control_net_unit_count",
        shared.OptionInfo(
            3,
            "Number of ControlNet Units",
            ui.Slider,
            {"minimum": 1, "maximum": 5, "step": 1},
            section=section,
            category_id=category_id,
        ).needs_reload_ui(),
    )
    shared.opts.add_option(
        "control_net_model_cache_size",
        shared.OptionInfo(
            1,
            "Number of Models to Cache in Memory",
            ui.Slider,
            {"minimum": 0, "maximum": 10, "step": 1},
            section=section,
            category_id=category_id,
        ).needs_reload_ui(),
    )
    shared.opts.add_option(
        "control_net_sync_field_args",
        shared.OptionInfo(
            True,
            "Read ControlNet parameters from Infotext",
            section=section,
            category_id=category_id,
        ).needs_reload_ui(),
    )
    shared.opts.add_option(
        "control_net_no_detectmap",
        shared.OptionInfo(
            False,
            "Do not append DetectMap to output Gallery",
            section=section,
            category_id=category_id,
        ),
    )

    shared.opts.add_option(
        "control_net_detectmap_autosaving",
        shared.OptionInfo(
            False,
            "Save DetectMap to disk",
            section=section,
            category_id=category_id,
        ),
    )

    shared.opts.add_option(
        "control_net_detectedmap_dir",
        shared.OptionInfo(
            "detected_maps",
            "Directory to save DetectMap",
            section=section,
            category_id=category_id,
        ),
    )


script_callbacks.on_ui_settings(on_ui_settings)

if shared.cmd_opts.api:
    script_callbacks.on_app_started(controlnet_api)
