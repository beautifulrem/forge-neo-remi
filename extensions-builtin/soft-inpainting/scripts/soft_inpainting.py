from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

import modules.scripts as scripts
from modules.torch_utils import float64
from remi import ui


@dataclass
class SoftInpaintingSettings:
    mask_blend_power: float | str
    mask_blend_scale: float | str
    inpaint_detail_preservation: float | str
    composite_mask_influence: float | str
    composite_difference_threshold: float | str
    composite_difference_contrast: float | str

    def add_generation_params(self, dest: dict):
        dest[enabled_gen_param_label] = True
        dest[gen_param_labels.mask_blend_power] = self.mask_blend_power
        dest[gen_param_labels.mask_blend_scale] = self.mask_blend_scale
        dest[gen_param_labels.inpaint_detail_preservation] = self.inpaint_detail_preservation
        dest[gen_param_labels.composite_mask_influence] = self.composite_mask_influence
        dest[gen_param_labels.composite_difference_threshold] = self.composite_difference_threshold
        dest[gen_param_labels.composite_difference_contrast] = self.composite_difference_contrast


# region Methods


def processing_uses_inpainting(p: "StableDiffusionProcessing") -> bool:
    if getattr(p, "mask", None) is not None:
        return True
    if getattr(p, "image_mask", None) is not None:
        return True
    if getattr(p, "nmask", None) is not None:
        return True

    return False


def latent_blend(settings: "SoftInpaintingSettings", a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Interpolates two latent image representations according to the parameter `t`,
    where the interpolated vectors' magnitudes are also interpolated separately.
    The `detail_preservation` factor biases the magnitude interpolation towards
    the larger of the two magnitudes.
    """

    ndim = a.ndim

    if t.ndim == 3:
        t = t.unsqueeze(0)

    if ndim == 5 and t.ndim == 4:
        t = t.unsqueeze(2)

    one_minus_t = 1 - t

    image_interp = a * one_minus_t
    image_interp.add_(b * t)
    result_type = image_interp.dtype

    current_magnitude = torch.norm(image_interp, p=2, dim=1, keepdim=True).to(float64(image_interp)).add_(0.00001)

    a_magnitude = torch.norm(a, p=2, dim=1, keepdim=True).to(float64(a)).pow_(settings.inpaint_detail_preservation) * one_minus_t
    b_magnitude = torch.norm(b, p=2, dim=1, keepdim=True).to(float64(b)).pow_(settings.inpaint_detail_preservation) * t

    desired_magnitude = a_magnitude
    desired_magnitude.add_(b_magnitude).pow_(1 / settings.inpaint_detail_preservation)

    scale = desired_magnitude.div_(current_magnitude).to(result_type)
    image_interp.mul_(scale)

    return image_interp


def get_modified_nmask(settings: "SoftInpaintingSettings", nmask: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Converts a negative mask representing the transparency of the original latent vectors being overlaid
    to a mask that is scaled according to the denoising strength for this step.

    Where:
        0 = fully opaque, infinite density, fully masked
        1 = fully transparent, zero density, fully unmasked

    We bring this transparency to a power, as this allows one to simulate N number of blending operations
    where N can be any positive real value. Using this one can control the balance of influence between
    the denoiser and the original latents according to the sigma value.
    """
    return torch.pow(nmask, (sigma**settings.mask_blend_power) * settings.mask_blend_scale)


def apply_adaptive_masks(settings: "SoftInpaintingSettings", nmask: torch.Tensor, latent_orig: torch.Tensor, latent_processed: torch.Tensor, overlay_images: list[Image.Image], width: int, height: int, paste_to: tuple[int]) -> list[Image.Image]:
    from PIL import ImageFilter, ImageOps

    import modules.images as images
    import modules.processing as proc

    if nmask.ndim == 4:  # (B, C, H, W)
        latent_mask = nmask[:, 0].float()
    elif nmask.ndim == 5:  # (B, C, T, H, W)
        latent_mask = nmask[:, 0]
        latent_mask = latent_mask.mean(dim=1).float()

    # convert the original mask into a form we use to scale distances for thresholding
    mask_scalar = 1 - (torch.clamp(latent_mask, min=0, max=1) ** (settings.mask_blend_scale / 2))
    mask_scalar = 0.5 * (1 - settings.composite_mask_influence) + mask_scalar * settings.composite_mask_influence
    mask_scalar = mask_scalar / (1.00001 - mask_scalar)
    mask_scalar = mask_scalar.cpu().numpy()

    latent_diff = latent_processed - latent_orig

    if latent_diff.ndim == 4:
        latent_distance = torch.norm(latent_diff, p=2, dim=1)
    elif latent_diff.ndim == 5:
        latent_distance = torch.norm(latent_diff, p=2, dim=1)
        latent_distance = latent_distance.mean(dim=1)

    kernel, kernel_center = get_gaussian_kernel(stddev_radius=1.5, max_radius=2)

    masks_for_overlay = []

    for i, (distance_map, overlay_image) in enumerate(zip(latent_distance, overlay_images)):
        converted_mask = distance_map.float().cpu().numpy()
        converted_mask = weighted_histogram_filter(converted_mask, kernel, kernel_center, percentile_min=0.9, percentile_max=1, min_width=1)
        converted_mask = weighted_histogram_filter(converted_mask, kernel, kernel_center, percentile_min=0.25, percentile_max=0.75, min_width=1)

        # The distance at which opacity of original decreases to 50%
        if len(mask_scalar.shape) == 3:
            if mask_scalar.shape[0] > i:
                half_weighted_distance = settings.composite_difference_threshold * mask_scalar[i]
            else:
                half_weighted_distance = settings.composite_difference_threshold * mask_scalar[0]
        else:
            half_weighted_distance = settings.composite_difference_threshold * mask_scalar

        converted_mask = converted_mask / half_weighted_distance

        converted_mask = 1 / (1 + converted_mask**settings.composite_difference_contrast)
        converted_mask = smootherstep(converted_mask)
        converted_mask = 1 - converted_mask
        converted_mask = 255.0 * converted_mask
        converted_mask = converted_mask.astype(np.uint8)
        converted_mask = Image.fromarray(converted_mask)
        converted_mask = images.resize_image(2, converted_mask, width, height)
        converted_mask = proc.create_binary_mask(converted_mask, round=False)

        # Remove aliasing artifacts using a gaussian blur.
        converted_mask = converted_mask.filter(ImageFilter.GaussianBlur(radius=4))

        # Expand the mask to fit the whole image if needed.
        if paste_to is not None:
            converted_mask = proc.uncrop(converted_mask, (overlay_image.width, overlay_image.height), paste_to)

        masks_for_overlay.append(converted_mask)

        image_masked = Image.new("RGBa", (overlay_image.width, overlay_image.height))
        image_masked.paste(overlay_image.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(converted_mask.convert("L")))

        overlay_images[i] = image_masked.convert("RGBA")

    return masks_for_overlay


def apply_masks(settings: "SoftInpaintingSettings", nmask: torch.Tensor, overlay_images: list[Image.Image], width: int, height: int, paste_to: tuple[int]) -> list[Image.Image]:
    from PIL import ImageFilter, ImageOps

    import modules.images as images
    import modules.processing as proc

    if nmask.ndim == 4:
        converted_mask = nmask[0, 0].float()
    elif nmask.ndim == 5:  # (B, C, T, H, W)
        converted_mask = nmask[0, 0].mean(dim=0).float()

    converted_mask = torch.clamp(converted_mask, min=0, max=1).pow_(settings.mask_blend_scale / 2)
    converted_mask = 255.0 * converted_mask
    converted_mask = converted_mask.cpu().numpy().astype(np.uint8)
    converted_mask = Image.fromarray(converted_mask)
    converted_mask = images.resize_image(2, converted_mask, width, height)
    converted_mask = proc.create_binary_mask(converted_mask, round=False)

    # Remove aliasing artifacts using a gaussian blur.
    converted_mask = converted_mask.filter(ImageFilter.GaussianBlur(radius=4))

    masks_for_overlay = []

    for i, overlay_image in enumerate(overlay_images):
        # Expand the mask to fit the whole image if needed.
        overlay_mask = proc.uncrop(converted_mask, (overlay_image.width, overlay_image.height), paste_to) if paste_to is not None else converted_mask
        masks_for_overlay.append(overlay_mask)

        image_masked = Image.new("RGBa", (overlay_image.width, overlay_image.height))
        image_masked.paste(overlay_image.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(overlay_mask.convert("L")))

        overlay_images[i] = image_masked.convert("RGBA")

    return masks_for_overlay


def weighted_histogram_filter(img, kernel, kernel_center, percentile_min=0.0, percentile_max=1.0, min_width=1.0, n_jobs=-1):
    """Generalized weighted histogram filter (vectorized NumPy, chunked by rows)."""

    if isinstance(kernel_center, int):
        kc = np.array([kernel_center, kernel_center])
    elif len(kernel_center) == 1:
        kc = np.array([kernel_center[0], kernel_center[0]])
    else:
        kc = np.asarray(kernel_center)

    kh, kw = kernel.shape
    pad_top, pad_left = int(kc[0]), int(kc[1])
    pad_bottom, pad_right = kh - 1 - pad_top, kw - 1 - pad_left
    padded = np.pad(img, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant", constant_values=0)

    h, w = img.shape
    img_out = np.zeros_like(img)
    w_flat = np.asarray(kernel, dtype=np.float64).ravel()
    sum_weights = float(w_flat.sum())
    window_min = max(0.0, sum_weights * percentile_min)
    window_max = min(sum_weights, sum_weights * percentile_max)
    if window_max - window_min < min_width:
        center = (window_min + window_max) * 0.5
        window_min = max(0.0, center - min_width * 0.5)
        window_max = min(sum_weights, center + min_width * 0.5)

    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    row_chunk = max(1, min(h, 16384 // max(1, w)))
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        vals = windows[r0:r1].reshape(-1, kh * kw)
        order = np.argsort(vals, axis=1)
        sorted_vals = np.take_along_axis(vals, order, axis=1)
        cum_w = np.cumsum(w_flat[order], axis=1)
        prev_w = np.empty_like(cum_w)
        prev_w[:, 0] = 0.0
        prev_w[:, 1:] = cum_w[:, :-1]
        overlap = np.maximum(0.0, np.minimum(window_max, cum_w) - np.maximum(window_min, prev_w))
        denom = overlap.sum(axis=1)
        num = (sorted_vals * overlap).sum(axis=1)
        img_out[r0:r1] = np.where(denom > 0, num / np.where(denom > 0, denom, 1.0), 0.0).reshape(r1 - r0, w)
    return img_out


def smootherstep(x):
    """
    The smootherstep function, input should be clamped to 0-1 range.
    Turns a diagonal line (f(x) = x) into a sigmoid-like curve.
    """
    return x * x * x * (x * (6 * x - 15) + 10)


def get_gaussian_kernel(stddev_radius=1.0, max_radius=2):
    """
    Creates a Gaussian kernel with thresholded edges.

    Args:
        stddev_radius (float):
            Standard deviation of the gaussian kernel, in pixels.
        max_radius (int):
            The size of the filter kernel. The number of pixels is (max_radius*2+1) ** 2.
            The kernel is thresholded so that any values one pixel beyond this radius
            is weighted at 0.

    Returns:
        (nparray, nparray): A kernel array (shape: (N, N)), its center coordinate (shape: (2))
    """

    # Evaluates a 0-1 normalized gaussian function for a given square distance from the mean.
    def gaussian(sqr_mag):
        return math.exp(-sqr_mag / (stddev_radius * stddev_radius))

    # Helper function for converting a tuple to an array.
    def vec(x):
        return np.array(x)

    """
    Since a gaussian is unbounded, we need to limit ourselves
    to a finite range.
    We taper the ends off at the end of that range so they equal zero
    while preserving the maximum value of 1 at the mean.
    """
    zero_radius = max_radius + 1.0
    gauss_zero = gaussian(zero_radius * zero_radius)
    gauss_kernel_scale = 1 / (1 - gauss_zero)

    def gaussian_kernel_func(coordinate):
        x = coordinate[0] ** 2.0 + coordinate[1] ** 2.0
        x = gaussian(x)
        x -= gauss_zero
        x *= gauss_kernel_scale
        x = max(0.0, x)
        return x

    size = max_radius * 2 + 1
    kernel_center = max_radius
    kernel = np.zeros((size, size))

    for index in np.ndindex(kernel.shape):
        kernel[index] = gaussian_kernel_func(vec(index) - kernel_center)

    return kernel, kernel_center


# region Constants


default = SoftInpaintingSettings(1, 0.5, 4, 0, 0.5, 2)

enabled_ui_label = "Soft inpainting"
enabled_gen_param_label = "Soft inpainting enabled"

ui_labels = SoftInpaintingSettings(
    "Schedule bias",
    "Preservation strength",
    "Transition contrast boost",
    "Mask influence",
    "Difference threshold",
    "Difference contrast",
)

ui_info = SoftInpaintingSettings(
    "Shifts when preservation of original content occurs during denoising.",
    "How strongly partially masked content should be preserved.",
    "Amplifies the contrast that may be lost in partially masked regions.",
    "How strongly the original mask should bias the difference threshold.",
    "How much an image region can change before the original pixels are not blended in anymore.",
    "How sharp the transition should be between blended and not blended.",
)

gen_param_labels = SoftInpaintingSettings(
    "Soft inpainting schedule bias",
    "Soft inpainting preservation strength",
    "Soft inpainting transition contrast boost",
    "Soft inpainting mask influence",
    "Soft inpainting difference threshold",
    "Soft inpainting difference contrast",
)

INTRO_TEXT = "Soft inpainting allows you to **seamlessly blend original content with inpainted content** according to the mask opacity.\nHigh **Mask blur** values are recommended!"

# One Markdown block (one translation key) per entry
HELP_TEXTS = (
    f"""### {ui_labels.mask_blend_power}

The blending strength of original content is scaled proportionally with the decreasing noise level values at each step (sigmas).
This ensures that the influence of the denoiser and original content preservation is roughly balanced at each step.
This balance can be shifted using this parameter, controlling whether earlier or later steps have stronger preservation.

- **Below 1**: Stronger preservation near the end (with low sigma)
- **1**: Balanced (proportional to sigma)
- **Above 1**: Stronger preservation in the beginning (with high sigma)""",
    f"""### {ui_labels.mask_blend_scale}

Skews whether partially masked image regions should be more likely to preserve the original content or favor inpainted content.
This may need to be adjusted depending on the {ui_labels.mask_blend_power}, CFG Scale, prompt and Denoising strength.

- **Low values**: Favors generated content.
- **High values**: Favors original content.""",
    f"""### {ui_labels.inpaint_detail_preservation}

This parameter controls how the original latent vectors and denoised latent vectors are interpolated.
With higher values, the magnitude of the resulting blended vector will be closer to the maximum of the two interpolated vectors.
This can prevent the loss of contrast that occurs with linear interpolation.

- **Low values**: Softer blending, details may fade.
- **High values**: Stronger contrast, may over-saturate colors.""",
    """## Pixel Composite Settings

Masks are generated based on how much a part of the image changed after denoising.
These masks are used to blend the original and final images together.
If the difference is low, the original pixels are used instead of the pixels returned by the inpainting process.""",
    f"""### {ui_labels.composite_mask_influence}

This parameter controls how much the mask should bias this sensitivity to difference.

- **0**: Ignore the mask, only consider differences in image content.
- **1**: Follow the mask closely despite image content changes.""",
    f"""### {ui_labels.composite_difference_threshold}

This value represents the difference at which the original pixels will have less than 50% opacity.

- **Low values**: Two images patches must be almost the same in order to retain original pixels.
- **High values**: Two images patches can be very different and still retain original pixels.""",
    f"""### {ui_labels.composite_difference_contrast}

This value represents the contrast between the opacity of the original and inpainted content.

- **Low values**: The blend will be more gradual and have longer transitions, but may cause ghosting.
- **High values**: Ghosting will be less common, but transitions may be very sudden.""",
)


# region Script


class Script(scripts.ScriptBuiltinUI):
    def __init__(self):
        self.section = "inpaint"

    def title(self):
        return "Soft Inpainting"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False

    def params(self, is_img2img):
        if not is_img2img:
            return None

        def slider(field: str, minimum: float, maximum: float, step: float) -> ui.Slider:
            return ui.Slider(
                field,
                minimum,
                maximum,
                getattr(default, field),
                step,
                label=getattr(ui_labels, field),
                info=getattr(ui_info, field),
                infotext=getattr(gen_param_labels, field),
            )

        return ui.Section(
            enabled_ui_label,
            enable=ui.Toggle("enabled", False, label=enabled_ui_label, infotext=enabled_gen_param_label),
            children=[
                ui.Markdown(INTRO_TEXT),
                slider("mask_blend_power", 0, 8, 0.1),
                slider("mask_blend_scale", 0, 8, 0.05),
                slider("inpaint_detail_preservation", 1, 32, 0.5),
                ui.Markdown("### Pixel Composite Settings"),
                slider("composite_mask_influence", 0, 1, 0.05),
                slider("composite_difference_threshold", 0, 8, 0.25),
                slider("composite_difference_contrast", 0, 8, 0.25),
                ui.Group("Help", [ui.Markdown(text) for text in HELP_TEXTS], open=False),
            ],
        )

    def process(self, p, enabled, power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr):
        if not enabled:
            return

        if not processing_uses_inpainting(p):
            return

        # Shut off the rounding it normally does.
        p.mask_round = False

        settings = SoftInpaintingSettings(power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr)

        # p.extra_generation_params["Mask rounding"] = False
        settings.add_generation_params(p.extra_generation_params)

    def on_mask_blend(self, p, mba: scripts.MaskBlendArgs, enabled, power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr):
        if not enabled:
            return

        if not processing_uses_inpainting(p):
            return

        if mba.is_final_blend:
            mba.blended_latent = mba.current_latent
            return

        settings = SoftInpaintingSettings(power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr)

        # todo: Why is sigma 2D? Both values are the same.
        mba.blended_latent = latent_blend(settings, mba.init_latent, mba.current_latent, get_modified_nmask(settings, mba.nmask, mba.sigma[0]))

    def post_sample(self, p, ps: scripts.PostSampleArgs, enabled, power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr):
        if not enabled:
            return

        if not processing_uses_inpainting(p):
            return

        # Per job (on p): the script object is shared with ADetailer's inner runs, and a job that
        # has nothing to blend (an empty "Only masked" mask) must keep the host's overlay.
        p._soft_inpainting_overlay = None

        nmask = getattr(p, "nmask", None)
        if nmask is None:
            return

        from modules import images
        from modules.shared import opts

        settings = SoftInpaintingSettings(power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr)

        # since the original code puts holes in the existing overlay images,
        # we have to rebuild them.
        overlay_images = []
        for img in p.init_images:

            image = images.flatten(img, opts.img2img_background_color)

            if p.paste_to is None and p.resize_mode != 3:
                image = images.resize_image(p.resize_mode, image, p.width, p.height)

            overlay_images.append(image.convert("RGBA"))

        if len(p.init_images) == 1:
            overlay_images = overlay_images * p.batch_size

        if getattr(ps.samples, "already_decoded", False):
            masks_for_overlay = apply_masks(settings=settings, nmask=nmask, overlay_images=overlay_images, width=p.width, height=p.height, paste_to=p.paste_to)
        else:
            masks_for_overlay = apply_adaptive_masks(settings=settings, nmask=nmask, latent_orig=p.init_latent, latent_processed=ps.samples, overlay_images=overlay_images, width=p.width, height=p.height, paste_to=p.paste_to)

        p._soft_inpainting_overlay = (masks_for_overlay, overlay_images)

    def postprocess_maskoverlay(self, p, ppmo: scripts.PostProcessMaskOverlayArgs, enabled, power, scale, detail_preservation, mask_inf, dif_thresh, dif_contr):
        if not enabled:
            return

        if not processing_uses_inpainting(p):
            return

        overlay = getattr(p, "_soft_inpainting_overlay", None)
        if overlay is None:
            return

        masks_for_overlay, overlay_images = overlay
        ppmo.mask_for_overlay = masks_for_overlay[ppmo.index]
        ppmo.overlay_image = overlay_images[ppmo.index]
