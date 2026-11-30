"""FLUX.1 Tools (Remi): FLUX.1 Fill [dev], FLUX.1 Depth / Canny [dev] and the Depth / Canny LoRAs.

These are FLUX.1 [dev] transformers whose ``img_in`` takes extra latent channels next to the 16 noise
channels (black-forest-labs/flux ``sampling.prepare_fill`` / ``prepare_control``, diffusers
``FluxFillPipeline`` / ``FluxControlPipeline``, ComfyUI ``model_base.Flux.concat_cond``):

- Fill (``img_in`` 384 = 96 x 2 x 2): the VAE latent of the masked image (masked pixels set to 0 in
  [-1, 1]), then the pixel mask (1 = fill) folded 8 x 8 into 64 channels: 16 + 16 + 64.
- Depth / Canny (``img_in`` 128 = 32 x 2 x 2): the VAE latent of the control image: 16 + 16.
- The Depth / Canny LoRAs widen FLUX.1 [dev]'s ``img_in`` from 64 to 128 inputs (the BFL LoRA format
  with ``img_in.reshape_weight``), so the channel count is read from the LoRA patches, not the stored weight
  (a LoRA is merged at load time, or on the fly, after the control image is prepared).
"""

from __future__ import annotations

import torch

IMG_IN_KEY = "diffusion_model.img_in.weight"
FILL_CHANNELS = 80  # masked-image latent 16 + folded mask 64
CONTROL_CHANNELS = 16  # control-image latent
LATENT_CHANNELS = 16

# black-forest-labs model cards (diffusers examples): Fill and Canny guidance 30 / 50 steps, Depth 10 / 30
RECIPES = {
    "fill": ("FLUX.1 Fill", 30.0, 50),
    "canny": ("FLUX.1 Canny", 30.0, 50),
    "depth": ("FLUX.1 Depth", 10.0, 30),
}


def _patch_width(value) -> int:
    """Input width a LoRA / diff patch widens ``img_in`` to, or 0."""
    from modules_forge.packages.comfy.weight_adapter import LoRAAdapter

    if isinstance(value, LoRAAdapter):
        reshape = value.weights[5]
        return int(reshape[1]) if reshape is not None and len(reshape) > 1 else 0
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], str):  # ("diff", (tensor, {"pad_weight": True}))
        value = value[1]
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]) and value[0].ndim == 2:
        if len(value) > 1 and isinstance(value[1], dict) and value[1].get("pad_weight"):
            return int(value[0].shape[1])
    return 0


def img_in_width(unet_patcher) -> int:
    """``img_in``'s input width once the LoRA patches on ``unet_patcher`` are applied."""
    diffusion_model = unet_patcher.model.diffusion_model
    # a merged LoRA stays in the module until the next model load unpatches it: the stored weight is in
    # the backup the patcher's clones share (the previous generation's Depth LoRA is not this one's)
    backup = (getattr(unet_patcher, "backup", None) or {}).get(IMG_IN_KEY)
    width = int((backup.weight if backup is not None else diffusion_model.img_in.weight).shape[1])
    for patch in unet_patcher.patches.get(IMG_IN_KEY, ()):
        width = max(width, _patch_width(patch[1]))
    for wrapper in getattr(unet_patcher, "weight_wrapper_patches", {}).get(IMG_IN_KEY, ()):
        for patch in getattr(wrapper, "patch", ()):
            width = max(width, _patch_width(patch[1]))
    return width


def extra_channels(unet_patcher) -> int:
    """Latent channels the transformer takes after the noise: 0 (FLUX.1 [dev]), 16 (Depth / Canny,
    full model or LoRA) or 80 (Fill). 0 for a transformer without a plain ``img_in`` Linear (Nunchaku
    SVDQuant FLUX.1 runs on the same engine)."""
    diffusion_model = unet_patcher.model.diffusion_model
    weight = getattr(getattr(diffusion_model, "img_in", None), "weight", None)
    if weight is None or len(weight.shape) != 2 or not hasattr(diffusion_model, "patch_size") or not hasattr(diffusion_model, "out_channels"):
        return 0
    patch = int(diffusion_model.patch_size) ** 2
    return max(0, img_in_width(unet_patcher) // patch - int(diffusion_model.out_channels) // patch)


def fold_mask(mask: torch.Tensor, latent_hw: tuple[int, int]) -> torch.Tensor:
    """A pixel mask (B, 1|C, H, W; 1 = fill) at the latent's pixel size, folded 8 x 8 into 64 channels:
    ``b 1 (h 8) (w 8) -> b (8 8) h w``, the order of BFL's ``prepare_fill`` and ComfyUI's ``concat_cond``."""
    h, w = latent_hw
    mask = mask.float().mean(dim=1, keepdim=True)
    if mask.shape[-2:] != (h * 8, w * 8):
        mask = torch.nn.functional.interpolate(mask, size=(h * 8, w * 8), mode="bilinear", align_corners=False)
    b = mask.shape[0]
    return mask.view(b, h, 8, w, 8).permute(0, 2, 4, 1, 3).reshape(b, 64, h, w)


def fill_conditioning(encode, source: torch.Tensor, mask: torch.Tensor | None, latent: torch.Tensor) -> torch.Tensor:
    """FLUX.1 Fill's extra channels for ``latent`` (B, 16, h, w): ``encode`` (pixels in [-1, 1] -> scaled
    latent) of ``source`` with the masked area set to 0, then the folded mask. ``source`` is already masked
    (``inpainting_image_conditioning`` blends it by the "Inpainting conditioning mask strength")."""
    h, w = latent.shape[-2:]
    if mask is None:
        mask = source.new_ones(source.shape[0], 1, *source.shape[-2:])
    image = encode(source)
    if image.shape[-2:] != (h, w):
        image = torch.nn.functional.interpolate(image.float(), size=(h, w), mode="bilinear", align_corners=False)
    folded = fold_mask(mask.to(image.device), (h, w))
    image, folded = _batch(image, latent.shape[0]), _batch(folded, latent.shape[0])
    return torch.cat([image.to(latent), folded.to(latent)], dim=1)


def _batch(t: torch.Tensor, n: int) -> torch.Tensor:
    if t.shape[0] == n:
        return t
    reps = -(-n // t.shape[0])
    return t.repeat(reps, *([1] * (t.ndim - 1)))[:n]


def fit_condition(cond: torch.Tensor | None, x: torch.Tensor, channels: int, default) -> tuple[torch.Tensor, bool]:
    """``cond`` resized and repeated to ``x``'s rows and latent size when it has ``channels`` channels;
    otherwise ``default()`` (True as the second value: the default was used)."""
    if torch.is_tensor(cond) and cond.ndim == 4 and cond.shape[1] == channels:
        if cond.shape[-2:] != x.shape[-2:]:
            if channels == FILL_CHANNELS:  # the folded mask must stay binary-ish: resize image and mask apart
                image = torch.nn.functional.interpolate(cond[:, :LATENT_CHANNELS].float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
                mask = torch.nn.functional.interpolate(_unfold_mask(cond[:, LATENT_CHANNELS:].float()), size=(x.shape[-2] * 8, x.shape[-1] * 8), mode="bilinear", align_corners=False)
                cond = torch.cat([image, fold_mask(mask, tuple(x.shape[-2:]))], dim=1)
            else:
                cond = torch.nn.functional.interpolate(cond.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return _batch(cond, x.shape[0]).to(x), False
    return default(), True


def _unfold_mask(folded: torch.Tensor) -> torch.Tensor:
    b, _, h, w = folded.shape
    return folded.reshape(b, 8, 8, h, w).permute(0, 3, 1, 4, 2).reshape(b, 1, h * 8, w * 8)


def default_condition(x: torch.Tensor, channels: int, process_in) -> torch.Tensor:
    """No image given (ComfyUI's default): a zero latent through the latent scaling, then, for Fill, a
    full mask (the whole canvas is filled)."""
    image = process_in(torch.zeros(x.shape[0], LATENT_CHANNELS, *x.shape[-2:], device=x.device, dtype=torch.float32))
    if channels == FILL_CHANNELS:
        image = torch.cat([image, torch.ones(x.shape[0], 64, *x.shape[-2:], device=x.device, dtype=image.dtype)], dim=1)
    return image.to(x)


def tool_kind(channels: int, names: str = "") -> str | None:
    """ "fill", "canny", "depth", "control" (a control model whose names say neither) or None."""
    if channels == FILL_CHANNELS:
        return "fill"
    if channels == CONTROL_CHANNELS:
        names = names.lower()
        return "canny" if "canny" in names else "depth" if "depth" in names else "control"
    return None


def _names(p) -> str:
    parts = []
    info = getattr(getattr(p, "sd_model", None), "sd_checkpoint_info", None)
    parts.append(str(getattr(info, "filename", "") or getattr(info, "name", "") or ""))
    for params in (getattr(p, "extra_network_data", None) or {}).get("lora", []) or []:
        parts.extend(str(item) for item in getattr(params, "items", []) or [])
    return " ".join(parts)


def flux_tools_workflow_advice(p, *, opts=None) -> list:
    """Non-blocking advice for FLUX.1 Fill / Depth / Canny: the official Distilled CFG and steps, and
    Fill's denoising strength."""
    sd_model = getattr(p, "sd_model", None)
    channels_fn = getattr(sd_model, "flux_extra_channels", None)
    if not callable(channels_fn):
        return []
    try:
        kind = tool_kind(channels_fn(), _names(p))
    except Exception:  # noqa: BLE001 - advice never blocks a generation
        return []
    if kind is None:
        return []

    from remi.ui.sentence import Sentence

    advice: list = []
    cfg = getattr(p, "distilled_cfg_scale", None)
    if kind in RECIPES and isinstance(cfg, (int, float)):
        label, rec_cfg, rec_steps = RECIPES[kind]
        if abs(float(cfg) - rec_cfg) > rec_cfg / 2:
            advice.append(Sentence("{{label}} detected with Distilled CFG {{cfg}}: the official recipe is Distilled CFG {{rec_cfg}} with {{rec_steps}} steps.", label=label, cfg=cfg, rec_cfg=rec_cfg, rec_steps=rec_steps))
    elif kind == "control" and isinstance(cfg, (int, float)) and cfg < 5:
        advice.append(Sentence("FLUX.1 Depth / Canny detected with Distilled CFG {{cfg}}: the official recipe is 10 for Depth and 30 for Canny.", cfg=cfg))
    if kind == "fill" and getattr(p, "init_images", None) and isinstance(strength := getattr(p, "denoising_strength", None), (int, float)) and strength < 1.0:
        advice.append(Sentence("FLUX.1 Fill inpaints from noise: Denoising strength {{strength}} keeps part of the masked area; the official setting is 1.0.", strength=strength))
    return advice
