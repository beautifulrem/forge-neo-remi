# 1st Edit by. https://github.com/shiimizu/ComfyUI-TiledDiffusion
# 2nd Edit by. Forge Official
# 3rd Edit by. Haoming02
# - Based on: https://github.com/pkuliyi2015/multidiffusion-upscaler-for-automatic1111

from typing import Final, Optional, Union

import numpy as np
import torch
from numpy import exp, pi, sqrt
from torch import Tensor

from backend import memory_management
from backend.args import dynamic_args
from backend.misc.image_resize import adaptive_resize
from backend.patcher.base import ModelPatcher
from backend.patcher.controlnet import ControlNet, T2IAdapter

_dev: Final[torch.device] = memory_management.get_torch_device()

opt_f: Optional[int] = None


class BBox:

    def __init__(self, x: int, y: int, w: int, h: int):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.box = [x, y, x + w, y + h]
        self.slicer = slice(None), slice(None), slice(y, y + h), slice(x, x + w)

    def __getitem__(self, idx: int) -> int:
        return self.box[idx]


def ceildiv(big, small):
    return -(big // -small)


def split_bboxes(w: int, h: int, tile_w: int, tile_h: int, overlap: int = 16, init_weight: Union[Tensor, float] = 1.0) -> tuple[list[BBox], Tensor]:
    cols = ceildiv((w - overlap), (tile_w - overlap))
    rows = ceildiv((h - overlap), (tile_h - overlap))
    dx = (w - tile_w) / (cols - 1) if cols > 1 else 0
    dy = (h - tile_h) / (rows - 1) if rows > 1 else 0

    bbox_list: list[BBox] = []
    weight = torch.zeros((1, 1, h, w), device=_dev, dtype=torch.float32)
    for row in range(rows):
        # the last row and column end on the edge: int() of a fractional step can stop one short
        y = h - tile_h if row == rows - 1 else min(int(row * dy), h - tile_h)
        for col in range(cols):
            x = w - tile_w if col == cols - 1 else min(int(col * dx), w - tile_w)

            bbox = BBox(x, y, tile_w, tile_h)
            bbox_list.append(bbox)
            weight[bbox.slicer] += init_weight

    return bbox_list, weight


class AbstractDiffusion:
    def __init__(self):
        self.method = self.__class__.__name__
        self.w: int = 0
        self.h: int = 0
        self.tile_width: int = None
        self.tile_height: int = None
        self.tile_overlap: int = None
        self.tile_batch_size: int = None
        self.x_buffer: Tensor = None
        self.enable_grid_bbox: bool = False
        self.tile_w: int = None
        self.tile_h: int = None
        self.tile_bs: int = None
        self.num_tiles: int = None
        self.num_batches: int = None
        self.batched_bboxes: list[list[BBox]] = []
        self.control_params: dict[tuple, list[list[Tensor]]] = {}
        self.draw_background: bool = True
        self.weights = None
        self.previous_wrapper = None
        self.opt_f: Optional[int] = None

    def _scale_factor(self) -> int:
        if isinstance(self.opt_f, int) and not isinstance(self.opt_f, bool) and self.opt_f > 0:
            return self.opt_f
        if isinstance(opt_f, int) and not isinstance(opt_f, bool) and opt_f > 0:
            return opt_f
        return 8

    def repeat_tensor(self, x: Tensor, n: int, concat=False, concat_to=0) -> Tensor:
        if n == 1:
            return x
        B = x.shape[0]
        r_dims = len(x.shape) - 1
        if B == 1:
            shape = [n] + [-1] * r_dims
            return x.expand(shape)
        else:
            if concat:
                return torch.cat([x for _ in range(n)], dim=0)[:concat_to]
            shape = [n] + [1] * r_dims
            return x.repeat(shape)

    def reset_buffer(self, x_in: Tensor):
        if self.x_buffer is None or self.x_buffer.shape != x_in.shape:
            self.x_buffer = torch.zeros_like(x_in, device=x_in.device, dtype=x_in.dtype)
        else:
            self.x_buffer.zero_()

    def init_grid_bbox(self, tile_w: int, tile_h: int, overlap: int, tile_bs: int):
        self.weights = torch.zeros((1, 1, self.h, self.w), device=_dev, dtype=torch.float32)
        self.enable_grid_bbox = True

        self.tile_w = min(tile_w, self.w)
        self.tile_h = min(tile_h, self.h)
        # against the tiles as clamped to the image, or an overlap as large as a smaller image is a step of 0
        overlap = max(0, min(overlap, min(self.tile_w, self.tile_h) - 4))
        bboxes, weights = split_bboxes(self.w, self.h, self.tile_w, self.tile_h, overlap, self.get_tile_weights())
        self.weights += weights
        self.num_tiles = len(bboxes)
        self.num_batches = ceildiv(self.num_tiles, tile_bs)
        self.tile_bs = ceildiv(len(bboxes), self.num_batches)
        self.batched_bboxes = [bboxes[i * self.tile_bs : (i + 1) * self.tile_bs] for i in range(self.num_batches)]

    def get_tile_weights(self) -> Union[Tensor, float]:
        return 1.0

    def init_done(self):
        self.total_bboxes = self.num_batches if self.enable_grid_bbox else 0
        assert self.total_bboxes > 0, "Nothing to paint! No background to draw."

    def process_controlnet(self, x_shape: torch.Size, x_dtype: torch.dtype, c_in: dict, cond_or_uncond: list[int], bboxes: list[BBox], batch_size: int, batch_id: int):
        control: ControlNet = c_in["control_model"]
        param_id = -1
        scale = self._scale_factor()
        tuple_key = tuple(cond_or_uncond) + tuple(x_shape)
        while control is not None:
            param_id += 1
            PH, PW = self.h * scale, self.w * scale

            # a slot per unit and tile batch, grown for each unit (not only the first seen under this key)
            val = self.control_params.setdefault(tuple_key, [])
            while len(val) <= param_id:
                val.append([])
            if len(val[param_id]) < len(self.batched_bboxes):
                val[param_id].extend([None] * (len(self.batched_bboxes) - len(val[param_id])))
            if self.refresh or control.cond_hint is None or not isinstance(self.control_params[tuple_key][param_id][batch_id], Tensor):
                dtype = getattr(control, "manual_cast_dtype", None)
                if dtype is None:
                    dtype = getattr(getattr(control, "control_model", None), "dtype", None)
                if dtype is None:
                    dtype = x_dtype
                if isinstance(control, T2IAdapter):
                    width, height = control.scale_image_to(PW, PH)
                    control.cond_hint = adaptive_resize(control.cond_hint_original, width, height, "nearest-exact", "center").float().to(control.device)
                    if control.channels_in == 1 and control.cond_hint.shape[1] > 1:
                        control.cond_hint = torch.mean(control.cond_hint, 1, keepdim=True)
                else:
                    if (PH, PW) == (control.cond_hint_original.shape[-2], control.cond_hint_original.shape[-1]):
                        control.cond_hint = control.cond_hint_original.clone().to(dtype=dtype, device=control.device)
                    else:
                        control.cond_hint = adaptive_resize(control.cond_hint_original, PW, PH, "nearest-exact", "center").to(dtype=dtype, device=control.device)
                cond_hint_pre_tile = control.cond_hint
                if control.cond_hint.shape[0] < batch_size:
                    cond_hint_pre_tile = self.repeat_tensor(control.cond_hint, ceildiv(batch_size, control.cond_hint.shape[0]))[:batch_size]
                cns = [cond_hint_pre_tile[:, :, bbox[1] * scale : bbox[3] * scale, bbox[0] * scale : bbox[2] * scale] for bbox in bboxes]
                control.cond_hint = torch.cat(cns, dim=0)
                self.control_params[tuple_key][param_id][batch_id] = control.cond_hint
            else:
                control.cond_hint = self.control_params[tuple_key][param_id][batch_id]
            control = control.previous_controlnet

    def process_controllllite(self, x_shape: torch.Size, x_dtype: torch.dtype, c_in: dict, cond_or_uncond: list[int], bboxes: list[BBox], batch_size: int, batch_id: int):
        scale = self._scale_factor()
        PH, PW = self.h * scale, self.w * scale
        tuple_key = tuple(cond_or_uncond) + tuple(x_shape)

        if patches_dict := c_in.get("transformer_options", {}).get("patches", {}):  # SDXL
            seen: set[int] = set()

            for patch in [*patches_dict.get("attn1_patch", []), *patches_dict.get("attn2_patch", [])]:
                if type(patch).__name__ != "control_net_lllite_patch":
                    continue
                if (pid := id(patch)) in seen:
                    continue

                if self.refresh:
                    patch.clear_cache()
                patch.prepare_tiled(bboxes, scale, PH, PW, batch_size, batch_id, x_dtype, tuple_key)

                seen.add(pid)

        if active_dits := getattr(dynamic_args, "ACTIVE_LLLITE_DIT", None):  # Anima
            for instance in active_dits:
                if self.refresh:
                    instance.clear_tiled_cache()
                instance.prepare_tiled(bboxes, scale, PH, PW, batch_size, batch_id, x_dtype, tuple_key)


    def _accumulate_tile(self, bbox: BBox, tile_out: Tensor) -> None:
        self.x_buffer[bbox.slicer] += tile_out

    def _finalize_output(self) -> Tensor:
        return torch.where(self.weights > 1, self.x_buffer / self.weights, self.x_buffer)

    @torch.no_grad()
    def __call__(self, model_function, args: dict):
        x_in: Tensor = args["input"]
        t_in: Tensor = args["timestep"]
        c_in: dict = args["c"]
        cond_or_uncond: list = args["cond_or_uncond"]
        c_crossattn: Tensor = c_in["c_crossattn"]

        is_5d = x_in.ndim == 5
        if is_5d:
            assert x_in.shape[2] == 1
            x_in = x_in.squeeze(2)

        N, _C, H, W = x_in.shape
        self.refresh = False
        if self.weights is None or self.h != H or self.w != W:
            self.h, self.w = H, W
            self.refresh = True
            self.init_grid_bbox(self.tile_width, self.tile_height, self.tile_overlap, self.tile_batch_size)
            self.init_done()
        self.h, self.w = H, W
        self.reset_buffer(x_in)
        if self.draw_background:
            for batch_id, bboxes in enumerate(self.batched_bboxes):
                x_tile = torch.cat([x_in[bbox.slicer] for bbox in bboxes], dim=0)
                n_rep = len(bboxes)
                ts_tile = self.repeat_tensor(t_in, n_rep)
                c_tile = c_in.copy()
                c_tile["c_crossattn"] = self.repeat_tensor(c_crossattn, n_rep)
                # Remi: Anima's per-prompt tensors (3.8B's connector inputs, NegPiP's mask) follow the prompts
                for key, value in c_in.items():
                    if key.startswith("anima_") or key == "c_negpip_mask":
                        c_tile[key] = value * n_rep if isinstance(value, list) else self.repeat_tensor(value, n_rep)
                if "time_context" in c_in:
                    c_tile["time_context"] = self.repeat_tensor(c_in["time_context"], n_rep)
                for key in ("y", "c_concat"):
                    if key in c_tile:
                        icond = c_tile[key]
                        if icond.ndim == 5:
                            assert icond.shape[2] == 1
                            icond = icond.squeeze(2)
                        if icond.shape[2:] == (self.h, self.w):
                            c_tile[key] = torch.cat([icond[bbox.slicer] for bbox in bboxes], dim=0)
                        else:
                            c_tile[key] = self.repeat_tensor(icond, n_rep)
                if "control" in c_in:
                    self.process_controlnet(x_tile.shape, x_tile.dtype, c_in, cond_or_uncond, bboxes, N, batch_id)
                    c_tile["control"] = c_in["control_model"].get_control(x_tile, ts_tile, c_tile, len(cond_or_uncond))

                self.process_controllllite(x_tile.shape, x_tile.dtype, c_in, cond_or_uncond, bboxes, N, batch_id)

                if is_5d:
                    x_tile = x_tile.unsqueeze(2)
                    for key in ("y", "c_concat"):
                        if key in c_tile and c_tile[key].ndim == 4:
                            c_tile[key] = c_tile[key].unsqueeze(2)
                    control = c_tile.get("control")
                    while control is not None:
                        if hasattr(control, "cond_hint") and control.cond_hint is not None and control.cond_hint.ndim == 4:
                            control.cond_hint = control.cond_hint.unsqueeze(2)
                        control = control.previous_controlnet

                if self.previous_wrapper is not None:
                    x_tile_out = self.previous_wrapper(model_function, {**args, "input": x_tile, "timestep": ts_tile, "c": c_tile})
                else:
                    x_tile_out = model_function(x_tile, ts_tile, **c_tile)

                if is_5d:
                    x_tile_out = x_tile_out.squeeze(2)

                for i, bbox in enumerate(bboxes):
                    self._accumulate_tile(bbox, x_tile_out[i * N : (i + 1) * N, :, :, :])
                del x_tile_out, x_tile, ts_tile, c_tile
        x_out = self._finalize_output()
        if is_5d:
            x_out = x_out.unsqueeze(2)
        return x_out


def gaussian_weights(tile_w: int, tile_h: int) -> Tensor:
    f = lambda x, midpoint, var=0.01: exp(-(x - midpoint) * (x - midpoint) / (tile_w * tile_w) / (2 * var)) / sqrt(2 * pi * var)
    x_probs = [f(x, (tile_w - 1) / 2) for x in range(tile_w)]
    y_probs = [f(y, tile_h / 2) for y in range(tile_h)]

    w = np.outer(y_probs, x_probs)
    return torch.from_numpy(w).to(_dev, dtype=torch.float32)


class MultiDiffusion(AbstractDiffusion):
    pass


class MixtureOfDiffusers(AbstractDiffusion):
    """
    Mixture-of-Diffusers Implementation
    https://github.com/albarji/mixture-of-diffusers
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.get_weight = gaussian_weights

    def init_done(self):
        super().init_done()
        self.rescale_factor = 1 / self.weights

    def get_tile_weights(self) -> Tensor:
        self.tile_weights = self.get_weight(self.tile_w, self.tile_h)
        return self.tile_weights

    def _accumulate_tile(self, bbox: BBox, tile_out: Tensor) -> None:
        self.x_buffer[bbox.slicer] += tile_out * (self.tile_weights * self.rescale_factor[bbox.slicer])

    def _finalize_output(self) -> Tensor:
        return self.x_buffer


class TiledDiffusion:

    @staticmethod
    def _resolve_downscale_ratio(vae=None) -> int:
        from modules import processing, shared

        if vae is None:
            vae = getattr(getattr(getattr(shared, "sd_model", None), "forge_objects", None), "vae", None)
        ratio = getattr(vae, "downscale_ratio", None)
        if isinstance(ratio, int) and not isinstance(ratio, bool) and ratio > 0:
            return ratio
        if isinstance(ratio, (tuple, list)) and len(ratio) >= 2:
            spatial = ratio[-1]
            if isinstance(spatial, int) and not isinstance(spatial, bool) and spatial > 0:
                return spatial
        fallback = getattr(processing, "opt_f", None)
        if isinstance(fallback, int) and not isinstance(fallback, bool) and fallback > 0:
            return fallback
        return 8

    @staticmethod
    def apply(model: ModelPatcher, method: str, tile_width: int, tile_height: int, tile_overlap: int, tile_batch_size: int, vae=None):
        match method:
            case "MultiDiffusion":
                implement = MultiDiffusion()
            case "Mixture of Diffusers":
                implement = MixtureOfDiffusers()
            case _:
                raise SystemError

        global opt_f
        opt_f = TiledDiffusion._resolve_downscale_ratio(vae)

        implement.opt_f = opt_f
        implement.tile_width = tile_width // opt_f
        implement.tile_height = tile_height // opt_f
        implement.tile_overlap = tile_overlap // opt_f
        implement.tile_batch_size = tile_batch_size

        model = model.clone()
        implement.previous_wrapper = model.model_options.get("model_function_wrapper")
        model.set_model_unet_function_wrapper(implement)
        model.model_options["tiled_diffusion"] = True
        return model
