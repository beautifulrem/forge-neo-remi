# https://github.com/Comfy-Org/ComfyUI/blob/v0.33.1/comfy/model_patcher.py

"""
This file is part of ComfyUI.
Copyright (C) 2024 Comfy

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import collections
import inspect
import logging
import uuid
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.operations import ForgeWeights

import torch

from backend import memory_management, utils
from backend.float import stochastic_rounding
from backend.logging import setup_logger
from backend.patcher import block_prefetch
from backend.patcher.lora import merge_lora_to_weight, string_to_seed
from backend.quant_ops import QuantizedTensor

logger = logging.getLogger("model_patcher")
setup_logger(logger)


def set_model_options_patch_replace(model_options, patch, name, block_name, number, transformer_index=None):
    to = model_options["transformer_options"].copy()

    if "patches_replace" not in to:
        to["patches_replace"] = {}
    else:
        to["patches_replace"] = to["patches_replace"].copy()

    if name not in to["patches_replace"]:
        to["patches_replace"][name] = {}
    else:
        to["patches_replace"][name] = to["patches_replace"][name].copy()

    if transformer_index is not None:
        block = (block_name, number, transformer_index)
    else:
        block = (block_name, number)

    to["patches_replace"][name][block] = patch
    model_options["transformer_options"] = to
    return model_options


def set_model_options_post_cfg_function(model_options, post_cfg_function, disable_cfg1_optimization=False):
    model_options["sampler_post_cfg_function"] = model_options.get("sampler_post_cfg_function", []) + [post_cfg_function]
    if disable_cfg1_optimization:
        model_options["disable_cfg1_optimization"] = True
    return model_options


def set_model_options_pre_cfg_function(model_options, pre_cfg_function, disable_cfg1_optimization=False):
    model_options["sampler_pre_cfg_function"] = model_options.get("sampler_pre_cfg_function", []) + [pre_cfg_function]
    if disable_cfg1_optimization:
        model_options["disable_cfg1_optimization"] = True
    return model_options


def wipe_lowvram_weight(m: "ForgeWeights"):
    if hasattr(m, "prev_parameters_manual_cast"):
        m.parameters_manual_cast = m.prev_parameters_manual_cast
        del m.prev_parameters_manual_cast

    if hasattr(m, "weight_function"):
        m.weight_function = []

    if hasattr(m, "bias_function"):
        m.bias_function = []


class LowVramPatch:
    """A LoRA on a streamed (low-VRAM) layer, merged each time the layer runs.

    Remi: with ``storage_dtype`` (a plain float weight) it computes exactly what
    ``ModelPatcher.patch_weight_to_device`` bakes into a resident layer: the merge in
    ``lora_compute_dtype``, rounded to the storage dtype with the key's seed.
    ``weights_manual_cast`` then hands it the weight in that storage dtype
    (``takes_storage_dtype``) and casts the result to the compute dtype, so a layer
    gives the same output whether it is resident or streamed and the low-VRAM split
    no longer changes the image. Without it (quantized / GGUF weights, which bake
    through their own set/convert functions) the merge runs in the compute dtype,
    as upstream."""

    def __init__(self, key, patches, storage_dtype: torch.dtype = None):
        self.key = key
        self.patches = patches
        self.storage_dtype = storage_dtype

    @property
    def takes_storage_dtype(self) -> bool:
        return self.storage_dtype is not None

    def __call__(self, weight):
        if self.storage_dtype is None or weight.dtype != self.storage_dtype:
            return merge_lora_to_weight(self.patches[self.key], weight, self.key, computation_dtype=weight.dtype)
        temp_dtype = _lora_temp_dtype(weight.device, weight.dtype)
        out = merge_lora_to_weight(self.patches[self.key], weight.to(temp_dtype, copy=True), self.key)
        return stochastic_rounding(out, weight.dtype, seed=string_to_seed(self.key))


def _lora_temp_dtype(device: torch.device, weight_dtype: torch.dtype) -> torch.dtype:
    """The dtype a LoRA merges in on ``device`` (resident and streamed alike)."""

    temp_dtype = memory_management.lora_compute_dtype(device)
    if temp_dtype == torch.float16 and weight_dtype == torch.bfloat16:
        # fp16 cannot hold bf16 weights: below 6.1e-5 they lose bits or flush to
        # zero, so even a strength-0 LoRA changed 0.06-0.27% of Anima's weights.
        temp_dtype = torch.float32
    return temp_dtype


def _lowvram_storage_dtype(model, key) -> torch.dtype | None:
    """The storage dtype a streamed LoRA rounds to like a resident one, or None when the
    weight bakes through its own set / convert function (quantized) or is not a plain float tensor."""

    weight, set_func, convert_func = get_key_weight(model, key)
    if set_func is not None or convert_func is not None or type(weight) not in (torch.Tensor, torch.nn.Parameter):
        return None
    return weight.dtype if weight.dtype.is_floating_point else None


class OnlineLoRAPatch:
    def __init__(self, name: str, key: str, patch: list):
        self.name = name
        self.key = key
        self.patch = [patch]

    def __call__(self, weight):
        return merge_lora_to_weight(self.patch, weight, self.key, computation_dtype=weight.dtype)


LOWVRAM_PATCH_ESTIMATE_MATH_FACTOR = 2


def low_vram_patch_estimate_vram(model, key):
    weight, _, _ = get_key_weight(model, key)
    if weight is None:
        return 0
    model_dtype = getattr(model, "manual_cast_dtype", torch.float32)
    if model_dtype is None:
        model_dtype = weight.dtype

    return weight.numel() * model_dtype.itemsize * LOWVRAM_PATCH_ESTIMATE_MATH_FACTOR


_BackupWeight = collections.namedtuple("Dimension", ["weight", "inplace_update"])


def get_key_weight(model: torch.nn.Linear, key: str) -> tuple[torch.nn.Parameter, Callable, Callable]:
    set_func = None
    convert_func = None
    op_keys = key.rsplit(".", 1)
    if len(op_keys) < 2:
        weight = utils.get_attr(model, key)
    else:
        op = utils.get_attr(model, op_keys[0])
        set_func = getattr(op, f"set_{op_keys[1]}", None)
        convert_func = getattr(op, f"convert_{op_keys[1]}", None)
        weight = getattr(op, op_keys[1])

    return weight, set_func, convert_func


def key_param_name_to_key(key: str, param: str) -> str:
    if len(key) == 0:
        return param
    return "{}.{}".format(key, param)


# region ModelPatcher


class ModelPatcher:
    def __init__(self, model: torch.nn.Module, load_device: torch.device, offload_device: torch.device, size: int = 0, *, current_device: torch.device = None, weight_inplace_update: bool = False):
        self.size = size
        self.model = model
        self.current_device = current_device or offload_device

        self.patches = {}
        self.backup = {}

        self.object_patches = {}
        self.object_patches_backup = {}

        self.weight_wrapper_patches = {}

        self.model_options = {"transformer_options": {}}
        self.load_device = load_device
        self.offload_device = offload_device
        self.weight_inplace_update = weight_inplace_update
        self.force_cast_weights = False
        self.patches_uuid = uuid.uuid4()
        self.parent = None
        self.pinned = set()

        if not hasattr(self.model, "model_loaded_weight_memory"):
            self.model.model_loaded_weight_memory = 0
        if not hasattr(self.model, "lowvram_patch_counter"):
            self.model.lowvram_patch_counter = 0
        if not hasattr(self.model, "model_lowvram"):
            self.model.model_lowvram = False
        if not hasattr(self.model, "current_weight_patches_uuid"):
            self.model.current_weight_patches_uuid = None
        if not hasattr(self.model, "model_offload_buffer_memory"):
            self.model.model_offload_buffer_memory = 0

    def has_online_lora(self) -> bool:
        return len(self.weight_wrapper_patches) > 0

    def model_size(self) -> int:
        if self.size == 0:
            self.size = memory_management.module_size(self.model)
        return self.size

    def loaded_size(self):
        return self.model.model_loaded_weight_memory

    def lowvram_patch_counter(self):
        return self.model.lowvram_patch_counter

    def clone(self):
        n = self.__class__(self.model, self.load_device, self.offload_device, self.model_size(), current_device=self.current_device, weight_inplace_update=self.weight_inplace_update)

        n.patches = {}
        for k in self.patches:
            n.patches[k] = self.patches[k][:]
        n.patches_uuid = self.patches_uuid

        n.object_patches = self.object_patches.copy()
        n.weight_wrapper_patches = self.weight_wrapper_patches.copy()
        n.model_options = utils.deepcopy_(self.model_options)
        n.parent = self

        n.force_cast_weights = self.force_cast_weights

        n.backup = self.backup
        n.object_patches_backup = self.object_patches_backup
        n.pinned = self.pinned

        return n

    def is_clone(self, other: "ModelPatcher") -> bool:
        return self.model is getattr(other, "model", None)

    def memory_required(self, input_shape):
        return self.model.memory_required(input_shape=input_shape)

    def disable_model_cfg1_optimization(self):
        self.model_options["disable_cfg1_optimization"] = True

    def set_model_sampler_cfg_function(self, sampler_cfg_function, disable_cfg1_optimization=False):
        if len(inspect.signature(sampler_cfg_function).parameters) == 3:
            self.model_options["sampler_cfg_function"] = lambda args: sampler_cfg_function(args["cond"], args["uncond"], args["cond_scale"])
        else:
            self.model_options["sampler_cfg_function"] = sampler_cfg_function
        if disable_cfg1_optimization:
            self.disable_model_cfg1_optimization()

    def set_model_sampler_post_cfg_function(self, post_cfg_function, disable_cfg1_optimization=False):
        self.model_options = set_model_options_post_cfg_function(self.model_options, post_cfg_function, disable_cfg1_optimization)

    def set_model_sampler_pre_cfg_function(self, pre_cfg_function, disable_cfg1_optimization=False):
        self.model_options = set_model_options_pre_cfg_function(self.model_options, pre_cfg_function, disable_cfg1_optimization)

    def set_model_sampler_calc_cond_batch_function(self, sampler_calc_cond_batch_function):
        self.model_options["sampler_calc_cond_batch_function"] = sampler_calc_cond_batch_function

    def set_model_unet_function_wrapper(self, unet_wrapper_function):
        self.model_options["model_function_wrapper"] = unet_wrapper_function

    def set_model_denoise_mask_function(self, denoise_mask_function):
        self.model_options["denoise_mask_function"] = denoise_mask_function

    def set_model_patch(self, patch, name):
        to = self.model_options["transformer_options"]
        if "patches" not in to:
            to["patches"] = {}
        to["patches"][name] = to["patches"].get(name, []) + [patch]

    def set_model_patch_replace(self, patch, name, block_name, number, transformer_index=None):
        self.model_options = set_model_options_patch_replace(self.model_options, patch, name, block_name, number, transformer_index=transformer_index)

    def set_model_attn1_patch(self, patch):
        self.set_model_patch(patch, "attn1_patch")

    def set_model_attn2_patch(self, patch):
        self.set_model_patch(patch, "attn2_patch")

    def set_model_attn1_replace(self, patch, block_name, number, transformer_index=None):
        self.set_model_patch_replace(patch, "attn1", block_name, number, transformer_index)

    def set_model_attn2_replace(self, patch, block_name, number, transformer_index=None):
        self.set_model_patch_replace(patch, "attn2", block_name, number, transformer_index)

    def set_model_attn1_output_patch(self, patch):
        self.set_model_patch(patch, "attn1_output_patch")

    def set_model_attn2_output_patch(self, patch):
        self.set_model_patch(patch, "attn2_output_patch")

    def set_model_input_block_patch(self, patch):
        self.set_model_patch(patch, "input_block_patch")

    def set_model_input_block_patch_after_skip(self, patch):
        self.set_model_patch(patch, "input_block_patch_after_skip")

    def set_model_output_block_patch(self, patch):
        self.set_model_patch(patch, "output_block_patch")

    def set_model_emb_patch(self, patch):
        self.set_model_patch(patch, "emb_patch")

    def set_model_forward_timestep_embed_patch(self, patch):
        self.set_model_patch(patch, "forward_timestep_embed_patch")

    def set_model_double_block_patch(self, patch):
        self.set_model_patch(patch, "double_block")

    def set_model_post_input_patch(self, patch):
        self.set_model_patch(patch, "post_input")

    def set_model_noise_refiner_patch(self, patch):
        self.set_model_patch(patch, "noise_refiner")

    def set_model_middle_block_after_patch(self, patch):
        self.set_model_patch(patch, "middle_block_after_patch")

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def add_weight_wrapper(self, name, function):
        self.weight_wrapper_patches[name] = self.weight_wrapper_patches.get(name, []) + [function]

    def get_model_object(self, name: str) -> torch.nn.Module:
        """Retrieves a nested attribute from an object using dot notation (e.g. `model.layer.weight`)"""
        if name in self.object_patches:
            return self.object_patches[name]
        else:
            if name in self.object_patches_backup:
                return self.object_patches_backup[name]
            else:
                return utils.get_attr(self.model, name)

    def _iter_model_patch_slots(self):
        to = self.model_options["transformer_options"]
        for patch_list in to.get("patches", {}).values():
            for i in range(len(patch_list)):
                yield patch_list, i
        for patch_map in to.get("patches_replace", {}).values():
            for k in patch_map:
                yield patch_map, k
        if "model_function_wrapper" in self.model_options:
            yield self.model_options, "model_function_wrapper"

    def model_patches_to(self, device):
        for container, key in self._iter_model_patch_slots():
            obj = container[key]
            if hasattr(obj, "to"):
                container[key] = obj.to(device)

    def model_patches_models(self):
        models = []
        for container, key in self._iter_model_patch_slots():
            obj = container[key]
            if hasattr(obj, "models"):
                models += obj.models()
        return models

    def model_patches_call_function(self, function_name="cleanup", arguments=None):
        kwargs = {} if arguments is None else arguments
        for container, key in self._iter_model_patch_slots():
            obj = container[key]
            if hasattr(obj, function_name):
                getattr(obj, function_name)(**kwargs)

    def model_dtype(self):
        if hasattr(self.model, "get_dtype"):
            return self.model.get_dtype()

    def add_patches(self, patches: dict, strength_patch: float = 1.0, strength_model: float = 1.0, *, filename: str | None = None, online_mode: bool | None = None):
        p = set()
        if isinstance(self.model, torch.nn.Module):
            model_keys = {k for k, _ in self.model.named_parameters(remove_duplicate=False)} | {
                k for k, _ in self.model.named_buffers(remove_duplicate=False)
            }
        else:
            model_keys = self.model.state_dict()
        for k in patches:
            offset = None
            function = None
            if isinstance(k, str):
                key = k
            else:
                offset = k[1]
                key = k[0]
                if len(k) > 2:
                    function = k[2]

            if key in model_keys:
                p.add(k)

                if online_mode:
                    self.add_weight_wrapper(key, OnlineLoRAPatch(filename, k, [strength_patch, patches[k], strength_model, offset, function]))
                else:
                    current_patches = self.patches.pop(key, [])
                    current_patches.append((strength_patch, patches[k], strength_model, offset, function))
                    self.patches[key] = current_patches

        self.patches_uuid = uuid.uuid4()
        return list(p)

    def get_key_patches(self, filter_prefix=None):
        model_sd = self.model_state_dict()
        p = {}
        for k in model_sd:
            if filter_prefix is not None:
                if not k.startswith(filter_prefix):
                    continue
            bk = self.backup.get(k, None)
            weight, _, convert_func = get_key_weight(self.model, k)
            if bk is not None:
                weight = bk.weight
            if convert_func is None:
                convert_func = lambda a, **kwargs: a

            if k in self.patches:
                p[k] = [(weight, convert_func)] + self.patches[k]
            else:
                p[k] = [(weight, convert_func)]
        return p

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        weight, set_func, convert_func = get_key_weight(self.model, key)
        if key not in self.patches and not force_cast:
            return weight

        inplace_update = self.weight_inplace_update or inplace_update

        if key not in self.backup and not return_weight:
            self.backup[key] = _BackupWeight(weight.to(device=self.offload_device, copy=inplace_update), inplace_update)

        temp_dtype = _lora_temp_dtype(device_to, weight.dtype) if key in self.patches else None
        if device_to is not None:
            temp_weight = memory_management.cast_to_device(weight, device_to, temp_dtype, copy=True)
        else:
            temp_weight = weight.to(temp_dtype, copy=True)
        if convert_func is not None:
            temp_weight = convert_func(temp_weight, inplace=True)

        out_weight = merge_lora_to_weight(self.patches[key], temp_weight, key) if key in self.patches else temp_weight
        shape_changed = out_weight.shape != weight.shape
        if set_func is None or shape_changed:
            if key in self.patches:
                orig_dtype = getattr(getattr(weight, "_params", None), "orig_dtype", None)
                if orig_dtype is not None:
                    target_dtype = orig_dtype
                else:
                    target_dtype = weight.dtype if getattr(weight, "is_floating_point", lambda: False)() else out_weight.dtype
                out_weight = stochastic_rounding(out_weight, target_dtype, seed=string_to_seed(key))
            if return_weight:
                return out_weight
            elif shape_changed:
                if key in self.backup:
                    self.backup[key] = _BackupWeight(self.backup[key].weight, False)
                utils.set_attr(self.model, key, out_weight)
            elif inplace_update:
                utils.copy_to_param(self.model, key, out_weight)
            else:
                utils.set_attr(self.model, key, out_weight)
        else:
            return set_func(out_weight, inplace_update=inplace_update, seed=string_to_seed(key), return_weight=return_weight)

    def pin_weight_to_device(self, key):
        weight, _, _ = get_key_weight(self.model, key)
        if memory_management.pin_memory(weight):
            self.pinned.add(key)

    def unpin_weight(self, key):
        if key in self.pinned:
            weight, _, _ = get_key_weight(self.model, key)
            memory_management.unpin_memory(weight)
            self.pinned.remove(key)

    def unpin_all_weights(self):
        for key in list(self.pinned):
            self.unpin_weight(key)

    def _load_list(self):
        loading = []
        for n, m in self.model.named_modules():
            default = False
            params = {name: param for name, param in m.named_parameters(recurse=False)}
            for name, _ in m.named_parameters(recurse=True):
                if name not in params:
                    default = True
                    break
            if not default and (hasattr(m, "parameters_manual_cast") or len(params) > 0):
                module_mem = memory_management.module_size(m)
                module_offload_mem = module_mem
                if hasattr(m, "parameters_manual_cast"):

                    def check_module_offload_mem(key):
                        if key in self.patches:
                            return low_vram_patch_estimate_vram(self.model, key)
                        model_dtype = getattr(self.model, "manual_cast_dtype", None)
                        weight, _, _ = get_key_weight(self.model, key)
                        if model_dtype is None or weight is None:
                            return 0
                        if weight.dtype != model_dtype or isinstance(weight, QuantizedTensor):
                            return weight.numel() * model_dtype.itemsize
                        return 0

                    module_offload_mem += check_module_offload_mem("{}.weight".format(n))
                    module_offload_mem += check_module_offload_mem("{}.bias".format(n))
                loading.append((module_offload_mem, module_mem, n, m, params))
        return loading

    def _apply_lowvram_patches(self, m, weight_key: str, bias_key: str, force_patch_weights: bool, *, replace: bool) -> int:
        count = 0
        for key, attr in ((weight_key, "weight_function"), (bias_key, "bias_function")):
            if key not in self.patches:
                continue
            if force_patch_weights:
                self.patch_weight_to_device(key)
            else:
                patch = LowVramPatch(key, self.patches, _lowvram_storage_dtype(self.model, key))
                if replace:
                    setattr(m, attr, [patch])
                else:
                    getattr(m, attr).append(patch)
                count += 1
        return count

    @staticmethod
    def _legacy_offload_reserve(offloaded, prefetched_ids: set[int]) -> int:
        legacy = [
            (mod_offload_mem, mod_mem)
            for mod_offload_mem, mod_mem, _n, m, params in offloaded
            if any((p := getattr(m, pname, None)) is not None and id(p) not in prefetched_ids for pname in params)
        ]
        reserve = 0
        for i, (mod_offload_mem, _mod_mem) in enumerate(legacy):
            reserve = max(reserve, mod_offload_mem + sum(x[1] for x in legacy[i + 1 : i + 1 + memory_management.NUM_STREAMS]))
        return reserve

    def _block_prefetch_excluded(self) -> set[int]:
        """The parameters with a LoRA: their blocks stream weight by weight, as the LoRA is merged on each weight."""

        return {id(p) for k, p in self.model.named_parameters() if k in self.patches or k in self.backup}

    def _block_prefetch_reserve(self, device_to, loading, budget: int) -> int:
        """The offload buffer that holds two slabs of the blocks' offloaded weights plus the largest weight
        streamed outside them (0: nothing to prefetch, or no room). The default buffer only holds one weight,
        far less than a block. Each pass repeats the split in ``load``: a larger buffer offloads more."""

        if not (memory_management.is_device_cuda(device_to) and block_prefetch.block_prefetch_enabled()):
            return 0
        excluded = self._block_prefetch_excluded()
        block_of = {id(m): i for i, block in enumerate(block_prefetch.extract_sequential_blocks(self.model)) if block_prefetch.is_packable_block(block, excluded) for m in block.modules()}
        reserve = 0
        while reserve < budget:
            blocks: dict[int, int] = {}
            used, single, buffer = 0, 0, reserve
            for offload_mem, mem, _n, m, params in loading:
                potential = max(buffer, offload_mem)
                if used + mem + potential < budget:
                    used += mem
                elif hasattr(m, "parameters_manual_cast"):
                    buffer = potential
                    block = block_of.get(id(m))
                    if block is None:
                        single = max(single, offload_mem)
                    else:
                        blocks[block] = blocks.get(block, 0) + mem + block_prefetch.ALIGN_BYTES * len(params)
            slabs = 2 * max(blocks.values(), default=0)
            if slabs == 0 or slabs >= sum(blocks.values()):
                return 0
            if slabs + single <= reserve:
                return reserve
            reserve = slabs + single
        return 0

    def _maybe_attach_block_prefetch(self, device_to, offload_buffer: int, offloaded) -> tuple[int, set[int]]:
        if not (memory_management.is_device_cuda(device_to) and block_prefetch.block_prefetch_enabled()):
            return offload_buffer, set()
        if offload_buffer <= 0:
            return offload_buffer, set()
        ctrl = block_prefetch.attach_block_prefetch(
            self.model,
            device_to,
            num_resident_blocks=0,
            only_cpu_params=True,
            min_block_bytes=1024 * 1024,
            max_slab_budget_bytes=offload_buffer,
            excluded_param_ids=self._block_prefetch_excluded(),
        )
        if ctrl is None:
            return offload_buffer, set()
        if ctrl.gpu_slab_bytes + self._legacy_offload_reserve(offloaded, ctrl.offloaded_param_ids) > offload_buffer:
            ctrl.detach()
            return offload_buffer, set()
        return offload_buffer, ctrl.offloaded_param_ids

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        block_prefetch.detach_block_prefetch(self.model)
        mem_counter = 0
        patch_counter = 0
        lowvram_counter = 0
        lowvram_mem_counter = 0
        loading = self._load_list()

        load_completely = []
        offloaded = []
        streamed_offloaded = []
        loading.sort(reverse=True)
        offload_buffer = 0 if full_load else self._block_prefetch_reserve(device_to, loading, lowvram_model_memory)
        if offload_buffer > 0:  # the slabs are pinned as a whole; the other weights are pinned again below
            self.unpin_all_weights()
        for i, x in enumerate(loading):
            module_offload_mem, module_mem, n, m, params = x

            lowvram_weight = False

            potential_offload = max(offload_buffer, module_offload_mem + sum([x1[1] for x1 in loading[i + 1 : i + 1 + memory_management.NUM_STREAMS]]))
            lowvram_fits = mem_counter + module_mem + potential_offload < lowvram_model_memory

            weight_key = "{}.weight".format(n)
            bias_key = "{}.bias".format(n)

            if not full_load and hasattr(m, "parameters_manual_cast"):
                if not lowvram_fits:
                    offload_buffer = potential_offload
                    lowvram_weight = True
                    lowvram_counter += 1
                    lowvram_mem_counter += module_mem
                    streamed_offloaded.append((module_offload_mem, module_mem, n, m, params))
                    if hasattr(m, "prev_parameters_manual_cast"):
                        continue

            cast_weight = self.force_cast_weights
            m.forge_force_cast_weights = self.force_cast_weights
            if lowvram_weight:
                if hasattr(m, "parameters_manual_cast"):
                    m.weight_function = []
                    m.bias_function = []

                patch_counter += self._apply_lowvram_patches(m, weight_key, bias_key, force_patch_weights, replace=True)

                cast_weight = True
                offloaded.append((module_offload_mem, module_mem, n, m, params))
            else:
                if hasattr(m, "parameters_manual_cast"):
                    wipe_lowvram_weight(m)

                if full_load or lowvram_fits:
                    mem_counter += module_mem
                    load_completely.append((module_mem, n, m, params))
                else:
                    offload_buffer = potential_offload

            if cast_weight and hasattr(m, "parameters_manual_cast"):
                m.prev_parameters_manual_cast = m.parameters_manual_cast
                m.parameters_manual_cast = True

            if weight_key in self.weight_wrapper_patches:
                m.weight_function.extend(self.weight_wrapper_patches[weight_key])

            if bias_key in self.weight_wrapper_patches:
                m.bias_function.extend(self.weight_wrapper_patches[bias_key])

        load_completely.sort(reverse=True)
        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        patched_any = False
        for x in load_completely:
            n = x[1]
            m = x[2]
            params = x[3]
            if getattr(m, "forge_patched_weights", False) is True:
                continue

            for param in params.keys():
                key = key_param_name_to_key(n, param)
                if key in self.pinned:
                    self.unpin_weight(key)
                    patched_any = True
                if key in self.patches:
                    patched_any = True
                self.patch_weight_to_device(key, device_to=device_to)

            if debug_enabled:
                logger.debug("lowvram: loaded module regularly %s %s", n, m)
            m.forge_patched_weights = True

        if patched_any:
            memory_management.synchronize()

        for x in load_completely:
            x[2].to(device_to)

        prefetched_param_ids: set[int] = set()
        if lowvram_counter > 0:
            offload_buffer, prefetched_param_ids = self._maybe_attach_block_prefetch(device_to, offload_buffer, streamed_offloaded)

        for x in offloaded:
            n = x[2]
            m = x[3]
            params = x[4]
            for param in params:
                p_obj = getattr(m, param, None)
                if p_obj is not None and id(p_obj) in prefetched_param_ids:
                    continue
                self.pin_weight_to_device(key_param_name_to_key(n, param))

        usable_stat = "{:.2f} MB usable, ".format(lowvram_model_memory / (1024 * 1024)) if lowvram_model_memory < 1e32 else ""
        if lowvram_counter > 0:
            logger.info("loaded partially; {}{:.2f} MB loaded, {:.2f} MB offloaded, {:.2f} MB buffer reserved, lowvram patches: {}".format(usable_stat, mem_counter / (1024 * 1024), lowvram_mem_counter / (1024 * 1024), offload_buffer / (1024 * 1024), patch_counter))
            self.model.model_lowvram = True
        else:
            logger.info("loaded completely; {}{:.2f} MB loaded, full load: {}".format(usable_stat, mem_counter / (1024 * 1024), full_load))
            self.model.model_lowvram = False
            if full_load:
                self.model.to(device_to)
                mem_counter = self.model_size()

        self.current_device = device_to
        self.model.lowvram_patch_counter += patch_counter
        self.model.model_loaded_weight_memory = mem_counter
        self.model.model_offload_buffer_memory = offload_buffer
        self.model.current_weight_patches_uuid = self.patches_uuid

    def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
        for k in self.object_patches:
            old = utils.set_attr_raw(self.model, k, self.object_patches[k])
            if k not in self.object_patches_backup:
                self.object_patches_backup[k] = old

        if lowvram_model_memory == 0:
            full_load = True
        else:
            full_load = False

        if load_weights:
            self.load(device_to, lowvram_model_memory=lowvram_model_memory, force_patch_weights=force_patch_weights, full_load=full_load)
        return self.model

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            block_prefetch.detach_block_prefetch(self.model)
            self.unpin_all_weights()
            if self.model.model_lowvram:
                self.model.model_lowvram = False
                self.model.lowvram_patch_counter = 0

            for m in self.model.modules():
                wipe_lowvram_weight(m)

            keys = list(self.backup.keys())

            for k in keys:
                bk = self.backup[k]
                if bk.inplace_update:
                    utils.copy_to_param(self.model, k, bk.weight)
                else:
                    utils.set_attr(self.model, k, bk.weight)

            self.model.current_weight_patches_uuid = None
            self.backup.clear()

            if device_to is not None:
                self.model.to(device_to)
                self.current_device = device_to
            self.model.model_loaded_weight_memory = 0
            self.model.model_offload_buffer_memory = 0

            for m in self.model.modules():
                if hasattr(m, "forge_patched_weights"):
                    del m.forge_patched_weights

        keys = list(self.object_patches_backup.keys())
        for k in keys:
            utils.set_attr_raw(self.model, k, self.object_patches_backup[k])

        self.object_patches_backup.clear()

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        block_prefetch.detach_block_prefetch(self.model)
        memory_freed = 0
        patch_counter = 0
        unload_list = self._load_list()
        unload_list.sort()

        offload_buffer = self.model.model_offload_buffer_memory
        if len(unload_list) > 0:
            NS = memory_management.NUM_STREAMS
            offload_weight_factor = [min(offload_buffer / (NS + 1), unload_list[0][1])] * NS

        for unload in unload_list:
            if memory_to_free + offload_buffer - self.model.model_offload_buffer_memory < memory_freed:
                break
            module_offload_mem, module_mem, n, m, params = unload

            potential_offload = module_offload_mem + sum(offload_weight_factor)

            lowvram_possible = hasattr(m, "parameters_manual_cast")
            if hasattr(m, "forge_patched_weights") and m.forge_patched_weights == True:
                move_weight = True
                for param in params:
                    key = key_param_name_to_key(n, param)
                    bk = self.backup.get(key, None)
                    if bk is not None:
                        if not lowvram_possible:
                            move_weight = False
                            break

                        if bk.inplace_update:
                            utils.copy_to_param(self.model, key, bk.weight)
                        else:
                            utils.set_attr(self.model, key, bk.weight)
                        self.backup.pop(key)

                weight_key = "{}.weight".format(n)
                bias_key = "{}.bias".format(n)
                if move_weight:
                    cast_weight = self.force_cast_weights
                    m.to(device_to)
                    if lowvram_possible:
                        patch_counter += self._apply_lowvram_patches(m, weight_key, bias_key, force_patch_weights, replace=False)
                        cast_weight = True

                    if cast_weight and hasattr(m, "parameters_manual_cast"):
                        m.prev_parameters_manual_cast = m.parameters_manual_cast
                        m.parameters_manual_cast = True
                    m.forge_patched_weights = False
                    memory_freed += module_mem
                    offload_buffer = max(offload_buffer, potential_offload)
                    offload_weight_factor.append(module_mem)
                    offload_weight_factor.pop(0)
                    logger.debug("freed {}".format(n))

                    for param in params:
                        self.pin_weight_to_device(key_param_name_to_key(n, param))

        self.model.model_lowvram = True
        self.model.lowvram_patch_counter += patch_counter
        self.model.model_loaded_weight_memory -= memory_freed
        self.model.model_offload_buffer_memory = offload_buffer
        logger.info("Unloaded partially: {:.2f} MB freed, {:.2f} MB remains loaded, {:.2f} MB buffer reserved, lowvram patches: {}".format(memory_freed / (1024 * 1024), self.model.model_loaded_weight_memory / (1024 * 1024), offload_buffer / (1024 * 1024), self.model.lowvram_patch_counter))
        return memory_freed

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        unpatch_weights = self.model.current_weight_patches_uuid is not None and (self.model.current_weight_patches_uuid != self.patches_uuid or force_patch_weights)

        used = self.model.model_loaded_weight_memory
        self.unpatch_model(self.offload_device, unpatch_weights=unpatch_weights)
        if unpatch_weights:
            extra_memory += used - self.model.model_loaded_weight_memory

        self.patch_model(load_weights=False)
        if extra_memory < 0 and not unpatch_weights:
            self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
            return 0
        full_load = False
        if self.model.model_lowvram == False and self.model.model_loaded_weight_memory > 0:
            return 0
        if self.model.model_loaded_weight_memory + extra_memory > self.model_size():
            full_load = True
        current_used = self.model.model_loaded_weight_memory

        try:
            self.load(device_to, lowvram_model_memory=current_used + extra_memory, force_patch_weights=force_patch_weights, full_load=full_load)
        except Exception as e:
            self.detach()
            raise e

        return self.model.model_loaded_weight_memory - current_used

    def detach(self, unpatch_all=True):
        block_prefetch.detach_block_prefetch(self.model)
        self.model_patches_to(self.offload_device)
        if unpatch_all:
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
        return self.model

    def cleanup(self):
        self.model_patches_call_function(function_name="cleanup")
        if hasattr(self.model, "current_patcher"):
            self.model.current_patcher = None

    def __del__(self):
        if self.parent is None:
            self.unpin_all_weights()
            self.detach(unpatch_all=False)
