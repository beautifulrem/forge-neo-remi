# Referenced some codes from ComfyUI, with some parts rewritten
# to support different special control methods in Forge
# Copyright Forge 2024

import collections
import contextlib
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher
    from modules.sd_samplers_cfg_denoiser import CFGDenoiser, CFGDenoiserParams

import torch

from backend import memory_management, utils
from backend.args import args, dynamic_args
from backend.nn.moss_control import uses_reference_kv
from backend.sampling import adaptive_cfg
from backend.sampling.condition import (
    Condition,
    compile_conditions,
    compile_weighted_conditions,
    repeat_to_batch_size,
)
from modules import shared


_CondObj = collections.namedtuple("cond_obj", ["input_x", "mult", "conditioning", "area", "control", "patches", "batch_indices"])


def get_area_and_mult(conds, x_in, timestep_in):
    batch_size = x_in.shape[0]
    batch_indices = conds.get("batch_indices")
    if batch_indices is not None:
        x_in = x_in[batch_indices]
    area = (x_in.shape[2], x_in.shape[3], 0, 0)
    strength = 1.0

    if "timestep_start" in conds:
        timestep_start = conds["timestep_start"]
        if timestep_in[0] > timestep_start:
            return None
    if "timestep_end" in conds:
        timestep_end = conds["timestep_end"]
        if timestep_in[0] < timestep_end:
            return None
    if "area" in conds:
        area = conds["area"]
    if "strength" in conds:
        strength = conds["strength"]

    input_x = x_in[:, :, area[2] : area[0] + area[2], area[3] : area[1] + area[3]]

    if "mask" in conds:
        mask_strength = 1.0
        if "mask_strength" in conds:
            mask_strength = conds["mask_strength"]
        mask = conds["mask"]
        if batch_indices is not None and mask.shape[0] == batch_size:
            mask = mask[batch_indices]
        assert mask.shape[1] == x_in.shape[2]
        assert mask.shape[2] == x_in.shape[3]
        mask = mask[:, area[2] : area[0] + area[2], area[3] : area[1] + area[3]] * mask_strength
        mask = mask.unsqueeze(1).repeat(input_x.shape[0] // mask.shape[0], input_x.shape[1], 1, 1)
    else:
        mask = torch.ones_like(input_x)
    mult = mask * strength

    if "mask" not in conds:
        rr = 8
        if area[2] != 0:
            for t in range(rr):
                mult[:, :, t : 1 + t, :] *= (1.0 / rr) * (t + 1)
        if (area[0] + area[2]) < x_in.shape[2]:
            for t in range(rr):
                mult[:, :, area[0] - 1 - t : area[0] - t, :] *= (1.0 / rr) * (t + 1)
        if area[3] != 0:
            for t in range(rr):
                mult[:, :, :, t : 1 + t] *= (1.0 / rr) * (t + 1)
        if (area[1] + area[3]) < x_in.shape[3]:
            for t in range(rr):
                mult[:, :, :, area[1] - 1 - t : area[1] - t] *= (1.0 / rr) * (t + 1)

    conditioning = {}
    model_conds = conds["model_conds"]
    for c in model_conds:
        value = model_conds[c]
        if batch_indices is not None and isinstance(value.cond, torch.Tensor) and value.cond.ndim > 0 and value.cond.shape[0] == batch_size:
            value = value._copy_with(value.cond[batch_indices])
        conditioning[c] = value.process_cond(batch_size=x_in.shape[0], device=x_in.device, area=area)

    control = conds.get("control", None)

    return _CondObj(input_x, mult, conditioning, area, control, None, batch_indices)


_ANIMA_SEMANTIC_KEYS = frozenset({"anima_source", "anima_ids", "anima_weights", "anima_semantic", "anima_semantic_mask"})
_ANIMA_SEMANTIC_REQUIRED = frozenset({"anima_source", "anima_ids", "anima_weights", "anima_semantic"})


def cond_equal_size(c1, c2):
    if c1 is c2:
        return True
    keys1 = c1.keys() - _ANIMA_SEMANTIC_KEYS
    keys2 = c2.keys() - _ANIMA_SEMANTIC_KEYS
    if keys1 != keys2:
        return False
    # Anima-3.8B's semantic connector inputs only accompany c_crossattn, and
    # cond / uncond often differ on whether they carry them (or on token length).
    # Allowing them to share one DiT call avoids splitting every CFG step in two.
    if (c1.keys() != c2.keys() or any(not c1[k].can_concat(c2[k]) for k in c1.keys() & _ANIMA_SEMANTIC_KEYS)) and "c_crossattn" not in keys1:
        return False
    for k in keys1:
        if not c1[k].can_concat(c2[k]):
            return False
    return True


def can_concat_cond(c1, c2):
    if not shared.batch_cond_uncond:
        return False
    if c1.batch_indices != c2.batch_indices:
        return False
    if any(ref.shape[0] > 1 for ref in dynamic_args.ref_latents):
        return False
    if c1.input_x.shape != c2.input_x.shape:
        return False

    def objects_concatable(obj1, obj2):
        if (obj1 is None) != (obj2 is None):
            return False
        if obj1 is not None:
            if obj1 is not obj2:
                return False
        return True

    if not objects_concatable(c1.control, c2.control):
        return False

    if not objects_concatable(c1.patches, c2.patches):
        return False

    return cond_equal_size(c1.conditioning, c2.conditioning)


def _anima_semantic_chunk(chunk):
    if not (_ANIMA_SEMANTIC_REQUIRED <= chunk.keys()):
        return None
    return {k: chunk[k].cond for k in _ANIMA_SEMANTIC_KEYS if k in chunk}


def cond_cat(c_list):
    has_semantic = any(_ANIMA_SEMANTIC_REQUIRED <= x.keys() for x in c_list)
    use_semantic_rows = has_semantic and len(c_list) > 1

    temp = {}
    for x in c_list:
        for k in x:
            if use_semantic_rows and k in _ANIMA_SEMANTIC_KEYS:
                continue
            cur = temp.get(k, [])
            cur.append(x[k])
            temp[k] = cur

    out = {}
    for k in temp:
        conds = temp[k]
        if len(conds) == 1 and k in _ANIMA_SEMANTIC_KEYS:
            # Avoid copying static Anima-3.8B connector inputs on single-chunk calls so the connector cache hits.
            out[k] = conds[0].cond
        else:
            out[k] = conds[0].concat(conds[1:])

    if use_semantic_rows:
        rows = []
        for x in c_list:
            batch = x["c_crossattn"].cond.shape[0]
            chunk = _anima_semantic_chunk(x)
            if chunk is None:
                rows.extend([None] * batch)
            else:
                rows.extend((chunk, row) for row in range(batch))
        out["anima_semantic_rows"] = rows

    return out


def compute_cond_mark(cond_or_uncond, sigmas):
    cond_or_uncond_size = int(sigmas.shape[0])

    cond_mark = []
    for cx in cond_or_uncond:
        cond_mark += [cx] * cond_or_uncond_size

    return torch.tensor(cond_mark, device=sigmas.device, dtype=sigmas.dtype)


def compute_cond_indices(cond_or_uncond, sigmas):
    cl = int(sigmas.shape[0])

    cond_indices = []
    uncond_indices = []
    for i, cx in enumerate(cond_or_uncond):
        if cx == 0:
            cond_indices += list(range(i * cl, (i + 1) * cl))
        else:
            uncond_indices += list(range(i * cl, (i + 1) * cl))

    return cond_indices, uncond_indices


def merges_by_free_memory(device: torch.device) -> bool:
    """Remi: whether cond / uncond / area chunks that fit share one model call when the free memory
    allows it (upstream's rule). Not on MPS and CPU: there ``get_free_memory`` is the system's
    available RAM, which other processes and the file cache move, so the same request ran as one
    batch-2 call or two batch-1 calls from one run to the next. Batch-2 kernels round differently
    in bf16, and the model and CFG amplify that into a different image (seen with Anima's hires
    pass). The chunks run one by one there; batching them was not faster on an M4."""

    return device.type not in ("mps", "cpu")


def calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options):
    out_cond = torch.zeros_like(x_in)
    out_count = torch.full_like(x_in, 1e-37)

    out_uncond = torch.zeros_like(x_in)
    out_uncond_count = torch.full_like(x_in, 1e-37) if uncond is not None else None

    COND = 0
    UNCOND = 1

    to_run = []
    for x in cond:
        p = get_area_and_mult(x, x_in, timestep)
        if p is None:
            continue

        to_run += [(p, COND)]
    if uncond is not None:
        for x in uncond:
            p = get_area_and_mult(x, x_in, timestep)
            if p is None:
                continue

            to_run += [(p, UNCOND)]

    can_merge_by_mem = merges_by_free_memory(x_in.device)
    check_gpu_warning = (not args.disable_gpu_warning) and x_in.device.type == "cuda"

    while len(to_run) > 0:
        first = to_run[0]
        first_shape = first[0][0].shape
        to_batch_temp = [0]
        for x in range(1, len(to_run)):
            if can_concat_cond(to_run[x][0], first[0]):
                to_batch_temp += [x]

        to_batch_temp.reverse()
        to_batch = to_batch_temp[:1]

        if memory_management.signal_empty_cache:
            memory_management.soft_empty_cache()

        need_merge = can_merge_by_mem and len(to_batch_temp) > 1
        if need_merge or check_gpu_warning:
            free_memory = memory_management.get_free_memory(x_in.device)

            if check_gpu_warning:
                free_memory_mb = free_memory / (1024.0 * 1024.0)
                safe_memory_mb = 1536.0
                if free_memory_mb < safe_memory_mb:
                    logger = memory_management.logger

                    logger.warning("The current free memory for GPU is {:.2f} MB".format(free_memory_mb))
                    logger.warning("This number is lower than the safe threshold ; This may cause extreme slow performance")
                    logger.warning('You can add "--reserve-vram 2" to keep a larger headroom')
                    logger.warning('You can also (not recommended) add "--disable-gpu-warning" to remove this warning')

            if need_merge:
                for i in range(1, len(to_batch_temp) + 1):
                    batch_amount = to_batch_temp[: len(to_batch_temp) // i]
                    input_shape = [len(batch_amount) * first_shape[0]] + list(first_shape)[1:]
                    if model.memory_required(input_shape) < free_memory:
                        to_batch = batch_amount
                        break

        input_x = []
        mult = []
        c = []
        cond_or_uncond = []
        area = []
        control = None
        for x in to_batch:
            o = to_run.pop(x)
            p = o[0]
            input_x.append(p.input_x)
            mult.append(p.mult)
            c.append(p.conditioning)
            area.append(p.area)
            cond_or_uncond.append(o[1])
            control = p.control

        batch_chunks = len(cond_or_uncond)
        input_x = torch.cat(input_x)
        c = cond_cat(c)
        batch_indices = first[0].batch_indices
        batch_timestep = timestep if batch_indices is None else repeat_to_batch_size(timestep, x_in.shape[0])[batch_indices]
        timestep_ = torch.cat([batch_timestep] * batch_chunks)

        transformer_options = {}
        if "transformer_options" in model_options:
            transformer_options = model_options["transformer_options"].copy()

        transformer_options["cond_or_uncond"] = cond_or_uncond[:]
        # The image rows of this call (None: all of them), for per-image state
        # in model wrappers when the rows have different conditioning shapes
        transformer_options["batch_indices"] = batch_indices
        transformer_options["sigmas"] = batch_timestep

        transformer_options["cond_mark"] = compute_cond_mark(cond_or_uncond=cond_or_uncond, sigmas=batch_timestep)
        transformer_options["cond_indices"], transformer_options["uncond_indices"] = compute_cond_indices(cond_or_uncond=cond_or_uncond, sigmas=batch_timestep)

        c["transformer_options"] = transformer_options

        batch_context = contextlib.nullcontext() if batch_indices is None else conditioning_batch(control, batch_indices, x_in.shape[0])
        with batch_context:
            if control is not None:
                p = control
                while p is not None:
                    p.transformer_options = transformer_options
                    p = p.previous_controlnet
                control_cond = c.copy()  # get_control may change items in this dict, so we need to copy it
                c["control"] = control.get_control(input_x, timestep_, control_cond, len(cond_or_uncond))
                c["control_model"] = control

            if "model_function_wrapper" in model_options:
                output = model_options["model_function_wrapper"](model.apply_model, {"input": input_x, "timestep": timestep_, "c": c, "cond_or_uncond": cond_or_uncond}).chunk(batch_chunks)
            else:
                output = model.apply_model(input_x, timestep_, **c).chunk(batch_chunks)
        del input_x

        rows = slice(None) if batch_indices is None else batch_indices
        for o in range(batch_chunks):
            if cond_or_uncond[o] == COND:
                out_cond[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += output[o] * mult[o]
                out_count[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += mult[o]
            else:
                out_uncond[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += output[o] * mult[o]
                out_uncond_count[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += mult[o]
        del mult

    out_cond /= out_count
    del out_count
    if out_uncond_count is not None:
        out_uncond /= out_uncond_count
        del out_uncond_count
    return out_cond, out_uncond


def sampling_function_inner(model, x, timestep, uncond, cond, cond_scale, model_options={}, seed=None, return_full=False, *, denoised_callback=None, cfg_cache=None):
    if any("batch_indices" in item for item in cond):
        edit_strength = x.new_zeros(x.shape[0])
        for item in cond:
            edit_strength[item.get("batch_indices", slice(None))] += item.get("strength", 1)
        edit_strength = edit_strength.reshape((-1,) + (1,) * (x.ndim - 1))
    else:
        edit_strength = sum((item["strength"] if "strength" in item else 1) for item in cond)

    if math.isclose(cond_scale, 1.0) and model_options.get("disable_cfg1_optimization", False) == False:
        uncond_ = None
    else:
        uncond_ = uncond

    for fn in model_options.get("sampler_pre_cfg_function", []):
        model, cond, uncond_, x, timestep, model_options = fn(model, cond, uncond_, x, timestep, model_options)

    def _eval_batch(m, c, u, x_in, t, opts):
        if getattr(dynamic_args.context_handler, "should_use_context", lambda *args: False)(x_in):
            return dynamic_args.context_handler.execute(calc_cond_uncond_batch, m, [c, u], x_in, t, opts)
        return calc_cond_uncond_batch(m, c, u, x_in, t, opts)

    # the on_cfg_denoised callback may read or change the unconditional prediction: it gets a real one
    cfg_cache = cfg_cache if denoised_callback is None else None
    cond_pred, uncond_pred = adaptive_cfg.run_with_cfg_cache(cfg_cache, _eval_batch, model, cond, uncond_, x, timestep, cond_scale, model_options)

    if denoised_callback is not None:  # Remi: on_cfg_denoised (see _cfg_denoised_hook)
        cond_pred, uncond_pred = denoised_callback(cond_pred, uncond_pred, uncond_ is not None)

    if "sampler_cfg_function" in model_options:
        args = {"cond": x - cond_pred, "uncond": x - uncond_pred, "cond_scale": cond_scale, "timestep": timestep, "input": x, "sigma": timestep, "cond_denoised": cond_pred, "uncond_denoised": uncond_pred, "model": model, "model_options": model_options, "edit_strength": edit_strength}
        cfg_result = x - model_options["sampler_cfg_function"](args)
    elif isinstance(edit_strength, torch.Tensor) or not math.isclose(edit_strength, 1.0):
        cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale * edit_strength
    else:
        cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale

    for fn in model_options.get("sampler_post_cfg_function", []):
        args = {"denoised": cfg_result, "cond": cond, "uncond": uncond, "cond_scale": cond_scale, "model": model, "uncond_denoised": uncond_pred, "cond_denoised": cond_pred, "sigma": timestep, "model_options": model_options, "input": x}
        cfg_result = fn(args)

    if return_full:
        return cfg_result, cond_pred, uncond_pred

    return cfg_result


@contextlib.contextmanager
def conditioning_batch(control, indices, batch_size):
    saved = []

    def select(obj, key):
        value = getattr(obj, key)
        saved.append((obj, key, value))
        setattr(obj, key, repeat_to_batch_size(value, batch_size)[indices])

    try:
        refs = dynamic_args.ref_latents
        if any(ref.shape[0] > 1 for ref in refs):
            saved.append((dynamic_args, "ref_latents", refs))
            dynamic_args.ref_latents = [repeat_to_batch_size(ref, batch_size)[indices] for ref in refs]
            saved.append((dynamic_args, "moss_ref_kv", dynamic_args.get("moss_ref_kv")))
            dynamic_args.moss_ref_kv = None

        while control is not None:
            if isinstance(control.cond_hint_original, torch.Tensor) and control.cond_hint_original.shape[0] > 1:
                select(control, "cond_hint_original")
                for key in ("cond_hint", "control_input"):
                    if hasattr(control, key):
                        saved.append((control, key, getattr(control, key)))
                        setattr(control, key, None)
            mask = getattr(control, "advanced_mask_weighting", None)
            if isinstance(mask, torch.Tensor) and mask.shape[0] > 1:
                select(control, "advanced_mask_weighting")
            frames = getattr(control, "advanced_frame_weighting", None)
            if frames is not None and len(frames) == batch_size:
                saved.append((control, "advanced_frame_weighting", frames))
                control.advanced_frame_weighting = [frames[i] for i in indices]
            control = control.previous_controlnet

        yield

    finally:
        for obj, key, value in reversed(saved):
            setattr(obj, key, value)


def sampling_function(self: "CFGDenoiser", denoiser_params: "CFGDenoiserParams", cond_scale: float, cond_composition, extra_model_options=None):
    unet_patcher = self.inner_model.inner_model.forge_objects.unet
    model = unet_patcher.model
    control = unet_patcher.controlnet_linked_list
    extra_concat_condition = unet_patcher.extra_concat_condition
    x = denoiser_params.x
    timestep = denoiser_params.sigma
    uncond = compile_conditions(denoiser_params.text_uncond)
    cond = compile_weighted_conditions(denoiser_params.text_cond, cond_composition)
    model_options = utils.join_dicts(unet_patcher.model_options, extra_model_options)
    seed = self.p.seeds[0]

    if extra_concat_condition is not None:
        image_cond_in = extra_concat_condition
    else:
        image_cond_in = denoiser_params.image_cond

    takes_concat = self.inner_model.inner_model.is_inpaint
    if callable(fit_concat := getattr(self.inner_model.inner_model, "fit_concat_condition", None)):
        # Remi: FLUX.1 Fill / Depth / Canny (and the control LoRAs) take extra latent channels (backend/nn/flux_tools.py)
        image_cond_in, takes_concat = fit_concat(x, image_cond_in)

    if isinstance(image_cond_in, torch.Tensor) and takes_concat:
        if image_cond_in.shape[0] == x.shape[0] and image_cond_in.shape[2] == x.shape[2] and image_cond_in.shape[3] == x.shape[3]:
            if uncond is not None:
                for i in range(len(uncond)):
                    uncond[i]["model_conds"]["c_concat"] = Condition(image_cond_in)
            for i in range(len(cond)):
                cond[i]["model_conds"]["c_concat"] = Condition(image_cond_in)

    if control is not None:
        for h in cond:
            h["control"] = control
        if uncond is not None:
            for h in uncond:
                h["control"] = control

    for modifier in model_options.get("conditioning_modifiers", []):
        model, x, timestep, uncond, cond, cond_scale, model_options, seed = modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed)

    denoised, cond_pred, uncond_pred = sampling_function_inner(model, x, timestep, uncond, cond, cond_scale, model_options, seed, return_full=True, denoised_callback=_cfg_denoised_hook(self), cfg_cache=self.cfg_cache)
    return denoised, cond_pred, uncond_pred


def _cfg_denoised_hook(denoiser: "CFGDenoiser"):
    """Remi: ``script_callbacks.on_cfg_denoised`` where A1111 runs it: the model
    has denoised the cond and uncond rows, CFG has not combined them yet.
    ``params.x`` is the cond prediction followed by the uncond one (batch
    dimension; only the cond one when the uncond pass is skipped, at CFG scale
    1), as A1111's ``x_out``; a callback may change it in place or replace it.
    None (nothing to do) without registered callbacks."""

    from modules import script_callbacks

    if not script_callbacks.callback_map["callbacks_cfg_denoised"]:
        return None

    def hook(cond_pred, uncond_pred, has_uncond):
        x = torch.cat([cond_pred, uncond_pred]) if has_uncond else cond_pred
        params = script_callbacks.CFGDenoisedParams(x, shared.state.sampling_step, shared.state.sampling_steps, denoiser.inner_model)
        script_callbacks.cfg_denoised_callback(params)
        if not has_uncond:
            return params.x, uncond_pred
        rows = cond_pred.shape[0]
        return params.x[:rows], params.x[rows:]

    return hook


def _reference_inference_memory(unet: "UnetPatcher", shape: list[int]) -> int:
    """Extra GPU memory needed during sampling when DiT reference latents are active
    (e.g. MOSS-Image's per-layer cached ``ref_kv`` and Krea-2's reference tokens /
    additive attention bias), so idle text encoders are offloaded before sampling."""

    ref_latents = list(dynamic_args.ref_latents)
    ctrl_options = (getattr(unet, "model_options", None) or {}).get("transformer_options", {})
    ctrl_entries = ctrl_options.get("moss_control_refs") or ()
    moss_refs = ref_latents + [entry.latent for entry in ctrl_entries if getattr(entry, "strength", 0.0) != 0.0]
    if not ref_latents and not moss_refs:
        return 0
    model = getattr(unet, "model", None)
    dit = getattr(model, "diffusion_model", None)
    if dit is None:
        return 0
    dtype_bytes = utils.dtype_to_element_size(getattr(model, "computation_dtype", torch.bfloat16))
    if dynamic_args.moss and moss_refs:
        num_layers = len(getattr(dit, "layers", ()))
        dim = int(getattr(getattr(dit, "video_embedder", None), "out_features", 0) or 0)
        ref_tokens = sum(int(r.shape[-2]) * int(r.shape[-1]) for r in moss_refs if hasattr(r, "shape") and len(r.shape) >= 2)
        ref_batch = max((int(r.shape[0]) for r in moss_refs if hasattr(r, "shape") and len(r.shape) >= 1), default=1)
        kv = uses_reference_kv(dynamic_args.moss_reference_method, bool(dynamic_args.get("moss_kv_cache", True)), bool(ctrl_entries))
        memory = 0
        if kv and num_layers > 0 and dim > 0 and ref_tokens > 0:
            memory += int(ref_batch * num_layers * 2 * ref_tokens * dim * dtype_bytes * 1.5) + 512 * 1024 * 1024
        raw_strength = dynamic_args.get("moss_ref_strength", 1.0)
        base_strength = 1.0 if raw_strength is None else float(raw_strength)
        strengths = [base_strength] * len(ref_latents) + [float(getattr(entry, "strength", 1.0)) for entry in ctrl_entries]
        if dim > 0 and ref_tokens > 0 and any(abs(strength - 1.0) >= 1e-6 for strength in strengths):
            # non-unit strength (incl. 0.0) or weighted control: compact (1,1,1,K)
            # bias vector plus one concatenated split-attention output workspace,
            # which also bounds the tiled mask — the dense (Q,K) mask when an
            # attention override hooks the single call
            video_tokens = int(shape[-2]) * int(shape[-1]) if len(shape) >= 2 else 0
            keys = video_tokens + ref_tokens + 512
            queries = video_tokens + 512 + (0 if kv else ref_tokens)
            if "optimized_attention_override" in ctrl_options:
                memory += int(keys * queries * dtype_bytes)
            else:
                memory += int((keys + int(shape[0]) * queries * dim) * dtype_bytes)
        return memory
    if dynamic_args.krea2:
        patch = max(1, int(getattr(dit, "patch", 2) or 2))
        ref_tokens = sum(((int(r.shape[-2]) + patch - 1) // patch) * ((int(r.shape[-1]) + patch - 1) // patch) for r in ref_latents if hasattr(r, "shape") and len(r.shape) >= 2)
        tgt_tokens = ((int(shape[-2]) + patch - 1) // patch) * ((int(shape[-1]) + patch - 1) // patch) if len(shape) >= 2 else 0
        if ref_tokens > 0:
            total_seq = tgt_tokens + ref_tokens + 512
            # Attention bias (L^2 * dtype) + reference token projections/activations
            return int(total_seq * total_seq * dtype_bytes + ref_tokens * 6144 * 4 * dtype_bytes)
    return 0


def sampling_prepare(unet: "UnetPatcher", x: torch.Tensor):
    shape = list(x.shape)
    mem_shape = [(2 if shared.batch_cond_uncond else 1) * shape[0]] + shape[1:]

    unet_inference_memory = unet.memory_required(mem_shape)
    additional_inference_memory = unet.extra_preserved_memory_during_sampling + _reference_inference_memory(unet, shape)
    additional_model_patchers = unet.extra_model_patchers_during_sampling

    if unet.controlnet_linked_list is not None:
        additional_inference_memory += unet.controlnet_linked_list.inference_memory_requirements(unet.model_dtype())
        additional_model_patchers += unet.controlnet_linked_list.get_models()

    if unet.has_online_lora():
        lora_memory = utils.nested_compute_size(unet.weight_wrapper_patches, element_size=utils.dtype_to_element_size(unet.model.computation_dtype))
        additional_inference_memory += lora_memory

    memory_management.load_models_gpu(models=[unet] + additional_model_patchers, memory_required=unet_inference_memory + additional_inference_memory, minimum_memory_required=unet_inference_memory // 2 + additional_inference_memory)

    real_model = unet.model

    percent_to_timestep_function = lambda p: real_model.predictor.percent_to_sigma(p)

    for cnet in unet.list_controlnets():
        cnet.pre_run(real_model, percent_to_timestep_function)


def sampling_cleanup(unet: "UnetPatcher"):
    for cnet in unet.list_controlnets():
        cnet.cleanup()

    # Release MOSS-Image cached reference KV (~2+ GB VRAM) & step caches before VAE decode / Hires.
    dynamic_args.moss_ref_kv = None
    dit = getattr(getattr(unet, "model", None), "diffusion_model", None)
    if callable(clear := getattr(dit, "clear_caches", None)):
        clear()

    memory_management.soft_empty_cache()
