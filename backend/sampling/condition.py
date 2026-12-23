import math
import weakref

import torch


def repeat_to_batch_size(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tensor.shape[0] > batch_size:
        return tensor[:batch_size]
    elif tensor.shape[0] < batch_size:
        return tensor.repeat([math.ceil(batch_size / tensor.shape[0])] + [1] * (len(tensor.shape) - 1))[:batch_size]
    return tensor


class Condition:
    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return self.__class__(cond)

    def process_cond(self, batch_size, device, **kwargs):
        return self._copy_with(repeat_to_batch_size(self.cond, batch_size).to(device))

    def can_concat(self, other):
        if self.cond.shape != other.cond.shape:
            return False
        return True

    def concat(self, others):
        conds = [self.cond]
        for x in others:
            conds.append(x.cond)
        return torch.cat(conds)


class ConditionNoiseShape(Condition):
    def process_cond(self, batch_size, device, area, **kwargs):
        data = self.cond[:, :, area[2] : area[0] + area[2], area[3] : area[1] + area[3]]
        return self._copy_with(repeat_to_batch_size(data, batch_size).to(device))


def tensor_version_meta(t: torch.Tensor) -> tuple:
    return (t.data_ptr(), t.storage_offset(), t.shape, t.stride(), t.dtype, t.device, t._version)


def valid_src_sig(t: torch.Tensor) -> tuple[weakref.ref[torch.Tensor], tuple, int] | None:
    if type(t) is not torch.Tensor or t.is_inference():
        return None
    sig = getattr(t, "_remi_src_sig", None)
    if not isinstance(sig, tuple) or len(sig) != 3:
        return None
    src_ref, src_meta, init_ver = sig
    if not isinstance(src_ref, weakref.ref) or t._version != init_ver:
        return None
    src = src_ref()
    if src is None or type(src) is not torch.Tensor or src.is_inference() or tensor_version_meta(src) != src_meta:
        return None
    return src_ref, src_meta, init_ver


def tag_derived_tensor(src: torch.Tensor, derived: torch.Tensor) -> None:
    sig = valid_src_sig(src)
    src_ref, src_meta = (sig[0], sig[1]) if sig is not None else (weakref.ref(src), tensor_version_meta(src))
    setattr(derived, "_remi_src_sig", (src_ref, src_meta, derived._version))


def stack_single_cond(src: torch.Tensor) -> torch.Tensor | None:
    if torch.compiler.is_compiling() or type(src) is not torch.Tensor or src.is_inference():
        return None
    with torch.inference_mode(False), torch.no_grad():
        out = src.unsqueeze(0).clone(memory_format=torch.contiguous_format)
    tag_derived_tensor(src, out)
    return out


def cast_tracked_tensor(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if not torch.compiler.is_compiling() and valid_src_sig(t) is not None:
        with torch.inference_mode(False), torch.no_grad():
            casted = t.to(dtype)
        if casted is not t:
            tag_derived_tensor(t, casted)
        return casted
    return t.to(dtype)


class ConditionCrossAttn(Condition):
    def process_cond(self, batch_size, device, **kwargs):
        src = self.cond
        if not torch.compiler.is_compiling() and type(src) is torch.Tensor and not src.is_inference() and src.shape[0] == batch_size:
            with torch.inference_mode(False), torch.no_grad():
                moved = src.to(device)
            if moved is not src:
                tag_derived_tensor(src, moved)
            return self._copy_with(moved)
        return super().process_cond(batch_size, device, **kwargs)

    def concat(self, others):
        if not others and not torch.compiler.is_compiling() and type(self.cond) is torch.Tensor and not self.cond.is_inference():
            src = self.cond
            with torch.inference_mode(False), torch.no_grad():
                out = src.clone(memory_format=torch.contiguous_format)
            tag_derived_tensor(src, out)
            return out
        return super().concat(others)


class ConditionConstant(Condition):
    def __init__(self, cond):
        self.cond = cond

    def process_cond(self, batch_size, device, **kwargs):
        return self._copy_with(self.cond)

    def can_concat(self, other):
        if self.cond != other.cond:
            return False
        return True

    def concat(self, others):
        return self.cond


def conditioning_shape(row):
    return tuple((k, v.shape) for k, v in row.items()) if isinstance(row, dict) else row.shape


def _stack_cond_rows(rows):
    if len(rows) == 1 and (stacked := stack_single_cond(rows[0])) is not None:
        return stacked
    from modules.prompt_parser import stack_conditioning

    return stack_conditioning(rows)


def _compile_condition_list(cond: list):
    groups = {}
    for i, row in enumerate(cond):
        groups.setdefault(conditioning_shape(row), []).append(i)
    result = []
    single_all = len(groups) == 1 and len(cond) == 1
    for indices in groups.values():
        compiled = compile_conditions(_stack_cond_rows([cond[i] for i in indices]))[0]
        if not (single_all and indices == [0]):
            compiled["batch_indices"] = indices
        result.append(compiled)
    return result


def compile_conditions(cond):
    if cond is None:
        return None
    if isinstance(cond, list):
        return _compile_condition_list(cond)

    if isinstance(cond, torch.Tensor):
        result = dict(
            cross_attn=cond,
            model_conds=dict(c_crossattn=ConditionCrossAttn(cond)),
        )
        return [result]

    cross_attn = cond["crossattn"]
    if "vector" not in cond:
        # Remi: per-prompt tensors besides the context (NegPiP's mask, Anima-3.8B's connector
        # inputs) go to the model as keyword arguments, batched like the context
        model_conds = {"c_crossattn": ConditionCrossAttn(cross_attn)}
        for key, value in cond.items():
            if key != "crossattn" and isinstance(value, torch.Tensor):
                model_conds[key] = Condition(value)
        return [dict(cross_attn=cross_attn, model_conds=model_conds)]

    pooled_output = cond["vector"]

    result = dict(
        cross_attn=cross_attn,
        pooled_output=pooled_output,
        model_conds=dict(c_crossattn=ConditionCrossAttn(cross_attn), y=Condition(pooled_output)),
    )

    if "guidance" in cond:
        result["model_conds"]["guidance"] = Condition(cond["guidance"])

    return [result]


def compile_weighted_conditions(cond, weights):
    if isinstance(cond, list):
        groups = {}
        for image, composition in enumerate(weights):
            for term, (index, weight) in enumerate(composition):
                key = (term, conditioning_shape(cond[index]), weight)
                groups.setdefault(key, []).append((image, index))
        results = []
        single_all = len(groups) == 1 and len(weights) == 1
        for (_, _, weight), rows in groups.items():
            compiled = compile_conditions(_stack_cond_rows([cond[index] for _, index in rows]))[0]
            if single_all and len(rows) == 1 and rows[0][0] == 0:
                compiled["strength"] = weight
            else:
                compiled.update(batch_indices=[image for image, _ in rows], strength=weight)
            results.append(compiled)
        return results
    transposed = list(map(list, zip(*weights)))
    results = []

    for cond_pre in transposed:
        current_indices = []
        current_weight = 0
        for i, w in cond_pre:
            current_indices.append(i)
            current_weight = w

        if hasattr(cond, "advanced_indexing"):
            feed = cond.advanced_indexing(current_indices)
        elif current_indices == [0] and isinstance(cond, torch.Tensor) and cond.shape[0] == 1:
            feed = cond
        else:
            feed = cond[current_indices]

        h = compile_conditions(feed)
        h[0]["strength"] = current_weight
        results += h

    return results
