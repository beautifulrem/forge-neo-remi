"""Remi: SVDQuant Flux on Nunchaku's Python transformer (``NunchakuFluxTransformer2DModelV2``), behind the
interface ``backend.nn.svdq.SVDQFluxTransformer2DModel`` drives on the C++ engine
(``NunchakuFluxTransformer2dModel``).

Why: the C++ engine runs its W4A4 GEMMs inside the compiled module, where ``svdq_deterministic``
cannot reach them, and their low-rank sums land in a different order on every run: the same seed
gave a slightly different Flux image each time. The Python transformer calls the same kernels
through ``nunchaku.ops``, so with "Repeatable results" on it gives the same image every time.

The Python transformer has no LoRA, no ControlNet, no CPU offload and no attention switch; this
class adds them as the C++ engine has them:

- LoRA: Nunchaku's converter (``to_nunchaku`` against the file's low-rank branches, as the C++
  engine's ``update_lora_params`` runs it) gives tensors under the C++ engine's names; they are
  renamed to the Python modules (``convert_flux_state_dict``, the loader's own mapping) and
  assigned. Every LoRA set starts from the file's tensors. The adaLN modulation layers are AWQ
  W4A16, which has no low-rank branch in Python: theirs runs as a bf16 side branch.
- FLUX.1 Depth / Canny LoRA: the C++ engine's ``_expand_module`` / ``reset_x_embedder`` (plain
  Python on the unquantized modules) widen and narrow ``x_embedder``.
- ControlNet: residuals added after each block as the C++ engine adds them.
- CPU offload: Nunchaku's ``CPUOffloadManager``, one per block kind, low-rank ranks padded to
  the same width across blocks (it copies every block into one buffer layout).
- First-block cache: Nunchaku's cached forward for this model, without ControlNet or offload
  (it runs the blocks itself).
"""

from __future__ import annotations

import gc
import json
import math
from typing import Any, Callable

import torch
import torch.nn as nn

BLOCK_PREFIXES = ("transformer_blocks.", "single_transformer_blocks.")
LOW_RANK = ("proj_down", "proj_up")


# region Pure helpers (CPU-tested)


def v1_base_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The C++ engine's ``_quantized_part_sd``, built from the file as its ``from_pretrained`` builds
    it: the blocks' vectors and low-rank branches, each quantized weight's shape (on ``meta``) and
    an empty low-rank branch for a quantized layer that has none (the AWQ modulation layers)."""

    blocks = {k: v for k, v in state_dict.items() if k.startswith(BLOCK_PREFIXES)}
    base: dict[str, torch.Tensor] = {}
    for k, v in blocks.items():
        if v.ndim == 1:
            base[k] = v
        elif "qweight" in k:
            base[k] = v.to("meta")
            for t in ("lora_up", "lora_down"):
                new_k = k.replace(".qweight", f".{t}")
                if new_k not in blocks:
                    oc, ic = v.shape
                    ic = ic * 2  # packed into INT8
                    base[new_k] = torch.zeros((0, ic) if t == "lora_down" else (oc, 0), device=v.device, dtype=torch.bfloat16)
        elif "lora" in k:
            base[k] = v
    return base


def controlnet_sample(samples: list[torch.Tensor] | None, layer: int, num_layers: int) -> torch.Tensor | None:
    """The ControlNet residual the C++ engine adds after block ``layer`` of ``num_layers``:
    ``samples[layer // ceil(num_layers / len(samples))]`` (diffusers' FluxTransformer2DModel too)."""

    if not samples:
        return None
    return samples[layer // math.ceil(num_layers / len(samples))]


def pad_packed_rank(weight: torch.Tensor, rank: int) -> torch.Tensor:
    """A packed low-rank weight (``proj_down`` / ``proj_up``: ``(features, rank)``, both multiples of
    16) widened to ``rank`` with zero ranks. Nunchaku packs 16x16 tiles, features-major: the new
    ranks are whole zero tiles after each row of tiles, the same as packing the zero-padded weight."""

    features, current = weight.shape
    if rank == current:
        return weight
    if rank < current or rank % 16 or current % 16 or features % 16:
        raise ValueError(f"cannot pad a packed low-rank weight of shape {tuple(weight.shape)} to rank {rank}")
    tiles = weight.reshape(features // 16, current // 16, 256)
    zeros = tiles.new_zeros(features // 16, (rank - current) // 16, 256)
    return torch.cat([tiles, zeros], dim=1).reshape(features, rank)


def pad_plain_rank(down: torch.Tensor, up: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """An unpacked ``(rank, in)`` / ``(out, rank)`` pair widened to ``rank`` with zero ranks."""

    extra = rank - down.shape[0]
    if extra <= 0:
        return down, up
    return torch.cat([down, down.new_zeros(extra, down.shape[1])], dim=0), torch.cat([up, up.new_zeros(up.shape[0], extra)], dim=1)


def is_awq(module: nn.Module) -> bool:
    return hasattr(module, "wzeros") and hasattr(module, "qweight")


def is_w4a4(module: nn.Module) -> bool:
    return hasattr(module, "proj_down") and hasattr(module, "proj_up") and hasattr(module, "qweight")


def _param(value: torch.Tensor, like: torch.Tensor | None) -> nn.Parameter:
    if like is not None:
        value = value.to(device=like.device, dtype=like.dtype)
    return nn.Parameter(value.contiguous(), requires_grad=False)


def load_block_tensors(model: nn.Module, state_dict: dict[str, torch.Tensor], rename: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]) -> list[str]:
    """Assign block tensors named as the C++ engine names them (``transformer_blocks.0.qkv_proj.lora_down``)
    to the Python modules (``rename``: Nunchaku's ``convert_flux_state_dict``). A W4A4 layer's
    ``proj_down`` / ``proj_up`` are replaced whatever their rank; an AWQ layer's go to its side branch
    (rank 0 removes it); a vector is copied in place. Returns the names it did not find."""

    missing: list[str] = []
    touched: set[nn.Module] = set()
    for v1_key, value in rename(dict(state_dict)).items():
        module_name, _, leaf = v1_key.rpartition(".")
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            missing.append(v1_key)
            continue
        if leaf in LOW_RANK and is_w4a4(module):
            setattr(module, leaf, _param(value, getattr(module, leaf)))
            touched.add(module)
        elif leaf in LOW_RANK and is_awq(module):
            down = value if leaf == "proj_down" else None
            up = value if leaf == "proj_up" else None
            set_side_branch(module, down=down, up=up)
        elif isinstance(getattr(module, leaf, None), torch.Tensor) and value.ndim == 1:
            target = getattr(module, leaf)
            if target.shape == value.shape:
                with torch.no_grad():
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
            else:
                setattr(module, leaf, _param(value, target))
        else:
            missing.append(v1_key)
    for module in touched:
        module.rank = int(module.proj_down.shape[1])
    return missing


def set_side_branch(module: nn.Module, *, down: torch.Tensor | None = None, up: torch.Tensor | None = None) -> None:
    """The low-rank side branch of an AWQ W4A16 layer: ``lora_down`` ``(rank, in)`` and ``lora_up``
    ``(out, rank)``, as Nunchaku's converter gives them for the adaLN layers (``lora_up`` already in
    the layer's output order). A rank-0 tensor (the base) clears it."""

    ref = module.wscales
    if down is not None:
        down = down if down.shape[0] > 0 else torch.zeros(0, module.in_features)
        module.lora_down = nn.Parameter(down.to(device=ref.device, dtype=ref.dtype).contiguous(), requires_grad=False)
    if up is not None:
        up = up if up.shape[-1] > 0 else torch.zeros(module.out_features, 0)
        module.lora_up = nn.Parameter(up.to(device=ref.device, dtype=ref.dtype).contiguous(), requires_grad=False)


def side_branch(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    down = getattr(module, "lora_down", None)
    up = getattr(module, "lora_up", None)
    if down is None or up is None or down.shape[0] == 0 or up.shape[1] == 0:
        return None
    rank = min(down.shape[0], up.shape[1])
    return (x.to(down.dtype) @ down[:rank].t()) @ up[:, :rank].t()


def equalise_ranks(blocks: list[nn.Module]) -> int:
    """Pad every low-rank branch to the widest rank its layer has in any of ``blocks`` (blocks of one
    kind), so they share one layout. Zero ranks add nothing to the output. Returns the layers padded."""

    if not blocks:
        return 0
    widest: dict[str, int] = {}
    for block in blocks:
        for name, module in block.named_modules():
            if is_w4a4(module):
                widest[name] = max(widest.get(name, 0), int(module.proj_down.shape[1]))
            elif is_awq(module) and hasattr(module, "lora_down"):
                widest[name] = max(widest.get(name, 0), int(module.lora_down.shape[0]), int(module.lora_up.shape[1]))
    padded = 0
    for block in blocks:
        for name, module in block.named_modules():
            if name not in widest:
                continue
            rank = widest[name]
            if is_w4a4(module) and module.proj_down.shape[1] != rank:
                module.proj_down = _param(pad_packed_rank(module.proj_down.data, rank), module.proj_down)
                module.proj_up = _param(pad_packed_rank(module.proj_up.data, rank), module.proj_up)
                module.rank = rank
                padded += 1
            elif is_awq(module) and hasattr(module, "lora_down") and module.lora_down.shape[0] != rank:
                down, up = pad_plain_rank(module.lora_down.data, module.lora_up.data, rank)
                module.lora_down = _param(down, module.lora_down)
                module.lora_up = _param(up, module.lora_up)
                padded += 1
    return padded


# endregion


try:
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    from nunchaku.caching.utils_v2 import cached_forward_v2
    from nunchaku.lora.flux.nunchaku_converter import fuse_vectors, to_nunchaku
    from nunchaku.lora.flux.utils import is_nunchaku_format
    from nunchaku.models.embeddings import pack_rotemb
    from nunchaku.models.linear import AWQW4A16Linear
    from nunchaku.models.transformers.transformer_flux import NunchakuFluxTransformer2dModel
    from nunchaku.models.transformers.transformer_flux_v2 import NunchakuFluxAttention, NunchakuFluxTransformer2DModelV2, convert_flux_state_dict
    from nunchaku.models.transformers.utils import patch_scale_key
    from nunchaku.models.utils import CPUOffloadManager
    from nunchaku.utils import load_state_dict_in_safetensors, pad_tensor

    AVAILABLE = True
except ImportError:
    AVAILABLE = False


if AVAILABLE:

    class AWQW4A16LinearWithLoRA(AWQW4A16Linear):
        """The adaLN modulation layer with the low-rank side branch the C++ engine gives it."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = super().forward(x)
            extra = side_branch(self, x)
            return output if extra is None else output + extra.to(output.dtype)

    class PythonFluxTransformer(NunchakuFluxTransformer2DModelV2):
        """``NunchakuFluxTransformer2DModelV2`` with the C++ engine's LoRA, ControlNet, offload and
        attention interface (see the module docstring)."""

        @classmethod
        def load(cls, path: str, *, device: torch.device, offload: bool = False, use_pin_memory: bool = True, num_blocks_on_gpu: int = 1, cache_threshold: float = 0.0, attention: str | None = None) -> "PythonFluxTransformer":
            transformer, state_dict, metadata = cls._build_model(path, torch_dtype=torch.bfloat16)
            quantization = json.loads(metadata.get("quantization_config", "{}"))
            weight = str(quantization.get("weight", {}).get("dtype", "int4")).lower()
            precision = "int4" if weight == "int4" else "nvfp4"
            transformer._patch_model(precision=precision, rank=quantization.get("rank", 32))
            transformer = transformer.to_empty(device=device)
            converted = convert_flux_state_dict(state_dict)
            patch_scale_key(transformer, converted)
            transformer.load_state_dict(converted)
            transformer._init_remi(state_dict, device)
            if attention:
                transformer.set_attention_impl(attention)
            transformer.set_cache_threshold(cache_threshold)
            transformer.set_offload(offload, use_pin_memory=use_pin_memory, num_blocks_on_gpu=num_blocks_on_gpu)
            return transformer

        def _init_remi(self, state_dict: dict[str, torch.Tensor], device: torch.device) -> None:
            for module in self.modules():
                if type(module) is AWQW4A16Linear:
                    module.__class__ = AWQW4A16LinearWithLoRA
                    set_side_branch(module, down=torch.zeros(0, module.in_features), up=torch.zeros(module.out_features, 0))
            # what the C++ engine keeps for LoRA (its from_pretrained / update_lora_params / reset_lora)
            self._quantized_part_sd = v1_base_state_dict(state_dict)
            self._unquantized_part_sd = {k: v.to(device) for k, v in state_dict.items() if not k.startswith(BLOCK_PREFIXES)}
            self._unquantized_part_loras: dict[str, torch.Tensor] = {}
            self._quantized_part_vectors: dict[str, torch.Tensor] = {}
            self._original_in_channels = self.config.in_channels
            self.comfy_lora_meta_list: list = []
            self.comfy_lora_sd_list: list = []
            self._device = torch.device(device)
            self._offload_managers: tuple[Any, Any] | None = None
            self._offload_settings: tuple[bool, int] = (True, 1)

        # the C++ engine's methods on the unquantized modules: plain Python, reused as they are
        _expand_module = NunchakuFluxTransformer2dModel._expand_module
        reset_x_embedder = NunchakuFluxTransformer2dModel.reset_x_embedder

        # region LoRA (the C++ engine's flow, block tensors assigned to the Python modules)

        def _update_unquantized_part_lora_params(self, strength: float = 1) -> None:
            device = self._device
            for k, v in self._unquantized_part_loras.items():
                if "lora_A" in k:
                    lora_b = self._unquantized_part_loras[k.replace(".lora_A.", ".lora_B.")]
                    diff_shape = (lora_b.shape[0], v.shape[1])
                    weight_shape = self._unquantized_part_sd[k.replace(".lora_A.", ".")].shape
                    if diff_shape[0] > weight_shape[0] or diff_shape[1] > weight_shape[1]:
                        self._expand_module(".".join(k.split(".")[:-2]), diff_shape)
                elif v.ndim == 1:
                    weight_shape = self._unquantized_part_sd[k].shape
                    if v.shape[0] > weight_shape[0]:
                        module_name = ".".join(k.split(".")[:-1])
                        self._expand_module(module_name, (v.shape[0], self.get_submodule(module_name).weight.shape[1]))
            new_state_dict = {}
            for k in list(self._unquantized_part_sd):
                v = self._unquantized_part_sd[k] = self._unquantized_part_sd[k].to(device)
                if v.ndim == 1 and k in self._unquantized_part_loras:
                    diff = strength * self._unquantized_part_loras[k].to(device=device, dtype=v.dtype)
                    if diff.shape[0] < v.shape[0]:
                        diff = torch.cat([diff, torch.zeros(v.shape[0] - diff.shape[0], device=device, dtype=v.dtype)], dim=0)
                    new_state_dict[k] = v + diff
                elif v.ndim == 2 and k.replace(".weight", ".lora_B.weight") in self._unquantized_part_loras:
                    lora_a = self._unquantized_part_loras[k.replace(".weight", ".lora_A.weight")].to(device=device, dtype=v.dtype)
                    lora_b = self._unquantized_part_loras[k.replace(".weight", ".lora_B.weight")].to(device=device, dtype=v.dtype)
                    if lora_a.shape[1] < v.shape[1]:
                        lora_a = torch.cat([lora_a, torch.zeros(lora_a.shape[0], v.shape[1] - lora_a.shape[1], device=device, dtype=v.dtype)], dim=1)
                    if lora_b.shape[0] < v.shape[0]:
                        lora_b = torch.cat([lora_b, torch.zeros(v.shape[0] - lora_b.shape[0], lora_b.shape[1], device=device, dtype=v.dtype)], dim=0)
                    new_state_dict[k] = v + strength * (lora_b @ lora_a)
                else:
                    new_state_dict[k] = v
            # the C++ engine loads these strictly into a module that holds nothing else; here the blocks are modules too
            result = self.load_state_dict(new_state_dict, strict=False)
            if result.unexpected_keys:
                raise RuntimeError(f"SVDQuant Flux LoRA: unexpected keys {result.unexpected_keys[:5]}")

        def _base_block_tensors(self) -> dict[str, torch.Tensor]:
            base = {k: v for k, v in self._quantized_part_sd.items() if "lora" in k}
            base.update(fuse_vectors({}, self._quantized_part_sd, 1))
            return base

        def _load_blocks(self, state_dict: dict[str, torch.Tensor]) -> None:
            offload = self._offload_managers is not None
            self._drop_offload()
            missing = load_block_tensors(self, state_dict, convert_flux_state_dict)
            if missing:
                raise RuntimeError(f"SVDQuant Flux LoRA: no module for {missing[:5]}")
            if offload:
                self.set_offload(True, *self._offload_settings)

        def update_lora_params(self, path_or_state_dict: str | dict[str, torch.Tensor]) -> None:
            state_dict = dict(path_or_state_dict) if isinstance(path_or_state_dict, dict) else load_state_dict_in_safetensors(path_or_state_dict)
            if not is_nunchaku_format(state_dict):
                state_dict = to_nunchaku(state_dict, base_sd=self._quantized_part_sd)
            unquantized = {k: state_dict.pop(k).to(self._device) for k in list(state_dict) if "transformer_blocks" not in k}
            if self._unquantized_part_loras or unquantized:
                self._unquantized_part_loras = unquantized
                self._unquantized_part_sd = {k: v for k, v in self._unquantized_part_sd.items() if "pulid_ca" not in k}
                self._update_unquantized_part_lora_params(1)
            vectors = {k: state_dict.pop(k) for k in list(state_dict) if state_dict[k].ndim == 1}
            self._quantized_part_vectors = vectors
            # every LoRA set starts from the file's tensors: a layer this set leaves alone drops the last set's
            tensors = self._base_block_tensors()
            tensors.update(fuse_vectors(vectors, self._quantized_part_sd, 1))
            tensors.update(state_dict)
            self._load_blocks(tensors)

        def reset_lora(self) -> None:
            if self._unquantized_part_loras:
                self._unquantized_part_loras = {}
                self._update_unquantized_part_lora_params(1)
            self._quantized_part_vectors = {}
            self._load_blocks(self._base_block_tensors())
            self.reset_x_embedder()

        # endregion

        def set_attention_impl(self, impl: str) -> None:
            for module in self.modules():
                if isinstance(module, NunchakuFluxAttention):
                    module.set_processor(impl)

        def set_cache_threshold(self, threshold: float) -> None:
            # read by Nunchaku's cached forward and by SVDQFluxTransformer2DModel (cache context per run)
            self.residual_diff_threshold_multi = float(threshold)
            self.residual_diff_threshold_single = -1.0
            self.use_double_fb_cache = False
            self.verbose = False
            self._is_cached = threshold > 0

        # region CPU offload

        def _drop_offload(self) -> None:
            if self._offload_managers is not None:
                self._offload_managers = None
                gc.collect()
                torch.cuda.empty_cache()

        def set_offload(self, offload: bool, use_pin_memory: bool = True, num_blocks_on_gpu: int = 1) -> None:
            self._drop_offload()
            self._offload_settings = (use_pin_memory, max(1, int(num_blocks_on_gpu)))
            if not offload:
                self.to(self._device)
                return
            equalise_ranks(list(self.transformer_blocks))
            equalise_ranks(list(self.single_transformer_blocks))
            on_gpu = [self.x_embedder, self.context_embedder, self.time_text_embed, self.pos_embed, self.norm_out, self.proj_out]
            use_pin_memory, num_blocks_on_gpu = self._offload_settings
            double = CPUOffloadManager(self.transformer_blocks, device=self._device, use_pin_memory=use_pin_memory, on_gpu_modules=on_gpu, num_blocks_on_gpu=num_blocks_on_gpu)
            single = CPUOffloadManager(self.single_transformer_blocks, device=self._device, use_pin_memory=use_pin_memory, on_gpu_modules=[], num_blocks_on_gpu=num_blocks_on_gpu)
            self._offload_managers = (double, single)
            gc.collect()
            torch.cuda.empty_cache()

        @property
        def offload(self) -> bool:
            return getattr(self, "_offload_managers", None) is not None

        def _apply(self, fn, recurse=True):
            # offloaded blocks stay where their manager keeps them; the rest moves as usual
            if getattr(self, "_offload_managers", None) is None:
                return super()._apply(fn, recurse)
            for name, module in self.named_children():
                if name not in ("transformer_blocks", "single_transformer_blocks"):
                    module._apply(fn)
            return self

        # endregion

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor = None,
            pooled_projections: torch.Tensor = None,
            timestep: torch.LongTensor = None,
            img_ids: torch.Tensor = None,
            txt_ids: torch.Tensor = None,
            guidance: torch.Tensor = None,
            joint_attention_kwargs: dict[str, Any] | None = None,
            controlnet_block_samples=None,
            controlnet_single_block_samples=None,
            return_dict: bool = True,
            controlnet_blocks_repeat: bool = False,
        ):
            control = bool(controlnet_block_samples) or bool(controlnet_single_block_samples)
            kwargs = dict(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, pooled_projections=pooled_projections, timestep=timestep, img_ids=img_ids, txt_ids=txt_ids, guidance=guidance, joint_attention_kwargs=joint_attention_kwargs, return_dict=return_dict)
            if self.residual_diff_threshold_multi > 0 and not control and not self.offload:
                return cached_forward_v2(self, **kwargs)
            return self._forward_blocks(**kwargs, controlnet_block_samples=controlnet_block_samples, controlnet_single_block_samples=controlnet_single_block_samples)

        def _forward_blocks(self, *, hidden_states, encoder_hidden_states, pooled_projections, timestep, img_ids, txt_ids, guidance, joint_attention_kwargs, return_dict, controlnet_block_samples, controlnet_single_block_samples):
            # NunchakuFluxTransformer2DModelV2.forward, with ControlNet residuals and offloaded blocks
            hidden_states = self.x_embedder(hidden_states)
            timestep = timestep.to(hidden_states.dtype) * 1000
            if guidance is not None:
                guidance = guidance.to(hidden_states.dtype) * 1000
            temb = self.time_text_embed(timestep, pooled_projections) if guidance is None else self.time_text_embed(timestep, guidance, pooled_projections)
            encoder_hidden_states = self.context_embedder(encoder_hidden_states)
            if txt_ids.ndim == 3:
                txt_ids = txt_ids[0]
            if img_ids.ndim == 3:
                img_ids = img_ids[0]
            image_rotary_emb = self.pos_embed(torch.cat((txt_ids, img_ids), dim=0))
            txt_tokens = encoder_hidden_states.shape[1]
            img_tokens = hidden_states.shape[1]
            image_rotary_emb = image_rotary_emb.reshape([1, txt_tokens + img_tokens, *image_rotary_emb.shape[3:]])
            rotary_emb_txt = pack_rotemb(pad_tensor(image_rotary_emb[:, :txt_tokens, ...], 256, 1))
            rotary_emb_img = pack_rotemb(pad_tensor(image_rotary_emb[:, txt_tokens:, ...], 256, 1))
            rotary_emb_single = pack_rotemb(pad_tensor(image_rotary_emb, 256, 1))

            managers = self._offload_managers
            stream = torch.cuda.current_stream() if managers is not None else None
            if managers is not None:
                managers[0].set_device(hidden_states.device)
                managers[1].set_device(hidden_states.device)
                managers[0].initialize(stream)
            num_double = len(self.transformer_blocks)
            for i, block in enumerate(self.transformer_blocks):
                if managers is not None:
                    block = managers[0].get_block(i)
                encoder_hidden_states, hidden_states = block(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states, temb=temb, image_rotary_emb=(rotary_emb_img, rotary_emb_txt), joint_attention_kwargs=joint_attention_kwargs)
                residual = controlnet_sample(controlnet_block_samples, i, num_double)
                if residual is not None:
                    hidden_states = hidden_states + residual.to(hidden_states)
                if managers is not None:
                    managers[0].step(stream)

            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
            if managers is not None:
                managers[1].initialize(stream)
            num_single = len(self.single_transformer_blocks)
            for i, block in enumerate(self.single_transformer_blocks):
                if managers is not None:
                    block = managers[1].get_block(i)
                hidden_states = block(hidden_states=hidden_states, temb=temb, image_rotary_emb=rotary_emb_single, joint_attention_kwargs=joint_attention_kwargs)
                residual = controlnet_sample(controlnet_single_block_samples, i, num_single)
                if residual is not None:
                    hidden_states = torch.cat([hidden_states[:, :txt_tokens], hidden_states[:, txt_tokens:] + residual.to(hidden_states)], dim=1)
                if managers is not None:
                    managers[1].step(stream)

            hidden_states = hidden_states[:, txt_tokens:]
            hidden_states = self.norm_out(hidden_states, temb)
            output = self.proj_out(hidden_states)
            if not return_dict:
                return (output,)
            return Transformer2DModelOutput(sample=output)
