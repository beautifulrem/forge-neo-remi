"""Asynchronous Double-Buffered Flat-Slab Block-Level Prefetcher for NVIDIA CUDA.

Reduces GPU VRAM usage of unquantized BF16/FP16/FP32 diffusion models by 40–85%
with **0.000000 MAE (bitwise exact)** weights by packing each offloaded sequential
block's parameters into a single 256-byte-aligned pinned CPU byte slab and
overlapping asynchronous H2D DMA transfers of Block ``i + 1`` on a dedicated
``torch.cuda.Stream`` with execution of Block ``i`` on the compute stream using
only two pre-allocated reusable GPU slabs.

Supports all major model families:
- Anima (``blocks``)
- FLUX.1 / FLUX.2 (``double_blocks`` + ``single_blocks``) and FLUX.3 (``single_blocks``)
- Qwen-Image v1 & 2.1 (``transformer_blocks``)
- MOSS-Image (``layers``)
- Z-Image / NextDiT (``layers``)
- SDXL / UNet (``input_blocks`` + ``middle_block`` + ``output_blocks``)

Kill switch: ``REMI_BLOCK_PREFETCH=0``.
"""

from __future__ import annotations

import logging
import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from backend import memory_management
from backend.logging import setup_logger

logger = logging.getLogger("BlockPrefetch")
setup_logger(logger)

ALIGN_BYTES = 256
_ATTR_CONTROLLER = "_remi_block_prefetch_controller"
_ORPHANED_UNPINS: list[torch.Tensor] = []


def _drain_orphaned_unpins() -> None:
    if not _ORPHANED_UNPINS:
        return
    _ORPHANED_UNPINS[:] = [slab for slab in _ORPHANED_UNPINS if not memory_management.unpin_memory(slab)]


def block_prefetch_enabled() -> bool:
    """True unless disabled via ``REMI_BLOCK_PREFETCH=0``."""

    return os.environ.get("REMI_BLOCK_PREFETCH", "1") != "0"


def _align_up(n: int) -> int:
    return (n + (ALIGN_BYTES - 1)) & ~(ALIGN_BYTES - 1)


def unwrap_diffusion_model(model: nn.Module) -> nn.Module:
    """Unwrap Forge ``BaseModel`` containers to their inner ``diffusion_model``."""

    inner = getattr(model, "diffusion_model", None)
    return inner if isinstance(inner, nn.Module) else model


def _extract_unet_blocks(in_blocks: nn.ModuleList, mid_block: Any, out_blocks: nn.ModuleList) -> list[nn.Module]:
    blocks: list[nn.Module] = list(in_blocks)
    if isinstance(mid_block, nn.Module):
        blocks.append(mid_block)
    blocks.extend(out_blocks)
    return blocks


def extract_sequential_blocks(model: nn.Module) -> list[nn.Module]:
    """Return the ordered sequential transformer/UNet blocks for supported architectures."""

    root = unwrap_diffusion_model(model)
    cls_name = root.__class__.__name__
    if cls_name in ("Flux", "IntegratedFluxTransformer2DModel"):
        dbl, sgl = getattr(root, "double_blocks", None), getattr(root, "single_blocks", None)
        if isinstance(dbl, nn.ModuleList) and isinstance(sgl, nn.ModuleList):
            return list(dbl) + list(sgl)
    in_blks, out_blks = getattr(root, "input_blocks", None), getattr(root, "output_blocks", None)
    if isinstance(in_blks, nn.ModuleList) and isinstance(out_blks, nn.ModuleList):
        return _extract_unet_blocks(in_blks, getattr(root, "middle_block", None), out_blks)
    for attr in ("blocks", "transformer_blocks", "layers", "single_blocks"):
        ml = getattr(root, attr, None)
        if isinstance(ml, nn.ModuleList) and len(ml) > 0:
            return list(ml)
    return []


class _StreamOps:
    """Thin abstraction over CUDA streams/events (with synchronous CPU stub for tests)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.is_cuda = device.type == "cuda" and torch.cuda.is_available()
        if self.is_cuda:  # pragma: no cover -- real CUDA stream/event creation
            self.copy_stream = torch.cuda.Stream(device=device)
            self.h2d_events = [torch.cuda.Event(), torch.cuda.Event()]
            self.compute_events = [torch.cuda.Event(), torch.cuda.Event()]
            self.compute_recorded = [False, False]
        else:
            self.copy_stream = None
            self.h2d_events = []
            self.compute_events = []
            self.compute_recorded = [False, False]

    def enqueue_h2d(self, dst_slab: torch.Tensor, src_slab: torch.Tensor, nbytes: int, slot: int) -> None:
        if self.is_cuda and self.copy_stream is not None:  # pragma: no cover -- real CUDA async DMA
            with torch.cuda.stream(self.copy_stream):
                if self.compute_recorded[slot]:
                    self.copy_stream.wait_event(self.compute_events[slot])
                dst_slab[:nbytes].copy_(src_slab, non_blocking=True)
                self.h2d_events[slot].record(self.copy_stream)
            return
        dst_slab[:nbytes].copy_(src_slab)

    def wait_h2d(self, slot: int) -> None:
        if self.is_cuda:  # pragma: no cover -- real CUDA stream sync
            torch.cuda.current_stream(self.device).wait_event(self.h2d_events[slot])

    def record_compute_done(self, slot: int) -> None:
        if self.is_cuda:  # pragma: no cover -- real CUDA event record
            self.compute_events[slot].record(torch.cuda.current_stream(self.device))
            self.compute_recorded[slot] = True

    def synchronize(self) -> None:
        if self.is_cuda and self.copy_stream is not None:  # pragma: no cover -- real CUDA sync
            self.copy_stream.synchronize()
            torch.cuda.current_stream(self.device).synchronize()


@dataclass
class _ParamSlice:
    param: nn.Parameter
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: torch.Size
    cpu_view: torch.Tensor


@dataclass
class _PackedBlock:
    module: nn.Module
    slab_cpu: torch.Tensor
    nbytes: int
    pinned: bool
    slices: list[_ParamSlice]
    gpu_views: list[list[torch.Tensor]]


def _has_active_weight_patch(block: nn.Module) -> bool:
    if hasattr(block, "_orig_mod"):
        return True
    return any(
        hasattr(mod, "_orig_mod") or getattr(mod, "weight_function", None) or getattr(mod, "bias_function", None)
        for mod in block.modules()
    )


def _is_packable_tensor(data: torch.Tensor) -> bool:
    return type(data) is torch.Tensor and data.is_floating_point() and not data.is_meta and not data.is_sparse


def is_packable_block(block: nn.Module, excluded_param_ids: set[int]) -> bool:
    return not _has_active_weight_patch(block) and all(id(p) not in excluded_param_ids and _is_packable_tensor(p.data) for p in block.parameters())


def _find_aliased_ptrs(model: nn.Module) -> set[int]:
    """Return data pointers referenced more than once across ``model`` (shared params or aliased storage)."""

    seen: set[int] = set()
    aliased: set[int] = set()
    for _name, p in model.named_parameters(remove_duplicate=False):
        data = p.data
        if not _is_packable_tensor(data) or data.numel() == 0:
            continue
        ptr = int(data.data_ptr())
        if ptr in seen:
            aliased.add(ptr)
        else:
            seen.add(ptr)
    return aliased


def _collect_block_params(
    block: nn.Module,
    *,
    aliased_ptrs: set[int],
    seen_storages: set[int],
    only_cpu: bool,
    excluded_param_ids: set[int],
) -> list[nn.Parameter] | None:
    if _has_active_weight_patch(block):
        return None
    params: list[nn.Parameter] = []
    local_ids: set[int] = set()
    local_ptrs: set[int] = set()
    for p in block.parameters(recurse=True):
        pid = id(p)
        if pid in local_ids:
            continue
        local_ids.add(pid)
        data = p.data
        if pid in excluded_param_ids or not _is_packable_tensor(data):
            return None
        if data.numel() == 0 or (only_cpu and data.device.type != "cpu"):
            continue
        ptr = int(data.data_ptr())
        if ptr in aliased_ptrs or ptr in seen_storages or ptr in local_ptrs:
            return None
        local_ptrs.add(ptr)
        params.append(p)
    if not params:
        return None
    seen_storages.update(local_ptrs)
    return params


def _pack_block_slab(
    block: nn.Module,
    params: list[nn.Parameter],
) -> _PackedBlock:
    """Pack a block's parameters into one 256-byte-aligned CPU slab in place,
    immediately rebinding each parameter to its slab view (0% RAM duplication)
    and page-locking via Forge's in-place ``memory_management.pin_memory``."""

    layout: list[tuple[nn.Parameter, int, int, torch.dtype, torch.Size]] = []
    total = 0
    for p in params:
        nbytes = p.numel() * p.element_size()
        layout.append((p, total, nbytes, p.dtype, p.shape))
        total = _align_up(total + nbytes)

    slab = torch.empty(total, dtype=torch.uint8)
    slices: list[_ParamSlice] = []
    for p, off, nbytes, dtype, shape in layout:
        src = p.data.detach().to(device="cpu").contiguous()
        slab[off : off + nbytes].copy_(src.reshape(-1).view(torch.uint8))
        cpu_view = slab[off : off + nbytes].view(dtype).view(shape)
        # Rebind immediately so the old parameter storage can be freed right away (0% RAM duplication)
        p.data = cpu_view
        del src
        slices.append(
            _ParamSlice(
                param=p,
                offset=off,
                nbytes=nbytes,
                dtype=dtype,
                shape=shape,
                cpu_view=cpu_view,
            )
        )
    # memory_management.pin_memory requires type name "Parameter"; wrap slab zero-copy without copying storage.
    pin_target = nn.Parameter(slab, requires_grad=False)
    pinned = bool(memory_management.pin_memory(pin_target, memory_management.MAX_PINNED_PREFETCH)) if torch.cuda.is_available() else False
    return _PackedBlock(module=block, slab_cpu=slab, nbytes=total, pinned=pinned, slices=slices, gpu_views=[])


def _bind_views(slices: list[_ParamSlice], views: list[torch.Tensor]) -> None:
    for sl, v in zip(slices, views, strict=True):
        sl.param.data = v


def _bind_cpu_views(slices: list[_ParamSlice]) -> None:
    for sl in slices:
        sl.param.data = sl.cpu_view


def _select_packable_blocks(
    candidates: list[nn.Module],
    *,
    aliased_ptrs: set[int],
    only_cpu: bool,
    min_block_bytes: int,
    excluded_param_ids: set[int],
) -> tuple[list[tuple[nn.Module, list[nn.Parameter], int]], int]:
    seen_storages: set[int] = set()
    selected: list[tuple[nn.Module, list[nn.Parameter], int]] = []
    max_blk_bytes = 0
    for blk in candidates:
        params = _collect_block_params(
            blk, aliased_ptrs=aliased_ptrs, seen_storages=seen_storages, only_cpu=only_cpu, excluded_param_ids=excluded_param_ids
        )
        if not params:
            continue
        est = sum(_align_up(p.numel() * p.element_size()) for p in params)
        if est < min_block_bytes:
            continue
        selected.append((blk, params, est))
        max_blk_bytes = max(max_blk_bytes, est)
    return selected, max_blk_bytes


class BlockPrefetchController:
    """Double-buffered async flat-slab block prefetcher attached via module hooks."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str,
        *,
        blocks: list[nn.Module] | None = None,
        num_resident_blocks: int = 1,
        only_cpu_params: bool = False,
        min_block_bytes: int = 0,
        max_slab_budget_bytes: int | None = None,
        excluded_param_ids: set[int] | None = None,
        stream_ops: _StreamOps | None = None,
    ):
        self._model_ref: weakref.ReferenceType[nn.Module] = weakref.ref(model)
        self.device = torch.device(device)
        self._ops = stream_ops if stream_ops is not None else _StreamOps(self.device)
        self._packed: list[_PackedBlock] = []
        self._gpu_slabs: list[torch.Tensor] = []
        self._handles: list[Any] = []
        self._staged_block: list[int] = [-1, -1]
        self._bound_idx: int | None = None
        self._detached = False
        self._unpin_retry: list[torch.Tensor] = []
        self.resident_blocks: list[nn.Module] = []
        self.total_offloaded_bytes = 0
        self.total_pinned_bytes = 0
        self.gpu_slab_bytes = 0

        all_blocks = list(blocks) if blocks is not None else extract_sequential_blocks(model)
        keep_resident = max(0, int(num_resident_blocks))
        self.resident_blocks = all_blocks[:keep_resident]
        candidates = all_blocks[keep_resident:]
        aliased_ptrs = _find_aliased_ptrs(model)
        raw_candidates, max_blk_bytes = _select_packable_blocks(
            candidates, aliased_ptrs=aliased_ptrs, only_cpu=only_cpu_params, min_block_bytes=min_block_bytes, excluded_param_ids=excluded_param_ids or set()
        )
        total_est_bytes = sum(est for _, _, est in raw_candidates)
        # Double-buffering requires >= 2 offloaded blocks and must strictly save VRAM over keeping them resident
        if len(raw_candidates) < 2 or max_blk_bytes == 0 or (2 * max_blk_bytes) >= total_est_bytes:
            return
        if max_slab_budget_bytes is not None and (2 * max_blk_bytes) > max_slab_budget_bytes:
            return

        self._init_slabs_and_hooks(raw_candidates, max_blk_bytes)

    def _init_slabs_and_hooks(self, raw_candidates: list[tuple[nn.Module, list[nn.Parameter], int]], max_blk_bytes: int) -> None:
        model = self._model_ref()
        if model is not None:
            _release_previous_controller(model)
            setattr(model, _ATTR_CONTROLLER, self)
        try:
            self._gpu_slabs = [
                torch.empty(max_blk_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_blk_bytes, dtype=torch.uint8, device=self.device),
            ]
            # Wait on the allocating stream before the first copy_stream write into a reused allocator block.
            self._ops.record_compute_done(0)
            self._ops.record_compute_done(1)
            self.gpu_slab_bytes = 2 * max_blk_bytes
            for blk, params, _est in raw_candidates:
                packed = _pack_block_slab(blk, params)
                packed.gpu_views = [
                    [slab[sl.offset : sl.offset + sl.nbytes].view(sl.dtype).view(sl.shape) for sl in packed.slices]
                    for slab in self._gpu_slabs
                ]
                _bind_cpu_views(packed.slices)
                self._packed.append(packed)
                self.total_offloaded_bytes += packed.nbytes
                if packed.pinned:
                    self.total_pinned_bytes += packed.nbytes

            self._register_hooks()
            self._prefetch(0)
        except BaseException:
            self.detach()
            raise

    @property
    def offloaded_param_ids(self) -> set[int]:
        return {id(sl.param) for pb in self._packed for sl in pb.slices}

    @property
    def active(self) -> bool:
        return bool(self._packed) and not self._detached

    @property
    def num_offloaded_blocks(self) -> int:
        return len(self._packed)

    def _prefetch(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._packed):
            return
        slot = idx & 1
        if self._staged_block[slot] == idx:
            return
        blk = self._packed[idx]
        self._ops.enqueue_h2d(self._gpu_slabs[slot], blk.slab_cpu, blk.nbytes, slot)
        self._staged_block[slot] = idx

    def _unbind_current(self) -> None:
        if self._bound_idx is None:
            return
        idx = self._bound_idx
        self._bound_idx = None
        slot = idx & 1
        self._ops.record_compute_done(slot)
        _bind_cpu_views(self._packed[idx].slices)

    def _make_pre_hook(self, idx: int):
        def _pre_hook(_mod, _args):
            if self._detached:
                return
            if self._bound_idx is not None:
                self._unbind_current()
            slot = idx & 1
            if self._staged_block[slot] != idx:
                self._prefetch(idx)
            # Overlap H2D of next block on copy_stream while compute_stream executes idx
            if idx + 1 < len(self._packed):
                self._prefetch(idx + 1)
            self._ops.wait_h2d(slot)
            _bind_views(self._packed[idx].slices, self._packed[idx].gpu_views[slot])
            self._bound_idx = idx

        return _pre_hook

    def _make_post_hook(self, idx: int):
        def _post_hook(_mod, _args, _out):
            if self._detached:
                return
            self._unbind_current()
            # Wrap-around prefetch: warm block 0 for the next denoising step
            if idx == len(self._packed) - 1 and len(self._packed) > 1:
                self._prefetch(0)

        return _post_hook

    def _register_hooks(self) -> None:
        for idx, packed in enumerate(self._packed):
            self._handles.append(packed.module.register_forward_pre_hook(self._make_pre_hook(idx)))
            self._handles.append(packed.module.register_forward_hook(self._make_post_hook(idx)))

    def _retry_unpins(self) -> None:
        if not self._unpin_retry:
            return
        remaining: list[torch.Tensor] = []
        for slab in self._unpin_retry:
            if not memory_management.unpin_memory(slab):
                remaining.append(slab)
        self._unpin_retry = remaining

    def _clear_model_attr(self) -> None:
        model = self._model_ref()
        if model is not None and getattr(model, _ATTR_CONTROLLER, None) is self and not self._unpin_retry:
            delattr(model, _ATTR_CONTROLLER)

    def detach(self) -> None:
        """Synchronize streams, remove hooks, unpin CPU slabs in-place, and release GPU slabs."""

        _drain_orphaned_unpins()
        self._retry_unpins()
        if self._detached:
            self._clear_model_attr()
            return
        # Synchronize BEFORE marking detached so a sync failure leaves teardown retryable
        self._ops.synchronize()
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._bound_idx = None
        self._gpu_slabs.clear()
        self._staged_block = [-1, -1]
        while self._packed:
            packed = self._packed.pop()
            # Ensure every parameter points at its CPU view and unregister page-lock in place (0 bytes allocated)
            _bind_cpu_views(packed.slices)
            if packed.pinned:
                if memory_management.unpin_memory(packed.slab_cpu):
                    packed.pinned = False
                else:
                    self._unpin_retry.append(packed.slab_cpu)
            packed.slices.clear()
        self._detached = True
        self._clear_model_attr()

    def __del__(self) -> None:
        try:
            self.detach()
        except Exception:  # pragma: no cover -- interpreter shutdown
            pass

    def __enter__(self) -> BlockPrefetchController:
        return self

    def __exit__(self, *_exc) -> None:
        self.detach()


def detach_block_prefetch(model: nn.Module) -> bool:
    """Detach and clean up any active ``BlockPrefetchController`` attached to ``model``."""

    _drain_orphaned_unpins()
    ctrl = getattr(model, _ATTR_CONTROLLER, None)
    if isinstance(ctrl, BlockPrefetchController):
        ctrl.detach()
        return True
    return False


def _release_previous_controller(model: nn.Module) -> None:
    detach_block_prefetch(model)
    prev = getattr(model, _ATTR_CONTROLLER, None)
    if isinstance(prev, BlockPrefetchController) and prev._detached and prev._unpin_retry:
        _ORPHANED_UNPINS.extend(prev._unpin_retry)
        prev._unpin_retry.clear()
        delattr(model, _ATTR_CONTROLLER)


def _move_resident_to_device(model: nn.Module, ctrl: BlockPrefetchController, dev: torch.device) -> None:
    offloaded_param_ids = ctrl.offloaded_param_ids
    moved: list[tuple[torch.Tensor, torch.device]] = []
    try:
        for p in model.parameters():
            if id(p) not in offloaded_param_ids and p.device != dev:
                orig = p.device
                p.data = p.data.to(dev)
                moved.append((p, orig))
        for buf in model.buffers():
            if buf.device != dev:
                orig = buf.device
                buf.data = buf.data.to(dev)
                moved.append((buf, orig))
    except BaseException:
        for tensor, orig in reversed(moved):
            tensor.data = tensor.data.to(orig)
        raise


def attach_block_prefetch(
    model: nn.Module,
    device: torch.device | str,
    *,
    only_cpu_params: bool = False,
    **kwargs: Any,
) -> BlockPrefetchController | None:
    """Attach a double-buffered flat-slab block prefetcher to ``model``.

    When ``only_cpu_params=False`` (standalone mode), moves non-offloaded modules
    (embedders, final head, and the first ``num_resident_blocks`` blocks) to ``device``
    while keeping all remaining eligible blocks in pinned CPU slabs streamed through
    two reusable GPU slabs. On failure after packing begins, hooks and GPU slabs are
    torn down and partially moved resident tensors are returned to their prior device,
    while already-packed offloaded blocks remain on CPU; callers can retry
    :func:`detach_block_prefetch` if CUDA synchronization fails during rollback.
    Additional keyword arguments are forwarded to :class:`BlockPrefetchController`.
    """

    _release_previous_controller(model)
    if not block_prefetch_enabled():
        return None
    dev = torch.device(device)
    ctrl = BlockPrefetchController(model, dev, only_cpu_params=only_cpu_params, **kwargs)
    if not ctrl.active:
        ctrl.detach()
        return None
    if not only_cpu_params:
        try:
            _move_resident_to_device(model, ctrl, dev)
        except BaseException:
            ctrl.detach()
            raise

    logger.info(
        "BlockPrefetch attached (%s): %d offloaded blocks (%.1f MiB CPU, %.1f MiB pinned) -> %.1f MiB GPU double-buffer",
        unwrap_diffusion_model(model).__class__.__name__,
        ctrl.num_offloaded_blocks,
        ctrl.total_offloaded_bytes / (1024 * 1024),
        ctrl.total_pinned_bytes / (1024 * 1024),
        ctrl.gpu_slab_bytes / (1024 * 1024),
    )
    return ctrl
