"""Tests for PR 4: NVIDIA CUDA Asynchronous Double-Buffered Flat-Slab
Block-Level Prefetcher across Anima, FLUX.1/2/3, Qwen-Image v1/2.1,
MOSS-Image, Z-Image (NextDiT), and SDXL (UNet)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch import nn

from backend.patcher import block_prefetch as bp


class _DummyBlock(nn.Module):
    def __init__(self, dim: int = 32, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.norm = nn.LayerNorm(dim, dtype=dtype)
        self.fc1 = nn.Linear(dim, dim * 2, dtype=dtype)
        self.fc2 = nn.Linear(dim * 2, dim, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))


class _DummyDiT(nn.Module):
    def __init__(self, n_blocks: int = 6, dim: int = 32, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.stem = nn.Linear(dim, dim, dtype=dtype)
        self.blocks = nn.ModuleList([_DummyBlock(dim, dtype=dtype) for _ in range(n_blocks)])
        self.head = nn.Linear(dim, dim, dtype=dtype)
        self.register_buffer("scale", torch.ones(1, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x) * self.scale
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


class _RecordingStreamOps(bp._StreamOps):
    """Records H2D, wait, and compute-done ordering on CPU to verify double-buffer overlap."""

    def __init__(self, device: torch.device):
        super().__init__(device)
        self.events: list[tuple] = []

    def enqueue_h2d(self, dst_slab: torch.Tensor, src_slab: torch.Tensor, nbytes: int, slot: int) -> None:
        self.events.append(("h2d", slot, nbytes))
        super().enqueue_h2d(dst_slab, src_slab, nbytes, slot)

    def wait_h2d(self, slot: int) -> None:
        self.events.append(("wait_h2d", slot))

    def record_compute_done(self, slot: int) -> None:
        self.events.append(("compute_done", slot))

    def synchronize(self) -> None:
        self.events.append(("sync",))


@pytest.mark.parametrize(
    ("cls_name", "attrs", "expected_count"),
    [
        ("Anima", {"blocks": 4}, 4),
        ("IntegratedFluxTransformer2DModel", {"double_blocks": 2, "single_blocks": 3}, 5),
        ("Flux", {"double_blocks": 1, "single_blocks": 2}, 3),
        ("Flux3", {"single_blocks": 4}, 4),
        ("QwenImageTransformer2DModel", {"transformer_blocks": 5}, 5),
        ("QwenImage21Transformer2DModel", {"transformer_blocks": 3}, 3),
        ("MOSSImage", {"layers": 4}, 4),
        ("NextDiT", {"layers": 6}, 6),
        ("IntegratedUNet2DConditionModel", {"input_blocks": 3, "middle_block": 1, "output_blocks": 3}, 7),
    ],
)
def test_extract_sequential_blocks_all_six_model_families(cls_name, attrs, expected_count):
    class _Holder(nn.Module):
        pass

    _Holder.__name__ = cls_name
    inner = _Holder()
    for name, count in attrs.items():
        if name == "middle_block":
            setattr(inner, name, _DummyBlock(8))
        else:
            setattr(inner, name, nn.ModuleList([_DummyBlock(8) for _ in range(count)]))

    wrapper = nn.Module()
    wrapper.diffusion_model = inner
    blocks = bp.extract_sequential_blocks(wrapper)
    assert len(blocks) == expected_count
    assert bp.extract_sequential_blocks(nn.Linear(4, 4)) == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_double_buffer_prefetch_bitwise_exact_overlap_and_detach(dtype):
    torch.manual_seed(42)
    model = _DummyDiT(n_blocks=5, dim=32, dtype=dtype).eval()
    x = torch.randn(2, 16, 32, dtype=dtype)
    with torch.inference_mode():
        ref = model(x)

    orig_weights = {name: p.data.clone() for name, p in model.named_parameters()}
    ops = _RecordingStreamOps(torch.device("cpu"))
    ctrl = bp.attach_block_prefetch(model, "cpu", num_resident_blocks=1, stream_ops=ops)
    assert ctrl is not None and ctrl.active is True
    assert ctrl.num_offloaded_blocks == 4  # block 0 resident, blocks 1..4 offloaded
    assert len(ctrl.resident_blocks) == 1
    assert ctrl.gpu_slab_bytes == 2 * max(pb.nbytes for pb in ctrl._packed)
    assert ctrl.total_offloaded_bytes >= 4 * min(pb.nbytes for pb in ctrl._packed)

    # Initial slab-allocation stream sync + warm prefetch of offloaded block 0 into slot 0
    assert ops.events == [("compute_done", 0), ("compute_done", 1), ("h2d", 0, ctrl._packed[0].nbytes)]
    ops.events.clear()

    with torch.inference_mode():
        out1 = model(x)
        out2 = model(x)
    # Bitwise identical (0.000000 MAE) across repeated denoising steps
    assert torch.equal(out1, ref)
    assert torch.equal(out2, ref)

    # Verify double-buffering overlap sequence on step 1:
    # Offloaded idx 0 (slot 0) prefetches idx 1 (slot 1) BEFORE waiting on slot 0!
    assert ops.events[0][0] == "h2d" and ops.events[0][1] == 1
    assert ops.events[1] == ("wait_h2d", 0)
    assert ops.events[2] == ("compute_done", 0)
    # Offloaded idx 1 (slot 1) prefetches idx 2 (slot 0) BEFORE waiting on slot 1!
    assert ops.events[3][0] == "h2d" and ops.events[3][1] == 0
    assert ops.events[4] == ("wait_h2d", 1)

    # Detach restores standalone unpinned tensors matching original weights bit-for-bit
    assert bp.detach_block_prefetch(model) is True
    assert bp.detach_block_prefetch(model) is False
    assert ctrl.active is False
    for name, p in model.named_parameters():
        assert not p.data.is_pinned()
        assert torch.equal(p.data, orig_weights[name])
    with torch.inference_mode():
        assert torch.equal(model(x), ref)


def test_skips_lora_patched_shared_storage_and_budget_exceeded(monkeypatch):
    # Env kill switch disables attach cleanly
    model = _DummyDiT(n_blocks=4, dim=16).eval()
    monkeypatch.setenv("REMI_BLOCK_PREFETCH", "0")
    assert bp.block_prefetch_enabled() is False
    assert bp.attach_block_prefetch(model, "cpu") is None
    monkeypatch.delenv("REMI_BLOCK_PREFETCH")

    # Block 1 has an active LoRA weight_function -> skipped; block 5 shares weight storage with block 4 -> BOTH 4 and 5 skipped!
    model7 = _DummyDiT(n_blocks=7, dim=16).eval()
    model7.blocks[1].fc1.weight_function = [lambda w: w]
    model7.blocks[5].fc1.weight = model7.blocks[4].fc1.weight
    with bp.BlockPrefetchController(model7, "cpu", num_resident_blocks=1) as ctrl:
        assert ctrl.active is True
        assert ctrl.num_offloaded_blocks == 3
        assert [pb.module for pb in ctrl._packed] == [model7.blocks[2], model7.blocks[3], model7.blocks[6]]
    assert ctrl.active is False

    # <= 2 equal-sized offloaded blocks cannot strictly save VRAM over 2 slabs -> cleanly declined
    assert bp.attach_block_prefetch(_DummyDiT(n_blocks=2, dim=16), "cpu", num_resident_blocks=0) is None
    # Budget smaller than 2 * max_block_bytes gracefully declines attach
    assert bp.attach_block_prefetch(model7, "cpu", num_resident_blocks=0, max_slab_budget_bytes=16) is None
    # min_block_bytes larger than any block declines attach
    assert bp.attach_block_prefetch(model7, "cpu", num_resident_blocks=0, min_block_bytes=10**9) is None
    # All blocks resident leaves 0 offloaded candidates
    assert bp.attach_block_prefetch(model7, "cpu", num_resident_blocks=10) is None
    # Excluded param ids skip affected blocks
    excl = {id(next(model7.blocks[0].parameters()))}
    ctrl2 = bp.attach_block_prefetch(model7, "cpu", num_resident_blocks=0, excluded_param_ids=excl)
    assert ctrl2 is not None and all(pb.module is not model7.blocks[0] for pb in ctrl2._packed)
    ctrl2.detach()


def test_init_prefetch_failure_sync_failure_and_unpin_retry():
    # 1. Error during initial _prefetch(0) cleans up hooks & slabs before re-raising
    class _FailInitOps(bp._StreamOps):
        def enqueue_h2d(self, dst_slab, src_slab, nbytes, slot):
            raise RuntimeError("cuda h2d init fail")

    model = _DummyDiT(n_blocks=4, dim=16).eval()
    with pytest.raises(RuntimeError, match="cuda h2d init fail"):
        bp.attach_block_prefetch(model, "cpu", num_resident_blocks=0, stream_ops=_FailInitOps(torch.device("cpu")))
    assert getattr(model, bp._ATTR_CONTROLLER, None) is None
    for blk in model.blocks:
        assert len(blk._forward_pre_hooks) == 0 and len(blk._forward_hooks) == 0

    # 2. Failed synchronize() during detach keeps teardown retryable; failed unpin retains slab for retry
    class _FlakySyncOps(bp._StreamOps):
        def __init__(self, device):
            super().__init__(device)
            self.fail_once = True

        def synchronize(self):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("transient sync failure")

    model2 = _DummyDiT(n_blocks=4, dim=16).eval()
    ops2 = _FlakySyncOps(torch.device("cpu"))
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(bp.memory_management, "pin_memory", side_effect=lambda t, _limit: type(t).__name__ == "Parameter"),
    ):
        ctrl = bp.attach_block_prefetch(model2, "cpu", num_resident_blocks=0, stream_ops=ops2)
    assert ctrl is not None and ctrl.total_pinned_bytes == ctrl.total_offloaded_bytes
    with pytest.raises(RuntimeError, match="transient sync failure"):
        ctrl.detach()
    assert ctrl.active is True  # still retryable!
    # Unpin fails first, succeeds on retry
    unpin_calls = {"n": 0}

    def flaky_unpin(_t):
        unpin_calls["n"] += 1
        return unpin_calls["n"] > 4

    with patch.object(bp.memory_management, "unpin_memory", side_effect=flaky_unpin):
        ctrl.detach()
        assert len(ctrl._unpin_retry) == 4
        assert getattr(model2, bp._ATTR_CONTROLLER, None) is ctrl
        ctrl.detach()
        assert len(ctrl._unpin_retry) == 0
        # Attribute cleared once retry queue empties so subsequent detach returns False
        assert getattr(model2, bp._ATTR_CONTROLLER, None) is None
        assert bp.detach_block_prefetch(model2) is False


def test_initial_slab_sync_and_rollback_ownership_on_failures():
    # 1. Initial slab allocation records compute-done events for both slots before first prefetch
    events: list[tuple[str, int]] = []

    class _TrackingOps(bp._StreamOps):
        def record_compute_done(self, slot: int) -> None:
            events.append(("record_compute_done", slot))
            super().record_compute_done(slot)

        def enqueue_h2d(self, dst_slab, src_slab, nbytes, slot) -> None:
            events.append(("enqueue_h2d", slot))
            super().enqueue_h2d(dst_slab, src_slab, nbytes, slot)

    model = _DummyDiT(n_blocks=3, dim=16).eval()
    ctrl = bp.attach_block_prefetch(model, "cpu", num_resident_blocks=0, stream_ops=_TrackingOps(torch.device("cpu")))
    assert ctrl is not None
    assert events[:3] == [("record_compute_done", 0), ("record_compute_done", 1), ("enqueue_h2d", 0)]
    ctrl.detach()

    # 2. If initial prefetch raises AND rollback sync also raises, controller stays published for retry
    class _FailPrefetchAndSyncOps(bp._StreamOps):
        def __init__(self, device):
            super().__init__(device)
            self.fail_sync = True

        def enqueue_h2d(self, dst_slab, src_slab, nbytes, slot) -> None:
            raise RuntimeError("h2d boom")

        def synchronize(self) -> None:
            if self.fail_sync:
                self.fail_sync = False
                raise RuntimeError("sync boom during rollback")

    model_err = _DummyDiT(n_blocks=3, dim=16).eval()
    with pytest.raises(RuntimeError, match="sync boom during rollback"):
        bp.attach_block_prefetch(model_err, "cpu", num_resident_blocks=0, stream_ops=_FailPrefetchAndSyncOps(torch.device("cpu")))
    # Controller stayed discoverable on the model; retry detach removes hooks and clears attribute
    assert getattr(model_err, bp._ATTR_CONTROLLER, None) is not None
    assert bp.detach_block_prefetch(model_err) is True
    assert getattr(model_err, bp._ATTR_CONTROLLER, None) is None

    # 3. Resident migration failure detaches controller cleanly and rolls back moved tensors
    model_mig = _DummyDiT(n_blocks=4, dim=16).eval()
    with (
        patch.object(bp, "_move_resident_to_device", side_effect=RuntimeError("resident OOM")),
        pytest.raises(RuntimeError, match="resident OOM"),
    ):
        bp.attach_block_prefetch(model_mig, "cpu", num_resident_blocks=1)
    assert getattr(model_mig, bp._ATTR_CONTROLLER, None) is None

    # Direct rollback test for _move_resident_to_device when a later parameter .to() raises
    model_rb = _DummyDiT(n_blocks=4, dim=16).eval()
    model_rb.register_buffer("buf_extra", torch.zeros(4))
    ctrl_rb = bp.BlockPrefetchController(model_rb, "cpu", num_resident_blocks=1)
    assert ctrl_rb.active is True
    target_dev = torch.device("cuda", 0)
    to_calls: list[torch.device] = []

    def flaky_to(self_t, dev, *_args, **_kwargs):
        to_calls.append(dev)
        if len(to_calls) == 2 and dev == target_dev:
            raise RuntimeError("mid-migration OOM")
        return self_t.clone()

    with (
        patch.object(torch.Tensor, "to", flaky_to),
        pytest.raises(RuntimeError, match="mid-migration OOM"),
    ):
        bp._move_resident_to_device(model_rb, ctrl_rb, target_dev)
    # First moved parameter was rolled back to CPU
    assert to_calls == [target_dev, target_dev, torch.device("cpu")]
    ctrl_rb.detach()

    # 4. Pending unpins survive reattachment via _ORPHANED_UNPINS and drain once unpin succeeds
    model_re = _DummyDiT(n_blocks=3, dim=16).eval()
    bp._ORPHANED_UNPINS.clear()
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(bp.memory_management, "pin_memory", return_value=True),
        patch.object(bp.memory_management, "unpin_memory", return_value=False),
    ):
        c1 = bp.attach_block_prefetch(model_re, "cpu", num_resident_blocks=0)
        assert c1 is not None
        c1.detach()
        assert len(c1._unpin_retry) == 3
        c2 = bp.attach_block_prefetch(model_re, "cpu", num_resident_blocks=0)
        assert c2 is not None and c2 is not c1
        assert len(bp._ORPHANED_UNPINS) == 3
    with patch.object(bp.memory_management, "unpin_memory", return_value=True) as mock_unpin:
        bp.detach_block_prefetch(model_re)
        assert len(bp._ORPHANED_UNPINS) == 0
        assert mock_unpin.call_count >= 6


def test_exception_recovery_restores_bound_block():
    model = _DummyDiT(n_blocks=4, dim=16).eval()
    x = torch.randn(1, 8, 16)
    with torch.inference_mode():
        ref = model(x)

    ctrl = bp.attach_block_prefetch(model, "cpu", num_resident_blocks=0)
    assert ctrl is not None
    boom = {"raise": True}

    def failing_hook(_mod, _args):
        if boom["raise"]:
            raise RuntimeError("injected mid-block failure")

    h = model.blocks[1].fc2.register_forward_pre_hook(failing_hook)
    try:
        with pytest.raises(RuntimeError, match="injected mid-block failure"):
            model(x)
        # Bound index was left set at block 1 after exception
        assert ctrl._bound_idx == 1
        boom["raise"] = False
        # Next forward automatically unbinds the stale block and produces exact output
        with torch.inference_mode():
            out = model(x)
        assert torch.equal(out, ref)
    finally:
        h.remove()
        ctrl.detach()


def test_model_patcher_load_and_unpatch_detach_prefetch():
    from backend.patcher.base import ModelPatcher

    model = _DummyDiT(n_blocks=3, dim=16).eval()
    model.model_lowvram = False
    model.lowvram_patch_counter = 0
    model.model_loaded_weight_memory = 0
    model.model_offload_buffer_memory = 0
    model.current_weight_patches_uuid = None

    patcher = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    ctrl = bp.attach_block_prefetch(model, "cpu", num_resident_blocks=0)
    assert ctrl is not None and ctrl.active is True
    # unpatch_model detaches controller cleanly
    patcher.unpatch_model(unpatch_weights=True)
    assert ctrl.active is False

    # partially_unload also detaches controller cleanly
    ctrl2 = bp.attach_block_prefetch(model, "cpu", num_resident_blocks=0)
    assert ctrl2 is not None and ctrl2.active is True
    patcher.partially_unload(torch.device("cpu"), memory_to_free=0)
    assert ctrl2.active is False

    # ModelPatcher.load with mocked CUDA lowvram invokes attach_block_prefetch
    for m in model.modules():
        if isinstance(m, nn.Linear):
            m.parameters_manual_cast = False
    attached_calls: list[dict] = []

    def fake_attach(mdl, dev, **kw):
        attached_calls.append({"dev": dev, **kw})
        return None

    with (
        patch("backend.patcher.base.memory_management.is_device_cuda", return_value=True),
        patch("backend.patcher.base.memory_management.get_free_memory", return_value=4 * 1024**3),
        patch.object(bp, "attach_block_prefetch", side_effect=fake_attach),
    ):
        patcher.load(device_to=torch.device("cpu"), lowvram_model_memory=1, full_load=False)
    assert len(attached_calls) == 1
    assert attached_calls[0]["only_cpu_params"] is True
    assert attached_calls[0]["num_resident_blocks"] == 0

    # Clone handoff detach(unpatch_all=False) reclaims prefetch slabs immediately
    ctrl3 = bp.attach_block_prefetch(model, "cpu", num_resident_blocks=0)
    assert ctrl3 is not None and ctrl3.active is True
    patcher.detach(unpatch_all=False)
    assert ctrl3.active is False
    assert getattr(model, bp._ATTR_CONTROLLER, None) is None

    # Mixed layout reserve guard declines prefetch when slab + legacy reserve exceeds offload_buffer
    big_legacy = nn.Linear(32, 32)
    offloaded_entries = [(16 * 1024 * 1024, 16 * 1024 * 1024, "extra", big_legacy, {"weight": big_legacy.weight})]
    with (
        patch("backend.patcher.base.memory_management.is_device_cuda", return_value=True),
        patch.object(bp, "attach_block_prefetch", return_value=bp.BlockPrefetchController(model, "cpu", num_resident_blocks=0)) as mock_att,
    ):
        ctrl_attached = mock_att.return_value
        assert ctrl_attached.active is True
        buf_out, ids_out = patcher._maybe_attach_block_prefetch(torch.device("cpu"), 16 * 1024 * 1024, offloaded_entries)
        assert buf_out == 16 * 1024 * 1024
        assert ids_out == set()
        assert ctrl_attached.active is False

    # Repeated partial load still includes previously streamed modules (prev_parameters_manual_cast) in reserve check
    seen_offloaded_counts: list[int] = []
    orig_maybe = patcher._maybe_attach_block_prefetch

    def spy_maybe(dev_to, buf, off_list):
        seen_offloaded_counts.append(len(off_list))
        return orig_maybe(dev_to, buf, off_list)

    with (
        patch("backend.patcher.base.memory_management.is_device_cuda", return_value=True),
        patch("backend.patcher.base.memory_management.get_free_memory", return_value=4 * 1024**3),
        patch.object(bp, "attach_block_prefetch", return_value=None),
        patch.object(patcher, "_maybe_attach_block_prefetch", side_effect=spy_maybe),
    ):
        patcher.load(device_to=torch.device("cpu"), lowvram_model_memory=1, full_load=False)
        patcher.load(device_to=torch.device("cpu"), lowvram_model_memory=1, full_load=False)
    assert len(seen_offloaded_counts) == 2
    assert seen_offloaded_counts[0] > 0 and seen_offloaded_counts[1] == seen_offloaded_counts[0]


def test_load_reserves_two_block_slabs_and_attaches():
    from backend import operations
    from backend.patcher.base import ModelPatcher

    with operations.using_forge_operations(dtype=torch.float32, manual_cast_enabled=True):
        model = _DummyDiT(n_blocks=12, dim=512).eval()
    for block in model.blocks:
        block.norm = nn.Identity()  # small weights stay resident, which only shows on a GPU
    for p in model.parameters():
        nn.init.normal_(p, std=0.02)
    model.__dict__.update(model_lowvram=False, lowvram_patch_counter=0, model_loaded_weight_memory=0, model_offload_buffer_memory=0, current_weight_patches_uuid=None)
    x = torch.randn(1, 4, 512)
    with torch.inference_mode():
        expected = model(x)
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    budget = size // 4
    patcher = ModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    with patch("backend.patcher.base.memory_management.is_device_cuda", return_value=True):
        for _ in range(2):  # a second load finds the first one's pinned weights and streamed modules
            patcher.load(device_to=torch.device("cpu"), lowvram_model_memory=budget)
            ctrl = getattr(model, bp._ATTR_CONTROLLER, None)
            assert ctrl is not None and ctrl.num_offloaded_blocks == 12
            assert ctrl.gpu_slab_bytes <= model.model_offload_buffer_memory
            assert model.model_loaded_weight_memory + model.model_offload_buffer_memory <= budget
            with torch.inference_mode():
                assert torch.equal(model(x), expected)

        # nothing to prefetch when the model fits, or when a LoRA patches every block
        loading = sorted(patcher._load_list(), key=lambda entry: entry[:2], reverse=True)
        assert patcher._block_prefetch_reserve(torch.device("cpu"), loading, 4 * size) == 0
        patcher.patches = {f"blocks.{i}.fc1.weight": [] for i in range(12)}
        assert patcher._block_prefetch_reserve(torch.device("cpu"), loading, budget) == 0
    patcher.unpatch_model(unpatch_weights=True)
