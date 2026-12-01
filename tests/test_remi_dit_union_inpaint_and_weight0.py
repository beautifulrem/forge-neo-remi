"""Fun ControlNet-Union units: a weight-0 unit leaves the model untouched, and inpaint inputs follow
VideoX-Fun (masked pixels mid grey, pure inpaint with zero control latents)."""

from types import SimpleNamespace

import torch

from backend.nn.dit_control_patch import DiTControlNetUnionPatcher, Qwen21FunControlNet, union_inpaint_inputs


def test_inpaint_preprocessor_marker_is_pure_inpaint_with_grey_fill():
    cond = torch.full((1, 3, 4, 4), 0.8)
    cond[:, :, :2, :2] = -1.0  # inpaint_global_harmonious marks the masked pixels -1
    control, mask, masked = union_inpaint_inputs(cond, None)
    assert control is None
    assert mask.shape == (1, 1, 4, 4) and mask[0, 0, :2, :2].eq(1).all() and mask.sum() == 4
    assert masked[:, :, :2, :2].eq(0.5).all()
    assert masked[:, :, 2:, 2:].eq(0.8).all()


def test_plain_image_with_mask_keeps_control_and_greys_the_masked_image():
    cond = torch.full((1, 3, 8, 8), 0.2)
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., :2, :] = 1.0
    control, out_mask, masked = union_inpaint_inputs(cond, mask)
    assert control is cond and out_mask is mask
    assert masked[:, :, :4, :].eq(0.5).all() and masked[:, :, 4:, :].eq(0.2).all()  # bilinear, cut at 0.5
    assert union_inpaint_inputs(cond, None) == (cond, None, None)


def test_weight_zero_unit_does_not_patch_the_model():
    ctrl = Qwen21FunControlNet(inner_dim=32, num_attention_heads=2, attention_head_dim=16, mlp_ratio=2, control_in_dim=17, latent_channels=8, num_base_layers=4, control_layers=[0, 2])
    patcher = DiTControlNetUnionPatcher(ctrl)
    patcher.strength = 0.0
    hooks = []
    dit = SimpleNamespace(transformer_blocks=[SimpleNamespace(register_forward_pre_hook=lambda *a, **k: hooks.append(a))])
    dit.register_forward_pre_hook = lambda *a, **k: hooks.append(a)

    def encode(_):
        raise AssertionError("a weight-0 unit must not encode its control image")

    process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=dit)), vae=SimpleNamespace(encode=encode))))
    patcher.process_before_every_sampling(process, torch.zeros(1, 3, 8, 8), None)
    assert patcher._patch is None and hooks == []


def _fake_run(monkeypatch, control_model, family, cond, mask=None, unet=None, **process_kw):
    import backend.nn.dit_control_patch as dcp

    made = {}

    class Recorder:
        def __init__(self, model, latent, **kw):
            made.update(latent=latent, **kw)

        def attach(self, dit):
            made["attached"] = True

        def detach(self):
            pass

    monkeypatch.setattr(dcp, "FunControlNetUnionPatch", Recorder)
    encoded = []

    def encode(pixels):  # (B, H, W, C) -> a latent tagged with the mean pixel value
        encoded.append(pixels)
        b, h, w, _ = pixels.shape
        return torch.full((b, control_model.latent_channels, h // 8, w // 8), float(pixels[..., :3].mean()))

    blocks = [object()] * 4
    dit = SimpleNamespace(layers=blocks, transformer_blocks=blocks)
    unet = unet or SimpleNamespace(load_device=torch.device("cpu"))
    unet.model = SimpleNamespace(diffusion_model=dit, computation_dtype=torch.float32)
    process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet, vae=SimpleNamespace(encode=encode))), **process_kw)
    patcher = dcp.DiTControlNetUnionPatcher.__new__(dcp.DiTControlNetUnionPatcher)
    patcher.__dict__.update(model_patcher=None, control_model=control_model, family=family, strength=1.0, start_percent=0.0, end_percent=1.0, _patch=None)
    patcher.process_before_every_sampling(process, cond, mask)
    made["unet"] = process.sd_model.forge_objects.unet
    return made, encoded


def test_zimage_21_inpaint_unit_gets_the_mask_and_masked_image(monkeypatch):
    """Z-Image counts control_in_dim per 2x2 patch: 2.1 is 33 x 4 = 132, inpaint capable."""
    model = SimpleNamespace(control_in_dim=132, latent_channels=16, patch_size=2, target_layers_for_dit=lambda n: [0], to=lambda **k: None)
    cond = torch.full((1, 3, 16, 16), 0.8)
    cond[:, :, :8, :] = -1.0
    made, encoded = _fake_run(monkeypatch, model, "zimage", cond)
    assert made["attached"] and made["masked_latent"] is not None
    assert made["mask"].sum() == 8 * 16
    assert len(encoded) == 1  # only the masked image: a pure-inpaint unit has zero control latents
    assert made["latent"].abs().sum() == 0
    assert encoded[0][0, :8, :, :3].eq(0.5).all()


def test_zimage_10_control_only_unit_is_unchanged(monkeypatch):
    model = SimpleNamespace(control_in_dim=64, latent_channels=16, patch_size=2, target_layers_for_dit=lambda n: [0], to=lambda **k: None)
    made, encoded = _fake_run(monkeypatch, model, "zimage", torch.full((1, 3, 16, 16), 0.3), mask=torch.ones(1, 1, 16, 16))
    assert made["masked_latent"] is None and len(encoded) == 1


def test_a_unit_given_the_img2img_image_inpaints_with_zero_control(monkeypatch):
    """img2img inpaint, a union unit with no image of its own and no preprocessor: ControlNet hands it
    the img2img image. As a control map that image held the old content of the masked region, so the
    fill redrew the parrot instead of the prompt's bird. It is VideoX-Fun's pure inpaint now: zero
    control latents, the mask, the image with the masked pixels mid grey."""
    import backend.nn.dit_control_patch as dcp

    model = SimpleNamespace(control_in_dim=132, latent_channels=16, patch_size=2, target_layers_for_dit=lambda n: [0], to=lambda **k: None)
    cond = torch.full((1, 3, 16, 16), 0.8)  # no -1 marker: preprocessor "None"
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., :8, :] = 1.0
    none = SimpleNamespace(name="None")

    def run(params):
        patcher = dcp.DiTControlNetUnionPatcher.__new__(dcp.DiTControlNetUnionPatcher)
        patcher.__dict__.update(model_patcher=None, control_model=model, family="zimage", strength=1.0, start_percent=0.0, end_percent=1.0, _patch=None)
        patcher.process_after_running_preprocessors(SimpleNamespace(), params)
        made = {}

        class Recorder:
            def __init__(self, model, latent, **kw):
                made.update(latent=latent, **kw)

            def attach(self, dit):
                pass

        monkeypatch.setattr(dcp, "FunControlNetUnionPatch", Recorder)
        encoded = []

        def encode(pixels):
            encoded.append(pixels)
            b, h, w, _ = pixels.shape
            return torch.full((b, 16, h // 8, w // 8), float(pixels[..., :3].mean()))

        dit = SimpleNamespace(layers=[object()] * 4)
        unet = SimpleNamespace(model=SimpleNamespace(diffusion_model=dit, computation_dtype=torch.float32), load_device=torch.device("cpu"))
        process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet, vae=SimpleNamespace(encode=encode))))
        patcher.process_before_every_sampling(process, cond, mask)
        return made, encoded

    made, encoded = run(SimpleNamespace(preprocessor=none, from_init_image=True))
    assert len(encoded) == 1 and made["latent"].abs().sum() == 0  # no control image encoded
    assert encoded[0][0, :8, :, :3].eq(0.5).all() and encoded[0][0, 8:, :, :3].eq(0.8).all()
    assert made["mask"] is mask
    # the unit's own image (a control map), or a preprocessor's output, stays the control signal
    for params in (SimpleNamespace(preprocessor=none, from_init_image=False), SimpleNamespace(preprocessor=SimpleNamespace(name="canny"), from_init_image=True)):
        made, encoded = run(params)
        assert len(encoded) == 2 and made["latent"].abs().sum() > 0
    # without a mask (plain img2img) the img2img image is still the control (a tile-like use)
    assert dcp.union_inpaint_inputs(cond, None, pure=True) == (cond, None, None)


def test_a_qwen21_union_unit_turns_off_the_img2img_edit_reference(monkeypatch):
    """Qwen-Image-2.1 img2img stores the img2img image as an edit reference (``qwen21_do_reference``,
    on by default): the job became an edit of the image, which kept its content against the control
    map and the inpaint prompt. VideoX-Fun's control and inpaint pipelines never show the image to the
    text encoder. A Fun ControlNet-Union unit turns it off for its job; the next job has it again."""
    import backend.diffusion_engine.base as base
    import backend.nn.dit_control_patch as dcp
    from backend.diffusion_engine.qwen21 import QwenImage21
    from remi.testing import webui_state

    monkeypatch.setattr(base.ForgeDiffusionEngine, "encode_first_stage", lambda self, x, **k: torch.zeros(1, 16, 2, 2))
    engine = object.__new__(QwenImage21)
    engine.ref_latents, engine.ini_latent, engine.is_qwen21_engine = [], None, True
    process = SimpleNamespace(sd_model=engine, init_images=[object()])
    patcher = dcp.DiTControlNetUnionPatcher.__new__(dcp.DiTControlNetUnionPatcher)
    patcher.__dict__.update(family="qwen21", _patch=None)
    x = torch.zeros(1, 3, 16, 16)
    with webui_state({"qwen21_do_reference": True}):
        patcher.process_after_running_preprocessors(process, SimpleNamespace(preprocessor=SimpleNamespace(name="canny"), from_init_image=False))
        engine.encode_first_stage(x)
        assert engine.ini_latent is None
        dcp.restore_init_image_reference(engine)
        engine.encode_first_stage(x)
        assert engine.ini_latent is not None
        # txt2img (no img2img image) and other engines are left alone
        other = SimpleNamespace(is_qwen21_engine=False)
        assert not dcp.turn_off_init_image_reference(SimpleNamespace(sd_model=other, init_images=[object()]))
        assert not dcp.turn_off_init_image_reference(SimpleNamespace(sd_model=engine, init_images=None))
    with webui_state({"qwen21_do_reference": False}):
        assert not dcp.turn_off_init_image_reference(process)


def test_the_qwen21_edit_reference_keys_the_conditioning_cache(monkeypatch):
    """The cached prompt conditioning holds the img2img image Qwen-Image-2.1 encoded as an edit reference.
    The cache was keyed on the prompt and the image only: a job with the reference off (the option, an
    ``override_settings``, or a Union unit turning it off) right after one with it on reused the edit
    conditioning, so turning it off changed nothing (byte-identical images) and the control map ghosted
    over the img2img image even at denoise 1.0."""
    from remi.testing import webui_state

    with webui_state() as state:
        from modules import processing
        from modules.processing import StableDiffusionProcessing

        monkeypatch.setattr(processing, "opts", state.opts)
        keys = {}
        for qwen21 in (False, True):
            engine = SimpleNamespace(is_qwen21_engine=qwen21, init_image_reference_off=False)
            p = SimpleNamespace(width=1024, height=1024, distilled_cfg_scale=3.5, sd_model=engine)
            for option in (True, False):
                state.opts.data["qwen21_do_reference"] = option
                for off in (False, True):
                    engine.init_image_reference_off = off
                    keys[qwen21, option, off] = StableDiffusionProcessing.cached_params(p, ["a bronze statue"], 8, {}, None)
        states = [(o, f) for o in (True, False) for f in (False, True)]
        qwen = [keys[True, *s] for s in states]
        assert all(a != b for i, a in enumerate(qwen) for b in qwen[i + 1 :])
        assert all(keys[False, *s] == keys[False, True, False] for s in states)  # other models: no extra misses


def test_zimage_21_control_without_inpaint_gets_a_grey_inpaint_image(monkeypatch):
    """A Z-Image 2.x control unit with no inpaint (txt2img pose, canny, multi): the inpaint channels hold
    a mid-grey picture through the VAE, as VideoX-Fun's z_image_fun control examples and ComfyUI give the
    model. A zero latent there made the model draw the control map itself (a pose skeleton's green and
    black background). Qwen-Image-2.1's pipeline encodes no image there, so it keeps a zero latent."""
    model = SimpleNamespace(control_in_dim=132, latent_channels=16, patch_size=2, target_layers_for_dit=lambda n: [0], to=lambda **k: None)
    cond = torch.full((1, 3, 16, 16), 0.3)
    made, encoded = _fake_run(monkeypatch, model, "zimage", cond)
    assert made["mask"] is None and made["masked_latent"] is not None
    assert len(encoded) == 2 and encoded[0][..., :3].eq(0.5).all() and encoded[1][..., :3].eq(0.3).all()
    assert made["masked_latent"].eq(0.5).all()  # the grey picture's latent, not zeros

    qwen = SimpleNamespace(control_in_dim=33, latent_channels=16, patch_size=1, target_layers_for_dit=lambda n: [0], to=lambda **k: None)
    made, encoded = _fake_run(monkeypatch, qwen, "qwen21", cond)
    assert made["masked_latent"] is None and len(encoded) == 1


def test_the_control_model_gets_room_before_it_moves_to_the_gpu(monkeypatch):
    """The union control model was moved to the GPU outside the memory manager, which still held the
    DiT from the last job: on an L4 (24 GB) the Z-Image 2.1 union raised CUDA out of memory and the
    unit was skipped. The memory manager frees its size (weights in the sampling dtype) first."""
    import backend.nn.dit_control_patch as dcp
    from backend import memory_management

    calls = []
    monkeypatch.setattr(memory_management, "free_memory", lambda required, device, keep_loaded=(): calls.append(("free", required, device.type)))
    monkeypatch.setattr(memory_management, "extra_reserved_memory", lambda: 100)
    weights = [torch.zeros(10, 10), torch.zeros(5)]  # 105 floats, 2 bytes each in bf16

    class Model(SimpleNamespace):
        def parameters(self):
            return iter(weights)

        def buffers(self):
            return iter([torch.zeros(3, dtype=torch.int64)])  # 24 bytes, not cast

        def to(self, **kwargs):
            calls.append(("to", kwargs["device"].type))

    model = Model(control_in_dim=64, latent_channels=16, patch_size=2, target_layers_for_dit=lambda n: [0])
    assert dcp.make_room_for(model, torch.device("cuda"), torch.bfloat16) == 105 * 2 + 24 + 100
    assert calls == [("free", 334, "cuda")]
    calls.clear()
    assert dcp.make_room_for(model, torch.device("cpu"), torch.bfloat16) == 0 and calls == []
    # in a job: the room is made before the move
    import backend.nn.dit_control_patch as dcp2

    monkeypatch.setattr(dcp2, "make_room_for", lambda m, device, dtype: calls.append(("free", device.type)))
    _fake_run(monkeypatch, model, "zimage", torch.full((1, 3, 16, 16), 0.3))
    assert calls == [("free", "cpu"), ("to", "cpu")]


def test_a_union_unit_keeps_room_for_its_hints_while_sampling(monkeypatch):
    """Two Qwen-Image-2.1 union units ran out of memory on a 24 GB card: each holds a hint per target
    layer (16 of 4096 tokens x 4096 wide, with CFG) through the DiT call, memory the sampler's estimate
    left out (1.4 GB free). The unit asks the sampler to keep it free, on this pass's copy of the UNet."""
    import backend.nn.dit_control_patch as dcp

    class Unet:
        load_device = torch.device("cpu")

        def __init__(self, preserved=0):
            self.preserved = preserved

        def clone(self):
            return Unet(self.preserved)

        def add_extra_preserved_memory_during_sampling(self, n):
            self.preserved += n

    monkeypatch.setattr(dcp, "make_room_for", lambda *a: 0)
    qwen = SimpleNamespace(control_in_dim=64, latent_channels=16, inner_dim=32, target_layers_for_dit=lambda n: [0, 2], to=lambda **k: None)
    shared = Unet()
    made, _ = _fake_run(monkeypatch, qwen, "qwen21", torch.full((1, 3, 64, 64), 0.3), unet=shared, batch_size=2, cfg_scale=2.5)
    # latent 8 x 8 -> 16 tokens of 2 x 2; 2 target hints + 1; batch 2 with the negative prompt; float32
    assert made["unet"] is not shared and shared.preserved == 0
    assert made["unet"].preserved == 3 * 4 * 16 * 32 * 4
    made, _ = _fake_run(monkeypatch, qwen, "qwen21", torch.full((1, 3, 64, 64), 0.3), unet=Unet(), cfg_scale=1.0)
    assert made["unet"].preserved == 3 * 1 * 16 * 32 * 4
    # the Z-Image VideoX-Fun 2.x model also holds its refiner hints and refined control tokens
    vx = SimpleNamespace(dim=8, patch_size=2, control_noise_refiner=[0, 1])
    assert dcp.hint_memory(vx, torch.zeros(1, 16, 16, 16), [0, 2, 4], 1, torch.bfloat16) == (3 + 2 + 1) * 64 * 8 * 2


def test_usage_docs_give_the_union_weights_the_reference_runs_support():
    """Z-Image 2.1 pose at 1.0 draws the map's colours into the picture in VideoX-Fun's own pipeline too (on Remi's
    noise the same images; on its own noise 3 of 24 T-pose runs), and a body-only skeleton does from 0.9 (a full
    dw_openpose map held at 0.95 on four seeds of four); two or more units combine as in ComfyUI (image tokens only,
    test_remi_zimage_vx_multi_unit.py): usage.md and its translation say so."""

    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs" / "remi-webui"
    en = (root / "usage.md").read_text(encoding="utf-8")
    zh = (root / "usage.zh-CN.md").read_text(encoding="utf-8")
    for needle in ("full `dw_openpose` map (hands and face included) at a weight of about 0.9 to 0.95", "body-only skeleton seldom holds", "combined as in ComfyUI", "**High res only**", "below denoise 1"):
        assert needle in en, needle
    for needle in ("完整的 `dw_openpose` 图（含手与脸），权重约 0.9 到 0.95", "只有躯干的骨架在任何权重下都很少能保持姿态", "按 ComfyUI 的方式组合", "**仅高分辨率**", "重绘幅度低于 1"):
        assert needle in zh, needle
