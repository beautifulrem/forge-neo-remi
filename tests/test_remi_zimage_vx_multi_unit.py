"""Two or more Z-Image Fun ControlNet-Union units in one DiT call run their control layers on the image
tokens only (ComfyUI's combination); one unit keeps VideoX-Fun's ``[caption, control]`` stream, whose
hints cover the caption tokens. Each unit's caption hint stacked made two units cast the colours."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from backend.nn.dit_control_patch import ZImageFunVXControlNet, ZImageFunVXPatch

_spec = importlib.util.spec_from_file_location("_zimage_fun_vx_helpers", Path(__file__).with_name("test_remi_zimage_fun_vx.py"))
_vx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vx)


def _setup():
    model = ZImageFunVXControlNet.from_state_dict(_vx._released_sd(True, 9), metadata={"control_num_base_layers": "4"})
    dit = _vx._tiny_nextdit()
    g = lambda s: torch.Generator().manual_seed(s)  # noqa: E731
    x, t, ctx = torch.randn(1, 4, 8, 8, generator=g(3)), torch.tensor([0.6]), torch.randn(1, 6, 16, generator=g(4))
    lats = [torch.randn(1, 4, 8, 8, generator=g(5)), torch.randn(1, 4, 8, 8, generator=g(6))]
    return model, dit, (x, t, ctx), lats


def _unit(model, lat, cls=ZImageFunVXPatch, **kw):
    return cls(model, lat, strength=kw.pop("strength", 0.75), masked_latent=torch.zeros(1, 4, 8, 8), **kw)


def _run(dit, inputs, units):
    for u in units:
        u.attach(dit)
    try:
        with torch.inference_mode():
            return dit(*inputs)
    finally:
        for u in units:
            u.detach()


class _ImageOnly(ZImageFunVXPatch):
    """Reference: ComfyUI's Z-Image control, the control layers on the image tokens only."""

    def _compute_call_hints(self, block_args, block_kwargs):
        ctrl, self._ctrl = self._ctrl, None
        if ctrl is None:
            return None
        x = block_args[0]
        freqs = block_args[2] if len(block_args) > 2 else block_kwargs.get("freqs_cis")
        adaln = block_args[3] if len(block_args) > 3 else block_kwargs.get("adaln_input")
        cap_len, n = self._dit._last_cap_len, ctrl.shape[1]
        hs = self.control_model.layer_hints(ctrl, x[:, cap_len : cap_len + n], None, freqs[:, cap_len : cap_len + n], adaln)
        full = []
        for h in hs:
            z = torch.zeros(x.shape, dtype=h.dtype)
            z[:, cap_len : cap_len + n] = h
            full.append(z)
        return {p: full[self._place_index[p]] for p in self.target_layers if p in self._place_index}


def _record(unit, out: list):
    orig = unit._compute_call_hints

    def rec(args, kwargs):
        hints = orig(args, kwargs)
        out.append({k: v.clone() for k, v in (hints or {}).items()})
        return hints

    unit._compute_call_hints = rec
    return unit


def test_caption_hint_only_for_a_single_unit():
    model, dit, inputs, lats = _setup()
    one: list = []
    _run(dit, inputs, [_record(_unit(model, lats[0]), one)])
    cap = dit._last_cap_len
    assert cap > 0 and one and all(h[:, :cap].abs().max() > 0 for h in one[0].values())

    two_a: list = []
    two_b: list = []
    _run(dit, inputs, [_record(_unit(model, lats[0]), two_a), _record(_unit(model, lats[1]), two_b)])
    for rec in (two_a, two_b):
        assert rec and all(h[:, :cap].abs().max() == 0 and h[:, cap:].abs().max() > 0 for h in rec[0].values())


def test_two_units_equal_comfyui_image_only_and_one_unit_is_videox():
    model, dit, inputs, lats = _setup()
    two = _run(dit, inputs, [_unit(model, lats[0]), _unit(model, lats[1])])
    ref = _run(dit, inputs, [_unit(model, lats[0], _ImageOnly), _unit(model, lats[1], _ImageOnly)])
    torch.testing.assert_close(two, ref, rtol=0, atol=0)
    swapped = _run(dit, inputs, [_unit(model, lats[1]), _unit(model, lats[0])])
    torch.testing.assert_close(two, swapped)

    one = _run(dit, inputs, [_unit(model, lats[0])])
    one_img = _run(dit, inputs, [_unit(model, lats[0], _ImageOnly)])
    assert (one - one_img).abs().max() > 1e-4  # a single unit keeps the caption stream


def test_an_idle_unit_does_not_count():
    model, dit, inputs, lats = _setup()
    one = _run(dit, inputs, [_unit(model, lats[0])])
    torch.testing.assert_close(_run(dit, inputs, [_unit(model, lats[0]), _unit(model, lats[1], strength=0.0)]), one, rtol=0, atol=0)

    on = {"v": False}
    window = [_unit(model, lats[0]), _unit(model, lats[1], active=lambda: on["v"])]
    torch.testing.assert_close(_run(dit, inputs, window), one, rtol=0, atol=0)
    on["v"] = True
    ref = _run(dit, inputs, [_unit(model, lats[0], _ImageOnly), _unit(model, lats[1], _ImageOnly)])
    torch.testing.assert_close(_run(dit, inputs, window), ref, rtol=0, atol=0)


def test_attach_and_detach_keep_the_unit_list():
    model, dit, _inputs, lats = _setup()
    a, b = _unit(model, lats[0]), _unit(model, lats[1])
    a.attach(dit)
    a.attach(dit)
    b.attach(dit)
    assert dit.__dict__[ZImageFunVXPatch._UNITS_ATTR] == [a, b]
    a.detach()
    assert dit.__dict__[ZImageFunVXPatch._UNITS_ATTR] == [b]
    b.detach()
    b.detach()
    assert dit.__dict__[ZImageFunVXPatch._UNITS_ATTR] == []
