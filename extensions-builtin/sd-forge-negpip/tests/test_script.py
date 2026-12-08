import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import remi_port_harness as harness
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

negpip = harness.load_script(ROOT / "scripts" / "negpip.py", "negpip_under_test")

from lib_negpip import anima as negpip_anima  # noqa: E402
from lib_negpip import sd as negpip_sd  # noqa: E402

from backend.nn.anima import SelfCrossAttention  # noqa: E402
from backend.nn.unet import CrossAttention  # noqa: E402
from backend.sampling import condition, sampling_function  # noqa: E402


class _Model:
    is_anima_engine = True

    def __init__(self, dit):
        self.forge_objects = SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=dit)))
        self.text_processing_engine_anima = SimpleNamespace(tokenize_line=lambda line: [])

    def is_webui_legacy_model(self):
        return False

    def get_learned_conditioning(self, prompt):
        return [torch.ones(2, 2) for _ in prompt]


class _DiT(torch.nn.Module):
    def forward(self, x, timesteps, context, padding_mask=None, **kwargs):
        return x


@pytest.fixture
def anima(monkeypatch):
    dit = _DiT()
    model = _Model(dit)
    monkeypatch.setattr(negpip_anima, "shared", SimpleNamespace(sd_model=model))  # the real one loads a checkpoint
    monkeypatch.setattr(negpip.NegPiP, "_patched", [False, False])
    monkeypatch.setattr(negpip, "on_cfg_denoiser", lambda callback: None)  # keep the global callback list clean
    originals = SelfCrossAttention.forward, condition.compile_conditions, sampling_function.compile_conditions
    yield model, dit, originals
    negpip_anima.patch_anima_negpip(negpip.NegPiP, unpatch=True)


def _process(model, prompt="a cat, (dog:-1)"):
    return SimpleNamespace(sd_model=model, prompts=[prompt], negative_prompts=[""], scripts=SimpleNamespace(scripts=[]), script_args=[], extra_generation_params={})


def _assert_restored(model, dit, originals):
    assert (SelfCrossAttention.forward, condition.compile_conditions, sampling_function.compile_conditions) == originals
    assert "get_learned_conditioning" not in model.__dict__ and "forward" not in dit.__dict__


@pytest.mark.parametrize("finish", ["cleanup", "postprocess"])
def test_anima_batch_hooks_the_model_and_finishing_unhooks_it(anima, finish):
    model, dit, originals = anima
    script = negpip.NegPiP()
    p = _process(model)

    script.process_batch(p)
    assert script.active and script.is_anima
    assert negpip.NegPiP._patched == [False, True]
    assert SelfCrossAttention.forward is not originals[0]
    assert "get_learned_conditioning" in model.__dict__ and "forward" in dit.__dict__
    assert p.extra_generation_params == {"NegPiP": True}
    assert p.cached_c == [None] * 3 and p.cached_uc == [None] * 3  # conditioning is encoded again, through the hook

    getattr(script, finish)(p)
    assert not script.active
    assert negpip.NegPiP._patched == [False, False]
    _assert_restored(model, dit, originals)

    script.cleanup(p)  # cleanup after postprocess (or twice) is harmless
    _assert_restored(model, dit, originals)


def test_every_sampling_pass_gets_the_negative_prompt_transfer(anima):
    """Forge copies forge_objects again after process_batch, right before each pass samples: a
    modifier put on the UNet in process_batch never ran ((aqua hair:-x) in the negative prompt
    gave the same images whatever the transfer did, Anima 2B on a GPU)."""
    from backend.patcher.unet import UnetPatcher

    class Unet(SimpleNamespace):
        add_conditioning_modifier = UnetPatcher.add_conditioning_modifier
        append_model_option = UnetPatcher.append_model_option

        def clone(self):
            return Unet(model=self.model, model_options={key: list(value) for key, value in self.model_options.items()})

    model, _dit, _originals = anima
    script = negpip.NegPiP()
    p = _process(model)
    script.process_batch(p)
    for _pass in ("first pass", "Hires. fix"):
        # what processing does before each pass: a fresh copy of the model's objects
        model.forge_objects.unet = Unet(model=model.forge_objects.unet.model, model_options={})
        script.process_before_every_sampling(p)
        assert model.forge_objects.unet.model_options["conditioning_modifiers"] == [negpip_anima.transfer_negative_prompt_negatives]

    script.cleanup(p)
    model.forge_objects.unet = Unet(model=model.forge_objects.unet.model, model_options={})
    script.process_before_every_sampling(p)  # NegPiP off: nothing added
    assert model.forge_objects.unet.model_options == {}


def test_a_batch_without_negative_weights_leaves_the_previous_hooks_undone(anima):
    model, dit, originals = anima
    script = negpip.NegPiP()
    script.process_batch(_process(model))
    assert script.active

    # The next batch (e.g. a later job) has no negative weight: the old hooks go
    p = _process(model, "a cat, (dog:1.2)")
    script.process_batch(p)
    assert not script.active and p.extra_generation_params == {}
    assert negpip.NegPiP._patched == [False, False]
    _assert_restored(model, dit, originals)


class _HiresProcess(SimpleNamespace):
    """Records the Hires conditioning encoded by whichever model is loaded."""

    def calculate_hr_conds(self):
        if self.hr_c is not None:
            return
        self.hr_c = negpip_anima.shared.sd_model.get_learned_conditioning(["(dog:-1)"])
        self.encodes += 1


def _hires_process(model):
    p = _process(model)
    return _HiresProcess(**vars(p), hr_c="first model's", hr_uc="first model's", encodes=0)


def test_a_hires_checkpoint_is_hooked_and_its_conditioning_encoded_again(anima):
    model, dit, originals = anima
    script = negpip.NegPiP()
    p = _hires_process(model)
    script.process_batch(p)
    p.cached_hr_c = ["stale", "stale", "stale"]

    # The Hires pass loaded another checkpoint (and encoded with it, unhooked)
    hires_dit = _DiT()
    hires_model = _Model(hires_dit)
    p.sd_model = negpip_anima.shared.sd_model = hires_model
    script.before_hr(p)

    assert script.active and script.is_hr
    assert negpip_anima.patched_engine() is hires_model
    assert "get_learned_conditioning" in hires_model.__dict__ and "forward" in hires_dit.__dict__
    assert "get_learned_conditioning" not in model.__dict__ and "forward" not in dit.__dict__
    assert p.encodes == 1 and "c_negpip_mask" in p.hr_c  # encoded again, through the hook
    assert p.cached_hr_c == [None] * 3

    script.cleanup(p)
    _assert_restored(hires_model, hires_dit, originals)


def test_the_same_model_in_hires_keeps_its_conditioning(anima):
    model, _dit, _originals = anima
    script = negpip.NegPiP()
    p = _hires_process(model)
    script.process_batch(p)
    script.before_hr(p)
    assert script.active and p.encodes == 0 and p.hr_c == "first model's"
    assert negpip_anima.patched_engine() is model


def test_a_hires_checkpoint_that_is_not_anima_turns_negpip_off_visibly(anima):
    model, dit, originals = anima
    script = negpip.NegPiP()
    p = _hires_process(model)
    script.process_batch(p)

    hires_model = _Model(_DiT())
    hires_model.is_anima_engine = False
    p.sd_model = negpip_anima.shared.sd_model = hires_model
    script.before_hr(p)

    assert not script.active and p.encodes == 0
    assert negpip.NegPiP._patched == [False, False]
    _assert_restored(model, dit, originals)
    assert "NegPiP off in Hires" in str(p.extra_generation_params)


# Forge's attention parser reads "(foo:- 1)" as the literal text "foo:- 1" at
# weight 1.1 (no space may follow the minus); "(foo:-1.)" is weight -1.
# A colon may sit in the text (Danbooru tags such as ":d", "re:zero"); a
# bracket after an escaped backslash and an escape ("\\\\\\(") is literal.
_NOT_NEGATIVE = ["a cat, (foo:- 1)", "a cat, (foo:-0)", "a cat, (foo:- .5)", r"a cat, \\\(x:-1)"]
_NEGATIVE = {
    "a cat, (foo:-1)": -1.0, "a cat, (foo:-0.5)": -0.5, "a cat, (foo:-.5)": -0.5, "a cat, (foo:-1.)": -1.0, "a cat, (foo : -2 )": -2.0,
    "a cat, (:d:-1)": -1.0, "a cat, (re:zero:-0.5)": -0.5,
}


@pytest.mark.parametrize("prompt", _NOT_NEGATIVE)
def test_anima_text_the_parser_reads_as_no_negative_weight_installs_nothing(anima, prompt):
    model, dit, originals = anima
    script = negpip.NegPiP()
    p = _process(model, prompt)
    script.process_batch(p)
    assert not script.active and p.extra_generation_params == {} and p.prompts == [prompt]
    assert negpip.NegPiP._patched == [False, False]
    _assert_restored(model, dit, originals)


@pytest.mark.parametrize("prompt", list(_NEGATIVE))
def test_anima_negative_weights_install_the_hooks(anima, prompt):
    model, _dit, _originals = anima
    script = negpip.NegPiP()
    p = _process(model, prompt)
    script.process_batch(p)
    assert script.active and p.extra_generation_params == {"NegPiP": True}
    assert p.prompts == [prompt]  # Anima reads the weights from the encoder's multipliers


class _SDModel:
    is_sdxl = False

    def __init__(self, unet):
        self.forge_objects = SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=unet)))
        self.text_processing_engine = SimpleNamespace(tokenize_line=lambda line: (None, len(line.split())))

    def is_webui_legacy_model(self):
        return True


class _SamplerConfig:
    def __init__(self, second_order):
        self.second_order = second_order

    def total_steps(self, steps):
        return steps * 2 if self.second_order else steps


@pytest.fixture
def sd(monkeypatch):
    import modules

    # sd_samplers needs the WebUI; schedule_steps only asks it for total steps
    configs = {"Euler": _SamplerConfig(False), "Heun": _SamplerConfig(True)}
    samplers = types.ModuleType("modules.sd_samplers")
    samplers.find_sampler_config = lambda name: configs.get(name)
    monkeypatch.setitem(sys.modules, "modules.sd_samplers", samplers)
    monkeypatch.setattr(modules, "sd_samplers", samplers, raising=False)
    model = _SDModel(torch.nn.Module())
    monkeypatch.setattr(negpip_sd, "shared", SimpleNamespace(sd_model=model))  # the real one loads a checkpoint
    monkeypatch.setattr(negpip.NegPiP, "_patched", [False, False])
    monkeypatch.setattr(negpip, "on_cfg_denoiser", lambda callback: None)
    script = negpip.NegPiP()
    encoded = []

    def cond_dealer(p, target):  # the text encoder is not loaded
        encoded.append(target)
        return torch.zeros(1, 2, 6), 2

    monkeypatch.setattr(script, "_cond_dealer", cond_dealer)
    yield model, script, encoded
    negpip_sd.patch_sd_negpip(None, negpip.NegPiP, unpatch=True)


def _sd_process(model, prompt):
    p = _process(model, prompt)
    p.steps, p.batch_size, p.sampler_name = 20, 1, "Euler"
    return p


@pytest.mark.parametrize("prompt", _NOT_NEGATIVE)
def test_sd_text_the_parser_reads_as_no_negative_weight_is_left_in_the_prompt(sd, prompt):
    # It used to be cut from the prompt, then float("- 1") raised
    model, script, encoded = sd
    p = _sd_process(model, prompt)
    script.process_batch(p)
    assert not script.active and p.extra_generation_params == {} and encoded == []
    assert p.prompts == [prompt]


@pytest.mark.parametrize(("prompt", "weight"), list(_NEGATIVE.items()))
def test_sd_negative_weights_are_moved_out_of_the_prompt_and_encoded(sd, prompt, weight):
    model, script, encoded = sd
    p = _sd_process(model, prompt)
    script.process_batch(p)
    assert script.active and p.extra_generation_params == {"NegPiP": True}
    assert p.prompts == ["a cat, "]
    text = prompt[prompt.index("(") + 1 : prompt.rindex(":")]
    assert encoded == [(text, weight)] and script.conds_all[0][0][2] == 2


# The labels Forge's calc_cond_uncond_batch gives a batched CFG call: [uncond, cond], a row each
_UNCOND_COND = {"cond_or_uncond": [1, 0], "sigmas": torch.ones(1)}

# Tokens each negative target encodes to (text tokens + end token, as _cond_dealer counts them)
_TARGET_TOKENS = {"red fur": 2, "blue eyes": 3, "green": 1, "a dark night sky": 4, "ugly": 1, "bad hands": 2}


def test_an_sd_step_applies_every_negative_target_of_its_schedule_entry(monkeypatch):
    monkeypatch.setattr(negpip, "on_cfg_denoiser", lambda callback: None)
    script = negpip.NegPiP()
    script.active, script.is_anima, script.is_hr = True, False, False
    script.is_xl, script.batch_size = False, 1
    script.has_hr_p = script.has_hr_n = False
    # The text encoder is not loaded: each target encodes to its own random tokens
    monkeypatch.setattr(script, "_cond_dealer", lambda p, target: (torch.randn(1, _TARGET_TOKENS[target[0]], 6), _TARGET_TOKENS[target[0]]))
    steps = 20
    positive = "a cat, [(red fur:-1), (blue eyes:-1):(green:-1), (a dark night sky:-1):10]"
    script.conds_all = script._calc_conds(None, script._getScheduledNegPip([positive], steps)[0])
    script.unconds_all = script._calc_conds(None, script._getScheduledNegPip(["(ugly:-1), (bad hands:-1)"], steps)[0])

    torch.manual_seed(0)
    attention = CrossAttention(8, context_dim=6, heads=2, dim_head=4)
    attention.to_k.weight = attention.to_v.weight  # a negated value token then reads -key
    seen = []

    def recording_attention(q, k, v, heads, mask=None):
        negated = sum(torch.allclose(v[0, t], -k[0, t]) and not torch.allclose(v[0, t], k[0, t]) for t in range(k.shape[1]))
        seen.append((k.shape[1], negated))
        return q

    monkeypatch.setattr(negpip_sd, "optimized_attention", recording_attention)
    negpip_sd._hook_forward(script, attention, False)
    try:
        # The CFG denoiser's call counter, which Forge picks the prompt entry by
        for step in range(steps):
            script.denoiser_callback(SimpleNamespace(sampling_step=max(0, step - 1), denoiser=SimpleNamespace(step=step)))
            seen.clear()
            with torch.inference_mode():
                attention(torch.randn(2, 5, 8), torch.randn(2, 77, 6), transformer_options=_UNCOND_COND)
            cond_tokens = 2 + 3 if step <= 10 else 1 + 4
            assert seen == [(77 + 1 + 2, 1 + 2), (77 + cond_tokens, cond_tokens)], step  # in row order: uncond, cond
    finally:
        negpip_sd._hook_forward(script, attention, True)


def test_an_sd_step_with_one_negative_target_negates_exactly_its_tokens(monkeypatch):
    monkeypatch.setattr(negpip, "on_cfg_denoiser", lambda callback: None)
    script = negpip.NegPiP()
    script.active, script.is_anima, script.is_hr = True, False, False
    script.is_xl, script.batch_size = False, 1
    script.has_hr_p = script.has_hr_n = False
    target = torch.randn(1, 3, 6)
    monkeypatch.setattr(script, "_cond_dealer", lambda p, t: (target, 3))
    script.conds_all = script._calc_conds(None, script._getScheduledNegPip(["a cat, (blue eyes:-1)"], 20)[0])
    script.unconds_all = script._calc_conds(None, script._getScheduledNegPip(["plain"], 20)[0])
    script.denoiser_callback(SimpleNamespace(sampling_step=0))

    torch.manual_seed(0)
    attention = CrossAttention(8, context_dim=6, heads=2, dim_head=4)
    x, context = torch.randn(2, 5, 8), torch.randn(2, 77, 6)
    uncond, cond = context.chunk(2)
    xn, xp = x.chunk(2)
    # Plain attention over the prompt plus the target, its value tokens negated
    ctx = torch.cat([cond, target], 1)
    v = attention.to_v(ctx)
    v[:, -3:] = -v[:, -3:]
    expected_p = attention.to_out(negpip_sd.optimized_attention(attention.to_q(xp), attention.to_k(ctx), v, attention.heads))
    expected_n = attention(xn, uncond)

    negpip_sd._hook_forward(script, attention, False)
    try:
        with torch.inference_mode():
            out = attention(x, context, transformer_options=_UNCOND_COND)
    finally:
        negpip_sd._hook_forward(script, attention, True)
    assert torch.allclose(out, torch.cat([expected_n, expected_p]), atol=1e-6)


# A negative weight around a nested group: the parser weights the text (the
# Anima mask comes from the parser), but the SD path only moves innermost
# groups out of the prompt, so it has nothing to do there.
_NESTED_ONLY = "a cat, (red, (dog):-1)"


def test_anima_a_nested_negative_weight_installs_the_hooks(anima):
    model, _dit, originals = anima
    script = negpip.NegPiP()
    p = _process(model, _NESTED_ONLY)
    script.process_batch(p)
    assert script.active and p.extra_generation_params == {"NegPiP": True}
    assert negpip.NegPiP._patched == [False, True]
    assert SelfCrossAttention.forward is not originals[0]
    assert p.prompts == [_NESTED_ONLY]


def test_sd_a_nested_negative_weight_alone_leaves_negpip_off(sd):
    model, script, encoded = sd
    p = _sd_process(model, _NESTED_ONLY)
    script.process_batch(p)
    assert not script.active and p.extra_generation_params == {} and encoded == []
    assert p.prompts == [_NESTED_ONLY]
    assert negpip.NegPiP._patched == [False, False]


def test_sd_a_negative_group_holding_prompt_editing_is_left_to_the_parser(sd):
    # "(dog [big:small:5]:-1)" reads as "(dog big:-1)" then "(dog small:-1)"
    # per step, neither of which is in the raw prompt to move out: NegPiP must
    # not negate it a second time on top of the parser's own -1
    model, script, encoded = sd
    prompt = "a cat, (dog [big:small:5]:-1)"
    p = _sd_process(model, prompt)
    script.process_batch(p)
    assert not script.active and encoded == [] and p.prompts == [prompt]
    assert negpip.NegPiP._patched == [False, False]


def test_sd_a_target_removed_at_one_step_is_still_encoded_at_the_next(sd):
    # A plain negative group next to prompt editing elsewhere: two schedule
    # steps, the target encoded for each
    model, script, encoded = sd
    p = _sd_process(model, "a cat, (dog:-1), [red:blue:5]")
    script.process_batch(p)
    assert script.active and "(dog:-1)" not in p.prompts[0]
    assert encoded == [("dog", -1.0)]  # encoded once, used by both entries
    assert [tokens for _step, _cond, tokens in script.conds_all[0]] == [2, 2]


def test_sd_an_edited_group_next_to_a_plain_one_moves_only_the_plain_one(sd):
    model, script, encoded = sd
    prompt = "a cat, (dog [big:small:5]:-1), (tree:-1)"
    p = _sd_process(model, prompt)
    script.process_batch(p)
    assert script.active and p.prompts == ["a cat, (dog [big:small:5]:-1), "]
    assert set(encoded) == {("tree", -1.0)}


def test_sd_a_hires_prompt_target_turns_negpip_on_when_the_base_one_has_none(sd):
    model, script, _encoded = sd
    p = _sd_process(model, "a cat, (dog [big:small:5]:-1)")
    p.hr_prompts = ["a cat, (tree:-1)"]
    script.process_batch(p)
    assert script.active
    assert all(not tokens for _step, _cond, tokens in script.conds_all[0])
    assert [tokens for _step, _cond, tokens in script.hr_conds_all[0]] == [2]


@pytest.mark.parametrize("prompt", ["a cat, (AND:-1)", "a cat, (ADDCOL:-1), [x:y:5]"])
def test_sd_a_weighted_keyword_alone_leaves_the_prompt_and_negpip_off(sd, prompt):
    model, script, encoded = sd
    p = _sd_process(model, prompt)
    script.process_batch(p)
    assert not script.active and encoded == [] and p.prompts == [prompt]


@pytest.mark.parametrize("prompt", ["a cat, [(dog:-1)::5]", "a cat, [:(dog:-1):5]", "a cat, [(dog:-1)|bird]", "a cat, [(dog:-1):(bird:-1):0.3]", "a cat, [(dog:-1)::25]"])
@pytest.mark.parametrize("sampler, hires", [("Euler", False), ("Heun", False), ("Euler", True), ("Heun", True)])
def test_sd_targets_follow_the_entry_forge_picks_for_the_main_prompt(sd, prompt, sampler, hires):
    # At every model call of the pass the negated target is the one the main
    # prompt's entry holds, as Forge builds the schedule (the sampler's total
    # steps; Hires counting on from the base pass) and as reconstruct_cond_batch
    # picks the entry (first end >= the denoiser's call counter)
    from modules.anima_support import schedule_index
    from modules.prompt_parser import get_learned_conditioning_prompt_schedules

    model, script, _encoded = sd
    steps, hr_steps = 10, 6
    p = _sd_process(model, "a cat" if hires else prompt)
    p.steps, p.sampler_name = steps, sampler
    total = steps * 2 if sampler == "Heun" else steps
    reference = (total, None)
    if hires:
        p.hr_prompts, p.hr_second_pass_steps, p.hr_sampler_name = [prompt], hr_steps, sampler
        reference = (total, hr_steps * 2 if sampler == "Heun" else hr_steps)
    script.process_batch(p)
    script.is_hr = hires
    (forge_entries,) = get_learned_conditioning_prompt_schedules([prompt], *reference)
    calls = reference[1] if hires else total
    expected_any = False
    for step in range(calls):
        script.denoiser_callback(SimpleNamespace(sampling_step=0, denoiser=SimpleNamespace(step=step)))
        text = forge_entries[schedule_index([end for end, _ in forge_entries], step)][1]
        expected = "(dog:-1)" in text or "(bird:-1)" in text
        expected_any |= expected
        assert bool(script.c_tokens) == expected, (step, text)  # None: NegPiP stayed off
    assert script.active == expected_any


def test_sd_a_batch_of_prompts_with_different_targets_is_left_to_the_parser(sd):
    # The hook applies one block to the whole batch: rows that disagree keep
    # their text (nothing lost, nothing borrowed) and the reason is recorded
    model, script, encoded = sd
    p = _sd_process(model, "a cat")
    p.prompts = ["a cat", "a cat, (dog:-1)"]
    p.batch_size = 2
    script.process_batch(p)
    assert not script.active and encoded == [] and p.prompts == ["a cat", "a cat, (dog:-1)"]
    assert "NegPiP skipped the batch's prompts" in str(p.extra_generation_params)


def test_sd_rows_are_compared_at_every_rows_switch_steps(sd):
    # Same targets, switched at different steps: between steps 6 and 8 the
    # rows negate different words, which only the second row's ends reveal
    model, script, encoded = sd
    prompts = ["a, [(dog:-1):(cat:-1):5]", "a, [(dog:-1):(cat:-1):8]"]
    p = _sd_process(model, "a cat")
    p.prompts, p.batch_size = list(prompts), 2
    script.process_batch(p)
    assert not script.active and encoded == [] and p.prompts == prompts
    assert "NegPiP skipped the batch's prompts" in str(p.extra_generation_params)


def test_sd_a_target_is_encoded_once_for_every_entry_that_holds_it(sd):
    model, script, encoded = sd
    p = _sd_process(model, "a cat, (dog:-1), [red|blue]")
    script.process_batch(p)
    assert script.active and encoded == [("dog", -1.0)]
    assert all(tokens == 2 for _step, _cond, tokens in script.conds_all[0])


def test_sd_a_batch_with_the_same_targets_and_other_editing_still_gets_negpip(sd):
    # Rows agree on what is negated at every step; the rest of their prompt
    # editing does not matter
    model, script, encoded = sd
    p = _sd_process(model, "a cat")
    p.prompts = ["a cat, (dog:-1), [red:blue:5]", "a cat, (dog:-1)"]
    p.batch_size = 2
    script.process_batch(p)
    assert script.active and encoded == [("dog", -1.0)]
    assert p.prompts == ["a cat, , [red:blue:5]", "a cat, "]
    assert "NegPiP skipped" not in str(p.extra_generation_params)


def test_instantiating_negpip_does_not_leak_cfg_callbacks():
    from modules import script_callbacks

    before = len(script_callbacks.callback_map["callbacks_cfg_denoiser"])
    _a, _b, _c = negpip.NegPiP(), negpip.NegPiP(), negpip.NegPiP()
    assert len(script_callbacks.callback_map["callbacks_cfg_denoiser"]) == before
