import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

sys.argv = sys.argv[:1]  # modules.shared parses sys.argv on import
EXTENSION_PATH = Path(__file__).parents[1]
for path in (str(EXTENSION_PATH.parents[1]), str(EXTENSION_PATH)):
    if path not in sys.path:
        sys.path.insert(0, path)

from lib_negpip import anima as negpip_anima  # noqa: E402

from backend.nn.anima import SelfCrossAttention  # noqa: E402
from backend.sampling import condition, sampling_function  # noqa: E402
from modules.anima_support import NEGPIP_CONTEXT_MASK_KEY, NEGPIP_MASK_KEY  # noqa: E402


class _Engine:
    """Stands in for AnimaTextProcessingEngine: per-line T5 weight multipliers."""

    def __init__(self, multipliers):
        self.multipliers = multipliers

    def tokenize_line(self, line):
        return [SimpleNamespace(t5_multipliers=chunk) for chunk in self.multipliers[line]]


class _Prompt(list):
    is_negative_prompt = False


@pytest.fixture
def negatives_seen():
    saved = negpip_anima._NEGATIVES_SEEN[0]
    yield negpip_anima._NEGATIVES_SEEN
    negpip_anima._NEGATIVES_SEEN[0] = saved


@pytest.fixture
def class_hook():
    original = SelfCrossAttention.forward
    negpip_anima._hook_forwards(False)
    try:
        yield original
    finally:
        negpip_anima._hook_forwards(True)
        SelfCrossAttention.forward = original


def _attention():
    torch.manual_seed(0)
    attention = SelfCrossAttention(8, context_dim=6, n_heads=2, head_dim=4)
    captured = {}

    def compute_attention(q, k, v, transformer_options=None, mask=None):
        captured.update(k=k, v=v)
        return q

    attention.compute_attention = compute_attention
    return attention, captured


def test_mask_holds_negative_weights_and_fits_the_token_length():
    engine = _Engine({"a": [[1.0, -0.5], [2.0]], "long": [[-1.5, 1.0, -1.0, -1.0]], "plain": [[]]})

    mask = negpip_anima._build_negpip_mask(engine, "a", 5, torch.device("cpu"), torch.float32)
    assert mask.tolist() == [1.0, -0.5, 1.0, 1.0, 1.0]  # chunks joined, padded with 1
    assert negpip_anima._build_negpip_mask(engine, "long", 3, "cpu", torch.float32).tolist() == [-1.5, 1.0, -1.0]
    assert negpip_anima._build_negpip_mask(engine, "plain", 2, "cpu", torch.float16).tolist() == [1.0, 1.0]


def test_conditioning_hook_restores_signs_and_returns_the_v_mask(negatives_seen):
    class Model:
        def __init__(self):
            self.text_processing_engine_anima = _Engine({"(cat:-1)": [[1.0, -1.0]], "dog": [[]]})

        def get_learned_conditioning(self, prompt):
            # the encoder applied the negative weight to token 1 of the first line
            return [torch.tensor([[1.0, 1.0], [-2.0, -2.0], [3.0, 3.0]]), torch.full((3, 2), 4.0)]

    model = Model()
    negatives_seen[0] = False
    negpip_anima._hook_get_learned_conditioning(model, False)
    try:
        conds = model.get_learned_conditioning(_Prompt(["(cat:-1)", "dog"]))
    finally:
        negpip_anima._hook_get_learned_conditioning(model, True)

    assert set(conds) == {"crossattn", "c_negpip_mask"}
    assert conds["crossattn"][0].tolist() == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    assert torch.equal(conds["crossattn"][1], torch.full((3, 2), 4.0))
    assert conds["c_negpip_mask"].shape == (2, 3, 1)
    assert conds["c_negpip_mask"][:, :, 0].tolist() == [[1.0, -1.0, 1.0], [1.0, 1.0, 1.0]]
    assert negatives_seen[0] is True
    assert "get_learned_conditioning" not in model.__dict__
    assert isinstance(model.get_learned_conditioning(_Prompt(["dog"])), list)


def test_conditioning_hook_keeps_prompts_of_different_padded_lengths(negatives_seen):
    from modules import prompt_parser

    lengths = {"short": 512, "long": 600}  # Anima pads to max(512, tokens)

    class Model:
        def __init__(self):
            self.text_processing_engine_anima = _Engine({"short": [[]], "long": [[-1.0]]})

        def get_learned_conditioning(self, prompt):
            return [torch.ones(1, lengths[line], 2) for line in prompt]

    model = Model()
    negpip_anima._hook_get_learned_conditioning(model, False)
    try:
        conds = model.get_learned_conditioning(_Prompt(["short", "long"]))
        assert [c.shape for c in conds["crossattn"]] == [(512, 2), (600, 2)]
        assert [m.shape for m in conds["c_negpip_mask"]] == [(512, 1), (600, 1)]
        assert conds["c_negpip_mask"][1][0, 0] == -1.0

        # A prompt scheduled across the 512 boundary, batched with a short one
        prompts = prompt_parser.SdConditioning(["[short:long:5]", "short"])
        multicond = prompt_parser.get_multicond_learned_conditioning(model, prompts, 10)
        _, early = prompt_parser.reconstruct_multicond_batch(multicond, 2)
        _, late = prompt_parser.reconstruct_multicond_batch(multicond, 8)
    finally:
        negpip_anima._hook_get_learned_conditioning(model, True)

    assert early["crossattn"].shape == (2, 512, 2)
    # upstream 2d79fc2f: rows of different lengths are no longer padded into one
    # tensor; they stay per-prompt dicts, each mask with its own context
    assert isinstance(late, list)
    assert [row["crossattn"].shape for row in late] == [(600, 2), (512, 2)]
    assert [row["c_negpip_mask"].shape for row in late] == [(600, 1), (512, 1)]
    assert [row["c_negpip_mask"][0, 0].item() for row in late] == [-1.0, 1.0]


def test_dit_hook_passes_the_mask_only_once_a_negative_was_seen(negatives_seen):
    class DiT(torch.nn.Module):
        def forward(self, x, timesteps, context, padding_mask=None, **kwargs):
            self.seen = kwargs["transformer_options"]
            return x

    dit, mask, options = DiT(), torch.ones(1, 3, 1), {"other": 1}
    negpip_anima._hook_dit_forward(dit, False)
    try:
        negatives_seen[0] = True
        dit.forward(torch.zeros(1), torch.zeros(1), torch.zeros(1, 3, 2), c_negpip_mask=mask, transformer_options=options)
        assert dit.seen[NEGPIP_MASK_KEY] is mask and dit.seen["other"] == 1
        assert options == {"other": 1}  # the caller's shared dict is not written to

        negatives_seen[0] = False
        dit.forward(torch.zeros(1), torch.zeros(1), torch.zeros(1, 3, 2), c_negpip_mask=mask, transformer_options=options)
        assert dit.seen[NEGPIP_MASK_KEY] is None
    finally:
        negpip_anima._hook_dit_forward(dit, True)
    assert "forward" not in dit.__dict__


def test_conditioning_hook_keeps_negative_tokens_unweighted_and_their_weights_in_the_mask(negatives_seen):
    class Model:
        def __init__(self):
            self.text_processing_engine_anima = _Engine({"(cat:-1.5)": [[1.0, -1.5]]})

        def get_learned_conditioning(self, prompt):
            return [torch.tensor([[1.0, 1.0], [-3.0, -3.0], [3.0, 3.0]])]

    model = Model()
    negpip_anima._hook_get_learned_conditioning(model, False)
    try:
        conds = model.get_learned_conditioning(_Prompt(["(cat:-1.5)"]))
    finally:
        negpip_anima._hook_get_learned_conditioning(model, True)
    assert conds["crossattn"][0].tolist() == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    assert conds["c_negpip_mask"][0, :, 0].tolist() == [1.0, -1.5, 1.0]


def test_cross_attention_hook_gives_negative_tokens_their_weight_in_k_and_v(class_hook):
    """The SD NegPiP's K grows with |weight|, and with it the spread of a negative token's
    attention logits; Anima's k_norm takes that size out of K. Without it put back, (red:-1.5)
    had the logits of (red:-1), too little to remove an explicit red dress (2B and 3.8B, real
    weights). Its mean attention share hardly moves (2B: 0.00063 at K 1, 0.00061 at K 1.5): the
    larger K sends the token's V to the image tokens whose queries match it, away from the rest."""
    attention, captured = _attention()
    x, context = torch.randn(2, 5, 8), torch.randn(2, 3, 6)
    mask = torch.tensor([[[1.0], [-1.5], [1.0]]])
    _, plain_k, _ = attention.compute_qkv(x, context)
    _, _, masked_v = attention.compute_qkv(x, context * mask)

    attention(x, context, None, {NEGPIP_MASK_KEY: mask})
    torch.testing.assert_close(captured["v"], masked_v)
    torch.testing.assert_close(captured["k"][:, 1], plain_k[:, 1] * 1.5)
    torch.testing.assert_close(captured["k"][:, [0, 2]], plain_k[:, [0, 2]])

    stacked = mask.unsqueeze(1)  # a stack of per-prompt contexts: [B, 1, tokens, dim]
    attention(x, context.unsqueeze(1), None, {NEGPIP_MASK_KEY: stacked})
    torch.testing.assert_close(captured["k"][:, 1], plain_k[:, 1] * 1.5)


def test_cross_attention_hook_negates_values_only(class_hook):
    attention, captured = _attention()
    x, context = torch.randn(2, 5, 8), torch.randn(2, 3, 6)
    mask = torch.tensor([[[1.0], [-1.0], [1.0]]])  # batch 1: tiled onto the CFG batch
    _, plain_k, plain_v = attention.compute_qkv(x, context)
    _, _, masked_v = attention.compute_qkv(x, context * mask)
    assert not torch.allclose(plain_v, masked_v)

    attention(x, context, None, {NEGPIP_MASK_KEY: mask})
    assert torch.allclose(captured["k"], plain_k)
    assert torch.allclose(captured["v"], masked_v)

    attention(x, context, None, {NEGPIP_MASK_KEY: mask, NEGPIP_CONTEXT_MASK_KEY: None})  # swapped-in context
    assert torch.allclose(captured["v"], plain_v)
    attention(x, context, None, {})
    assert torch.allclose(captured["v"], plain_v)


def test_unpatching_restores_the_original_attention_forward(class_hook):
    original = class_hook
    assert SelfCrossAttention.forward is not original

    negpip_anima._hook_forwards(True)
    assert SelfCrossAttention.__dict__["forward"] is original

    # Another patch wrapped ours: unpatching keeps its chain but ours passes through.
    negpip_anima._hook_forwards(False)
    ours = SelfCrossAttention.forward
    SelfCrossAttention.forward = lambda self, *args, **kwargs: ours(self, *args, **kwargs)
    negpip_anima._hook_forwards(True)
    attention, captured = _attention()
    x, context = torch.randn(1, 5, 8), torch.randn(1, 3, 6)
    attention(x, context, None, {NEGPIP_MASK_KEY: torch.tensor([[[-1.0], [-1.0], [-1.0]]])})
    assert torch.allclose(captured["v"], attention.compute_qkv(x, context)[2])


def test_patch_and_unpatch_round_trip(monkeypatch, negatives_seen):
    class Model:
        def get_learned_conditioning(self, prompt):
            return [torch.ones(2, 2) for _ in prompt]

    class DiT(torch.nn.Module):
        def forward(self, x, timesteps, context, padding_mask=None, **kwargs):
            return x

    class NegPiP:
        _patched = [False, False]

    model, dit = Model(), DiT()
    model.text_processing_engine_anima = _Engine({"x": [[]]})
    model.forge_objects = SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=dit)))
    monkeypatch.setattr(negpip_anima, "shared", SimpleNamespace(sd_model=model))  # the real one loads a checkpoint
    originals = SelfCrossAttention.forward, condition.compile_conditions, sampling_function.compile_conditions

    negpip_anima.patch_anima_negpip(NegPiP)
    try:
        hooked_attention = SelfCrossAttention.forward
        negpip_anima.patch_anima_negpip(NegPiP)  # already patched: no second layer
        assert NegPiP._patched[1] and SelfCrossAttention.forward is hooked_attention
        assert hooked_attention is not originals[0]
        assert "get_learned_conditioning" in model.__dict__ and "forward" in dit.__dict__
        assert sampling_function.compile_conditions is condition.compile_conditions is not originals[1]

        crossattn, mask = torch.ones(1, 2, 4), -torch.ones(1, 2, 1)
        (compiled,) = condition.compile_conditions({"crossattn": crossattn, "c_negpip_mask": mask})
        assert compiled["cross_attn"] is crossattn
        assert compiled["model_conds"]["c_negpip_mask"].cond is mask

        # Prompts of different lengths in one batch (upstream 2d79fc2f) arrive as
        # a list of rows; Forge groups them by shape and each group goes through
        # the hook again, so every group keeps its own mask
        rows = [
            {"crossattn": torch.ones(2, 4), "c_negpip_mask": -torch.ones(2, 1)},
            {"crossattn": torch.ones(1, 4), "c_negpip_mask": torch.ones(1, 1)},
            {"crossattn": torch.ones(2, 4), "c_negpip_mask": torch.ones(2, 1)},
        ]
        groups: Any = condition.compile_conditions(rows)
        assert [group["batch_indices"] for group in groups] == [[0, 2], [1]]
        masks = [group["model_conds"]["c_negpip_mask"].cond[:, :, 0].tolist() for group in groups]
        assert masks == [[[-1.0, -1.0], [1.0, 1.0]], [[1.0]]]
        assert all(group["model_conds"]["c_crossattn"].cond.shape[:2] == group["model_conds"]["c_negpip_mask"].cond.shape[:2] for group in groups)
    finally:
        negpip_anima.patch_anima_negpip(NegPiP, unpatch=True)

    assert not NegPiP._patched[1]
    assert (SelfCrossAttention.forward, condition.compile_conditions, sampling_function.compile_conditions) == originals
    assert "get_learned_conditioning" not in model.__dict__ and "forward" not in dit.__dict__


@pytest.mark.parametrize("regional_first", [False, True])
def test_extra_prompts_of_a_feature_that_yields_do_not_enable_negpip(regional_first):
    from lib_negpip.utils import any_negative

    from modules.anima_feature_conflicts import ARTIST_MIXER, REGIONAL, set_feature_active
    from modules.anima_support import register_negpip_prompts

    p = SimpleNamespace(prompts=["a cat"], negative_prompts=[""])
    register_negpip_prompts(p, ARTIST_MIXER, ["(wlop:-1)"])
    assert any_negative(p)  # the Artist Mixer runs alone

    # Regional takes priority, whatever order the process() callbacks ran in
    steps = [lambda: register_negpip_prompts(p, ARTIST_MIXER, ["(wlop:-1)"]), lambda: (register_negpip_prompts(p, REGIONAL, ["a dog"]), set_feature_active(p, REGIONAL))]
    for step in reversed(steps) if regional_first else steps:
        step()
    assert not any_negative(p)
    register_negpip_prompts(p, REGIONAL, ["(a dog:-0.5)"])
    assert any_negative(p)


def test_negpip_logger_is_visible():
    # The WebUI root logger sits at ERROR: an unconfigured logger drops every warning
    assert negpip_anima.logger.handlers and not negpip_anima.logger.propagate


def test_negative_k_factor_is_capped_and_scaled_by_the_model_gain():
    """(red:-2.5) at K 2.5 broke the 2B's image (a collage); SDXL's stays whole at -2.5."""
    mask = torch.tensor([[[1.0], [-1.0], [-1.5], [-2.5], [-4.0], [0.5]]])
    assert negpip_anima.negative_k_factor(mask)[0, :, 0].tolist() == [1.0, 1.0, 1.5, 2.0, 2.0, 1.0]
    gained = negpip_anima.negative_k_factor(mask, 4.0 / 3.0)[0, :, 0]
    torch.testing.assert_close(gained, torch.tensor([1.0, 4.0 / 3.0, 2.0, 2.0, 2.0, 1.0]))


def _adapter(kind, drift=0.0, dtype=torch.bfloat16):
    """An LLM adapter whose output bias has the signature of ``kind`` (each 128-value run summing
    to it), moved ``drift`` of its size off it."""
    torch.manual_seed(0)
    runs = torch.tensor(negpip_anima.ADAPTER_SIGNATURES[kind]) * (1 + drift)
    noise = torch.randn(8, 128) * 0.01
    bias = (noise - noise.mean(dim=1, keepdim=True) + (runs / 128)[:, None]).reshape(-1)
    return SimpleNamespace(out_proj=SimpleNamespace(bias=torch.nn.Parameter(bias.to(dtype), requires_grad=False)))


def _dit(blocks, own_adapter=None):
    return SimpleNamespace(blocks=torch.nn.ModuleList(torch.nn.Identity() for _ in range(blocks)), llm_adapter=own_adapter)


def test_the_k_gain_follows_the_llm_adapter_not_the_depth():
    """Swapping the adapters between 2B and 2.9B moved the K threshold with the adapter; the depth
    left it (zeroing 2.9B's inserted blocks kept it)."""
    gain = negpip_anima.ADAPTER_K_GAIN
    assert gain == pytest.approx(4.0 / 3.0)
    assert negpip_anima.negpip_k_gain(_dit(28), _adapter("2B")) == 1.0  # Anima 2B
    assert negpip_anima.negpip_k_gain(_dit(40), _adapter("2.9B")) == pytest.approx(gain)  # Anima-2.9B
    assert negpip_anima.negpip_k_gain(_dit(28), _adapter("2.9B")) == pytest.approx(gain)  # 2B, 2.9B's adapter
    assert negpip_anima.negpip_k_gain(_dit(40), _adapter("2B")) == 1.0  # 2.9B, 2B's adapter
    # Anima-3.8B runs the DiT's own copy of the adapter (2.9B's), whatever the text encoder holds
    assert negpip_anima.negpip_k_gain(_dit(52, _adapter("2.9B")), None) == pytest.approx(gain)
    assert negpip_anima.negpip_k_gain(_dit(52, _adapter("2.9B")), _adapter("2B")) == pytest.approx(gain)


def test_an_adapter_is_named_at_any_stored_precision_and_only_near_its_signature():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        assert negpip_anima.adapter_kind(_adapter("2B", dtype=dtype)) == "2B"
        assert negpip_anima.adapter_kind(_adapter("2.9B", dtype=dtype)) == "2.9B"
    # anima-preview3's adapter sits 0.0015 from 2B's, 2.9B's 0.0085: neither is named
    assert negpip_anima.adapter_kind(_adapter("2B", drift=0.0015)) is None
    assert negpip_anima.adapter_kind(None) is None
    assert negpip_anima.adapter_kind(SimpleNamespace(out_proj=SimpleNamespace(bias=None))) is None


def test_an_unknown_adapter_falls_back_to_the_depth():
    gain = negpip_anima.ADAPTER_K_GAIN
    unknown = _adapter("2B", drift=0.01)
    assert negpip_anima.negpip_k_gain(_dit(28), unknown) == 1.0
    assert negpip_anima.negpip_k_gain(_dit(40), unknown) == pytest.approx(gain)
    assert negpip_anima.negpip_k_gain(_dit(36)) == pytest.approx(gain)  # no adapter to read
    assert negpip_anima.negpip_k_gain(SimpleNamespace()) == 1.0


def test_the_hook_reads_the_adapter_of_the_engine_text_encoder():
    adapter = _adapter("2.9B")
    engine = SimpleNamespace(text_processing_engine_anima=SimpleNamespace(text_encoder=SimpleNamespace(llm_adapter=adapter)))
    assert negpip_anima._text_encoder_adapter(engine) is adapter
    assert negpip_anima._text_encoder_adapter(SimpleNamespace()) is None


def test_cross_attention_hook_caps_k_and_applies_the_gain(class_hook):
    attention, captured = _attention()
    x, context = torch.randn(1, 5, 8), torch.randn(1, 3, 6)
    mask = torch.tensor([[[-1.5], [-3.0], [1.0]]])
    _, plain_k, _ = attention.compute_qkv(x, context)

    attention(x, context, None, {NEGPIP_MASK_KEY: mask})
    torch.testing.assert_close(captured["k"][:, 1], plain_k[:, 1] * 2.0)
    attention(x, context, None, {NEGPIP_MASK_KEY: mask, negpip_anima.NEGPIP_K_GAIN_KEY: 4.0 / 3.0})
    torch.testing.assert_close(captured["k"][:, 0], plain_k[:, 0] * 2.0)
    torch.testing.assert_close(captured["k"][:, 2], plain_k[:, 2])


def _compiled(context, mask, indices=None):
    entry = {
        "cross_attn": context,
        "model_conds": {"c_crossattn": condition.ConditionCrossAttn(context), "c_negpip_mask": condition.ConditionCrossAttn(mask)},
    }
    if indices is not None:
        entry["batch_indices"] = indices
    return entry


def _transfer(uncond, cond, monkeypatch):
    monkeypatch.setattr(negpip_anima, "_NEGATIVES_SEEN", [True])
    result = negpip_anima.transfer_negative_prompt_negatives("model", "x", "t", uncond, cond, 5.0, {}, 1)
    return result[3], result[4]


def test_negative_prompt_negatives_move_to_the_cond_rows(monkeypatch):
    """(aqua hair:-1.5) in the negative prompt: the negated V in the uncond left the hair dark on
    2B and 3.8B; the text at |weight| on the cond side pulls the colour in (real weights)."""
    uncond_context = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3) + 1
    uncond_mask = torch.tensor([[[1.0], [-1.5], [-2.0], [1.0]], [[1.0], [1.0], [1.0], [1.0]]])
    cond_context = torch.ones(2, 4, 3)
    uncond, cond = _transfer([_compiled(uncond_context, uncond_mask)], [_compiled(cond_context, torch.ones(2, 4, 1))], monkeypatch)

    (u,), (c,) = uncond, cond
    # the negatives leave the uncond: zero context (as padding), mask 1
    assert u["model_conds"]["c_crossattn"].cond[0, 1:3].abs().sum() == 0
    assert torch.equal(u["cross_attn"], u["model_conds"]["c_crossattn"].cond)
    torch.testing.assert_close(u["model_conds"]["c_crossattn"].cond[:, [0, 3]], uncond_context[:, [0, 3]])
    torch.testing.assert_close(u["model_conds"]["c_crossattn"].cond[1], uncond_context[1])
    assert (u["model_conds"]["c_negpip_mask"].cond == 1).all()
    # image 0's cond row carries them at |weight|; image 1 had none
    extra = c["model_conds"][negpip_anima.TRANSFER_COND].cond
    weight = c["model_conds"][negpip_anima.TRANSFER_WEIGHT_COND].cond
    torch.testing.assert_close(extra[0], uncond_context[0, 1:3])
    assert weight[:, :, 0].tolist() == [[1.5, 2.0], [0.0, 0.0]] and extra[1].abs().sum() == 0
    # the uncond carries zero entries of the same shapes, so cond and uncond still batch
    for key in (negpip_anima.TRANSFER_COND, negpip_anima.TRANSFER_WEIGHT_COND):
        assert u["model_conds"][key].cond.abs().sum() == 0
        assert u["model_conds"][key].can_concat(c["model_conds"][key])
    # the caller's tensors are not changed
    assert uncond_mask[0, 1, 0] == -1.5 and uncond_context[0, 1, 0] != 0


def test_transfer_follows_the_batch_indices_of_grouped_rows(monkeypatch):
    # prompts of different lengths arrive as groups: image 1's uncond negatives go to image 1's cond row
    u_short = _compiled(torch.ones(1, 2, 3), torch.ones(1, 2, 1), [0])
    u_long = _compiled(torch.full((1, 3, 3), 7.0), torch.tensor([[[1.0], [-1.0], [1.0]]]), [1])
    c_rows = _compiled(torch.ones(2, 2, 3), torch.ones(2, 2, 1), [0, 1])
    uncond, (c,) = _transfer([u_short, u_long], [c_rows], monkeypatch)
    assert c["model_conds"][negpip_anima.TRANSFER_WEIGHT_COND].cond[:, :, 0].tolist() == [[0.0], [1.0]]
    torch.testing.assert_close(c["model_conds"][negpip_anima.TRANSFER_COND].cond[1, 0], torch.full((3,), 7.0))
    assert [u["model_conds"][negpip_anima.TRANSFER_COND].cond.shape for u in uncond] == [(1, 1, 3), (1, 1, 3)]


def test_transfer_is_a_no_op_without_negative_prompt_negatives(monkeypatch):
    uncond, cond = [_compiled(torch.ones(1, 2, 3), torch.ones(1, 2, 1))], [_compiled(torch.ones(1, 2, 3), -torch.ones(1, 2, 1))]
    assert _transfer(uncond, cond, monkeypatch) == (uncond, cond)
    monkeypatch.setattr(negpip_anima, "_NEGATIVES_SEEN", [False])
    args = ("m", "x", "t", [_compiled(torch.ones(1, 2, 3), -torch.ones(1, 2, 1))], cond, 5.0, {}, 1)
    assert negpip_anima.transfer_negative_prompt_negatives(*args) == args


def test_cross_attention_hook_appends_the_transferred_tokens_per_row(class_hook):
    attention, captured = _attention()
    x, context = torch.randn(2, 5, 8), torch.randn(2, 3, 6)
    extra = torch.randn(2, 2, 6)
    weight = torch.tensor([[[1.5], [2.0]], [[0.0], [0.0]]])  # row 0: cond, row 1: uncond
    options = {NEGPIP_MASK_KEY: torch.ones(1, 3, 1), negpip_anima.NEGPIP_TRANSFER_KEY: extra, negpip_anima.NEGPIP_TRANSFER_WEIGHT_KEY: weight}
    _, plain_k, _ = attention.compute_qkv(x, context)
    k_extra, v_extra = attention.compute_kv(extra)

    attention(x, context, None, options)
    assert captured["k"].shape[1] == captured["v"].shape[1] == 5
    torch.testing.assert_close(captured["k"][:, :3], plain_k)
    torch.testing.assert_close(captured["k"][0, 3:], k_extra[0])
    torch.testing.assert_close(captured["v"][0, 3:], v_extra[0] * weight[0].unsqueeze(-1) * negpip_anima.TRANSFER_V_SCALE)
    assert negpip_anima.TRANSFER_V_SCALE == 0.25  # measured: SDXL NegPiP's share of the concept (0.5: twice it)
    assert captured["k"][1, 3:].abs().sum() == 0 and captured["v"][1, 3:].abs().sum() == 0

    attention(x, context, None, {**options, NEGPIP_CONTEXT_MASK_KEY: torch.ones(1, 3, 1)})  # a swapped-in context
    assert captured["k"].shape[1] == 3


def test_dit_hook_moves_the_transfer_conds_into_transformer_options(negatives_seen):
    class DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(36))

        def forward(self, x, timesteps, context, padding_mask=None, **kwargs):
            self.seen, self.kwargs = kwargs["transformer_options"], kwargs
            return x

    dit, extra, weight = DiT(), torch.ones(1, 2, 2), torch.ones(1, 2, 1)
    conds = {"c_negpip_mask": torch.ones(1, 3, 1), negpip_anima.TRANSFER_COND: extra, negpip_anima.TRANSFER_WEIGHT_COND: weight}
    negpip_anima._hook_dit_forward(dit, False)
    try:
        negatives_seen[0] = True
        dit.forward(torch.zeros(1), torch.zeros(1), torch.zeros(1, 3, 2), **conds)
        assert dit.seen[negpip_anima.NEGPIP_TRANSFER_KEY] is extra and dit.seen[negpip_anima.NEGPIP_TRANSFER_WEIGHT_KEY] is weight
        assert dit.seen[negpip_anima.NEGPIP_K_GAIN_KEY] == pytest.approx(4.0 / 3.0)
        assert negpip_anima.TRANSFER_COND not in dit.kwargs and negpip_anima.TRANSFER_WEIGHT_COND not in dit.kwargs

        negatives_seen[0] = False  # the model never gets them, even unused
        dit.forward(torch.zeros(1), torch.zeros(1), torch.zeros(1, 3, 2), **conds)
        assert negpip_anima.TRANSFER_COND not in dit.kwargs and dit.seen[negpip_anima.NEGPIP_TRANSFER_KEY] is None
    finally:
        negpip_anima._hook_dit_forward(dit, True)


def test_install_transfer_adds_the_modifier_to_a_clone_once():
    from backend.patcher.unet import UnetPatcher

    class Unet:
        def __init__(self, options=None):
            self.model_options = options or {}

        def clone(self):
            return Unet({key: list(value) for key, value in self.model_options.items()})

        add_conditioning_modifier = UnetPatcher.add_conditioning_modifier
        append_model_option = UnetPatcher.append_model_option

    original = Unet()
    p = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=original)))
    negpip_anima.install_transfer(p)
    installed = p.sd_model.forge_objects.unet
    assert installed is not original and original.model_options == {}
    assert installed.model_options["conditioning_modifiers"] == [negpip_anima.transfer_negative_prompt_negatives]
    negpip_anima.install_transfer(p)  # Hires on the same model: once
    assert p.sd_model.forge_objects.unet is installed
    negpip_anima.install_transfer(SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=SimpleNamespace()))))
