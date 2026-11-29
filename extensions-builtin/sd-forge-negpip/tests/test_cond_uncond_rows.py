"""Which rows of a cross-attention call are the prompt's and which the
negative prompt's, however Forge runs the CFG step.

``calc_cond_uncond_batch`` runs cond and uncond as one ``[uncond, cond]`` call
when they concatenate and fit (CUDA with free memory, the same chunk count),
and as separate calls otherwise: one by one on MPS and CPU
(``merges_by_free_memory``), uncond first when they could concatenate, cond
first when their chunk counts differ. It tells the model which chunk is which
in ``transformer_options["cond_or_uncond"]`` (0 = cond, 1 = uncond); the hook
reads that instead of guessing from the row count, a per-module call counter
and the sampler name.

The steps are replayed through the real ``calc_cond_uncond_batch`` with a
model of hooked ``CrossAttention`` modules (16 for SD1, 70 for SDXL, as many as
the real UNets have) whose output, per row, is how many value tokens the hook
negated: the prompt's target encodes to 2 tokens and the negative prompt's to
3, so ``out_cond`` must read 2 and ``out_uncond`` 3 at every step."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import remi_port_harness as harness
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

negpip = harness.load_script(ROOT / "scripts" / "negpip.py", "negpip_rows_under_test")

from lib_negpip import sd as negpip_sd  # noqa: E402

from backend.nn.unet import BasicTransformerBlock, CrossAttention  # noqa: E402
from backend.sampling import sampling_function  # noqa: E402
from backend.sampling.condition import ConditionCrossAttn  # noqa: E402

C_TOKENS, UC_TOKENS = 2, 3
_TARGETS = {"dog": C_TOKENS, "ugly": UC_TOKENS}
_ATTN2_MODULES = {False: 16, True: 70}  # SD1, SDXL


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn2 = CrossAttention(8, context_dim=6, heads=2, dim_head=4)
        self.attn2.to_k.weight = self.attn2.to_v.weight  # a negated value token reads -key
        with torch.no_grad():  # the attention output passes through unchanged
            self.attn2.to_out[0].weight.copy_(torch.eye(8))
            self.attn2.to_out[0].bias.zero_()


class _UNet(torch.nn.Module):
    """Every hooked cross-attention once per model call, like the real UNet;
    the output at ``[row, 0, 0, m]`` is what module ``m`` negated for that row."""

    def __init__(self, modules):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block() for _ in range(modules)])

    def memory_required(self, shape):
        return 0

    def apply_model(self, x, t, c_crossattn=None, transformer_options=None, **kwargs):
        out = torch.zeros_like(x)
        h = torch.zeros(x.shape[0], 1, 8)
        for m, block in enumerate(self.blocks):
            out[:, 0, 0, m] = block.attn2(h, context=c_crossattn, transformer_options=transformer_options)[:, 0, 0]
        return out


def _counting_attention(q, k, v, heads, mask=None):
    negated = ((v + k).abs().amax(-1) < 1e-5) & (k.abs().amax(-1) > 1e-5)
    return torch.zeros_like(q) + negated.sum(1).to(q.dtype).view(-1, 1, 1)


class _SamplerConfig:
    second_order = False

    def total_steps(self, steps):
        return steps


def _model(unet, xl):
    tokenize = SimpleNamespace(tokenize_line=lambda line: (None, len(line.split())))  # a token per word
    return SimpleNamespace(
        is_sdxl=xl,
        forge_objects=SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=unet))),
        text_processing_engine=tokenize,
        text_processing_engine_l=tokenize,
        is_webui_legacy_model=lambda: True,
    )


@pytest.fixture
def replay(monkeypatch):
    import modules

    samplers = types.ModuleType("modules.sd_samplers")
    samplers.find_sampler_config = lambda name: _SamplerConfig()
    monkeypatch.setitem(sys.modules, "modules.sd_samplers", samplers)
    monkeypatch.setattr(modules, "sd_samplers", samplers, raising=False)
    monkeypatch.setattr(negpip.NegPiP, "_patched", [False, False])
    monkeypatch.setattr(negpip, "on_cfg_denoiser", lambda callback: None)
    monkeypatch.setattr(negpip_sd, "optimized_attention", _counting_attention)
    yield monkeypatch
    negpip_sd.patch_sd_negpip(None, negpip.NegPiP, unpatch=True)


def _start(monkeypatch, *, xl, sampler, steps, batch, c_chunks, uc_chunks):
    torch.manual_seed(0)
    unet = _UNet(_ATTN2_MODULES[xl])
    model = _model(unet, xl)
    monkeypatch.setattr(negpip_sd, "shared", SimpleNamespace(sd_model=model))  # the real one loads a checkpoint
    script = negpip.NegPiP()
    monkeypatch.setattr(script, "_cond_dealer", lambda p, target: (torch.randn(1, _TARGETS[target[0]], 6).repeat(batch, 1, 1), _TARGETS[target[0]]))
    # 75 tokens a chunk: the words before the target fill c_chunks / uc_chunks chunks
    prompt = "cat " * (75 * (c_chunks - 1) + 10) + "(dog:-1)"
    negative = "bad " * (75 * (uc_chunks - 1) + 10) + "(ugly:-1)"
    p = SimpleNamespace(
        sd_model=model, prompts=[prompt] * batch, negative_prompts=[negative] * batch, steps=steps, batch_size=batch,
        sampler_name=sampler, scripts=SimpleNamespace(scripts=[]), script_args=[], extra_generation_params={},
    )
    script.process_batch(p)
    assert script.active
    return script, unet


def _cfg_step(unet, *, batch, c_chunks, uc_chunks, with_uncond=True):
    def entry(chunks):
        return [{"model_conds": {"c_crossattn": ConditionCrossAttn(torch.randn(batch, 77 * chunks, 6))}}]

    x = torch.zeros(batch, 1, 1, len(unet.blocks))
    uncond = entry(uc_chunks) if with_uncond else None
    with torch.inference_mode():
        return sampling_function.calc_cond_uncond_batch(unet, entry(c_chunks), uncond, x, torch.ones(batch), {})


def _run(monkeypatch, *, xl, sampler, merges, c_chunks, uc_chunks, batch=2, with_uncond=True):
    monkeypatch.setattr(sampling_function, "merges_by_free_memory", lambda device: merges)
    steps = 40 if xl else 20  # past the SDXL counter's 35 two-call steps / SD1's 8
    script, unet = _start(monkeypatch, xl=xl, sampler=sampler, steps=steps, batch=batch, c_chunks=c_chunks, uc_chunks=uc_chunks)
    calls = []
    run_model = unet.apply_model
    monkeypatch.setattr(unet, "apply_model", lambda x, *a, **k: calls.append(list(k["transformer_options"]["cond_or_uncond"])) or run_model(x, *a, **k))
    for step in range(steps):
        script.denoiser_callback(SimpleNamespace(sampling_step=max(0, step - 1), denoiser=SimpleNamespace(step=step)))
        out_cond, out_uncond = _cfg_step(unet, batch=batch, c_chunks=c_chunks, uc_chunks=uc_chunks, with_uncond=with_uncond)
        assert torch.allclose(out_cond, torch.full_like(out_cond, C_TOKENS)), (step, out_cond[:, 0, 0].tolist())
        if with_uncond:
            assert torch.allclose(out_uncond, torch.full_like(out_uncond, UC_TOKENS)), (step, out_uncond[:, 0, 0].tolist())
    return calls


@pytest.mark.parametrize("xl", [False, True], ids=["sd1", "sdxl"])
def test_batched_cond_uncond_call_keeps_each_half_its_targets(replay, xl):
    # CUDA with free memory, the same chunk count: one [uncond, cond] call (must not regress)
    calls = _run(replay, xl=xl, sampler="Euler", merges=True, c_chunks=1, uc_chunks=1)
    assert set(map(tuple, calls)) == {(1, 0)}


@pytest.mark.parametrize("xl", [False, True], ids=["sd1", "sdxl"])
def test_separate_calls_uncond_first_get_their_own_targets(replay, xl):
    # MPS / CPU, the same chunk count: uncond then cond, one call each.
    # The counter applied the prompt's targets to both (CFG cancelled them)
    # and never the negative prompt's.
    calls = _run(replay, xl=xl, sampler="Euler", merges=False, c_chunks=1, uc_chunks=1)
    assert calls[:2] == [[1], [0]]


@pytest.mark.parametrize("merges", [True, False], ids=["cuda", "mps"])
@pytest.mark.parametrize("xl", [False, True], ids=["sd1", "sdxl"])
def test_different_chunk_counts_apply_at_every_step(replay, xl, merges):
    # Different lengths never concatenate, on any device: cond then uncond.
    # Each module's counter turned the hook off for steps 8-15 (SD1) /
    # 35-69 (SDXL) of every cycle.
    calls = _run(replay, xl=xl, sampler="Euler", merges=merges, c_chunks=2, uc_chunks=1)
    assert calls[:2] == [[0], [1]]
    _run(replay, xl=xl, sampler="Euler", merges=merges, c_chunks=1, uc_chunks=2)


@pytest.mark.parametrize("sampler", ["DDIM", "PLMS", "UniPC"])
def test_timestep_samplers_batch_uncond_first_too(replay, sampler):
    # DDIM / PLMS (CFGDenoiserTimesteps) and UniPC run the same sampling
    # function: [uncond, cond], not the reverse the sampler name assumed
    calls = _run(replay, xl=False, sampler=sampler, merges=True, c_chunks=1, uc_chunks=1)
    assert set(map(tuple, calls)) == {(1, 0)}


@pytest.mark.parametrize("merges", [True, False], ids=["cuda", "mps"])
def test_a_cond_only_step_gets_the_prompt_targets(replay, merges):
    # CFG 1 (or a skipped negative prompt): no uncond call at all
    _run(replay, xl=False, sampler="Euler", merges=merges, c_chunks=1, uc_chunks=1, with_uncond=False)


def test_a_batch_of_tiles_repeats_the_chunk_labels(replay):
    # MultiDiffusion stacks tiles of the whole [uncond, cond] batch in one call
    script, unet = _start(replay, xl=False, sampler="Euler", steps=20, batch=2, c_chunks=1, uc_chunks=1)
    script.denoiser_callback(SimpleNamespace(sampling_step=0, denoiser=SimpleNamespace(step=0)))
    attention = unet.blocks[0].attn2
    tiles, batch = 3, 2
    options = {"cond_or_uncond": [1, 0], "sigmas": torch.ones(batch)}
    with torch.inference_mode():
        out = attention(torch.zeros(tiles * 2 * batch, 1, 8), context=torch.randn(tiles * 2 * batch, 77, 6), transformer_options=options)
    assert out[:, 0, 0].tolist() == [UC_TOKENS] * batch + [C_TOKENS] * batch + [UC_TOKENS] * batch + [C_TOKENS] * batch + [UC_TOKENS] * batch + [C_TOKENS] * batch


def test_the_rows_of_a_subset_of_the_batch_get_their_targets(replay):
    # Rows with different conditioning shapes run as separate row subsets
    # (batch_indices): the joined targets of the whole batch fit any subset
    script, unet = _start(replay, xl=False, sampler="Euler", steps=20, batch=3, c_chunks=1, uc_chunks=1)
    script.denoiser_callback(SimpleNamespace(sampling_step=0, denoiser=SimpleNamespace(step=0)))
    options = {"cond_or_uncond": [1, 0], "sigmas": torch.ones(2), "batch_indices": [0, 2]}
    with torch.inference_mode():
        out = unet.blocks[0].attn2(torch.zeros(4, 1, 8), context=torch.randn(4, 77, 6), transformer_options=options)
    assert out[:, 0, 0].tolist() == [UC_TOKENS, UC_TOKENS, C_TOKENS, C_TOKENS]


def test_the_labels_reach_the_hook_through_a_real_transformer_block(replay):
    # BasicTransformerBlock hands attn2 the sampling function's options
    # (cond_or_uncond included) as transformer_options
    block = BasicTransformerBlock(8, 2, 4, context_dim=6, checkpoint=False)
    block.attn2 = _Block().attn2
    unet = torch.nn.Module()
    unet.block = block
    torch.manual_seed(0)
    model = _model(unet, False)
    replay.setattr(negpip_sd, "shared", SimpleNamespace(sd_model=model))
    script = negpip.NegPiP()
    script.active, script.is_anima, script.is_hr, script.is_xl, script.batch_size = True, False, False, False, 1
    script.conds, script.c_tokens = torch.randn(1, C_TOKENS, 6), C_TOKENS
    script.unconds, script.uc_tokens = torch.randn(1, UC_TOKENS, 6), UC_TOKENS
    negpip_sd.patch_sd_negpip(script, negpip.NegPiP)
    seen = []

    def recording(q, k, v, heads, mask=None):
        out = _counting_attention(q, k, v, heads, mask)
        seen.append(out[:, 0, 0].tolist())
        return out

    replay.setattr(negpip_sd, "optimized_attention", recording)
    options = {"cond_or_uncond": [0], "sigmas": torch.ones(1), "block": ("input", 1), "block_index": 0}
    with torch.inference_mode():
        for _ in range(40):  # separate cond calls, past the old counter's off-window
            block(torch.randn(1, 5, 8), context=torch.randn(1, 77, 6), transformer_options=options)
    assert seen == [[C_TOKENS]] * 40


def test_a_call_without_labels_is_plain_cross_attention(replay):
    # Only the sampling function says which rows are which: a caller outside
    # it gets the attention unchanged instead of a guess
    script, unet = _start(replay, xl=False, sampler="Euler", steps=20, batch=1, c_chunks=1, uc_chunks=1)
    script.denoiser_callback(SimpleNamespace(sampling_step=0, denoiser=SimpleNamespace(step=0)))
    with torch.inference_mode():
        out = unet.blocks[0].attn2(torch.zeros(2, 1, 8), context=torch.randn(2, 77, 6))
    assert out[:, 0, 0].tolist() == [0, 0]
