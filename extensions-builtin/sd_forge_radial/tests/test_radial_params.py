"""The ported panel: params() declares what the Gradio ui() did, in the
processing order (which differs from the panel's)."""

import json
from pathlib import Path

import pytest
import remi_port_harness as harness

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "forge_radial.py"


@pytest.fixture(scope="module")
def radial():
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(SCRIPT, "radial_params_under_test")


@pytest.mark.parametrize("tab", harness.TABS)
def test_params_match_the_legacy_ui(radial, tab):
    layout = harness.script_layout(radial.RadialAttentionForForge(), tab)
    harness.assert_matches_snapshot(layout, harness.load_snapshot(SCRIPT, tab))


def test_arguments_reach_the_patch_in_its_order(radial, monkeypatch):
    seen = {}

    def patch_radial_attn(model, *args, on_short=None):
        seen["args"] = args
        return model

    monkeypatch.setattr(radial.PatchRadialAttn, "patch_radial_attn", staticmethod(patch_radial_attn))
    script = radial.RadialAttentionForForge()
    args = harness.script_layout(script).values_to_args(
        {"enable": True, "dense_block": 3, "decay_factor": 0.5, "dense_timestep": 4, "last_dense_timestep": 5, "block_size": 64, "allow_compile": True}
    )
    unet = object()
    p = type("P", (), {})()
    p.sd_model = type("M", (), {})()
    p.sd_model.forge_objects = type("F", (), {"unet": unet})()
    script.process_before_every_sampling(p, *args)
    # patch_radial_attn(model, dense_block, dense_timestep, last_dense_timestep, block_size, decay_factor, allow_compile)
    assert seen["args"] == (3, 4, 5, 64, 0.5, True)


def test_schema_export(radial):
    schema = harness.script_layout(radial.RadialAttentionForForge()).schema()
    json.dumps(schema, allow_nan=False)
    assert schema["enable"]["name"] == "enable"
    block_size = schema["children"][2]["children"][0]
    assert block_size["style"] == "radio" and [choice["value"] for choice in block_size["choices"]] == [64, 128]


def test_zh_cn_covers_the_panel(radial):
    harness.assert_localized(SCRIPT.parents[1], [harness.script_layout(radial.RadialAttentionForForge(), tab).schema() for tab in harness.TABS])


def test_imports_standalone():
    harness.assert_imports_standalone([SCRIPT])


def test_cleanup_puts_back_wan_attention(radial):
    """The wrapper swaps the module-global wan.attention and restores it only on a dense step: a run
    ending on a radial step, or raising, must not leave it to the next Wan generation."""
    radial.wan.attention = lambda *args, **kwargs: "radial"
    try:
        script = radial.RadialAttentionForForge()
        script.cleanup(object(), False)  # a run without Radial leaves it to whoever set it
        assert radial.wan.attention is not radial.ORIG_ATTENTION
        script.cleanup(object(), True)
        assert radial.wan.attention is radial.ORIG_ATTENTION
    finally:
        radial.wan.attention = radial.ORIG_ATTENTION


def test_patch_chains_previous_wrapper_and_restores_wan_attention(radial, monkeypatch):
    import torch

    class WanModel:
        patch_size = (1, 2, 2)

    class FakeModel:
        def __init__(self, previous):
            self.model_options = {"transformer_options": {}, "model_function_wrapper": previous}
            self.wrapper = None

        def clone(self):
            cloned = FakeModel(self.model_options["model_function_wrapper"])
            cloned.model_options = {
                "transformer_options": dict(self.model_options["transformer_options"]),
                "model_function_wrapper": self.model_options["model_function_wrapper"],
            }
            return cloned

        def get_model_object(self, name):
            assert name == "diffusion_model"
            return WanModel()

        def set_model_unet_function_wrapper(self, wrapper):
            self.wrapper = wrapper
            self.model_options["model_function_wrapper"] = wrapper

    monkeypatch.setattr(radial, "get_radial_attn_func", lambda *args: (lambda *a, **kw: None))
    events = []

    def previous_wrapper(model_function, kwargs):
        events.append(("previous", radial.wan.attention is not radial.ORIG_ATTENTION))
        return model_function(kwargs["input"], kwargs["timestep"], **kwargs["c"])

    def model_function(x, t, **c):
        events.append(("model", radial.wan.attention is not radial.ORIG_ATTENTION))
        return x

    patched = radial.PatchRadialAttn.patch_radial_attn(
        FakeModel(previous_wrapper),
        dense_block=0,
        dense_timestep=0,
        last_dense_timestep=0,
        block_size=64,
        decay_factor=0.5,
        allow_compile=True,
    )
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    # Step index 1 is a radial step even with last_dense_timestep=0
    patched.wrapper(
        model_function,
        {
            "input": torch.zeros(1, 4, 1, 4, 4),
            "timestep": torch.tensor([0.5]),
            "c": {"transformer_options": {"sampling_sigmas": sigmas, "radial_attn": patched.model_options["transformer_options"]["radial_attn"]}},
        },
    )
    assert events == [("previous", True), ("model", True)]
    assert radial.wan.attention is radial.ORIG_ATTENTION

    def failing_model(x, t, **c):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        patched.wrapper(
            failing_model,
            {
                "input": torch.zeros(1, 4, 1, 4, 4),
                "timestep": torch.tensor([0.5]),
                "c": {"transformer_options": {"sampling_sigmas": sigmas, "radial_attn": patched.model_options["transformer_options"]["radial_attn"]}},
            },
        )
    assert radial.wan.attention is radial.ORIG_ATTENTION


@pytest.fixture
def backend(monkeypatch):
    """lib_radial's attention as the sparse kernel runs it (absent without spas_sage_attn): ONE
    sequence, of which it reads the first ``video_token_num`` tokens; here it returns their values."""
    from dataclasses import dataclass

    from lib_radial import attn_mask

    @dataclass
    class MaskMap:
        video_token_num: int
        num_frame: int

    calls = []

    def radial_attention(query, key, value, mask_map=None, block_size=128, decay_factor=1, model_type=None):
        assert query.ndim == 3 and query.shape == key.shape == value.shape  # (tokens, heads, head_dim)
        calls.append(query.shape[0])
        return value[: mask_map.video_token_num]

    monkeypatch.setattr(attn_mask, "MaskMap", MaskMap, raising=False)
    monkeypatch.setattr(attn_mask, "RadialAttention", radial_attention, raising=False)
    return calls


@pytest.mark.parametrize("skip_reshape", [False, True])
def test_radial_attention_runs_each_sample_of_the_batch(radial, backend, skip_reshape):
    """cond and uncond in one call (2 rows): each row is one video, which the backend reads as one
    sequence of ``video_token_num`` tokens; the flattened batch gave it the first video only. The
    rows are not padded to the block size (72 tokens, block 64): zero tokens were keys the kernel
    attends to (logit 0), while it masks the keys past an unpadded sequence itself."""
    import torch

    heads, head_dim, tokens = 2, 4, 72
    attention = radial.get_radial_attn_func(tokens, 1, 64, 0.5, True)
    v = torch.arange(2 * tokens * heads * head_dim, dtype=torch.float32).reshape(2, tokens, heads * head_dim)
    if skip_reshape:
        v = v.reshape(2, tokens, heads, head_dim).permute(0, 2, 1, 3)  # (b, heads, tokens, head_dim)
    out = attention(v.clone(), v.clone(), v, heads, skip_reshape=skip_reshape, skip_output_reshape=skip_reshape)
    assert backend == [tokens, tokens]
    assert torch.equal(out, v)


def test_the_frame_token_count_rounds_up_as_wan_pads(radial, monkeypatch):
    """Wan pads the latent up to the patch size: 17x15 latents are 9x8 patches, 72 tokens a frame,
    not the 8x7 (56) of a floor division."""
    import torch

    class WanModel:
        patch_size = (1, 2, 2)

    class FakeModel:
        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.wrapper = None

        def clone(self):
            return self

        def get_model_object(self, name):
            return WanModel()

        def set_model_unet_function_wrapper(self, wrapper):
            self.wrapper = wrapper

    seen = []
    monkeypatch.setattr(radial, "get_radial_attn_func", lambda *args: seen.append(args[:2]) or (lambda *a, **kw: None))
    patched = radial.PatchRadialAttn.patch_radial_attn(FakeModel(), dense_block=0, dense_timestep=0, last_dense_timestep=0, block_size=64, decay_factor=0.5, allow_compile=True)
    options = patched.model_options["transformer_options"]["radial_attn"]
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    patched.wrapper(lambda x, t, **c: x, {"input": torch.zeros(1, 16, 3, 17, 15), "timestep": torch.tensor([0.5]), "c": {"transformer_options": {"sampling_sigmas": sigmas, "radial_attn": options}}})
    # 3 frames of 9 x 8 patches: 216 tokens (the mask, not the sequence, is padded to the block size)
    assert seen == [(216, 3)]
