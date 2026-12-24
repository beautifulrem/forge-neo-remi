"""The ported panel: params() declares what the Gradio ui() did. The
"Timestep Range" RangeSlider is ``ui.RangeSlider`` (the shared
``range-slider`` widget): one ``[low, high]`` argument, as Gradio passed it."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import remi_port_harness as harness

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sparse.py"
# Gradio's RangeSlider had no remi.ui equivalent (a json param in the record)
RANGE_SLIDER = {2: {"kind": "custom", "widget": "range-slider", "props": {"minimum": 0.0, "maximum": 1.0, "step": 0.05}}}
# Intended: a run that used sparse attention records it in the infotext
# ("Sparse attention tau", ...) and pasting restores it (the legacy ui() wrote nothing)
INFOTEXT = {
    0: {"paste": True},
    1: {"infotext": "Sparse attention tau"},
    2: {"infotext": "Sparse attention range"},
    3: {"infotext": "Sparse attention min tokens"},
    4: {"infotext": "Sparse attention extra tokens"},
    5: {"paste": True},
}
# Intended: defaults without duplicated subjects. The legacy 0.15 start ran
# sparse attention on the steps that set the composition (a second head on
# Anima at 1536², three foxes on Z-Image at 2048², A100); from 30% to the
# end with Tau 1.3 and 256 extra tokens (ComfyUI's node, later start) keeps
# the composition and 1.1-1.25x of the speed-up.
DEFAULTS = {1: {"default": 1.3}, 2: {"default": [0.3, 1.0]}, 4: {"default": 256}}
# Upstream's Spark-Attn (bbbe4208), appended so API argument positions stay
SPARK = {
    7: {"kind": "choice", "label": "Method", "default": "Sol-Attn", "choices": ["Sol-Attn", "Spark-Attn"], "paste": True},
    8: {"kind": "slider", "label": "Keep Percent", "default": 20.0, "minimum": 0.5, "maximum": 95.0, "step": 0.5, "infotext": "Sparse attention keep percent", "paste": False, "visible_if": {"param": "method", "eq": "Spark-Attn"}},
}
SOL_ONLY = {index: {"visible_if": {"param": "method", "eq": "Sol-Attn"}} for index in (1, 4)}
CHANGES = {index: {**RANGE_SLIDER.get(index, {}), **INFOTEXT.get(index, {}), **DEFAULTS.get(index, {}), **SOL_ONLY.get(index, {})} for index in {*RANGE_SLIDER, *INFOTEXT, *DEFAULTS}} | SPARK


@pytest.fixture(scope="module")
def sparse():
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(SCRIPT, "sparse_params_under_test")


@pytest.mark.parametrize("tab", harness.TABS)
def test_params_match_the_legacy_ui(sparse, tab):
    layout = harness.script_layout(sparse.SparseAttentionForForge(), tab)
    harness.assert_matches_snapshot(layout, harness.load_snapshot(SCRIPT, tab), CHANGES)


def test_arguments_are_the_processing_signature(sparse):
    layout = harness.script_layout(sparse.SparseAttentionForForge())
    hook = inspect.signature(sparse.SparseAttentionForForge.process_before_every_sampling)
    assert layout.names == [name for name in hook.parameters if name not in ("self", "p", "kwargs")]
    defaults = [parameter.default for name, parameter in hook.parameters.items() if name not in ("self", "p", "kwargs", "enable")]
    assert layout.values_to_args({})[1:] == [list(value) if isinstance(value, tuple) else value for value in defaults]


@pytest.mark.parametrize(
    ("given", "expected"),
    [([0.2, 0.6], [0.2, 0.6]), ([0.9, 0.1], [0.1, 0.9]), ([-1, 2], [0.0, 1.0]), ((0, 1), [0.0, 1.0]), (["0.2", 0.5], [0.2, 0.5]), (["x", 0.5], None), ([0.5], None), ("0.2,0.5", None), ([True, 0.5], None), (None, None)],
)
def test_the_range_is_two_ordered_numbers_inside_the_bounds(sparse, given, expected):
    from remi import ui

    layout = harness.script_layout(sparse.SparseAttentionForForge())
    if expected is None:
        with pytest.raises(ui.ValidationError):
            layout.values_to_args({"percent": given})
    else:
        assert layout.values_to_args({"percent": given})[2] == expected


def test_the_range_pastes_from_infotext_text(sparse):
    from remi import ui

    node = harness.script_layout(sparse.SparseAttentionForForge()).by_name["percent"]
    assert isinstance(node, ui.RangeSlider)
    assert node.from_paste("0.1, 0.9", ui.Context()) == node.from_paste("(0.9, 0.1)", ui.Context()) == [0.1, 0.9]


class _Predictor:
    def __init__(self, seen):
        self.seen = seen

    def percent_to_sigma(self, percent):
        self.seen.setdefault("percents", []).append(percent)
        return 1.0 - percent


def _fake_p(seen):
    class Unet:
        model = SimpleNamespace(predictor=_Predictor(seen))
        model_options = {"transformer_options": {}}

        def clone(self):
            return self

    comments = []
    return SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=Unet())), extra_generation_params={}, comment=comments.append, comments=comments)


def test_the_range_reaches_the_patch(sparse, monkeypatch):
    monkeypatch.setattr(sparse, "unavailable_reason", lambda device: None)  # a CUDA GPU with sol_attn
    seen = {}
    script = sparse.SparseAttentionForForge()
    layout = harness.script_layout(script)
    values = {"enable": True, "percent": [0.25, 0.75], "dense_blocks": "1, 3-4", "tau": 1.5, "min_tokens": 1024}
    p = _fake_p(seen)
    script.process_before_every_sampling(p, *layout.values_to_args(values))
    assert seen["percents"] == [0.25, 0.75]
    assert "optimized_attention_override" in p.sd_model.forge_objects.unet.model_options["transformer_options"]
    assert p.comments == []

    # The infotext records the run and pastes back to the same values
    from modules.infotext_utils import parse_generation_parameters, quote

    text = "cat\nSteps: 20, Sampler: Euler, " + ", ".join(f"{key}: {quote(value)}" for key, value in p.extra_generation_params.items())
    pasted, problems = layout.paste(parse_generation_parameters(text))
    assert problems == [] and pasted == {"enable": True, "tau": 1.5, "percent": [0.25, 0.75], "min_tokens": 1024, "extra_tokens": 256, "dense_blocks": "1, 3-4", "method": "Sol-Attn"}
    # an image made without it turns it off
    assert layout.paste(parse_generation_parameters("cat\nSteps: 20, Sampler: Euler, Seed: 1"))[0] == {"enable": False}


@pytest.mark.parametrize("device", ["mps", "cpu"])
def test_without_the_kernels_the_reference_runs_and_the_job_says_so(sparse, monkeypatch, device):
    """MPS / the CPU have no Sol-Attn kernels: the run patches attention with
    the reference implementation (tests/test_sparse_attention.py), records it
    in the infotext like a GPU run, and warns that it is slower."""
    import torch

    from modules import devices

    assert sparse.unavailable_reason(torch.device(device)) == "CUDA device is required"
    monkeypatch.setattr(devices, "device", torch.device(device))
    seen = {}
    p = _fake_p(seen)
    script = sparse.SparseAttentionForForge()
    script.process_before_every_sampling(p, *harness.script_layout(script).values_to_args({"enable": True, "min_tokens": 256}))
    assert p.comments == ["Sparse Attention Integrated used the reference implementation (CUDA device is required): slower than regular attention"]
    assert seen["percents"] == [0.3, 1.0]
    override = p.sd_model.forge_objects.unet.model_options["transformer_options"]["optimized_attention_override"]
    assert override.__closure__ is not None and any(getattr(cell.cell_contents, "fused", None) is False for cell in override.__closure__)
    assert p.extra_generation_params == {"Sparse attention tau": 1.3, "Sparse attention range": "0.3, 1.0", "Sparse attention min tokens": 256, "Sparse attention extra tokens": 256}


def test_spark_attn_stays_dense_without_the_kernels(sparse, monkeypatch):
    """Its key regrouping exists in the fused kernels only: the job says it did not run and records nothing."""
    import torch

    from modules import devices

    monkeypatch.setattr(devices, "device", torch.device("cpu"))
    p = _fake_p({})
    script = sparse.SparseAttentionForForge()
    script.process_before_every_sampling(p, *harness.script_layout(script).values_to_args({"enable": True, "method": "Spark-Attn"}))
    assert p.comments == ["Sparse Attention Integrated did not run: Spark-Attn needs the fused kernels (CUDA device is required)"]
    assert p.extra_generation_params == {}


def test_spark_attn_pastes_back(sparse, monkeypatch):
    monkeypatch.setattr(sparse, "unavailable_reason", lambda device: None)
    script = sparse.SparseAttentionForForge()
    layout = harness.script_layout(script)
    p = _fake_p({})
    script.process_before_every_sampling(p, *layout.values_to_args({"enable": True, "method": "Spark-Attn", "keep_percent": 35.0}))
    pasted, problems = layout.paste({key: str(value) for key, value in p.extra_generation_params.items()})
    assert problems == [] and (pasted["method"], pasted["keep_percent"]) == ("Spark-Attn", 35.0)


def test_schema_export(sparse):
    schema = harness.script_layout(sparse.SparseAttentionForForge()).schema()
    json.dumps(schema, allow_nan=False)
    # after the GPU requirement note, the first row
    timestep_range = schema["children"][1]["children"][1]
    assert timestep_range == {
        "type": "custom",
        "name": "percent",
        "label": "Timestep Range",
        "default": [0.3, 1.0],
        "widget": "range-slider",
        "props": {"minimum": 0.0, "maximum": 1.0, "step": 0.05},
        "infotext": "Sparse attention range",
    }


def test_zh_cn_covers_the_panel(sparse):
    harness.assert_localized(SCRIPT.parents[1], [harness.script_layout(sparse.SparseAttentionForForge(), tab).schema() for tab in harness.TABS])


def test_imports_standalone():
    harness.assert_imports_standalone([SCRIPT])
