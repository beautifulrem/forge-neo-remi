"""FP8 fallback telemetry, load-time guardrails, tracing, and real-GPU A/B plan validation."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from backend import memory_management, operations, quant_ops
from backend.args import args as backend_args
from backend.args import dynamic_args
from backend.nn import anima_quant

REPO = Path(__file__).resolve().parents[1]
PERF = REPO / "tools" / "perf"
PLANS = PERF / "plans"


def _load_perf_module(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("REMI_PERF_TRACE", str(tmp_path / "trace.jsonl"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(f"remi_fp8_test_{name}", PERF / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fast_fp8_defaults_to_false():
    assert backend_args.fast_fp8 is False


@pytest.mark.parametrize(
    ("fast_fp8", "supports_fp8", "expected_ops", "expected_mode", "expected_reason"),
    [
        (False, True, "ForgeOperations", "dequant_bf16", "--fast-fp8 is disabled"),
        (True, False, "ForgeOperations", "dequant_bf16", "supports_fp8_compute is false"),
        (True, True, "ForgeOperationsFP8", "native_fp8", None),
    ],
)
def test_plain_fp8_load_guardrail_and_telemetry(monkeypatch, fast_fp8, supports_fp8, expected_ops, expected_mode, expected_reason):
    warnings: list[str] = []
    monkeypatch.setattr(backend_args, "fast_fp8", fast_fp8)
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: supports_fp8)
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management.logger, "warning", warnings.append)
    monkeypatch.setattr(dynamic_args, "ops", None)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float8_e4m3fn, manual_cast_enabled=True):
        pass

    assert dynamic_args.ops == expected_ops
    assert quant_ops.get_fp8_telemetry() == {"fp8_mode": expected_mode, "rowwise_fallback_count": 0}
    if expected_reason is None:
        assert warnings == []
    else:
        assert len(warnings) == 1
        assert expected_reason in warnings[0]
        assert "dequantize-to-BF16" in warnings[0]
        assert "int8 (ConvRot)" in warnings[0]


@pytest.mark.parametrize(
    ("fast_fp8", "supports_fp8", "expected_mode", "expected_reason"),
    [
        (False, True, "dequant_bf16", "--fast-fp8 is disabled"),
        (True, False, "dequant_bf16", "supports_fp8_compute is false"),
        (True, True, "native_fp8", None),
    ],
)
def test_scaled_fp8_load_guardrail_and_telemetry(monkeypatch, caplog, fast_fp8, supports_fp8, expected_mode, expected_reason):
    monkeypatch.setattr(backend_args, "fast_fp8", fast_fp8)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda _device=None: True)
    monkeypatch.setattr(memory_management, "supports_cast", lambda _device, _dtype: True)
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: supports_fp8)
    monkeypatch.setattr(anima_quant, "scale_fp8_state_dict", lambda _sd, **_kw: 4)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    with caplog.at_level(logging.WARNING, logger="loader"):
        anima_quant.quantize_on_load({}, anima_quant.ANIMA_QUANT_SCALED_FP8, torch.device("cpu"))

    assert quant_ops.get_fp8_telemetry() == {"fp8_mode": expected_mode, "rowwise_fallback_count": 0}
    if expected_reason is None:
        assert caplog.records == []
    else:
        assert len(caplog.records) == 1
        msg = caplog.records[0].getMessage()
        assert expected_reason in msg
        assert "dequantize-to-BF16" in msg
        assert "int8 (ConvRot)" in msg


def test_rowwise_fp8_linear_fallback_warns_once_per_signature_and_counts(monkeypatch, caplog):
    quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
    monkeypatch.setattr(quant_ops, "_can_use_rowwise_scaled_mm", lambda *_args: True)
    monkeypatch.setattr(quant_ops, "ScalingType", SimpleNamespace(RowWise="rowwise"))

    exc_to_raise: list[Exception] = [RuntimeError("unsupported sm")]

    def fake_scaled_mm(*_args, **_kwargs):
        raise exc_to_raise[0]

    monkeypatch.setattr(torch.nn.functional, "scaled_mm", fake_scaled_mm, raising=False)

    def make_weight(out_features: int, in_features: int):
        raw = torch.randn(out_features, in_features, dtype=torch.bfloat16)
        qdata, params = quant_ops.RowWiseFP8E4M3Layout.quantize(raw)
        return quant_ops.QuantizedTensor(qdata, "RowWiseFP8E4M3Layout", params)

    w1 = make_weight(16, 16)
    x1 = torch.randn(16, 16, dtype=torch.bfloat16)
    bias1 = torch.randn(16, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x1, w1.dequantize().to(dtype=x1.dtype), bias1)

    with caplog.at_level(logging.WARNING, logger="quant_ops"):
        out_first = quant_ops._rowwise_fp8_linear(x1, w1, bias1)
        out_second = quant_ops._rowwise_fp8_linear(x1, w1, bias1)

        assert torch.allclose(out_first, expected)
        assert torch.allclose(out_second, expected)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 2
        assert len(caplog.records) == 1
        assert "RuntimeError" in caplog.records[0].getMessage()

        # Different shape class emits one new warning
        x2 = torch.randn(32, 16, dtype=torch.bfloat16)
        quant_ops._rowwise_fp8_linear(x2, w1, bias1)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 3
        assert len(caplog.records) == 2

        # Different exception type on original shape emits one new warning
        exc_to_raise[0] = TypeError("bad signature")
        quant_ops._rowwise_fp8_linear(x1, w1, bias1)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 4
        assert len(caplog.records) == 3

        # Resetting telemetry clears counter and allows warning again on the next model load
        quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
        assert quant_ops.get_rowwise_fp8_fallback_count() == 0
        quant_ops._rowwise_fp8_linear(x1, w1, bias1)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 1
        assert len(caplog.records) == 4


def test_serve_traced_emits_fp8_mode_and_per_request_rowwise_fallback_delta(monkeypatch, tmp_path):
    traced = _load_perf_module("serve_traced", monkeypatch, tmp_path)
    try:
        quant_ops.reset_fp8_telemetry(execution_mode="dequant_bf16")
        # Simulate a prior fallback during warmup before process_images
        quant_ops._record_rowwise_fp8_fallback(RuntimeError("warmup"), 16, 16, 16)

        def process_images(p):
            quant_ops._record_rowwise_fp8_fallback(RuntimeError("step1"), 16, 16, 16)
            quant_ops._record_rowwise_fp8_fallback(RuntimeError("step2"), 16, 16, 16)
            return p

        module = SimpleNamespace(__name__="modules.processing", process_images=process_images)
        monkeypatch.setitem(traced.STAGES, "modules.processing", ())
        traced._patch_stages(module)
        module.process_images("req")

        record = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert record["e"] == "stages"
        assert record["fp8_mode"] == "dequant_bf16"
        assert record["rowwise_fallback_count"] == 2
    finally:
        traced._out.close()


def test_bench_models_writes_and_reports_fp8_telemetry(monkeypatch, tmp_path):
    bench = _load_perf_module("bench_models", monkeypatch, tmp_path)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "prompts": ["anime"],
                "seeds": [1001],
                "rounds": 1,
                "variants": {
                    "bf16_ref": {"options": {"forge_unet_storage_dtype": "Automatic"}},
                    "fp8_plain_off": {"options": {"forge_unet_storage_dtype": "float8-e4m3fn"}},
                },
            }
        ),
        encoding="utf-8",
    )

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.variant = data_dir.name
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, path, body, timeout):
            if path.endswith("options"):
                return None
            time.sleep(0.001)
            fp8_mode = "dequant_bf16" if self.variant == "fp8_plain_off" else None
            fallbacks = 3 if self.variant == "fp8_plain_off" else 0
            self.trace.write_text(
                json.dumps(
                    {
                        "e": "stages",
                        "total": 2.0,
                        "stages": {"dit": 1.5, "load": 0.1, "text": 0.1, "vae_decode": 0.1, "save": 0.1, "other": 0.1},
                        "dit_steps": [0.25],
                        "peak_mb": 4096,
                        "fp8_mode": fp8_mode,
                        "rowwise_fallback_count": fallbacks,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 8"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    out = tmp_path / "out"
    assert bench.main([str(plan_path), str(out)]) == 0
    rows = bench.read_rows(out)
    by_variant = {row["variant"]: row for row in rows}
    assert by_variant["bf16_ref"]["fp8_mode"] is None
    assert by_variant["bf16_ref"]["rowwise_fallback_count"] == 0
    assert by_variant["fp8_plain_off"]["fp8_mode"] == "dequant_bf16"
    assert by_variant["fp8_plain_off"]["rowwise_fallback_count"] == 3

    table = bench.report(bench.load_plan(plan_path), rows)
    assert "| FP8 mode | Rowwise fallbacks |" in table
    assert "| dequant_bf16 | 3 |" in table


@pytest.mark.parametrize(
    ("plan_name", "expected_steps", "expect_cfg"),
    [
        ("fp8_ab_zimage_turbo.json", 8, False),
        ("fp8_ab_anima.json", 30, True),
    ],
)
def test_checked_in_fp8_ab_plans_validate_and_separate_fast_fp8_server_groups(monkeypatch, tmp_path, plan_name, expected_steps, expect_cfg):
    bench = _load_perf_module("bench_models", monkeypatch, tmp_path)
    plan = bench.load_plan(PLANS / plan_name)

    assert plan["seeds"] == [1001, 2002]
    assert plan["rounds"] == 2
    assert plan["request"]["width"] == 1024
    assert plan["request"]["height"] == 1024
    assert plan["request"]["steps"] == expected_steps
    assert (plan["request"]["cfg_scale"] > 1.0) is expect_cfg

    expected_variants = [
        "bf16_ref",
        "fp8_plain_off",
        "fp8_plain_on",
        "fp8_scaled_off",
        "fp8_scaled_on",
        "int8_convrot",
    ]
    assert list(plan["variants"]) == expected_variants
    assert plan["variants"]["bf16_ref"]["options"]["forge_unet_storage_dtype"] == "Automatic"
    assert plan["variants"]["fp8_plain_off"]["options"]["forge_unet_storage_dtype"] == "float8-e4m3fn"
    assert "args" not in plan["variants"]["fp8_plain_off"]
    assert plan["variants"]["fp8_plain_on"]["args"] == ["--fast-fp8"]
    assert plan["variants"]["fp8_scaled_off"]["options"]["forge_unet_storage_dtype"] == "float8-e4m3fn (scaled)"
    assert "args" not in plan["variants"]["fp8_scaled_off"]
    assert plan["variants"]["fp8_scaled_on"]["args"] == ["--fast-fp8"]
    assert plan["variants"]["int8_convrot"]["options"]["forge_unet_storage_dtype"] == "int8 (ConvRot)"

    groups = bench.server_groups(plan)
    assert len(groups) == 6
    assert groups == [[name] for name in expected_variants]
