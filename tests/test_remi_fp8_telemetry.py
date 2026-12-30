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

from backend import loader, memory_management, operations, quant_ops
from backend.args import args as backend_args
from backend.args import dynamic_args
from backend.nn import anima_quant
from backend.state_dict import encode_comfy_quant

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
    ("weight_dtype", "fast_fp8", "supports_fp8", "expected_ops", "expected_mode", "expected_reason"),
    [
        (torch.float8_e4m3fn, False, True, "ForgeOperations", "dequant_bf16", "--fast-fp8 is disabled"),
        (torch.float8_e4m3fn, True, False, "ForgeOperations", "dequant_bf16", "supports_fp8_compute is false"),
        (torch.float8_e4m3fn, True, True, "ForgeOperationsFP8", "native_fp8", None),
        (torch.float8_e5m2, False, True, "ForgeOperations", "dequant_bf16", "--fast-fp8 is disabled"),
        (torch.float8_e5m2, True, False, "ForgeOperations", "dequant_bf16", "supports_fp8_compute is false"),
        (torch.float8_e5m2, True, True, "ForgeOperations", "dequant_bf16", "is not supported by native FP8 matmul"),
    ],
)
def test_plain_fp8_load_guardrail_and_telemetry(monkeypatch, weight_dtype, fast_fp8, supports_fp8, expected_ops, expected_mode, expected_reason):
    warnings: list[str] = []
    monkeypatch.setattr(backend_args, "fast_fp8", fast_fp8)
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: supports_fp8)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda _device=None: True)
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management.logger, "warning", warnings.append)
    monkeypatch.setattr(dynamic_args, "ops", None)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    with operations.using_forge_operations(
        device=torch.device("cpu"),
        dtype=weight_dtype,
        manual_cast_enabled=True,
        compute_dtype=torch.bfloat16,
        track_fp8_telemetry=True,
    ):
        pass

    assert dynamic_args.ops == expected_ops
    telemetry = quant_ops.get_fp8_telemetry()
    assert telemetry["fp8_mode"] == expected_mode
    assert telemetry["rowwise_fallback_count"] == 0
    if expected_reason is None:
        assert warnings == []
    else:
        assert len(warnings) == 1
        assert expected_reason in warnings[0]
        assert "dequantize-to-BF16" in warnings[0]
        assert "int8 (ConvRot)" in warnings[0]


@pytest.mark.parametrize(
    ("compute_dtype", "expected_label", "expected_mode"),
    [
        (torch.bfloat16, "BF16", "dequant_bf16"),
        (torch.float16, "FP16", "dequant_fp16"),
        (torch.float32, "FP32", "dequant_fp32"),
    ],
)
def test_plain_fp8_warning_and_mode_reflect_actual_compute_dtype(monkeypatch, compute_dtype, expected_label, expected_mode):
    warnings: list[str] = []
    monkeypatch.setattr(backend_args, "fast_fp8", False)
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: True)
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management.logger, "warning", warnings.append)
    monkeypatch.setattr(dynamic_args, "ops", None)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    with operations.using_forge_operations(
        device=torch.device("cpu"),
        dtype=torch.float8_e4m3fn,
        manual_cast_enabled=True,
        compute_dtype=compute_dtype,
        track_fp8_telemetry=True,
    ):
        pass

    assert quant_ops.get_fp8_telemetry()["fp8_mode"] == expected_mode
    assert len(warnings) == 1
    assert f"dequantize-to-{expected_label}" in warnings[0]


def test_unrelated_component_does_not_overwrite_dit_fp8_mode(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(backend_args, "fast_fp8", False)
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: True)
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management.logger, "warning", warnings.append)
    quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
    quant_ops._record_rowwise_fp8_fallback(RuntimeError("dit fallback"), 16, 16, 16)

    # Loading an FP8 text encoder or auxiliary component (track_fp8_telemetry defaults to False)
    # must not overwrite the active DiT mode or reset its fallback counter.
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float8_e4m3fn, manual_cast_enabled=True):
        pass

    telemetry = quant_ops.get_fp8_telemetry()
    assert telemetry["fp8_mode"] == "native_fp8"
    assert telemetry["rowwise_fallback_count"] == 1
    assert warnings == []


@pytest.mark.parametrize(
    ("conf", "supports_fp8", "use_bf16", "expected_mode", "expected_warn_substr"),
    [
        ({"format": "float8_e4m3fn_rowwise"}, True, True, "native_fp8", None),
        ({"format": "float8_e4m3fn_rowwise"}, False, True, "dequant_bf16", "supports_fp8_compute is false"),
        ({"format": "float8_e4m3fn", "full_precision_matrix_mult": True}, True, True, "dequant_bf16", "full_precision_matrix_mult is enabled"),
        ({"format": "float8_e5m2"}, False, False, "dequant_fp32", "dequantize-to-FP32"),
        ({"format": "int8_tensorwise"}, False, True, None, None),
    ],
)
def test_prequantized_scaled_fp8_dit_sets_telemetry_mode(monkeypatch, caplog, conf, supports_fp8, use_bf16, expected_mode, expected_warn_substr):
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: supports_fp8)
    monkeypatch.setattr(memory_management, "supports_nvfp4_compute", lambda _device=None: False)
    monkeypatch.setattr(memory_management, "supports_mxfp8_compute", lambda _device=None: False)
    monkeypatch.setattr(memory_management, "supports_int8_compute", lambda _device=None: True)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda _device=None: use_bf16)
    monkeypatch.setattr(memory_management, "is_device_mps", lambda _device=None: False)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    sd = {
        "blocks.0.attn.weight": torch.zeros((16, 16), dtype=torch.float8_e4m3fn),
        "blocks.0.attn.comfy_quant": encode_comfy_quant(conf),
    }
    with caplog.at_level(logging.WARNING, logger="loader"):
        loader._record_prequantized_fp8_telemetry(sd, torch.device("cpu"))

    assert quant_ops.get_fp8_telemetry()["fp8_mode"] == expected_mode
    if expected_warn_substr is None:
        assert caplog.records == []
    else:
        assert len(caplog.records) == 1
        assert expected_warn_substr in caplog.records[0].getMessage()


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

    telemetry = quant_ops.get_fp8_telemetry()
    assert telemetry["fp8_mode"] == expected_mode
    assert telemetry["rowwise_fallback_count"] == 0
    if expected_reason is None:
        assert caplog.records == []
    else:
        assert len(caplog.records) == 1
        msg = caplog.records[0].getMessage()
        assert expected_reason in msg
        assert "dequantize-to-BF16" in msg
        assert "int8 (ConvRot)" in msg


@pytest.mark.parametrize(
    ("use_bf16", "is_mps", "backend_name", "quantized_count", "expected_backend"),
    [
        (False, False, "triton", 4, "unsupported"),
        (True, False, None, 4, "unsupported"),
        (True, False, "triton", 4, "triton"),
        (True, False, "cuda", 0, "unsupported"),
        (True, True, None, 4, "mps_dequant"),
    ],
)
def test_int8_convrot_records_active_backend_or_unsupported(monkeypatch, use_bf16, is_mps, backend_name, quantized_count, expected_backend):
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda _device=None: use_bf16)
    monkeypatch.setattr(memory_management, "is_device_mps", lambda _device=None: is_mps)
    monkeypatch.setattr(anima_quant, "int8_matmul_backend", lambda _device: backend_name)
    monkeypatch.setattr(anima_quant, "quantize_int8_convrot_state_dict", lambda _sd, **_kw: quantized_count)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    anima_quant.quantize_on_load({}, anima_quant.ANIMA_QUANT_INT8_CONVROT, torch.device("cpu"))
    assert quant_ops.get_fp8_telemetry()["int8_backend"] == expected_backend


def test_int8_matmul_backend_reports_cuda_backend_or_none(monkeypatch):
    assert anima_quant.int8_matmul_backend(torch.device("cpu")) is None
    monkeypatch.setattr(torch, "zeros", lambda *shape, **kwargs: torch.empty(shape, dtype=kwargs.get("dtype", torch.float32)))
    monkeypatch.setattr(torch, "ones", lambda *shape, **kwargs: torch.empty(shape, dtype=kwargs.get("dtype", torch.float32)))

    monkeypatch.setattr(quant_ops.ck.registry, "get_capable_backend", lambda _op, _kwargs: "triton")
    assert anima_quant.int8_matmul_backend(torch.device("cuda:0")) == "triton"
    assert anima_quant.int8_matmul_available(torch.device("cuda:0")) is True

    monkeypatch.setattr(quant_ops.ck.registry, "get_capable_backend", lambda _op, _kwargs: "eager")
    assert anima_quant.int8_matmul_backend(torch.device("cuda:0")) is None
    assert anima_quant.int8_matmul_available(torch.device("cuda:0")) is False

    def _boom(_op, _kwargs):
        raise RuntimeError("no backend")

    monkeypatch.setattr(quant_ops.ck.registry, "get_capable_backend", _boom)
    assert anima_quant.int8_matmul_backend(torch.device("cuda:0")) is None


def test_rowwise_fp8_linear_fallback_warns_once_per_signature_and_counts(monkeypatch, caplog):
    quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
    start_total = quant_ops.get_rowwise_fp8_fallback_total()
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
        assert quant_ops.get_rowwise_fp8_fallback_total() == start_total + 2
        assert len(caplog.records) == 1
        assert "RuntimeError" in caplog.records[0].getMessage()
        assert "falling back to BF16 dequantization" in caplog.records[0].getMessage()

        # Different shape class with FP16 input names FP16 in the fallback warning
        x2 = torch.randn(32, 16, dtype=torch.float16)
        bias2 = torch.randn(16, dtype=torch.float16)
        quant_ops._rowwise_fp8_linear(x2, w1, bias2)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 3
        assert len(caplog.records) == 2
        assert "falling back to FP16 dequantization" in caplog.records[1].getMessage()

        # Different exception type on original shape emits one new warning
        exc_to_raise[0] = TypeError("bad signature")
        quant_ops._rowwise_fp8_linear(x1, w1, bias1)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 4
        assert len(caplog.records) == 3

        # Resetting telemetry clears per-load counter while keeping monotonic total intact
        quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
        assert quant_ops.get_rowwise_fp8_fallback_count() == 0
        assert quant_ops.get_rowwise_fp8_fallback_total() == start_total + 4
        quant_ops._rowwise_fp8_linear(x1, w1, bias1)
        assert quant_ops.get_rowwise_fp8_fallback_count() == 1
        assert quant_ops.get_rowwise_fp8_fallback_total() == start_total + 5
        assert len(caplog.records) == 4


def test_serve_traced_emits_fp8_mode_and_per_request_rowwise_fallback_delta(monkeypatch, tmp_path):
    traced = _load_perf_module("serve_traced", monkeypatch, tmp_path)
    try:
        quant_ops.reset_fp8_telemetry(execution_mode="dequant_bf16", int8_backend="triton")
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
        assert record["int8_backend"] == "triton"
        assert record["rowwise_fallback_count"] == 2
    finally:
        traced._out.close()


@pytest.mark.parametrize(
    ("initial_count", "pre_reset_in_req", "post_reset_in_req", "expected_delta"),
    [
        (3, 0, 1, 1),  # smaller post-reset count
        (3, 0, 3, 3),  # equal post-reset count (previously reported 0)
        (3, 0, 5, 5),  # larger post-reset count (previously reported 2)
        (3, 0, 0, 0),  # zero post-reset count
        (3, 1, 2, 3),  # fallbacks both before and after mid-request reload
    ],
)
def test_serve_traced_monotonic_delta_across_dit_reset(monkeypatch, tmp_path, initial_count, pre_reset_in_req, post_reset_in_req, expected_delta):
    traced = _load_perf_module("serve_traced", monkeypatch, tmp_path)
    try:
        quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
        for i in range(initial_count):
            quant_ops._record_rowwise_fp8_fallback(RuntimeError(f"prior-{i}"), 16, 16, 16)

        def process_images(p):
            for i in range(pre_reset_in_req):
                quant_ops._record_rowwise_fp8_fallback(RuntimeError(f"pre-{i}"), 16, 16, 16)
            # Simulate a DiT reload resetting per-load counters mid-request
            quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
            for i in range(post_reset_in_req):
                quant_ops._record_rowwise_fp8_fallback(RuntimeError(f"post-{i}"), 16, 16, 16)
            return p

        module = SimpleNamespace(__name__="modules.processing", process_images=process_images)
        monkeypatch.setitem(traced.STAGES, "modules.processing", ())
        traced._patch_stages(module)
        module.process_images("req")

        record = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert record["rowwise_fallback_count"] == expected_delta
        assert quant_ops.get_rowwise_fp8_fallback_count() == post_reset_in_req
    finally:
        traced._out.close()


def test_bench_models_writes_and_reports_fp8_and_int8_telemetry(monkeypatch, tmp_path, capsys):
    bench = _load_perf_module("bench_models", monkeypatch, tmp_path)
    (tmp_path / "telemetry.ckpt").write_bytes(b"test checkpoint")
    monkeypatch.setenv("COMMANDLINE_ARGS", f'--ckpt-dirs "{tmp_path.as_posix()}"')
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
                    "int8_ok": {"options": {"forge_unet_storage_dtype": "int8 (ConvRot)"}, "args": ["--enable-triton-backend"]},
                    "int8_fallback": {"options": {"forge_unet_storage_dtype": "int8 (ConvRot)"}},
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

        def request(self, method, path, body=None, timeout=30):
            if path.endswith(("options", "models/reload")):
                return {"ok": True, "message": "telemetry.ckpt"}
            time.sleep(0.001)
            fp8_mode = "dequant_bf16" if self.variant == "fp8_plain_off" else None
            int8_backend = {"int8_ok": "triton", "int8_fallback": "unsupported"}.get(self.variant)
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
                        "int8_backend": int8_backend,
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
    captured = capsys.readouterr().out
    assert "UNSUPPORTED: INT8 fell back to full precision" in captured

    rows = bench.read_rows(out)
    by_variant = {row["variant"]: row for row in rows}
    assert by_variant["bf16_ref"]["fp8_mode"] is None
    assert by_variant["bf16_ref"]["rowwise_fallback_count"] == 0
    assert by_variant["fp8_plain_off"]["fp8_mode"] == "dequant_bf16"
    assert by_variant["fp8_plain_off"]["rowwise_fallback_count"] == 3
    assert by_variant["int8_ok"]["int8_backend"] == "triton"
    assert "quant_unsupported" not in by_variant["int8_ok"]
    assert by_variant["int8_fallback"]["int8_backend"] == "unsupported"
    assert by_variant["int8_fallback"]["quant_unsupported"] is True

    table = bench.report(bench.load_plan(plan_path), rows)
    assert "| Quant mode | Rowwise fallbacks |" in table
    assert "| dequant_bf16 | 3 |" in table
    assert "| int8:triton | 0 |" in table
    assert "| int8:unsupported | 0 |" in table
    assert "Warning: int8_fallback fell back to full precision" in table


def test_bench_models_report_preserves_pr40_timing_columns_with_quant_telemetry(monkeypatch, tmp_path):
    bench = _load_perf_module("bench_models", monkeypatch, tmp_path)
    plan = {"variants": {"bf16_ref": {}, "fp8_plain_on": {}, "int8_convrot": {"options": {"forge_unet_storage_dtype": "int8 (ConvRot)"}}}}
    rows = [
        {
            "variant": "bf16_ref",
            "round": 0,
            "wall": 10.5,
            "total": 10.0,
            "reload_wall_s": 4.2,
            "http_base64_delta": 0.5,
            "stages": {"dit": 9.0},
            "dit_steps": [0.5],
            "peak_mb": 8192,
            "fp8_mode": None,
            "rowwise_fallback_count": 0,
        },
        {
            "variant": "fp8_plain_on",
            "round": 0,
            "wall": 8.4,
            "total": 8.0,
            "reload_wall_s": 3.8,
            "http_base64_delta": 0.4,
            "stages": {"dit": 7.0},
            "dit_steps": [0.4],
            "peak_mb": 6144,
            "fp8_mode": "native_fp8",
            "rowwise_fallback_count": 0,
        },
        {
            "variant": "int8_convrot",
            "round": 0,
            "wall": 7.3,
            "total": 7.0,
            "reload_wall_s": 5.1,
            "http_base64_delta": 0.3,
            "stages": {"dit": 6.0},
            "dit_steps": [0.35],
            "peak_mb": 6000,
            "int8_backend": "triton",
            "rowwise_fallback_count": 0,
        },
    ]

    table = bench.report(plan, rows)
    header = table.splitlines()[0]
    assert "| Peak (MiB) | reload_wall_s | http_base64_delta | Quant mode | Rowwise fallbacks |" in header
    assert "| 8192 | 4.20 | 0.50 | - | 0 |" in table
    assert "| 6144 | 3.80 | 0.40 | native_fp8 | 0 |" in table
    assert "| 6000 | 5.10 | 0.30 | int8:triton | 0 |" in table

    # Timing-only rows (no quant telemetry) still render timing columns cleanly
    timing_only_rows = [{k: v for k, v in r.items() if k not in ("fp8_mode", "int8_backend", "rowwise_fallback_count")} for r in rows[:2]]
    timing_table = bench.report({"variants": {"bf16_ref": {}, "fp8_plain_on": {}}}, timing_only_rows)
    assert timing_table.splitlines()[0].endswith("| Peak (MiB) | reload_wall_s | http_base64_delta |")
    assert "| 8192 | 4.20 | 0.50 |" in timing_table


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
    assert plan["variants"]["int8_convrot"]["args"] == ["--enable-triton-backend"]

    groups = bench.server_groups(plan)
    assert len(groups) == 6
    assert groups == [[name] for name in expected_variants]


@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("backend", ["unsupported", None])
def test_int8_without_a_verified_backend_is_excluded_from_speedups(monkeypatch, tmp_path, reference, backend):
    bench = _load_perf_module("bench_models", monkeypatch, tmp_path)
    names = ["int8", "plain"] if reference else ["plain", "int8"]
    plan = {"variants": {name: {"options": {"forge_unet_storage_dtype": "int8 (ConvRot)"}} if name == "int8" else {} for name in names}}
    row = {"round": 0, "wall": 1.0, "stages": {}, "dit_steps": [0.2], "peak_mb": 42}
    low_bit = dict(row, variant="int8")
    if backend is not None:
        low_bit["int8_backend"] = backend
    report = bench.report(plan, [low_bit, dict(row, variant="plain")])
    for line in report.splitlines():
        if line.startswith("| int8 |") or (reference and line.startswith("| plain |")):
            assert line.split("|")[4].strip() == "-"
    assert "int8:unsupported" in report or "int8:unverified" in report


@pytest.mark.parametrize(("quantized_count", "expected_backend"), [(4, "mps_dequant"), (0, "unsupported")])
def test_scaled_fp8_mps_int8_fallback_records_int8_backend(monkeypatch, quantized_count, expected_backend):
    quant_ops.reset_fp8_telemetry()
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda _dev: True)
    monkeypatch.setattr(memory_management, "is_device_mps", lambda _dev: True)
    monkeypatch.setattr(memory_management, "supports_cast", lambda _dev, _dtype: False)
    monkeypatch.setattr(anima_quant, "capability_for_state_dict", lambda _sd: SimpleNamespace(engine_label="Anima", int8_convrot_filter=object()))
    monkeypatch.setattr(anima_quant, "quantize_int8_convrot_state_dict", lambda _sd, device: quantized_count)

    anima_quant.quantize_on_load({}, anima_quant.ANIMA_QUANT_SCALED_FP8, torch.device("cpu"))
    assert quant_ops.get_fp8_telemetry()["int8_backend"] == expected_backend


def test_bench_models_draw_keeps_missing_int8_backend_distinct_from_unsupported(monkeypatch, tmp_path, capsys):
    bench = _load_perf_module("bench_models", monkeypatch, tmp_path)
    (tmp_path / "telemetry.ckpt").write_bytes(b"test checkpoint")
    monkeypatch.setenv("COMMANDLINE_ARGS", f'--ckpt-dirs "{tmp_path.as_posix()}"')
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "prompts": ["anime"],
                "seeds": [1001],
                "rounds": 1,
                "variants": {
                    "bf16_ref": {"options": {"forge_unet_storage_dtype": "Automatic"}},
                    "int8_legacy": {"options": {"forge_unet_storage_dtype": "int8 (ConvRot)"}},
                },
            }
        ),
        encoding="utf-8",
    )

    class LegacyServer:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, path, body=None, timeout=30):
            if path.endswith(("options", "models/reload")):
                return {"ok": True, "message": "telemetry.ckpt"}
            # Older trace record: has fp8_mode and rowwise_fallback_count, but omits int8_backend
            self.trace.write_text(
                json.dumps(
                    {
                        "e": "stages",
                        "total": 2.0,
                        "stages": {"dit": 1.5},
                        "dit_steps": [0.25],
                        "peak_mb": 4096,
                        "fp8_mode": None,
                        "rowwise_fallback_count": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 8"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", LegacyServer)
    out = tmp_path / "out"
    assert bench.main([str(plan_path), str(out)]) == 0
    captured = capsys.readouterr().out
    assert "[UNVERIFIED: no INT8 backend recorded]" in captured
    assert "UNSUPPORTED: INT8 fell back to full precision" not in captured

    rows = bench.read_rows(out)
    legacy_row = next(r for r in rows if r["variant"] == "int8_legacy")
    assert "int8_backend" not in legacy_row
    assert "quant_unsupported" not in legacy_row

    table = bench.report(bench.load_plan(plan_path), rows)
    assert "| int8:unverified | 0 |" in table
    assert "int8:unsupported" not in table
    assert "Warning: int8_legacy has no recorded INT8 backend." in table
    assert "fell back to full precision" not in table


def _make_rowwise_weight(out_features: int, in_features: int, dtype: torch.dtype = torch.bfloat16, *, transposed: bool = False):
    raw = torch.randn(out_features, in_features, dtype=dtype)
    qdata, params = quant_ops.RowWiseFP8E4M3Layout.quantize(raw)
    if transposed:
        params = quant_ops.RowWiseFP8LayoutBase.Params(
            scale=params.scale,
            orig_dtype=params.orig_dtype,
            orig_shape=(in_features, out_features),
            transposed=True,
        )
    return quant_ops.QuantizedTensor(qdata, "RowWiseFP8E4M3Layout", params)


def test_rowwise_fp8_fallback_reason_counters_and_reset(monkeypatch):
    quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
    start_telemetry = quant_ops.get_fp8_telemetry()
    start_total = start_telemetry["rowwise_fallback_total"]
    start_reasons_total = dict(start_telemetry["rowwise_fallback_reasons_total"])

    assert start_telemetry["rowwise_fallback_count"] == 0
    assert start_telemetry["rowwise_fallback_reasons"] == {
        "transposed": 0,
        "precondition": 0,
        "alignment": 0,
        "exception": 0,
    }

    # 1. Transposed fallback
    w_t = _make_rowwise_weight(16, 16, transposed=True)
    x_16 = torch.randn(16, 16, dtype=torch.bfloat16)
    quant_ops._rowwise_fp8_linear(x_16, w_t)

    # 2. Precondition fallback (_can_use_rowwise_scaled_mm returns False on CPU)
    w_16 = _make_rowwise_weight(16, 16)
    monkeypatch.setattr(quant_ops, "_can_use_rowwise_scaled_mm", lambda *_args: False)
    quant_ops._rowwise_fp8_linear(x_16, w_16)

    # 3. Alignment fallbacks: m == 0 and unaligned m, k, n
    monkeypatch.setattr(quant_ops, "_can_use_rowwise_scaled_mm", lambda *_args: True)
    quant_ops._rowwise_fp8_linear(torch.empty(0, 16, dtype=torch.bfloat16), w_16)
    quant_ops._rowwise_fp8_linear(torch.randn(10, 16, dtype=torch.bfloat16), w_16)
    w_unaligned_k = _make_rowwise_weight(16, 20)
    quant_ops._rowwise_fp8_linear(torch.randn(16, 20, dtype=torch.bfloat16), w_unaligned_k)
    w_unaligned_n = _make_rowwise_weight(20, 16)
    quant_ops._rowwise_fp8_linear(x_16, w_unaligned_n)

    # 4. Exception fallback
    monkeypatch.setattr(quant_ops, "ScalingType", SimpleNamespace(RowWise="rowwise"))

    def _boom(*_args, **_kwargs):
        raise RuntimeError("kernel unsupported")

    monkeypatch.setattr(torch.nn.functional, "scaled_mm", _boom, raising=False)
    quant_ops._rowwise_fp8_linear(x_16, w_16)

    telemetry = quant_ops.get_fp8_telemetry()
    assert telemetry["rowwise_fallback_count"] == 7
    assert telemetry["rowwise_fallback_total"] == start_total + 7
    assert telemetry["rowwise_fallback_reasons"] == {
        "transposed": 1,
        "precondition": 1,
        "alignment": 4,
        "exception": 1,
    }
    assert telemetry["rowwise_fallback_reasons_total"] == {
        "transposed": start_reasons_total["transposed"] + 1,
        "precondition": start_reasons_total["precondition"] + 1,
        "alignment": start_reasons_total["alignment"] + 4,
        "exception": start_reasons_total["exception"] + 1,
    }

    # Resetting clears per-load reason counts while preserving monotonic totals
    quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
    after_reset = quant_ops.get_fp8_telemetry()
    assert after_reset["rowwise_fallback_count"] == 0
    assert after_reset["rowwise_fallback_total"] == start_total + 7
    assert after_reset["rowwise_fallback_reasons"] == {
        "transposed": 0,
        "precondition": 0,
        "alignment": 0,
        "exception": 0,
    }
    assert after_reset["rowwise_fallback_reasons_total"] == telemetry["rowwise_fallback_reasons_total"]


@pytest.mark.parametrize(
    ("cap", "scaled_mm_v2", "expected_mode", "expect_warning"),
    [
        (None, True, "native_fp8", False),
        (None, False, "fp8_dequant_fallback", True),
        (SimpleNamespace(engine_label="Z-Image", fp8_rowwise=True), True, "native_fp8", False),
        (SimpleNamespace(engine_label="Z-Image", fp8_rowwise=True), False, "fp8_dequant_fallback", True),
        (SimpleNamespace(engine_label="Anima", fp8_rowwise=False), False, "native_fp8", False),
    ],
)
def test_scaled_fp8_load_checks_has_scaled_mm_v2(monkeypatch, caplog, cap, scaled_mm_v2, expected_mode, expect_warning):
    monkeypatch.setattr(backend_args, "fast_fp8", True)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda _device=None: True)
    monkeypatch.setattr(memory_management, "supports_cast", lambda _device, _dtype: True)
    monkeypatch.setattr(memory_management, "supports_fp8_compute", lambda _device=None: True)
    monkeypatch.setattr(anima_quant, "capability_for_state_dict", lambda _sd: cap)
    monkeypatch.setattr(anima_quant, "scale_fp8_state_dict", lambda _sd, **_kw: 4)
    monkeypatch.setattr(quant_ops, "has_scaled_mm_v2", lambda: scaled_mm_v2)
    quant_ops.reset_fp8_telemetry(execution_mode=None)

    with caplog.at_level(logging.WARNING, logger="loader"):
        anima_quant.quantize_on_load({}, anima_quant.ANIMA_QUANT_SCALED_FP8, torch.device("cpu"))

    telemetry = quant_ops.get_fp8_telemetry()
    assert telemetry["fp8_mode"] == expected_mode
    assert telemetry["rowwise_fallback_count"] == 0
    if expect_warning:
        assert len(caplog.records) == 1
        msg = caplog.records[0].getMessage()
        assert "has_scaled_mm_v2()" in msg
        assert "fp8_dequant_fallback" in msg
    else:
        assert caplog.records == []


def test_rowwise_fp8_cached_scale_t_reuse_and_lifecycle(monkeypatch):
    quant_ops.reset_fp8_telemetry(execution_mode="native_fp8")
    monkeypatch.setattr(quant_ops, "_can_use_rowwise_scaled_mm", lambda *_args: True)
    monkeypatch.setattr(quant_ops, "ScalingType", SimpleNamespace(RowWise="rowwise"))

    seen_scales: list[torch.Tensor] = []

    def fake_scaled_mm(x_q, w_t, *, scale_a, scale_recipe_a, scale_b, scale_recipe_b, bias, output_dtype, use_fast_accum):
        seen_scales.append(scale_b)
        return torch.zeros((x_q.shape[0], w_t.shape[1]), dtype=output_dtype)

    monkeypatch.setattr(torch.nn.functional, "scaled_mm", fake_scaled_mm, raising=False)

    w = _make_rowwise_weight(16, 32)
    cached_scale_t = w._params.get_scale_t(w._qdata.device)
    assert cached_scale_t.dtype == torch.float32
    assert cached_scale_t.shape == (1, 16)

    x = torch.randn(16, 32, dtype=torch.bfloat16)
    quant_ops._rowwise_fp8_linear(x, w)
    quant_ops._rowwise_fp8_linear(x, w)

    assert len(seen_scales) == 2
    assert seen_scales[0] is cached_scale_t
    assert seen_scales[1] is cached_scale_t
    assert quant_ops.get_rowwise_fp8_fallback_count() == 0

    # clone() and copy_from() keep _scale_t valid and synchronized
    cloned = w._params.clone()
    assert cloned.get_scale_t(w._qdata.device) is not cached_scale_t
    assert torch.equal(cloned.get_scale_t(w._qdata.device), cached_scale_t)

    new_scale = torch.full_like(w._params.scale, 2.5)
    src_params = quant_ops.RowWiseFP8LayoutBase.Params(scale=new_scale, orig_dtype=w._params.orig_dtype, orig_shape=w._params.orig_shape)
    cloned.copy_from(src_params)
    assert torch.equal(cloned.get_scale_t(w._qdata.device), new_scale.t())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rowwise_activation_quantization_does_not_mutate_input(dtype):
    torch.manual_seed(0)
    x = torch.randn(32, 64, dtype=dtype)
    x_orig = x.clone()

    x_q, scale_a = quant_ops._quantize_activations_rowwise_fp8(x, torch.float8_e4m3fn)

    assert torch.equal(x, x_orig)
    assert x_q.dtype == torch.float8_e4m3fn
    assert x_q.is_contiguous()
    assert scale_a.dtype == torch.float32
    assert scale_a.shape == (32, 1)

    fmax = torch.finfo(torch.float8_e4m3fn).max
    ref_scale = x_orig.abs().amax(dim=-1, keepdim=True).to(dtype=torch.float32).clamp_min(1e-12) / fmax
    ref_q = (x_orig.to(dtype=torch.float32) / ref_scale).clamp(-fmax, fmax).to(dtype=torch.float8_e4m3fn)
    assert torch.allclose(scale_a, ref_scale, rtol=1e-6, atol=1e-7)
    assert torch.allclose(x_q.float(), ref_q.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype,rtol,atol", [(torch.bfloat16, 2e-2, 2e-2), (torch.float16, 5e-3, 5e-3)])
@pytest.mark.parametrize("transposed", [False, True])
def test_rowwise_fp8_dequantize_and_fallback_numerical_parity(monkeypatch, dtype, rtol, atol, transposed):
    torch.manual_seed(42)
    raw = torch.randn(32, 64, dtype=dtype)
    qdata, params = quant_ops.RowWiseFP8E4M3Layout.quantize(raw)
    if transposed:
        params = quant_ops.RowWiseFP8LayoutBase.Params(
            scale=params.scale,
            orig_dtype=params.orig_dtype,
            orig_shape=(64, 32),
            transposed=True,
        )

    # Reference FP32 dequantization
    ref_deq = qdata.to(dtype=torch.float32) * params.scale.to(device=qdata.device, dtype=torch.float32)
    if transposed:
        ref_deq = ref_deq.t()
    ref_deq = ref_deq.to(dtype=dtype)

    actual_deq = quant_ops.RowWiseFP8E4M3Layout.dequantize(qdata, params)
    assert actual_deq.dtype == dtype
    assert actual_deq.shape == ref_deq.shape
    assert torch.allclose(actual_deq, ref_deq, rtol=rtol, atol=atol)

    if not transposed:
        # Compare _rowwise_fp8_linear fallback output against FP32-dequantized linear reference
        monkeypatch.setattr(quant_ops, "_can_use_rowwise_scaled_mm", lambda *_args: False)
        weight = quant_ops.QuantizedTensor(qdata, "RowWiseFP8E4M3Layout", params)
        in_features = ref_deq.shape[1]
        out_features = ref_deq.shape[0]
        x = torch.randn(16, in_features, dtype=dtype) / (in_features**0.5)
        bias = torch.randn(out_features, dtype=dtype)

        actual_out = quant_ops._rowwise_fp8_linear(x, weight, bias)
        ref_out = torch.nn.functional.linear(x, ref_deq, bias)
        assert actual_out.dtype == dtype
        assert torch.allclose(actual_out, ref_out, rtol=rtol, atol=atol)
