"""The real-model benchmark (tools/perf/bench_models.py, score_images.py) and its stage clock."""

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

PERF = Path(__file__).resolve().parents[1] / "tools" / "perf"


def load(name, monkeypatch, tmp_path):
    monkeypatch.setenv("REMI_PERF_TRACE", str(tmp_path / "trace.jsonl"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(f"remi_perf_{name}", PERF / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bench(monkeypatch, tmp_path):
    return load("bench_models", monkeypatch, tmp_path)


@pytest.fixture
def traced(monkeypatch, tmp_path):
    module = load("serve_traced", monkeypatch, tmp_path)
    yield module
    module._out.close()


def plan_file(tmp_path, **changes):
    plan = {"prompts": ["anime", "counting"], "seeds": [1, 2], "rounds": 2, "variants": {"base": {}, "fast": {"request": {"steps": 4}}, "int8": {"options": {"forge_unet_storage_dtype": "x"}}}, **changes}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_variants_share_a_server_and_take_turns(bench, tmp_path):
    plan = bench.load_plan(plan_file(tmp_path))
    assert bench.server_groups(plan) == [["base", "fast"], ["int8"]]
    turns = bench.schedule(plan, ["base", "fast"], 0, set())
    assert [name for name, _, _ in turns] == ["base", "fast", "fast", "base"] * 2
    assert bench.schedule(plan, ["base", "fast"], 1, set())[0][0] == "fast"
    # started again, only what is missing is drawn
    done = {(name, prompt["id"], seed, 0) for name, prompt, seed in turns[:7]}
    assert [(name, prompt["id"], seed) for name, prompt, seed in bench.schedule(plan, ["base", "fast"], 0, done)] == [("base", "counting", 2)]


@pytest.mark.parametrize("change", [{"seeds": [1, -1]}, {"request": {"n_iter": 2}}, {"variants": {"base": {}, "fast": {"request": {"batch_size": 2}}}}])
def test_a_plan_draws_one_known_image_per_request(bench, tmp_path, change):
    with pytest.raises(SystemExit):
        bench.load_plan(plan_file(tmp_path, **change))


def test_a_run_discards_the_warm_up_and_goes_on(bench, tmp_path, monkeypatch):
    path, started = plan_file(tmp_path, prompts=["anime"], seeds=[1], variants={"base": {}, "fast": {"request": {"steps": 4}}, "int8": {"options": {"dtype": "int8"}}}), []

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            started.append((env["REMI_PERF_STAGES"], Path(launcher).name, data_dir.name))
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, path, body, timeout):
            if path.endswith(("options", "models/reload")):
                return {"ok": True}
            seconds = 2.0 if body.get("steps") else 8.0
            time.sleep(0.001)
            self.trace.write_text(json.dumps({"e": "stages", "total": seconds, "stages": {"dit": seconds}, "dit_steps": [seconds / 4], "peak_mb": 100}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    out = tmp_path / "out"
    assert bench.main([str(path), str(out)]) == 0
    rows = bench.read_rows(out)
    assert [(row["variant"], row["round"]) for row in rows] == [("base", 0), ("fast", 0), ("int8", 0), ("int8", 1), ("fast", 1), ("base", 1)]
    assert started == [("1", "serve_traced.py", group) for group in ("base", "int8", "int8", "base")] and (out / "images" / "fast" / "anime-1.png").is_file()
    assert (out / "provenance.json").is_file()
    assert all("reload_wall_s" in row and "http_base64_delta" in row for row in rows)
    assert bench.main([str(path), str(out)]) == 0 and len(started) == 4  # nothing left to draw
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], variants={"base": {}, "fast": {"request": {"steps": 6}}})
    with pytest.raises(SystemExit, match="variant fast"):
        bench.main([str(path), str(out)])


def test_reload_wall_s_times_models_reload_independently_of_patch_options(bench, tmp_path, monkeypatch):
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=1, variants={"base": {}})
    now = {"t": 10.0}
    calls: list[tuple[str, str]] = []

    def fake_clock():
        return now["t"]

    monkeypatch.setattr(bench.time, "perf_counter", fake_clock)

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            calls.append((method, req_path))
            if req_path == "/api/v2/options":
                now["t"] += 0.15  # settings PATCH latency must not be counted as reload_wall_s
                return None
            if req_path == "/api/v2/models/reload":
                assert body == {"force": False}
                now["t"] += 4.25  # delayed model load independent of PATCH
                return {"ok": True}
            now["t"] += 5.25
            self.trace.write_text(json.dumps({"e": "stages", "total": 5.0, "stages": {"dit": 4.8, "other": 0.2}, "dit_steps": [0.5], "peak_mb": 512}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    out = tmp_path / "out"
    out.mkdir()
    runner = bench.Bench(bench.load_plan(path), out, sys.executable, 7893, warmup_images=0)
    runner.run()
    rows = bench.read_rows(out)
    assert calls == [("PATCH", "/api/v2/options"), ("POST", "/api/v2/models/reload"), ("POST", "/sdapi/v1/txt2img")]
    assert len(rows) == 1
    assert rows[0]["reload_wall_s"] == 4.25
    assert rows[0]["wall"] == 5.25
    assert rows[0]["total"] == 5.0
    assert rows[0]["http_base64_delta"] == 0.25
    assert runner.group_metadata == [{"round": 0, "group": ["base"], "reload_wall_s": 4.25}]


def test_warmup_images_and_warmup_seconds(bench, tmp_path, monkeypatch):
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=1, variants={"base": {}, "fast": {"request": {"steps": 4}}})
    draws: list[str] = []

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True}
            draws.append(body["prompt"])
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.25], "peak_mb": 64}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    # Default --warmup-images is 3 per variant -> 6 warmup draws + 2 timed draws = 8 total
    out_default = tmp_path / "out-default"
    assert bench.main([str(path), str(out_default)]) == 0
    assert draws.count("a grey stone on a table") == 6
    assert len(bench.read_rows(out_default)) == 2

    # --warmup-images 0 with --warmup-seconds 5.0 using fake clock advancing 2.0s per draw
    draws.clear()
    now = {"t": 0.0}

    def fake_clock():
        return now["t"]

    class TimedServer(Server):
        def request(self, method, req_path, body, timeout):
            if not req_path.endswith(("options", "models/reload")):
                now["t"] += 2.0
            return super().request(method, req_path, body, timeout)

    monkeypatch.setattr(bench.smoke_real, "Server", TimedServer)
    monkeypatch.setattr(bench.time, "perf_counter", fake_clock)
    out_sec = tmp_path / "out-sec"
    assert bench.main([str(path), str(out_sec), "--warmup-images", "0", "--warmup-seconds", "5.0"]) == 0
    # 3 warmup draws reach 6.0s >= 5.0s, then 2 timed draws
    assert draws.count("a grey stone on a table") == 3
    assert len(bench.read_rows(out_sec)) == 2

    with pytest.raises(SystemExit):
        bench.main([str(path), str(tmp_path / "bad-img"), "--warmup-images", "-1"])
    for bad in ("-0.5", "inf", "-inf", "nan"):
        with pytest.raises(SystemExit):
            bench.main([str(path), str(tmp_path / f"bad-sec-{bad}"), "--warmup-seconds", bad])
    plan = bench.load_plan(path)
    for bad_float in (float("inf"), float("-inf"), float("nan"), -1.0):
        with pytest.raises(ValueError, match="warmup_seconds"):
            bench.Bench(plan, tmp_path / "bad-direct", sys.executable, 7893, warmup_seconds=bad_float)


def test_alternate_groups_flag_controls_odd_round_order(bench, tmp_path, monkeypatch):
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=2, variants={"a": {"options": {"k": 1}}, "b": {"options": {"k": 2}}})
    started: list[str] = []

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            started.append(data_dir.name)
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True}
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.5], "peak_mb": 64}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    # Default: alternating enabled -> a, b then b, a
    assert bench.main([str(path), str(tmp_path / "alt"), "--warmup-images", "0"]) == 0
    assert started == ["a", "b", "b", "a"]

    # Explicit --no-alternate-groups -> fixed order a, b then a, b
    started.clear()
    assert bench.main([str(path), str(tmp_path / "fixed"), "--warmup-images", "0", "--no-alternate-groups"]) == 0
    assert started == ["a", "b", "a", "b"]


def test_provenance_probes_server_interpreter_without_driver_cuda_and_resolves_per_group_checkpoints(bench, tmp_path, monkeypatch):
    import hashlib
    import os

    # Create a fake --python executable that emits distinct server-interpreter metadata and echoes CUDA_VISIBLE_DEVICES.
    fake_python = tmp_path / "server-python"
    fake_python.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                'dev="cuda:${CUDA_VISIBLE_DEVICES:-0} (NVIDIA L4)"',
                'printf \'{"python_version": "3.13.99", "torch_version": "2.99.0+cu128", "cuda_version": "12.8", "device": "%s"}\\n\' "$dev"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    os.chmod(fake_python, 0o755)

    # Plant a poisonous torch in the driver process to prove the driver never imports/queries CUDA in-process.
    def _must_not_touch_driver_cuda(*_args, **_kwargs):
        raise AssertionError("driver process must not query torch.cuda")

    poison_torch = SimpleNamespace(
        __version__="0.0.0-driver",
        version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(is_available=_must_not_touch_driver_cuda, current_device=_must_not_touch_driver_cuda, get_device_name=_must_not_touch_driver_cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=_must_not_touch_driver_cuda)),
    )
    monkeypatch.setitem(sys.modules, "torch", poison_torch)

    # Two server groups pointing at different --ckpt-dirs with same filename model.ckpt + subdirectory hash-qualified title + unresolved hash mismatch.
    dir_a = tmp_path / "ckpts_a"
    dir_b = tmp_path / "ckpts_b"
    (dir_a / "sub_a").mkdir(parents=True)
    (dir_a / "sub_b").mkdir(parents=True)
    dir_b.mkdir(parents=True)

    bytes_a_root = b"group-a-root-weights"
    bytes_b_root = b"group-b-root-weights-different"
    bytes_sub_a = b"subdir-a-weights"
    bytes_sub_b = b"subdir-b-weights-target"

    ckpt_a = dir_a / "model.ckpt"
    ckpt_b = dir_b / "model.ckpt"
    sub_a = dir_a / "sub_a" / "nested.safetensors"
    sub_b = dir_a / "sub_b" / "nested.safetensors"
    ckpt_a.write_bytes(bytes_a_root)
    ckpt_b.write_bytes(bytes_b_root)
    sub_a.write_bytes(bytes_sub_a)
    sub_b.write_bytes(bytes_sub_b)

    sha_a = hashlib.sha256(bytes_a_root).hexdigest()
    sha_b = hashlib.sha256(bytes_b_root).hexdigest()
    sha_sub_b = hashlib.sha256(bytes_sub_b).hexdigest()

    path = plan_file(
        tmp_path,
        prompts=["anime"],
        seeds=[1],
        rounds=1,
        options={"sd_model_checkpoint": "model.ckpt"},
        variants={
            "grp_a": {"args": ["--ckpt-dirs", str(dir_a), "--fp16"], "env": {"CUDA_VISIBLE_DEVICES": "0"}},
            "grp_b": {"args": ["--ckpt-dirs", str(dir_b)], "env": {"CUDA_VISIBLE_DEVICES": "1"}},
            "grp_sub": {"args": ["--ckpt-dirs", str(dir_a)], "options": {"sd_model_checkpoint": f"nested.safetensors [{sha_sub_b[:10]}]"}},
            "grp_bad_hash": {"args": ["--ckpt-dirs", str(dir_a)], "options": {"sd_model_checkpoint": "model.ckpt [0000000000]"}},
        },
    )

    provenance_existed_before_server: list[bool] = []
    out = tmp_path / "out"

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            provenance_existed_before_server.append((out / "provenance.json").is_file())
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True}
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.5], "peak_mb": 64}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    monkeypatch.setattr(bench, "_driver_version", lambda: "550.54.15")

    argv = [str(path), str(out), "--python", str(fake_python), "--warmup-images", "0", "--warmup-seconds", "0"]
    assert bench.main(argv) == 0
    assert provenance_existed_before_server and all(provenance_existed_before_server)

    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["git_sha"] and len(prov["git_sha"]) == 40
    assert prov["python_version"] == "3.13.99"
    assert prov["python_executable"] == str(fake_python)
    assert prov["torch_version"] == "2.99.0+cu128"
    assert prov["cuda_version"] == "12.8"
    assert prov["device"] == "cuda:0 (NVIDIA L4)"
    assert prov["driver_version"] == "550.54.15"
    assert prov["launch_args"]["cli"] == argv
    assert prov["launch_args"]["warmup_images"] == 0
    assert prov["launch_args"]["alternate_groups"] is True
    assert prov["launch_args"]["server_args"]["grp_a"] == ["--ckpt-dirs", str(dir_a), "--fp16"]
    # Per-group env probing captured CUDA_VISIBLE_DEVICES=1 for grp_b
    group_envs = {tuple(entry["group"]): entry for entry in prov["group_environments"]}
    assert group_envs[("grp_a",)]["device"] == "cuda:0 (NVIDIA L4)"
    assert group_envs[("grp_b",)]["device"] == "cuda:1 (NVIDIA L4)"

    # Per-group checkpoint resolution: grp_a and grp_b get distinct digests, grp_sub resolves subdirectory by hash, grp_bad_hash stays unresolved
    by_group = {tuple(entry["group"]): entry for entry in prov["checkpoints"]}
    assert by_group[("grp_a",)] == {"group": ["grp_a"], "name": "model.ckpt", "path": str(ckpt_a.resolve()), "size_bytes": len(bytes_a_root), "sha256": sha_a}
    assert by_group[("grp_b",)] == {"group": ["grp_b"], "name": "model.ckpt", "path": str(ckpt_b.resolve()), "size_bytes": len(bytes_b_root), "sha256": sha_b}
    assert by_group[("grp_sub",)] == {"group": ["grp_sub"], "name": f"nested.safetensors [{sha_sub_b[:10]}]", "path": str(sub_b.resolve()), "size_bytes": len(bytes_sub_b), "sha256": sha_sub_b}
    assert by_group[("grp_bad_hash",)] == {"group": ["grp_bad_hash"], "name": "model.ckpt [0000000000]", "path": None, "size_bytes": None, "sha256": None}

    # Ambiguous bare basename across two subdirectories without hash must stay unresolved instead of guessing
    assert bench._resolve_checkpoint_path("nested.safetensors", [dir_a]) is None

    # MPS backend provenance check via child interpreter script
    fake_mps_python = tmp_path / "mps-python"
    fake_mps_python.write_text(
        '#!/bin/sh\nprintf \'{"python_version": "3.13.1", "torch_version": "2.99.0", "cuda_version": null, "device": "mps (arm64)"}\\n\'\n',
        encoding="utf-8",
    )
    os.chmod(fake_mps_python, 0o755)
    mps_prov = bench.collect_provenance(bench.load_plan(path), python=str(fake_mps_python))
    assert mps_prov["python_version"] == "3.13.1"
    assert mps_prov["torch_version"] == "2.99.0"
    assert mps_prov["cuda_version"] is None
    assert mps_prov["device"] == "mps (arm64)"


def test_resume_preserves_provenance_on_noop_and_rejects_incompatible_resume(bench, tmp_path, monkeypatch):
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1, 2], rounds=1, variants={"base": {}})
    started: list[str] = []
    current_sha = {"value": "a" * 40}

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            started.append(data_dir.name)
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True}
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.5], "peak_mb": 64}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    monkeypatch.setattr(bench, "_git_sha", lambda _root=None: current_sha["value"])
    monkeypatch.setattr(bench, "_probe_server_env", lambda _py=None, env=None: {"python_version": "3.13.0", "torch_version": "2.9.0", "cuda_version": None, "device": "cpu"})

    out = tmp_path / "out"
    assert bench.main([str(path), str(out), "--warmup-images", "2"]) == 0
    assert len(started) == 1
    original_prov_text = (out / "provenance.json").read_text(encoding="utf-8")
    assert json.loads(original_prov_text)["git_sha"] == "a" * 40

    # No-op resume on a different revision and different warmup setting must not rewrite provenance or start a server.
    current_sha["value"] = "b" * 40
    assert bench.main([str(path), str(out), "--warmup-images", "0"]) == 0
    assert len(started) == 1
    assert (out / "provenance.json").read_text(encoding="utf-8") == original_prov_text

    # Simulate an incomplete run by dropping the second row; incompatible resume (different git_sha) must be rejected.
    rows = bench.read_rows(out)
    assert len(rows) == 2
    (out / "results.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="git_sha"):
        bench.main([str(path), str(out), "--warmup-images", "2"])
    assert len(started) == 1
    assert (out / "provenance.json").read_text(encoding="utf-8") == original_prov_text

    # Compatible resume (matching revision and warmup settings) finishes pending work while preserving original provenance.
    current_sha["value"] = "a" * 40
    assert bench.main([str(path), str(out), "--warmup-images", "2"]) == 0
    assert len(started) == 2
    assert len(bench.read_rows(out)) == 2
    assert (out / "provenance.json").read_text(encoding="utf-8") == original_prov_text


def test_report_compares_medians_with_the_first_variant(bench):
    def row(variant, round_no, wall):
        return {"variant": variant, "round": round_no, "wall": wall, "stages": {"dit": wall - 1}, "dit_steps": [0.5], "peak_mb": 2048}

    rows = [row("base", 0, 10.0), row("base", 1, 10.2), row("fast", 0, 5.0), row("fast", 1, 5.1)]
    lines = bench.report({"variants": {"base": {}, "fast": {}, "missing": {}}}, rows).splitlines()
    assert len(lines) == 4 and "| 10.10 | 1.00x | 2.0% |" in lines[2] and "| 5.05 | 2.00x | 2.0% |" in lines[3] and "| 500 | 2048 |" in lines[3]
    assert "| reload_wall_s | http_base64_delta |" in lines[0]
    assert lines[2].endswith("| 2048 | - | - |")


def test_report_cli_renders_new_and_legacy_results_jsonl(bench, tmp_path, capsys):
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=1, variants={"base": {}, "fast": {}})
    # New schema rows
    out_new = tmp_path / "new"
    out_new.mkdir()
    new_rows = [
        {"variant": "base", "prompt": "anime", "seed": 1, "round": 0, "wall": 10.5, "total": 10.2, "reload_wall_s": 3.4, "http_base64_delta": 0.3, "stages": {"dit": 10.0}, "dit_steps": [0.5], "peak_mb": 1024},
        {"variant": "fast", "prompt": "anime", "seed": 1, "round": 0, "wall": 5.25, "total": 5.0, "reload_wall_s": 1.2, "http_base64_delta": 0.25, "stages": {"dit": 4.9}, "dit_steps": [0.25], "peak_mb": 512},
    ]
    (out_new / "results.jsonl").write_text("\n".join(json.dumps(r) for r in new_rows) + "\n", encoding="utf-8")
    assert bench.main([str(path), str(out_new), "--report"]) == 0
    assert not (out_new / "provenance.json").exists()
    out_text = capsys.readouterr().out
    assert "| reload_wall_s | http_base64_delta |" in out_text
    assert "| 1024 | 3.40 | 0.30 |" in out_text
    assert "| 512 | 1.20 | 0.25 |" in out_text

    # Legacy schema rows (no reload_wall_s or http_base64_delta, but has total)
    out_legacy = tmp_path / "legacy"
    out_legacy.mkdir()
    legacy_rows = [
        {"variant": "base", "prompt": "anime", "seed": 1, "round": 0, "wall": 10.5, "total": 10.1, "stages": {"dit": 10.0}, "dit_steps": [0.5], "peak_mb": 1024},
    ]
    (out_legacy / "results.jsonl").write_text("\n".join(json.dumps(r) for r in legacy_rows) + "\n", encoding="utf-8")
    assert bench.main([str(path), str(out_legacy), "--report"]) == 0
    legacy_text = capsys.readouterr().out
    assert "| 1024 | - | 0.40 |" in legacy_text


def test_stages_leave_out_what_is_nested_in_them(traced, monkeypatch, tmp_path):
    clock, ticks = traced._clock, iter([0.0, 1.0, 2.0, 5.0, 5.0, 6.0, 10.0, 12.0])
    monkeypatch.setattr(clock, "now", lambda: next(ticks))
    load_model = clock.wrap("load", lambda: None)
    decode = clock.wrap("vae_decode", lambda: load_model())
    step = clock.wrap("dit", lambda: None)

    def process_images(p):
        decode()
        step()
        return p

    module = SimpleNamespace(__name__="modules.processing", process_images=process_images)
    monkeypatch.setitem(traced.STAGES, "modules.processing", ())
    traced._patch_stages(module)
    assert module.process_images("p") == "p"
    record = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[-1])
    assert record["total"] == 12.0 and record["dit_steps"] == [4.0]
    assert record["stages"] == {"load": 3.0, "vae_decode": 1.0, "dit": 4.0, "other": 4.0}


def test_a_nested_pass_counts_towards_its_request(traced, monkeypatch, tmp_path):
    step = traced._clock.wrap("dit", lambda: None)

    def process_images(p):
        step()
        if p == "outer":
            module.process_images("inner")

    module = SimpleNamespace(__name__="modules.processing", process_images=process_images)
    monkeypatch.setitem(traced.STAGES, "modules.processing", ())
    traced._patch_stages(module)
    module.process_images("outer")
    (record,) = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines() if '"stages"' in line]
    assert len(record["dit_steps"]) == 2


def test_every_timed_function_exists(traced):
    for module_name, functions in traced.STAGES.items():
        source = (PERF.parents[1] / Path(*module_name.split("."))).with_suffix(".py").read_text(encoding="utf-8")
        for _, path in functions:
            assert path.rsplit(".", 1)[-1] in source, f"{module_name}.{path}"


def test_sheets_hide_the_order_when_blind(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)
    for variant, colour in (("base", "red"), ("fast", "blue")):
        folder = tmp_path / "images" / variant
        folder.mkdir(parents=True)
        for name in ("anime-1", "anime-2"):
            Image.new("RGB", (16, 16), colour).save(folder / f"{name}.png")
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps({"variant": name}) for name in ("base", "fast")))
    assert score.main(["sheet", str(tmp_path)]) == 0
    assert score.pixels(tmp_path / "sheets" / "anime-1.png").shape == (44, 40, 3)
    assert score.main(["sheet", str(tmp_path), "--blind", "--sheets", str(tmp_path / "blind")]) == 0
    key = json.loads((tmp_path / "blind" / "key.json").read_text())
    assert set(key) == {"fast/anime-1.png", "fast/anime-2.png"} and all(sorted(sides.values()) == ["base", "fast"] for sides in key.values())
    first = score.pixels(tmp_path / "blind" / "fast" / "anime-1.png")
    assert tuple(first[40, 8]) == ((255, 0, 0) if key["fast/anime-1.png"]["A"] == "base" else (0, 0, 255))
    red, blue = (score.pixels(tmp_path / "images" / name / "anime-1.png") for name in ("base", "fast"))
    assert score.psnr(red, red) == 99.0 and round(score.psnr(red, blue), 2) == 1.76


def test_the_prompt_score_is_the_mean_over_its_questions(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)
    prompts = json.loads((PERF / "prompts.json").read_text(encoding="utf-8"))
    assert all(answer == "Yes" or answer in score.NUMBERS for entry in prompts for _, answer in entry["questions"])
    judge = SimpleNamespace(probability=lambda path, question, answer: 1.0 if answer == "Yes" else 0.5)
    scores = score.prompt_scores(judge, {"counting-1": tmp_path}, {"counting": [["Red?", "Yes"], ["How many?", "three"]]})
    assert scores == {"counting-1": {"prompt": 0.75}} and score.summary(scores).startswith("prompt median 0.750")
