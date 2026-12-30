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
    if "options" not in changes:
        # Timing-only servers have no library. Supply a checkpoint and its model root.
        model = tmp_path / "fixture.ckpt"
        model.write_bytes(b"weights")
        plan["options"] = {"sd_model_checkpoint": model.name}
        for variant in plan["variants"].values():
            variant["args"] = [*variant.get("args", []), "--ckpt-dirs", str(tmp_path)]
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
                return {"ok": True, "message": "fixture.ckpt"}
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
                return {"ok": True, "message": "fixture.ckpt"}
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
                return {"ok": True, "message": "fixture.ckpt"}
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
                return {"ok": True, "message": "fixture.ckpt"}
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
    import platform

    # Cross-platform fake torch packages loaded only by the child Python subprocess via PYTHONPATH.
    fake_cuda_site = tmp_path / "fake_cuda_site"
    fake_cuda_site.mkdir()
    (fake_cuda_site / "torch.py").write_text(
        "\n".join(
            [
                "import os",
                "from types import SimpleNamespace",
                "__version__ = '2.99.0+cu128'",
                "version = SimpleNamespace(cuda='12.8')",
                "class _Cuda:",
                "    @staticmethod",
                "    def is_available():",
                "        return True",
                "    @staticmethod",
                "    def current_device():",
                "        return 0",
                "    @staticmethod",
                "    def get_device_name(idx):",
                "        assert idx == 0",
                "        return {'0': 'NVIDIA L4', '1': 'NVIDIA A100', '2': 'NVIDIA H100'}[os.environ['CUDA_VISIBLE_DEVICES']]",
                "cuda = _Cuda()",
                "backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))",
                "",
            ]
        ),
        encoding="utf-8",
    )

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

    cuda_env = {"PYTHONPATH": str(fake_cuda_site)}
    path = plan_file(
        tmp_path,
        prompts=["anime"],
        seeds=[1],
        rounds=1,
        options={"sd_model_checkpoint": "model.ckpt"},
        variants={
            "grp_a": {"args": ["--ckpt-dirs", str(dir_a), "--fp16"], "env": {**cuda_env, "CUDA_VISIBLE_DEVICES": "0"}},
            "grp_b": {"args": ["--ckpt-dirs", str(dir_b)], "env": {**cuda_env, "CUDA_VISIBLE_DEVICES": "1"}},
            "grp_gpu2": {"args": ["--ckpt-dirs", str(dir_a), "--gpu-device-id", "2"], "env": cuda_env},
            "grp_cpu": {"args": ["--ckpt-dirs", str(dir_a), "--cpu"], "env": cuda_env},
            "grp_sub": {"args": ["--ckpt-dirs", str(dir_a)], "env": cuda_env, "options": {"sd_model_checkpoint": f"nested.safetensors [{sha_sub_b[:10]}]"}},
        },
    )

    provenance_existed_before_server: list[bool] = []
    out = tmp_path / "out"

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.loaded = f"sub_b/nested.safetensors [{sha_sub_b[:10]}]" if data_dir.name == "grp_sub" else "model.ckpt"
            provenance_existed_before_server.append((out / "provenance.json").is_file())
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True, "message": self.loaded}
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.5], "peak_mb": 64}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    monkeypatch.setattr(bench, "_driver_version", lambda: "550.54.15")

    argv = [str(path), str(out), "--python", sys.executable, "--warmup-images", "0", "--warmup-seconds", "0"]
    assert bench.main(argv) == 0
    assert provenance_existed_before_server and all(provenance_existed_before_server)

    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["git_sha"] and len(prov["git_sha"]) == 40
    assert prov["python_version"] == platform.python_version()
    assert prov["python_executable"] == sys.executable
    assert prov["torch_version"] == "2.99.0+cu128"
    assert prov["cuda_version"] == "12.8"
    assert prov["device"] == "cuda:0 (NVIDIA L4)"
    assert prov["driver_version"] == "550.54.15"
    assert prov["launch_args"]["cli"] == argv
    assert prov["launch_args"]["warmup_images"] == 0
    assert prov["launch_args"]["alternate_groups"] is True
    assert prov["launch_args"]["server_args"]["grp_a"] == ["--ckpt-dirs", str(dir_a), "--fp16"]
    # Per-group env probing captured CUDA_VISIBLE_DEVICES=1, --gpu-device-id=2, and --cpu independently
    group_envs = {tuple(entry["group"]): entry for entry in prov["group_environments"]}
    assert group_envs[("grp_a",)]["device"] == "cuda:0 (NVIDIA L4)"
    assert group_envs[("grp_b",)]["device"] == "cuda:0 (NVIDIA A100)"
    assert group_envs[("grp_gpu2",)]["device"] == "cuda:0 (NVIDIA H100)"
    assert group_envs[("grp_cpu",)]["device"] == "cpu"
    assert group_envs[("grp_cpu",)]["torch_version"] == "2.99.0+cu128"

    # Per-group checkpoint resolution: grp_a and grp_b get distinct digests, grp_sub resolves subdirectory by hash, an incorrect hash stays unresolved
    by_group = {tuple(entry["group"]): entry for entry in prov["checkpoints"]}
    assert by_group[("grp_a",)] == {"group": ["grp_a"], "name": "model.ckpt", "path": str(ckpt_a.resolve()), "size_bytes": len(bytes_a_root), "sha256": sha_a}
    assert by_group[("grp_b",)] == {"group": ["grp_b"], "name": "model.ckpt", "path": str(ckpt_b.resolve()), "size_bytes": len(bytes_b_root), "sha256": sha_b}
    assert by_group[("grp_sub",)] == {"group": ["grp_sub"], "name": f"nested.safetensors [{sha_sub_b[:10]}]", "path": str(sub_b.resolve()), "size_bytes": len(bytes_sub_b), "sha256": sha_sub_b}
    assert bench._resolve_checkpoint_path("model.ckpt [0000000000]", [dir_a]) is None

    # Ambiguous bare basename across two subdirectories without hash must stay unresolved instead of guessing
    assert bench._resolve_checkpoint_path("nested.safetensors", [dir_a]) is None

    # MPS backend provenance check via cross-platform child Python process
    fake_mps_site = tmp_path / "fake_mps_site"
    fake_mps_site.mkdir()
    (fake_mps_site / "torch.py").write_text(
        "\n".join(
            [
                "from types import SimpleNamespace",
                "__version__ = '2.99.0'",
                "version = SimpleNamespace(cuda=None)",
                "cuda = SimpleNamespace(is_available=lambda: False)",
                "backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))",
                "",
            ]
        ),
        encoding="utf-8",
    )
    mps_plan = bench.load_plan(plan_file(tmp_path, options={}, prompts=["anime"], seeds=[1], rounds=1, variants={"mps": {"env": {"PYTHONPATH": str(fake_mps_site)}}}))
    mps_prov = bench.collect_provenance(mps_plan, python=sys.executable, repo_root=tmp_path / "empty")
    assert mps_prov["python_version"] == platform.python_version()
    assert mps_prov["torch_version"] == "2.99.0"
    assert mps_prov["cuda_version"] is None
    assert mps_prov["device"].startswith("mps (")
    # Implicit checkpoint selection (no sd_model_checkpoint in plan or variant) records a server default marker
    assert mps_prov["checkpoints"] == [{"group": ["mps"], "name": "server default", "path": None, "size_bytes": None, "sha256": None}]

    # Verify distinct --python interpreter metadata comes from child subprocess output, not the driver interpreter
    monkeypatch.setattr(bench.shutil, "which", lambda cmd: "/custom/venv/bin/python" if cmd == "custom-python" else None)
    monkeypatch.setattr(
        bench.subprocess,
        "check_output",
        lambda cmd, **kwargs: json.dumps({"python_version": "3.13.99", "torch_version": "2.99.1", "cuda_version": None, "device": "cpu"}) + "\n",
    )
    custom_prov = bench.collect_provenance(mps_plan, python="custom-python")
    assert custom_prov["python_version"] == "3.13.99"
    assert custom_prov["python_executable"] == "custom-python"


def test_checkpoint_roots_resolve_relative_to_repo_root_and_respect_model_ref(bench, tmp_path, monkeypatch):
    import hashlib

    repo_root = tmp_path / "repo"
    caller_cwd = tmp_path / "caller"
    (repo_root / "weights").mkdir(parents=True)
    (caller_cwd / "weights").mkdir(parents=True)
    (repo_root / "models" / "Stable-diffusion").mkdir(parents=True)
    (repo_root / "models" / "checkpoints").mkdir(parents=True)
    (repo_root / "alt_models" / "Stable-diffusion").mkdir(parents=True)

    repo_weights = b"repo-relative-weights"
    caller_weights = b"caller-cwd-weights-must-not-match"
    alt_weights = b"alt-model-ref-weights"
    default_weights = b"default-models-weights"
    extra_subdir_weights = b"extra-comfy-subdir-must-not-match"

    (repo_root / "weights" / "unique.ckpt").write_bytes(repo_weights)
    (caller_cwd / "weights" / "unique.ckpt").write_bytes(caller_weights)
    (repo_root / "alt_models" / "Stable-diffusion" / "shared.ckpt").write_bytes(alt_weights)
    (repo_root / "models" / "Stable-diffusion" / "shared.ckpt").write_bytes(default_weights)
    (repo_root / "models" / "checkpoints" / "only_in_checkpoints.ckpt").write_bytes(extra_subdir_weights)

    monkeypatch.chdir(caller_cwd)
    plan = {
        "options": {},
        "variants": {
            "rel_ckpt_dir": {"args": ["--ckpt-dirs", "weights"], "options": {"sd_model_checkpoint": "unique.ckpt"}},
            "rel_model_ref": {"args": ["--model-ref", "models", "--model-ref=alt_models"], "options": {"sd_model_checkpoint": "shared.ckpt"}},
            "default_no_extra": {"args": [], "options": {"sd_model_checkpoint": "only_in_checkpoints.ckpt"}},
        },
    }
    by_group = {tuple(entry["group"]): entry for entry in bench._collect_checkpoints(plan, repo_root=repo_root)}
    assert by_group[("rel_ckpt_dir",)]["path"] == str((repo_root / "weights" / "unique.ckpt").resolve())
    assert by_group[("rel_ckpt_dir",)]["sha256"] == hashlib.sha256(repo_weights).hexdigest()
    # Last --model-ref replaces default repo_root/models so shared.ckpt resolves unambiguously to alt_models/Stable-diffusion
    assert by_group[("rel_model_ref",)]["path"] == str((repo_root / "alt_models" / "Stable-diffusion" / "shared.ckpt").resolve())
    assert by_group[("rel_model_ref",)]["sha256"] == hashlib.sha256(alt_weights).hexdigest()
    # Non-Stable-diffusion subdirectories like models/checkpoints are not searched by default
    assert by_group[("default_no_extra",)]["path"] is None


def test_benchmark_titles_never_use_the_callers_directory(bench, tmp_path, monkeypatch):
    folder = tmp_path / "weights"
    folder.mkdir()
    target = folder / "model.ckpt"
    target.write_bytes(b"server")
    (tmp_path / "model.ckpt").write_bytes(b"unrelated")
    monkeypatch.chdir(tmp_path)
    assert bench._resolve_checkpoint_path("model.ckpt", [folder]) == (target, bench._sha256_file(target))
    assert bench._resolve_checkpoint_path(str(tmp_path / "model.ckpt"), [folder]) is None


def test_benchmark_env_args_follow_server_order_and_quoting(bench, tmp_path, monkeypatch):
    monkeypatch.setenv("COMMANDLINE_ARGS", '--cpu --model-ref "shared models"')
    variant = {"args": ["--model-ref", "first", "--gpu-device-id=1"]}
    assert bench._device_args_from_variant(variant) == (True, "1")
    assert bench._checkpoint_search_dirs_for_variant(variant, tmp_path) == [tmp_path / "shared models" / "Stable-diffusion"]
    variant["env"] = {"COMMANDLINE_ARGS": '--gpu-device-id 3 --ckpt-dirs="extra weights"'}
    assert bench._device_args_from_variant(variant) == (False, "3")
    assert bench._checkpoint_search_dirs_for_variant(variant, tmp_path) == [tmp_path / "extra weights", tmp_path / "first" / "Stable-diffusion"]


def test_benchmark_resume_detects_changed_default_weights(bench, tmp_path, monkeypatch):
    monkeypatch.delenv("COMMANDLINE_ARGS", raising=False)
    folder = tmp_path / "models" / "Stable-diffusion"
    folder.mkdir(parents=True)
    model = folder / "one.ckpt"
    model.write_bytes(b"first")
    plan = {"variants": {"base": {}}}
    before = bench._collect_checkpoints(plan, tmp_path)
    assert before[0]["sha256"] == bench._sha256_file(model)
    model.write_bytes(b"other")
    after = bench._collect_checkpoints(plan, tmp_path)
    updated, changed = bench._merge_or_validate_provenance({"checkpoints": before}, {"checkpoints": after}, tmp_path)
    assert changed and updated["checkpoints"] == after
    (tmp_path / "results.jsonl").write_text(json.dumps({"variant": "base"}) + "\n")
    with pytest.raises(SystemExit, match="checkpoints"):
        bench._merge_or_validate_provenance({"checkpoints": before}, {"checkpoints": after}, tmp_path)


def test_checkpoint_override_is_applied_to_the_timed_load_and_to_provenance(bench, tmp_path):
    weights = tmp_path / "models" / "Stable-diffusion"
    weights.mkdir(parents=True)
    for name in ("default.ckpt", "shared.ckpt", "other.ckpt"):
        (weights / name).write_bytes(name.encode())
    plan = bench.load_plan(plan_file(tmp_path, options={"sd_model_checkpoint": "default.ckpt"}, request={"override_settings": {"sd_model_checkpoint": "shared.ckpt", "eta_noise_seed_delta": 1}}, variants={"base": {}, "other": {"request": {"override_settings": {"sd_model_checkpoint": "other.ckpt"}}}, "reset": {"request": {"override_settings": {}}}}))
    assert bench.server_groups(plan) == [["base"], ["other"], ["reset"]]
    assert {e["group"][0]: e["path"] for e in bench._collect_checkpoints(plan, tmp_path)} == {name: str((weights / file).resolve()) for name, file in [("base", "shared.ckpt"), ("other", "other.ckpt"), ("reset", "default.ckpt")]}
    assert plan["request"]["override_settings"] == {"eta_noise_seed_delta": 1}
    assert plan["variants"]["other"]["request"]["override_settings"] == {}


def test_diffusers_title_pins_every_shard_and_config_even_when_primary_is_unchanged(bench, tmp_path):
    folder = tmp_path / "sub" / "Qwen-Image-Edit-2511"
    folder.mkdir(parents=True)
    primary = folder / "part-1.safetensors"
    secondary = folder / "part-2.safetensors"
    primary.write_bytes(b"main")
    secondary.write_bytes(b"more")
    config = folder / "config.json"
    config.write_bytes(b"{}")
    title = f"sub/Qwen-Image-Edit-2511 [{bench._sha256_file(primary)[:10]}]"
    plan = {"variants": {"base": {"args": ["--ckpt-dirs", str(tmp_path)], "options": {"sd_model_checkpoint": title}}}}
    first = bench._collect_checkpoints(plan, tmp_path)[0]
    assert first["path"] == str(folder.resolve()) and first["size_bytes"] == 10 and first["sha256"]
    assert bench._resolve_checkpoint_path(title.split(" [")[0] + " [0000000000]", [tmp_path]) is None
    secondary.write_bytes(b"diff")
    second = bench._collect_checkpoints(plan, tmp_path)[0]
    assert second["sha256"] != first["sha256"]
    config.write_bytes(b"[]")
    assert bench._collect_checkpoints(plan, tmp_path)[0]["sha256"] != second["sha256"]
    assert bench._resolve_checkpoint_path("../" + folder.name, [folder]) is None


def test_explicit_checkpoint_rejects_a_fallback_and_an_unmeasured_group_can_retry(bench, tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    first = weights / "a.ckpt"
    second = weights / "b.ckpt"
    first.write_bytes(b"a")
    variant = {"args": ["--ckpt-dirs", str(weights)], "options": {"sd_model_checkpoint": "b.ckpt"}}
    plan = {"variants": {"measured": {}, "waiting": variant}}
    before = {"checkpoints": bench._collect_checkpoints(plan, tmp_path)}
    assert not before["checkpoints"][1]["sha256"]
    second.write_bytes(b"b")
    now = {"checkpoints": bench._collect_checkpoints(plan, tmp_path)}
    before["checkpoints"][0].update(path=str(first), size_bytes=1, sha256=bench._sha256_file(first))
    (tmp_path / "results.jsonl").write_text(json.dumps({"variant": "measured"}) + "\n")
    updated, changed = bench._merge_or_validate_provenance(before, now, tmp_path)
    assert changed and updated["checkpoints"] == [before["checkpoints"][0], now["checkpoints"][1]]
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(updated))
    runner = bench.Bench(plan, tmp_path, sys.executable, 7893)
    with pytest.raises(SystemExit, match="does not match"):
        runner._confirm_checkpoint("a.ckpt", ["waiting"], variant)
    runner._confirm_checkpoint("b.ckpt", ["waiting"], variant)
    assert json.loads(path.read_text()) == updated


def test_benchmark_resume_refuses_unverified_default_weights(bench, tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"variant": "base"}) + "\n")
    unknown = {"checkpoints": [{"name": "server default", "group": ["base"], "sha256": None}]}
    with pytest.raises(SystemExit, match="sd_model_checkpoint"):
        bench._merge_or_validate_provenance(unknown, unknown, tmp_path)


def test_benchmark_confirms_the_servers_actual_default_before_drawing(bench, tmp_path, monkeypatch):
    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / "a.ckpt").write_bytes(b"first")
    chosen = folder / "b.ckpt"
    chosen.write_bytes(b"selected")
    draws = []
    selected = {"value": "b.ckpt"}

    class Server:
        def __init__(self, *args, env, **kwargs):
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, path, body=None, timeout=30):
            if path == "/api/v2/app":
                return {"models": {"checkpoint": "a.ckpt"}}  # stale setting, not the loaded title
            if path.endswith(("options", "models/reload")):
                return {"ok": True, "message": selected["value"]}
            assert path == "/sdapi/v1/txt2img"
            draws.append(body["seed"])
            self.trace.write_text(json.dumps({"e": "stages", "total": 1, "stages": {}, "dit_steps": [], "peak_mb": 0}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    monkeypatch.setattr(bench, "_probe_server_env", lambda *a, **kw: dict.fromkeys(["python_version", "torch_version", "cuda_version", "device"]))
    plan = bench.load_plan(plan_file(tmp_path, options={}, prompts=["anime"], seeds=[1], rounds=1, variants={"base": {"args": ["--ckpt-dirs", str(folder)]}}))
    runner = bench.Bench(plan, tmp_path, sys.executable, 7893, warmup_images=0)
    # A failed first reload leaves no rows and must not pin its selection.
    selected["value"] = None
    with pytest.raises(SystemExit, match="checkpoint"):
        runner.run()
    assert draws == []
    selected["value"] = "b.ckpt"
    runner.run()
    first = (tmp_path / "provenance.json").read_text()
    assert json.loads(first)["checkpoints"][0]["sha256"] == bench._sha256_file(chosen)
    plan["seeds"].append(2)
    selected["value"] = "a.ckpt"
    with pytest.raises(SystemExit, match="checkpoint"):
        runner.run()
    assert draws == [1]
    assert (tmp_path / "provenance.json").read_text() == first
    selected["value"] = "b.ckpt"
    runner.run()
    assert draws == [1, 2]


def test_resume_preserves_provenance_on_noop_and_rejects_incompatible_resume(bench, tmp_path, monkeypatch):
    monkeypatch.delenv("COMMANDLINE_ARGS", raising=False)
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1, 2], rounds=1, variants={"base": {}})
    started: list[str] = []
    current_sha = {"value": "a" * 40}
    current_driver = {"value": "550.54.15"}

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            started.append(data_dir.name)
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True, "message": "fixture.ckpt"}
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.5], "peak_mb": 64}) + "\n")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8)))], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    monkeypatch.setattr(bench, "_git_sha", lambda _root=None: current_sha["value"])
    monkeypatch.setattr(bench, "_driver_version", lambda: current_driver["value"])
    monkeypatch.setattr(bench, "_probe_server_env", lambda _py=None, env=None, **_kw: {"python_version": "3.13.0", "torch_version": "2.9.0", "cuda_version": None, "device": "cpu"})

    out = tmp_path / "out"
    assert bench.main([str(path), str(out), "--warmup-images", "2"]) == 0
    assert len(started) == 1
    original_prov_text = (out / "provenance.json").read_text(encoding="utf-8")
    original_prov = json.loads(original_prov_text)
    assert original_prov["git_sha"] == "a" * 40

    # No-op resume on a different revision and different warmup setting must not rewrite provenance or start a server.
    current_sha["value"] = "b" * 40
    assert bench.main([str(path), str(out), "--warmup-images", "0"]) == 0
    assert len(started) == 1
    assert (out / "provenance.json").read_text(encoding="utf-8") == original_prov_text

    # Simulate an incomplete run by dropping the second row; incompatible resume (different git_sha or driver_version) must be rejected.
    rows = bench.read_rows(out)
    assert len(rows) == 2
    (out / "results.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="git_sha"):
        bench.main([str(path), str(out), "--warmup-images", "2"])
    current_sha["value"] = "a" * 40
    current_driver["value"] = "560.35.03"
    with pytest.raises(SystemExit, match="driver_version"):
        bench.main([str(path), str(out), "--warmup-images", "2"])
    assert len(started) == 1
    assert (out / "provenance.json").read_text(encoding="utf-8") == original_prov_text

    # Compatible resume (matching revision, driver, and warmup settings) finishes pending work while preserving original provenance.
    current_driver["value"] = "550.54.15"
    with monkeypatch.context() as changed:
        changed.setenv("COMMANDLINE_ARGS", "--cpu")
        with pytest.raises(SystemExit, match="COMMANDLINE_ARGS"):
            bench.main([str(path), str(out), "--warmup-images", "2"])
    assert len(started) == 1
    assert bench.main([str(path), str(out), "--warmup-images", "2"]) == 0
    assert len(started) == 2
    assert len(bench.read_rows(out)) == 2
    assert (out / "provenance.json").read_text(encoding="utf-8") == original_prov_text

    # Adding a new variant to a completed run is allowed and extends provenance without replacing the original variant's metadata.
    extended_plan = plan_file(tmp_path, prompts=["anime"], seeds=[1, 2], rounds=1, variants={"base": {}, "extra": {"args": ["--fp16"]}})
    assert bench.main([str(extended_plan), str(out), "--warmup-images", "2"]) == 0
    assert len(started) == 3
    assert len(bench.read_rows(out)) == 4
    extended_prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert extended_prov["timestamp"] == original_prov["timestamp"]
    assert extended_prov["launch_args"]["server_args"] == {"base": ["--ckpt-dirs", str(tmp_path)], "extra": ["--fp16", "--ckpt-dirs", str(tmp_path)]}
    assert [tuple(entry["group"]) for entry in extended_prov["checkpoints"]] == [("base",), ("extra",)]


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

    # Per-event reload median: 4 rows from a 10s reload + 1 row from a 2s reload in the same round -> median is 6.00, not 10.00
    partial_resume_rows = [{"variant": "base", "prompt": "anime", "seed": seed, "round": 0, "reload_id": "ev1", "reload_wall_s": 10.0, "wall": 5.2, "total": 5.0, "http_base64_delta": 0.2, "stages": {"dit": 5.0}, "dit_steps": [0.5], "peak_mb": 512} for seed in (1, 2, 3, 4)] + [
        {"variant": "base", "prompt": "anime", "seed": 5, "round": 0, "reload_id": "ev2", "reload_wall_s": 2.0, "wall": 5.2, "total": 5.0, "http_base64_delta": 0.2, "stages": {"dit": 5.0}, "dit_steps": [0.5], "peak_mb": 512},
    ]
    partial_table = bench.report({"variants": {"base": {}}}, partial_resume_rows)
    assert "| 512 | 6.00 | 0.20 |" in partial_table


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


def test_default_off_parity_uses_the_other_revision_and_requires_complete_pairs(tmp_path, monkeypatch):
    score = load("score_images", monkeypatch, tmp_path)
    before, after = tmp_path / "before", tmp_path / "after"
    for root in (before, after):
        folder = root / "images" / "baseline"
        folder.mkdir(parents=True)
        (folder / "anime-1.png").touch()
        (root / "results.jsonl").write_text(json.dumps({"variant": "baseline"}))

    def compare(found, *, device):
        assert device == "cpu"
        assert found == [("anime-1", before / "images/baseline/anime-1.png", after / "images/baseline/anime-1.png")]
        return {"anime-1": {"max_abs_diff": 0.0}}

    monkeypatch.setattr(score, "same_scores", compare)
    args = ["same", str(after), "--reference-out", str(before), "--reference", "baseline", "--device", "cpu"]
    assert score.main(args) == 0
    assert json.loads((after / "scores-same-cross-run.json").read_text())["baseline"]["anime-1"]["max_abs_diff"] == 0
    assert not (after / "scores-same.json").exists()
    (before / "images/baseline/anime-2.png").touch()
    with pytest.raises(SystemExit, match="matching, nonempty"):
        score.main(args)
    with pytest.raises(SystemExit, match="matching, nonempty"):
        score.main([*args, "--variants", "missing"])
    with pytest.raises(SystemExit):
        score.main(["prompt", *args[1:]])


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
    assert isinstance(key["seed"], int)
    sheets = key["sheets"]
    assert set(sheets) == {"fast/anime-1.png", "fast/anime-2.png"} and all(sorted(sides.values()) == ["base", "fast"] for sides in sheets.values())
    first = score.pixels(tmp_path / "blind" / "fast" / "anime-1.png")
    assert tuple(first[40, 8]) == ((255, 0, 0) if sheets["fast/anime-1.png"]["A"] == "base" else (0, 0, 255))
    red, blue = (score.pixels(tmp_path / "images" / name / "anime-1.png") for name in ("base", "fast"))
    assert score.psnr(red, red) == 99.0 and round(score.psnr(red, blue), 2) == 1.76


def test_blind_sheets_use_unique_seeds_by_default_and_reproduce_with_seed(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)
    for variant, colour in (("base", "red"), ("fast", "blue")):
        folder = tmp_path / "images" / variant
        folder.mkdir(parents=True)
        for i in range(6):
            Image.new("RGB", (8, 8), colour).save(folder / f"anime-{i}.png")
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps({"variant": name}) for name in ("base", "fast")))

    run1, run2 = tmp_path / "run1", tmp_path / "run2"
    assert score.write_sheets(tmp_path, "base", ["fast"], run1, blind=True) == 6
    assert score.write_sheets(tmp_path, "base", ["fast"], run2, blind=True) == 6
    key1 = json.loads((run1 / "key.json").read_text())
    key2 = json.loads((run2 / "key.json").read_text())
    assert key1["seed"] != key2["seed"]

    fixed1, fixed2, zero = tmp_path / "fixed1", tmp_path / "fixed2", tmp_path / "zero"
    assert score.main(["sheet", str(tmp_path), "--blind", "--seed", "12345", "--sheets", str(fixed1)]) == 0
    assert score.main(["sheet", str(tmp_path), "--blind", "--seed", "12345", "--sheets", str(fixed2)]) == 0
    assert score.main(["sheet", str(tmp_path), "--blind", "--seed", "0", "--sheets", str(zero)]) == 0
    fixed_key1 = json.loads((fixed1 / "key.json").read_text())
    fixed_key2 = json.loads((fixed2 / "key.json").read_text())
    zero_key = json.loads((zero / "key.json").read_text())
    assert fixed_key1 == fixed_key2 and fixed_key1["seed"] == 12345
    assert zero_key["seed"] == 0


def test_same_scores_reports_pixel_parity_metrics(monkeypatch, tmp_path):
    import contextlib

    import numpy as np

    score = load("score_images", monkeypatch, tmp_path)
    left_dir, right_dir = tmp_path / "left", tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    base_arr = np.full((4, 4, 3), 100, dtype=np.uint8)
    diff_arr = base_arr.copy()
    diff_arr[0, 0, 0] = 112  # 1 pixel changed by 12 in 1 channel

    Image.fromarray(base_arr).save(left_dir / "same.png")
    Image.fromarray(base_arr).save(right_dir / "same.png")
    Image.fromarray(base_arr).save(left_dir / "diff.png")
    Image.fromarray(diff_arr).save(right_dir / "diff.png")

    class FakeTensor:
        def __init__(self, arr):
            self.arr = arr

        def permute(self, *_):
            return self

        def __getitem__(self, _):
            return self

        def to(self, _device):
            return self

        def float(self):
            return self

        def __truediv__(self, _):
            return self

        def __sub__(self, _):
            return self

    class FakeLPIPS:
        def __init__(self, **_kwargs):
            self.device = None

        def to(self, device):
            self.device = device
            return self

        def __call__(self, a, b):
            return 0.0 if np.array_equal(a.arr, b.arr) else 0.05

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        from_numpy=lambda arr: FakeTensor(arr),
        inference_mode=contextlib.nullcontext,
    )
    fake_lpips = SimpleNamespace(LPIPS=FakeLPIPS)
    fake_skimage_metrics = SimpleNamespace(structural_similarity=lambda a, b, channel_axis=2: 1.0 if np.array_equal(a, b) else 0.98)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "lpips", fake_lpips)
    monkeypatch.setitem(sys.modules, "skimage", SimpleNamespace(metrics=fake_skimage_metrics))
    monkeypatch.setitem(sys.modules, "skimage.metrics", fake_skimage_metrics)

    found = [
        ("same", left_dir / "same.png", right_dir / "same.png"),
        ("diff", left_dir / "diff.png", right_dir / "diff.png"),
    ]
    scores = score.same_scores(found)

    assert scores["same"]["max_abs_diff"] == 0.0
    assert scores["same"]["mean_abs_diff"] == 0.0
    assert scores["same"]["exact_match_ratio"] == 1.0
    assert scores["same"]["psnr"] == 99.0

    assert scores["diff"]["max_abs_diff"] == 12.0
    assert scores["diff"]["mean_abs_diff"] == pytest.approx(12.0 / (4 * 4 * 3))
    assert scores["diff"]["exact_match_ratio"] == pytest.approx(15 / 16)
    assert scores["diff"]["max_abs_diff"] > 0


def test_summary_uses_correct_worst_direction_for_all_metrics(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)
    scores = {
        "img-1": {"psnr": 40.0, "ssim": 0.99, "lpips": 0.02, "max_abs_diff": 2.0, "mean_abs_diff": 0.1, "exact_match_ratio": 0.9},
        "img-2": {"psnr": 30.0, "ssim": 0.90, "lpips": 0.15, "max_abs_diff": 10.0, "mean_abs_diff": 1.5, "exact_match_ratio": 0.5},
    }
    text = score.summary(scores)
    parts = {chunk.split(" ", 1)[0]: chunk for chunk in text.split("; ")}
    assert parts["psnr"].endswith("worst 30.000")
    assert parts["ssim"].endswith("worst 0.900")
    assert parts["exact_match_ratio"].endswith("worst 0.500")
    assert parts["lpips"].endswith("worst 0.150")
    assert parts["max_abs_diff"].endswith("worst 10.000")
    assert parts["mean_abs_diff"].endswith("worst 1.500")


@pytest.mark.parametrize(("requested", "expected_dtype"), [("cpu", "float32"), ("mps", "float16")])
def test_judge_honors_non_cuda_devices_without_cuda_calls(monkeypatch, tmp_path, requested, expected_dtype):
    import contextlib

    score = load("score_images", monkeypatch, tmp_path)
    recorded = {"pretrained_kwargs": None, "model_to": [], "inputs_to": []}

    class FakeLogits:
        def float(self):
            return self

        def softmax(self, _dim):
            return self

        def __getitem__(self, _idx):
            return self

        def sum(self):
            return 0.875

    class FakeOutput:
        logits = FakeLogits()

    class FakeModel:
        def to(self, device):
            assert device != "cuda"
            recorded["model_to"].append(device)
            return self

        def __call__(self, **_kwargs):
            return FakeOutput()

    class FakeInputs(dict):
        def to(self, device):
            assert device != "cuda"
            recorded["inputs_to"].append(device)
            return self

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [len(text)]

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def apply_chat_template(self, *_args, **_kwargs):
            return FakeInputs(input_ids="tokens")

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(_name, **kwargs):
            assert "device_map" not in kwargs
            recorded["pretrained_kwargs"] = kwargs
            return FakeModel()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(_name):
            return FakeProcessor()

    fake_torch = SimpleNamespace(
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: requested == "mps")),
        inference_mode=contextlib.nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForImageTextToText=FakeAutoModel, AutoProcessor=FakeAutoProcessor))

    judge = score.Judge(device=requested)
    assert judge.device == requested
    assert recorded["pretrained_kwargs"] == {"dtype": expected_dtype}
    assert recorded["model_to"] == [requested]
    assert judge.probability(tmp_path / "img.png", "Is there a cat?", "Yes") == 0.875
    assert recorded["inputs_to"] == [requested]

    # Verify CLI --device passes through to Judge without CUDA calls
    (tmp_path / "images" / "base").mkdir(parents=True)
    Image.new("RGB", (8, 8), "red").save(tmp_path / "images" / "base" / "counting-1.png")
    (tmp_path / "results.jsonl").write_text(json.dumps({"variant": "base"}) + "\n")
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(json.dumps([{"id": "counting", "questions": [["Is there a cat?", "Yes"]]}]))
    assert score.main(["prompt", str(tmp_path), "--prompts", str(prompts_file), "--device", requested]) == 0
    prompt_out = json.loads((tmp_path / "scores-prompt.json").read_text())
    assert prompt_out == {"base": {"counting-1": {"prompt": 0.875}}}
    assert recorded["model_to"] == [requested, requested]
    assert recorded["inputs_to"] == [requested, requested]


def test_resolve_device_auto_prefers_cuda_then_mps_then_cpu(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)
    cuda_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
    mps_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
    cpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    assert score.resolve_device("auto", cuda_torch) == "cuda"
    assert score.resolve_device("auto", mps_torch) == "mps"
    assert score.resolve_device("auto", cpu_torch) == "cpu"
    assert score.resolve_device("cpu", cuda_torch) == "cpu"
    with pytest.raises(ValueError, match="unsupported device"):
        score.resolve_device("tpu", cpu_torch)


def test_the_prompt_score_is_the_mean_over_its_questions(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)
    prompts = json.loads((PERF / "prompts.json").read_text(encoding="utf-8"))
    assert all(answer == "Yes" or answer in score.NUMBERS for entry in prompts for _, answer in entry["questions"])
    judge = SimpleNamespace(probability=lambda path, question, answer: 1.0 if answer == "Yes" else 0.5)
    scores = score.prompt_scores(judge, {"counting-1": tmp_path}, {"counting": [["Red?", "Yes"], ["How many?", "three"]]})
    assert scores == {"counting-1": {"prompt": 0.75}} and score.summary(scores).startswith("prompt median 0.750")


def test_report_checks_the_original_plan_before_normalizing_checkpoint_overrides(bench, tmp_path, monkeypatch):
    request = {"override_settings": {"sd_model_checkpoint": "model.ckpt", "eta_noise_seed_delta": 1}}
    path = plan_file(tmp_path, options={}, request=request, prompts=["anime"], variants={"base": {}})
    original = json.loads(path.read_text())
    original["prompts"] = bench.load_plan(path)["prompts"]
    out = tmp_path / "saved"
    out.mkdir()
    bench.check_plan(original, out)
    sidecar = out / "plan.json"
    saved = sidecar.read_bytes()
    monkeypatch.setattr(bench, "report", lambda plan, rows: "existing report")
    assert bench.main([str(path), str(out), "--report"]) == 0
    assert sidecar.read_bytes() == saved
    original = json.loads(path.read_text())
    original["request"]["override_settings"]["sd_model_checkpoint"] = "other.ckpt"
    path.write_text(json.dumps(original))
    with pytest.raises(SystemExit, match="another plan"):
        bench.main([str(path), str(out), "--report"])


@pytest.mark.parametrize("alias_length", [8, 10, 64])
def test_checkpoint_alias_requires_an_unambiguous_identity(bench, tmp_path, alias_length):
    model = tmp_path / "b.ckpt"
    model.write_bytes(b"selected model")
    full = bench._sha256_file(model)
    alias = bench._model_hash(model) if alias_length == 8 else full[:alias_length]
    if alias_length != 8:
        (tmp_path / "unrelated-00001-of-00002.safetensors").write_bytes(b"other")
        (tmp_path / "unrelated.safetensors.index.json").write_text("invalid")
    assert bench._resolve_checkpoint_path(alias, [tmp_path]) == (model.resolve(), full)
    (tmp_path / "second.ckpt").write_bytes(model.read_bytes())
    assert bench._resolve_checkpoint_path(alias, [tmp_path]) is None


@pytest.mark.parametrize("linked", [False, True])
def test_shard_identity_includes_index_and_every_part(bench, tmp_path, linked):
    root = tmp_path / "weights"
    folder = root / "diffusers"
    folder.mkdir(parents=True)
    primary = folder / "model-00001-of-00002.safetensors"
    primary.write_bytes(b"first")
    other = folder / "parts"
    if linked:
        target = tmp_path / "linked"
        target.mkdir()
        try:
            other.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("directory links unavailable")
    else:
        other.mkdir()
    secondary = other / "model-00002-of-00002.safetensors"
    secondary.write_bytes(b"second")
    index = folder / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"u": primary.name, "v": "parts/" + secondary.name}}))
    prefix = bench._sha256_file(primary)[:10]

    def snapshot():
        entries = []
        for title in ("diffusers", "diffusers/" + primary.name):
            variant = {"args": ["--ckpt-dirs", str(root)], "options": {"sd_model_checkpoint": f"{title} [{prefix}]"}}
            entries.extend(bench._collect_checkpoints({"variants": {title: variant}}, tmp_path))
        return entries

    before = snapshot()
    secondary.write_bytes(b"mutate")
    after = snapshot()
    expected = sum(f.stat().st_size for f in (primary, secondary, index))
    for prior, current in zip(before, after, strict=True):
        assert prior["size_bytes"] == current["size_bytes"] == expected
        assert prior["sha256"] and current["sha256"] and prior["sha256"] != current["sha256"]
        (tmp_path / "results.jsonl").write_text(json.dumps({"variant": prior["group"][0]}) + "\n")
        with pytest.raises(SystemExit, match="checkpoints"):
            bench._merge_or_validate_provenance({"checkpoints": [prior]}, {"checkpoints": [current]}, tmp_path)
    index.write_text(index.read_text() + " ")
    assert all(old["sha256"] != new["sha256"] for old, new in zip(after, snapshot(), strict=True))


def test_per_round_rgb_hashing_and_save_all_rounds(bench, tmp_path, monkeypatch):
    import base64
    import io

    from PIL import PngImagePlugin

    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=2, variants={"base": {}})
    call_count = {"n": 0}

    def encode_with_meta(img: Image.Image, tag: str) -> str:
        buf = io.BytesIO()
        info = PngImagePlugin.PngInfo()
        info.add_text("comment", tag)
        img.save(buf, format="PNG", pnginfo=info)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True, "message": "fixture.ckpt"}
            call_count["n"] += 1
            self.trace.write_text(json.dumps({"e": "stages", "total": 1.0, "stages": {"dit": 1.0}, "dit_steps": [0.5], "peak_mb": 64}) + "\n")
            # Different PNG metadata on each round, identical RGB pixels -> must produce identical image_sha256
            img = Image.new("RGB", (8, 8), (12, 34, 56))
            return {"images": [encode_with_meta(img, f"round-tag-{call_count['n']}")], "info": json.dumps({"infotexts": ["Steps: 4"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    # Default: round 0 PNG saved, no round-<r> folders, every round has matching image_sha256
    out_default = tmp_path / "default"
    assert bench.main([str(path), str(out_default), "--warmup-images", "0"]) == 0
    rows = bench.read_rows(out_default)
    assert len(rows) == 2
    assert rows[0]["image_sha256"] == rows[1]["image_sha256"]
    assert len(rows[0]["image_sha256"]) == 64
    assert (out_default / "images" / "base" / "anime-1.png").is_file()
    assert not (out_default / "images" / "base" / "round-0").exists()
    assert not (out_default / "images" / "base" / "round-1").exists()

    # --save-all-rounds: preserves round-0 path and saves images/<variant>/round-<r>/<prompt>-<seed>.png
    out_all = tmp_path / "all-rounds"
    assert bench.main([str(path), str(out_all), "--warmup-images", "0", "--save-all-rounds"]) == 0
    assert (out_all / "images" / "base" / "anime-1.png").is_file()
    assert (out_all / "images" / "base" / "round-0" / "anime-1.png").is_file()
    assert (out_all / "images" / "base" / "round-1" / "anime-1.png").is_file()


def test_report_warnings_and_strict_gate(bench, tmp_path, capsys):
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=2, variants={"base": {}, "fast": {}})

    def run_report(name: str, rows: list[dict], *, strict: bool = False) -> tuple[int, str]:
        out = tmp_path / name
        out.mkdir()
        (out / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        argv = [str(path), str(out), "--report"]
        if strict:
            argv.append("--strict-gate")
        rc = bench.main(argv)
        return rc, capsys.readouterr().out

    def mkrow(variant: str, round_no: int, wall: float, **extra) -> dict:
        return {"variant": variant, "prompt": "anime", "seed": 1, "round": round_no, "wall": wall, "total": wall, "stages": {"dit": wall}, "dit_steps": [0.5], "peak_mb": 512, **extra}

    # Clean run (matching hashes, spread <= 3%, 0 fallbacks) passes --strict-gate
    clean = [
        mkrow("base", 0, 10.0, image_sha256="aaa"),
        mkrow("base", 1, 10.2, image_sha256="aaa"),
        mkrow("fast", 0, 5.0, image_sha256="bbb", rowwise_fallback_count=0),
        mkrow("fast", 1, 5.1, image_sha256="bbb", rowwise_fallback_count=0),
    ]
    rc, text = run_report("clean", clean, strict=True)
    assert rc == 0 and "Warning:" not in text

    # Cross-round image_sha256 mismatch warns, exits 0 by default, exits 1 with --strict-gate
    mismatch = [
        mkrow("base", 0, 10.0, image_sha256="aaa"),
        mkrow("base", 1, 10.1, image_sha256="zzz"),
    ]
    rc_default, text_default = run_report("mismatch-default", mismatch, strict=False)
    assert rc_default == 0 and "cross-round image_sha256 mismatch" in text_default
    rc_strict, _ = run_report("mismatch-strict", mismatch, strict=True)
    assert rc_strict == 1

    # Inter-round spread > 3.0% warns and fails --strict-gate
    noisy = [mkrow("base", 0, 10.0, image_sha256="aaa"), mkrow("base", 1, 10.5, image_sha256="aaa")]
    rc_noisy, text_noisy = run_report("noisy", noisy, strict=True)
    assert rc_noisy == 1 and "inter-round spread exceeds 3.0%" in text_noisy

    # rowwise_fallback_count > 0 warns and fails --strict-gate
    fallback = [mkrow("base", 0, 10.0, image_sha256="aaa", rowwise_fallback_count=2)]
    rc_fb, text_fb = run_report("fallback", fallback, strict=True)
    assert rc_fb == 1 and "rowwise_fallback_count > 0" in text_fb

    # Unverified or unsupported INT8 backend fails --strict-gate
    int8_path = plan_file(tmp_path, prompts=["anime"], seeds=[1], rounds=1, variants={"int8": {"options": {"forge_unet_storage_dtype": "int8 (ConvRot)"}}})
    out_int8 = tmp_path / "int8-unverified"
    out_int8.mkdir()
    (out_int8 / "results.jsonl").write_text(json.dumps(mkrow("int8", 0, 5.0, image_sha256="ccc")) + "\n", encoding="utf-8")
    assert bench.main([str(int8_path), str(out_int8), "--report", "--strict-gate"]) == 1
    assert "no recorded INT8 backend" in capsys.readouterr().out


def test_score_images_gate_equivalent_and_altering_modes(monkeypatch, tmp_path):
    score = load("score_images", monkeypatch, tmp_path)

    def write_results(folder: Path, rows: list[dict]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 1. Equivalent mode: PASS
    eq_pass = tmp_path / "eq-pass"
    write_results(
        eq_pass,
        [
            {"variant": "ref", "prompt": "anime", "seed": 1, "round": 0, "wall": 10.0, "image_sha256": "h1"},
            {"variant": "ref", "prompt": "anime", "seed": 1, "round": 1, "wall": 10.2, "image_sha256": "h1"},
            {"variant": "opt", "prompt": "anime", "seed": 1, "round": 0, "wall": 8.0, "image_sha256": "h2", "rowwise_fallback_count": 0},
            {"variant": "opt", "prompt": "anime", "seed": 1, "round": 1, "wall": 8.1, "image_sha256": "h2", "rowwise_fallback_count": 0},
        ],
    )
    (eq_pass / "scores-same.json").write_text(json.dumps({"opt": {"anime-1": {"psnr": 30.5, "ssim": 0.96, "lpips": 0.04}}}), encoding="utf-8")
    assert score.main(["gate", str(eq_pass), "--gate-mode", "equivalent"]) == 0
    rep = json.loads((eq_pass / "gate-report.json").read_text(encoding="utf-8"))
    assert rep["passed"] is True and rep["mode"] == "equivalent"
    assert all(check["passed"] for check in rep["checks"])

    # 2. Equivalent mode: FAIL on PSNR, LPIPS, determinism, spread, fallback, and speedup
    eq_fail = tmp_path / "eq-fail"
    write_results(
        eq_fail,
        [
            {"variant": "ref", "prompt": "anime", "seed": 1, "round": 0, "wall": 10.0, "image_sha256": "h1"},
            {"variant": "ref", "prompt": "anime", "seed": 1, "round": 1, "wall": 10.1, "image_sha256": "h1"},
            {"variant": "opt", "prompt": "anime", "seed": 1, "round": 0, "wall": 9.8, "image_sha256": "h2", "rowwise_fallback_count": 1},
            {"variant": "opt", "prompt": "anime", "seed": 1, "round": 1, "wall": 10.5, "image_sha256": "h3", "rowwise_fallback_count": 0},
        ],
    )
    (eq_fail / "scores-same.json").write_text(json.dumps({"opt": {"anime-1": {"psnr": 20.0, "ssim": 0.80, "lpips": 0.15}}}), encoding="utf-8")
    assert score.main(["gate", str(eq_fail), "--gate-mode", "equivalent"]) == 1
    rep_fail = json.loads((eq_fail / "gate-report.json").read_text(encoding="utf-8"))
    assert rep_fail["passed"] is False
    failed_names = {(c["variant"], c["name"]) for c in rep_fail["checks"] if not c["passed"]}
    assert {("opt", "determinism"), ("opt", "spread"), ("opt", "fallbacks"), ("opt", "speedup"), ("opt", "psnr"), ("opt", "lpips")}.issubset(failed_names)

    # 3. Altering mode: PASS
    alt_pass = tmp_path / "alt-pass"
    write_results(
        alt_pass,
        [
            {"variant": "baseline", "prompt": "anime", "seed": 1, "round": 0, "wall": 12.0, "image_sha256": "a1"},
            {"variant": "baseline", "prompt": "anime", "seed": 1, "round": 1, "wall": 12.1, "image_sha256": "a1"},
            {"variant": "adaptive_cfg_on", "prompt": "anime", "seed": 1, "round": 0, "wall": 9.5, "image_sha256": "b1"},
            {"variant": "adaptive_cfg_on", "prompt": "anime", "seed": 1, "round": 1, "wall": 9.6, "image_sha256": "b1"},
        ],
    )
    (alt_pass / "scores-prompt.json").write_text(
        json.dumps({"baseline": {"anime-1": {"prompt": 0.90}}, "adaptive_cfg_on": {"anime-1": {"prompt": 0.88}}}),
        encoding="utf-8",
    )
    assert score.main(["gate", str(alt_pass), "--gate-mode", "altering"]) == 0
    alt_rep = json.loads((alt_pass / "gate-report.json").read_text(encoding="utf-8"))
    assert alt_rep["passed"] is True and alt_rep["mode"] == "altering"

    # 4. Altering mode: FAIL on VLM prompt-score drop > 3%
    (alt_pass / "scores-prompt.json").write_text(
        json.dumps({"baseline": {"anime-1": {"prompt": 0.90}}, "adaptive_cfg_on": {"anime-1": {"prompt": 0.80}}}),
        encoding="utf-8",
    )
    assert score.main(["gate", str(alt_pass), "--gate-mode", "altering"]) == 1
    alt_fail = json.loads((alt_pass / "gate-report.json").read_text(encoding="utf-8"))
    assert alt_fail["passed"] is False
    assert any(c["name"] == "prompt_drop" and not c["passed"] for c in alt_fail["checks"])

    # 5. Missing --gate-mode rejected by CLI parser
    with pytest.raises(SystemExit):
        score.main(["gate", str(alt_pass)])


def test_adaptive_cfg_ab_anima_plan_validates(bench):
    plan_path = PERF / "plans" / "adaptive_cfg_ab_anima.json"
    plan = bench.load_plan(plan_path)
    assert plan["gate_mode"] == "altering"
    assert plan["rounds"] >= 2
    assert set(plan["variants"]) == {"baseline", "adaptive_cfg_on"}
    assert bench.server_groups(plan) == [["baseline"], ["adaptive_cfg_on"]]
    assert plan["variants"]["baseline"]["env"]["REMI_ADAPTIVE_CFG_CACHE"] == "0"
    assert plan["variants"]["adaptive_cfg_on"]["env"]["REMI_ADAPTIVE_CFG_CACHE"] == "1"
