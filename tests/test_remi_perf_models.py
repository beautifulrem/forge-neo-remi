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
            if path.endswith("options"):
                return None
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
    assert [(row["variant"], row["round"]) for row in rows] == [("base", 0), ("fast", 0), ("int8", 0), ("fast", 1), ("base", 1), ("int8", 1)]
    assert started == [("1", "serve_traced.py", group) for group in ("base", "int8")] * 2 and (out / "images" / "fast" / "anime-1.png").is_file()
    assert bench.main([str(path), str(out)]) == 0 and len(started) == 4  # nothing left to draw
    path = plan_file(tmp_path, prompts=["anime"], seeds=[1], variants={"base": {}, "fast": {"request": {"steps": 6}}})
    with pytest.raises(SystemExit, match="variant fast"):
        bench.main([str(path), str(out)])


def test_report_compares_medians_with_the_first_variant(bench):
    def row(variant, round_no, wall):
        return {"variant": variant, "round": round_no, "wall": wall, "stages": {"dit": wall - 1}, "dit_steps": [0.5], "peak_mb": 2048}

    rows = [row("base", 0, 10.0), row("base", 1, 10.2), row("fast", 0, 5.0), row("fast", 1, 5.1)]
    lines = bench.report({"variants": {"base": {}, "fast": {}, "missing": {}}}, rows).splitlines()
    assert len(lines) == 4 and "| 10.10 | 1.00x | 2.0% |" in lines[2] and "| 5.05 | 2.00x | 2.0% |" in lines[3] and "| 500 | 2048 |" in lines[3]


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
