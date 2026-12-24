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
