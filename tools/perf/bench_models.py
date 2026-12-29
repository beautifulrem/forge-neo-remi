"""Time and picture of real checkpoints, variant against variant, through a running WebUI.

    python tools/perf/bench_models.py plan.json /tmp/bench             # run (again: go on where it stopped)
    python tools/perf/bench_models.py plan.json /tmp/bench --report    # only the table

The plan (JSON):

- ``options``: settings to apply (``sd_model_checkpoint``, ``forge_additional_modules``, ...);
- ``request``: the ``/sdapi/v1/txt2img`` body every image shares (size, steps, sampler, ...);
- ``variants``: ``{name: {"request": {...}, "options": {...}, "args": [...], "env": {...}}}``, all
  optional; the first one is the reference. ``options`` here, ``args`` (launch flags) and ``env``
  need a server of their own;
- ``prompts`` (default ``prompts.json``, next to this file: a path, or ids of it), ``seeds``
  (default two) and ``rounds`` (default 1).

The variants take turns on every prompt and seed, and which one goes first changes with every
image. Variants that need another server take turns by round. Each server draws one image per
variant first that is not counted. A line per image goes to ``results.jsonl`` with the stages of
``serve_traced.py``, the picture to ``images/<variant>/<prompt>-<seed>.png`` (first round only).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import smoke_real  # noqa: E402

STAGES = ("text", "load", "dit", "vae_encode", "vae_decode", "upscale", "save", "other")


def load_plan(path: Path) -> dict:
    plan = {"options": {}, "request": {}, "seeds": [1001, 2002], "rounds": 1, "prompts": str(HERE / "prompts.json"), **json.loads(path.read_text(encoding="utf-8"))}
    chosen = plan["prompts"]
    if isinstance(chosen, str):
        plan["prompts"] = json.loads(Path(chosen).read_text(encoding="utf-8"))
    else:
        known = {entry["id"]: entry for entry in json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))}
        plan["prompts"] = [known[prompt] for prompt in chosen]
    if min(plan["seeds"]) < 0:
        raise SystemExit("a random seed (-1) draws another image for each variant: name the seeds")
    requests = [plan["request"], *(variant.get("request", {}) for variant in plan["variants"].values())]
    if any(request.get(key, 1) != 1 for request in requests for key in ("batch_size", "n_iter")):
        raise SystemExit("one image per request: batch_size and n_iter must be 1")
    return plan


def server_groups(plan: dict) -> list[list[str]]:
    """The variants that can share a server, in the plan's order."""

    groups: dict[str, list[str]] = defaultdict(list)
    for name, variant in plan["variants"].items():
        groups[json.dumps([variant.get(key) for key in ("options", "args", "env")], sort_keys=True)].append(name)
    return list(groups.values())


def schedule(plan: dict, names: list[str], round_no: int, done: set[tuple]) -> list[tuple[str, dict, int]]:
    """``(variant, prompt, seed)`` of the images a round still needs, the variants taking turns."""

    images = [(prompt, seed) for prompt in plan["prompts"] for seed in plan["seeds"]]
    out = []
    for index, (prompt, seed) in enumerate(images):
        turn = (index + round_no) % len(names)
        out += [(name, prompt, seed) for name in names[turn:] + names[:turn] if (name, prompt["id"], seed, round_no) not in done]
    return out


def check_plan(plan: dict, out: Path) -> None:
    """Refuse to go on in a folder whose images another plan drew. More rounds, seeds, prompts or variants are fine."""

    now = {"options": plan["options"], "request": plan["request"], **{f"variant {name}": variant for name, variant in plan["variants"].items()}, **{f"prompt {entry['id']}": entry["prompt"] for entry in plan["prompts"]}}
    path = out / "plan.json"
    before = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if changed := [key for key, value in now.items() if before.get(key, value) != value]:
        raise SystemExit(f"{out} holds the results of another plan ({', '.join(changed)}): use a new folder")
    path.write_text(json.dumps({**before, **now}, ensure_ascii=False, indent=1), encoding="utf-8")


def read_rows(out: Path) -> list[dict]:
    path = out / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def _variant_requests_int8(plan: dict, name: str) -> bool:
    options = {**plan.get("options", {}), **plan.get("variants", {}).get(name, {}).get("options", {})}
    storage = str(options.get("forge_unet_storage_dtype") or "").strip().lower()
    return storage.startswith("int8")


def _row_http_base64_delta(row: dict) -> float | None:
    if row.get("http_base64_delta") is not None:
        return float(row["http_base64_delta"])
    if row.get("total") is not None and row.get("wall") is not None:
        return round(float(row["wall"]) - float(row["total"]), 4)
    return None


class Bench:
    def __init__(self, plan: dict, out: Path, python: str, port: int) -> None:
        self.plan, self.out, self.python, self.port = plan, out, python, port
        self.trace = out / "trace.jsonl"

    def draw(self, server, name: str, prompt: dict, seed: int) -> tuple[dict, str, str]:
        """One image: its stages (with ``wall``, the whole request), its PNG as base64, its infotext."""

        body = {"save_images": True, **self.plan["request"], **self.plan["variants"][name].get("request", {}), "prompt": prompt["prompt"], "seed": seed}
        self.trace.write_text("", encoding="utf-8")
        start = time.perf_counter()
        answer = server.request("POST", "/sdapi/v1/txt2img", body, timeout=3600)
        wall = time.perf_counter() - start
        records = [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]
        record = [entry for entry in records if entry["e"] == "stages"][-1]
        row = {"wall": round(wall, 4), **{key: record[key] for key in ("total", "stages", "dit_steps", "peak_mb")}}
        if "fp8_mode" in record:
            row["fp8_mode"] = record["fp8_mode"]
        if "int8_backend" in record:
            row["int8_backend"] = record["int8_backend"]
        if "rowwise_fallback_count" in record:
            row["rowwise_fallback_count"] = record["rowwise_fallback_count"]
        if _variant_requests_int8(self.plan, name) and row.get("int8_backend") in (None, "unsupported"):
            row["int8_backend"] = "unsupported"
            row["quant_unsupported"] = True
        return row, answer["images"][0], json.loads(answer["info"])["infotexts"][0]

    def run_group(self, names: list[str], round_no: int) -> None:
        todo = schedule(self.plan, names, round_no, {(r["variant"], r["prompt"], r["seed"], r["round"]) for r in read_rows(self.out)})
        if not todo:
            return
        variant = self.plan["variants"][names[0]]
        env = {"REMI_PERF_STAGES": "1", "REMI_PERF_TRACE": str(self.trace), **variant.get("env", {})}
        data = self.out / "data" / names[0]  # one per group: a server saves its settings there
        data.mkdir(parents=True, exist_ok=True)
        server = smoke_real.Server(self.python, self.port, data, self.out / f"server-{names[0]}-{round_no}.log", variant.get("args"), env=env, launcher=str(HERE / "serve_traced.py"))
        try:
            if not server.wait_ready(900):
                raise RuntimeError(f"the server did not start: {server.log_path}")
            server.request("PATCH", "/api/v2/options", {"live_previews_enable": False, **self.plan["options"], **variant.get("options", {})}, timeout=1800)
            for name in dict.fromkeys(name for name, _, _ in todo):
                self.draw(server, name, {"prompt": "a grey stone on a table"}, 1)
            with open(self.out / "results.jsonl", "a", encoding="utf-8") as results:
                for name, prompt, seed in todo:
                    row, image, infotext = self.draw(server, name, prompt, seed)
                    target = self.out / "images" / name / f"{prompt['id']}-{seed}.png"
                    if round_no == 0:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        smoke_real.decode(image).save(target)
                    results.write(json.dumps({"variant": name, "prompt": prompt["id"], "seed": seed, "round": round_no, **row, "infotext": infotext}, ensure_ascii=False) + "\n")
                    results.flush()
                    suffix = " [UNSUPPORTED: INT8 fell back to full precision]" if row.get("quant_unsupported") else ""
                    print(f"round {round_no} {name} {prompt['id']}-{seed}: {row['wall']:.2f} s{suffix}", flush=True)
        finally:
            server.stop()

    def run(self) -> None:
        for round_no in range(self.plan["rounds"]):
            for names in server_groups(self.plan):
                self.run_group(names, round_no)


def spread(rows: list[dict]) -> float:
    """How far apart the rounds' medians are, in percent (0 for a single round)."""

    rounds = defaultdict(list)
    for row in rows:
        rounds[row["round"]].append(row["wall"])
    medians = [statistics.median(walls) for walls in rounds.values()]
    return (max(medians) / min(medians) - 1) * 100


def report(plan: dict, rows: list[dict]) -> str:
    """Medians per variant: the request, its stages, a DiT step; the highest peak of the memory."""

    has_timing = any("reload_wall_s" in row or "http_base64_delta" in row for row in rows)
    has_quant = any(
        "fp8_mode" in row or "int8_backend" in row or "rowwise_fallback_count" in row or "quant_unsupported" in row
        for row in rows
    )
    extra_header = ""
    extra_cols = 0
    if has_timing:
        extra_header += " | reload_wall_s | http_base64_delta"
        extra_cols += 2
    if has_quant:
        extra_header += " | Quant mode | Rowwise fallbacks"
        extra_cols += 2
    lines = [
        f"| Variant | Images | Request (s) | Speed-up | Spread | {' | '.join(STAGES)} | DiT step (ms) | Peak (MiB){extra_header} |",
        "|---|" + "---:|" * (len(STAGES) + 6 + extra_cols),
    ]
    found = {name: [row for row in rows if row["variant"] == name] for name in plan["variants"]}
    found = {name: mine for name, mine in found.items() if mine}
    walls = {name: statistics.median(row["wall"] for row in mine) for name, mine in found.items()}
    unsupported_variants: list[str] = []
    for name, mine in found.items():
        speed_up = next(iter(walls.values())) / walls[name]
        stages = " | ".join(f"{statistics.median(row['stages'].get(stage, 0.0) for row in mine):.2f}" for stage in STAGES)
        step = statistics.median(seconds for row in mine for seconds in row["dit_steps"]) * 1000
        peak = max(row["peak_mb"] or 0 for row in mine)
        extra_cells = ""
        if has_timing:
            reloads = [float(row["reload_wall_s"]) for row in mine if row.get("reload_wall_s") is not None]
            deltas = [delta for row in mine if (delta := _row_http_base64_delta(row)) is not None]
            reload_str = f"{statistics.median(reloads):.2f}" if reloads else "-"
            delta_str = f"{statistics.median(deltas):.2f}" if deltas else "-"
            extra_cells += f" | {reload_str} | {delta_str}"
        if has_quant:
            labels: list[str] = []
            for row in mine:
                if row.get("fp8_mode"):
                    labels.append(str(row["fp8_mode"]))
                if row.get("quant_unsupported") or row.get("int8_backend") == "unsupported":
                    labels.append("int8:unsupported")
                elif row.get("int8_backend"):
                    labels.append(f"int8:{row['int8_backend']}")
                elif _variant_requests_int8(plan, name):
                    labels.append("int8:unsupported")
            modes = list(dict.fromkeys(labels))
            if "int8:unsupported" in modes:
                unsupported_variants.append(name)
            mode_str = ",".join(modes) if modes else "-"
            fallbacks = sum(int(row.get("rowwise_fallback_count") or 0) for row in mine)
            extra_cells += f" | {mode_str} | {fallbacks}"
        lines.append(f"| {name} | {len(mine)} | {walls[name]:.2f} | {speed_up:.2f}x | {spread(mine):.1f}% | {stages} | {step:.0f} | {peak}{extra_cells} |")
    if unsupported_variants:
        joined = ", ".join(unsupported_variants)
        lines.append(f"\nWarning: {joined} fell back to full precision (no active INT8 GEMM backend); exclude from FP8 vs INT8 comparisons.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--python", default=sys.executable, help="the WebUI's interpreter")
    parser.add_argument("--port", type=int, default=7893)
    parser.add_argument("--report", action="store_true", help="only print the table of the results so far")
    options = parser.parse_args(argv)
    plan, out = load_plan(options.plan), options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    check_plan(plan, out)
    if not options.report:
        Bench(plan, out, options.python, options.port).run()
    print(report(plan, read_rows(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
