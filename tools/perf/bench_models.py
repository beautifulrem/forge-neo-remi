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
image. Variants that need another server take turns by round (reversing group order on odd rounds
by default). Each server draws warmup images first that are not counted. A line per image goes to
``results.jsonl`` with the stages of ``serve_traced.py`` plus ``reload_wall_s`` and
``http_base64_delta``, run metadata goes to ``provenance.json``, and the picture to
``images/<variant>/<prompt>-<seed>.png`` (first round only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))

import smoke_real  # noqa: E402

STAGES = ("text", "load", "dit", "vae_encode", "vae_decode", "upscale", "save", "other")
_HASH_SUFFIX_RE = re.compile(r"\s+\[[0-9a-fA-F]+\]$")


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


def _git_sha(repo_root: Path = ROOT) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True, timeout=5).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _driver_version() -> str | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        for line in out.splitlines():
            line = line.strip()
            if line:
                return line
    except (OSError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            return f"macOS {mac_ver}"
    return None


def _torch_device_info(python: str | None = None) -> dict[str, str | None]:
    try:
        import torch
    except Exception:
        torch = None
    if torch is not None:
        torch_version = getattr(torch, "__version__", None)
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        cuda_mod = getattr(torch, "cuda", None)
        mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
        if cuda_mod is not None and cuda_mod.is_available():
            idx = cuda_mod.current_device()
            device = f"cuda:{idx} ({cuda_mod.get_device_name(idx)})"
        elif mps_mod is not None and mps_mod.is_available():
            device = f"mps ({platform.machine() or 'apple-silicon'})"
        else:
            device = "cpu"
        return {"torch_version": torch_version, "cuda_version": cuda_version, "device": device}
    if python and python != sys.executable and Path(python).is_file():
        probe = (
            "import json, platform\n"
            "try:\n"
            "    import torch\n"
            "except Exception:\n"
            "    print(json.dumps({'torch_version': None, 'cuda_version': None, 'device': 'cpu'}))\n"
            "else:\n"
            "    if getattr(torch, 'cuda', None) and torch.cuda.is_available():\n"
            "        idx = torch.cuda.current_device()\n"
            "        dev = f'cuda:{idx} ({torch.cuda.get_device_name(idx)})'\n"
            "    elif getattr(getattr(torch, 'backends', None), 'mps', None) and torch.backends.mps.is_available():\n"
            "        dev = f'mps ({platform.machine() or \"apple-silicon\"})'\n"
            "    else:\n"
            "        dev = 'cpu'\n"
            "    print(json.dumps({'torch_version': getattr(torch, '__version__', None), 'cuda_version': getattr(getattr(torch, 'version', None), 'cuda', None), 'device': dev}))\n"
        )
        try:
            raw = subprocess.check_output([python, "-c", probe], stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
            if raw:
                parsed = json.loads(raw)
                return {
                    "torch_version": parsed.get("torch_version"),
                    "cuda_version": parsed.get("cuda_version"),
                    "device": parsed.get("device") or "cpu",
                }
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return {"torch_version": None, "cuda_version": None, "device": "cpu"}


def _checkpoint_search_dirs(plan: dict, repo_root: Path = ROOT) -> list[Path]:
    dirs: list[Path] = []
    for variant in plan.get("variants", {}).values():
        args = variant.get("args") or []
        for idx, arg in enumerate(args):
            if arg in ("--ckpt-dir", "--ckpt-dirs") and idx + 1 < len(args):
                dirs.append(Path(args[idx + 1]))
            elif arg.startswith(("--ckpt-dir=", "--ckpt-dirs=")):
                dirs.append(Path(arg.split("=", 1)[1]))
    dirs.extend([repo_root / "models" / "Stable-diffusion", repo_root / "models" / "Diffusion", repo_root / "models" / "Checkpoint", repo_root])
    return dirs


def _resolve_checkpoint_path(name: str, search_dirs: list[Path]) -> Path | None:
    cleaned = _HASH_SUFFIX_RE.sub("", name).strip()
    candidates = [name] if cleaned == name else [name, cleaned]
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return path.resolve()
        for base in search_dirs:
            joined = base / candidate
            if joined.is_file():
                return joined.resolve()
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_checkpoints(plan: dict, repo_root: Path = ROOT) -> list[dict[str, Any]]:
    names: list[str] = []
    top = plan.get("options", {}).get("sd_model_checkpoint")
    if isinstance(top, str) and top.strip():
        names.append(top)
    for variant in plan.get("variants", {}).values():
        ckpt = (variant.get("options") or {}).get("sd_model_checkpoint")
        if isinstance(ckpt, str) and ckpt.strip():
            names.append(ckpt)
    search_dirs = _checkpoint_search_dirs(plan, repo_root)
    checkpoints: list[dict[str, Any]] = []
    for name in dict.fromkeys(names):
        resolved = _resolve_checkpoint_path(name, search_dirs)
        if resolved is not None:
            checkpoints.append({"name": name, "path": str(resolved), "size_bytes": resolved.stat().st_size, "sha256": _sha256_file(resolved)})
        else:
            checkpoints.append({"name": name, "path": None, "size_bytes": None, "sha256": None})
    return checkpoints


def collect_provenance(
    plan: dict,
    *,
    python: str,
    cli_args: list[str] | None = None,
    warmup_images: int = 3,
    warmup_seconds: float = 0.0,
    alternate_groups: bool = True,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    torch_info = _torch_device_info(python)
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(repo_root),
        "python_version": platform.python_version(),
        "python_executable": python,
        "torch_version": torch_info["torch_version"],
        "cuda_version": torch_info["cuda_version"],
        "device": torch_info["device"],
        "driver_version": _driver_version(),
        "platform": platform.platform(),
        "launch_args": {
            "cli": list(cli_args) if cli_args is not None else [],
            "warmup_images": warmup_images,
            "warmup_seconds": warmup_seconds,
            "alternate_groups": alternate_groups,
            "server_args": {name: list(variant.get("args") or []) for name, variant in plan.get("variants", {}).items()},
        },
        "checkpoints": _collect_checkpoints(plan, repo_root),
    }


class Bench:
    def __init__(
        self,
        plan: dict,
        out: Path,
        python: str,
        port: int,
        *,
        warmup_images: int = 3,
        warmup_seconds: float = 0.0,
        alternate_groups: bool = True,
        cli_args: list[str] | None = None,
    ) -> None:
        self.plan, self.out, self.python, self.port = plan, out, python, port
        self.warmup_images = warmup_images
        self.warmup_seconds = warmup_seconds
        self.alternate_groups = alternate_groups
        self.cli_args = list(cli_args) if cli_args is not None else []
        self.trace = out / "trace.jsonl"
        self.group_metadata: list[dict[str, Any]] = []

    def write_provenance(self) -> Path:
        path = self.out / "provenance.json"
        provenance = collect_provenance(
            self.plan,
            python=self.python,
            cli_args=self.cli_args,
            warmup_images=self.warmup_images,
            warmup_seconds=self.warmup_seconds,
            alternate_groups=self.alternate_groups,
        )
        path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def draw(self, server, name: str, prompt: dict, seed: int) -> tuple[dict, str, str]:
        """One image: its stages (with ``wall`` and ``http_base64_delta``), its PNG as base64, its infotext."""

        body = {"save_images": True, **self.plan["request"], **self.plan["variants"][name].get("request", {}), "prompt": prompt["prompt"], "seed": seed}
        self.trace.write_text("", encoding="utf-8")
        start = time.perf_counter()
        answer = server.request("POST", "/sdapi/v1/txt2img", body, timeout=3600)
        wall = time.perf_counter() - start
        records = [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines()]
        record = [entry for entry in records if entry["e"] == "stages"][-1]
        return {"wall": round(wall, 4), "http_base64_delta": round(wall - record["total"], 4), **{key: record[key] for key in ("total", "stages", "dit_steps", "peak_mb")}}, answer["images"][0], json.loads(answer["info"])["infotexts"][0]

    def _warmup(self, server, variants: list[str]) -> int:
        drawn = 0
        warmup_start = time.perf_counter()
        warmup_prompt = {"prompt": "a grey stone on a table"}
        for _ in range(self.warmup_images):
            for name in variants:
                self.draw(server, name, warmup_prompt, 1)
                drawn += 1
        if self.warmup_seconds > 0 and variants:
            extra = 0
            while time.perf_counter() - warmup_start < self.warmup_seconds:
                self.draw(server, variants[extra % len(variants)], warmup_prompt, 1)
                drawn += 1
                extra += 1
        return drawn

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
            reload_start = time.perf_counter()
            server.request("PATCH", "/api/v2/options", {"live_previews_enable": False, **self.plan["options"], **variant.get("options", {})}, timeout=1800)
            reload_wall_s = round(time.perf_counter() - reload_start, 4)
            self.group_metadata.append({"round": round_no, "group": list(names), "reload_wall_s": reload_wall_s})
            self._warmup(server, list(dict.fromkeys(name for name, _, _ in todo)))
            with open(self.out / "results.jsonl", "a", encoding="utf-8") as results:
                for name, prompt, seed in todo:
                    row, image, infotext = self.draw(server, name, prompt, seed)
                    target = self.out / "images" / name / f"{prompt['id']}-{seed}.png"
                    if round_no == 0:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        smoke_real.decode(image).save(target)
                    results.write(json.dumps({"variant": name, "prompt": prompt["id"], "seed": seed, "round": round_no, "reload_wall_s": reload_wall_s, **row, "infotext": infotext}, ensure_ascii=False) + "\n")
                    results.flush()
                    print(f"round {round_no} {name} {prompt['id']}-{seed}: {row['wall']:.2f} s", flush=True)
        finally:
            server.stop()

    def run(self) -> None:
        self.write_provenance()
        groups = server_groups(self.plan)
        for round_no in range(self.plan["rounds"]):
            order = list(reversed(groups)) if (self.alternate_groups and round_no % 2 == 1) else groups
            for names in order:
                self.run_group(names, round_no)


def spread(rows: list[dict]) -> float:
    """How far apart the rounds' medians are, in percent (0 for a single round)."""

    rounds = defaultdict(list)
    for row in rows:
        rounds[row["round"]].append(row["wall"])
    medians = [statistics.median(walls) for walls in rounds.values()]
    return (max(medians) / min(medians) - 1) * 100


def _row_http_base64_delta(row: dict) -> float | None:
    if row.get("http_base64_delta") is not None:
        return float(row["http_base64_delta"])
    if row.get("total") is not None and row.get("wall") is not None:
        return round(float(row["wall"]) - float(row["total"]), 4)
    return None


def report(plan: dict, rows: list[dict]) -> str:
    """Medians per variant: the request, its stages, a DiT step, peak memory, reload time, and HTTP/base64 delta."""

    lines = [f"| Variant | Images | Request (s) | Speed-up | Spread | {' | '.join(STAGES)} | DiT step (ms) | Peak (MiB) | reload_wall_s | http_base64_delta |", "|---|" + "---:|" * (len(STAGES) + 8)]
    found = {name: [row for row in rows if row["variant"] == name] for name in plan["variants"]}
    found = {name: mine for name, mine in found.items() if mine}
    walls = {name: statistics.median(row["wall"] for row in mine) for name, mine in found.items()}
    for name, mine in found.items():
        speed_up = next(iter(walls.values())) / walls[name]
        stages = " | ".join(f"{statistics.median(row['stages'].get(stage, 0.0) for row in mine):.2f}" for stage in STAGES)
        step = statistics.median(seconds for row in mine for seconds in row["dit_steps"]) * 1000
        peak = max(row["peak_mb"] or 0 for row in mine)
        reloads = [float(row["reload_wall_s"]) for row in mine if row.get("reload_wall_s") is not None]
        deltas = [delta for row in mine if (delta := _row_http_base64_delta(row)) is not None]
        reload_str = f"{statistics.median(reloads):.2f}" if reloads else "-"
        delta_str = f"{statistics.median(deltas):.2f}" if deltas else "-"
        lines.append(f"| {name} | {len(mine)} | {walls[name]:.2f} | {speed_up:.2f}x | {spread(mine):.1f}% | {stages} | {step:.0f} | {peak} | {reload_str} | {delta_str} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--python", default=sys.executable, help="the WebUI's interpreter")
    parser.add_argument("--port", type=int, default=7893)
    parser.add_argument("--report", action="store_true", help="only print the table of the results so far")
    parser.add_argument("--warmup-images", type=int, default=3, help="warmup images to discard per variant before timing (default: 3)")
    parser.add_argument("--warmup-seconds", type=float, default=0.0, help="optional minimum warmup duration in seconds per server group")
    parser.add_argument("--alternate-groups", action=argparse.BooleanOptionalAction, default=True, help="reverse server_groups order on odd rounds (default: enabled)")
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    options = parser.parse_args(argv)
    if options.warmup_images < 0:
        parser.error("--warmup-images must be >= 0")
    if options.warmup_seconds < 0:
        parser.error("--warmup-seconds must be >= 0")
    plan, out = load_plan(options.plan), options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    check_plan(plan, out)
    if not options.report:
        Bench(
            plan,
            out,
            options.python,
            options.port,
            warmup_images=options.warmup_images,
            warmup_seconds=options.warmup_seconds,
            alternate_groups=options.alternate_groups,
            cli_args=raw_argv,
        ).run()
    print(report(plan, read_rows(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
