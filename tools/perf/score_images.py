"""Score the pictures of ``bench_models.py`` against its reference variant.

    python tools/perf/score_images.py same /tmp/bench            # the same picture? PSNR, SSIM, LPIPS
    python tools/perf/score_images.py prompt /tmp/bench          # what the prompt asks for? 0 to 1
    python tools/perf/score_images.py sheet /tmp/bench --sheets /tmp/review          # side by side
    python tools/perf/score_images.py sheet /tmp/bench --sheets /tmp/review --blind  # A / B, order hidden

``same`` suits what should not change the picture (caches, quantization). A schedule, staged
sampling or distilled weights draw another one, where PSNR says nothing: use ``prompt``, and people
choosing between the ``--blind`` sheets (``key.json`` tells which side was which).

``same`` needs ``lpips`` and ``scikit-image``. ``prompt`` asks a vision model (``JUDGE``, a 17 GB
download, needs a 24 GB GPU) every question of the prompt's ``questions`` in ``--prompts``: a
picture's score is the mean probability of the expected answers. That is the idea of GenEval 2's
Soft-TIFA; its 800 prompts have a non-commercial license, so convert them yourself to use them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
JUDGE = "Qwen/Qwen3-VL-8B-Instruct"
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def pictures(out: Path, variant: str) -> dict[str, Path]:
    return {path.stem: path for path in sorted((out / "images" / variant).glob("*.png"))}


def pairs(out: Path, reference: str, variant: str) -> list[tuple[str, Path, Path]]:
    left, right = pictures(out, reference), pictures(out, variant)
    return [(name, left[name], right[name]) for name in left if name in right]


def pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """dB; 99 for identical pictures."""

    error = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if error == 0 else 10 * float(np.log10(255.0**2 / error))


def same_scores(found: list[tuple[str, Path, Path]]) -> dict[str, dict[str, float]]:
    import lpips
    import torch
    from skimage.metrics import structural_similarity

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = lpips.LPIPS(net="alex", verbose=False).to(device)
    scores = {}
    for name, left, right in found:
        a, b = pixels(left), pixels(right)
        tensors = [torch.from_numpy(x.copy()).permute(2, 0, 1)[None].to(device).float() / 127.5 - 1 for x in (a, b)]
        with torch.inference_mode():
            distance = float(network(*tensors))
        scores[name] = {"psnr": psnr(a, b), "ssim": float(structural_similarity(a, b, channel_axis=2)), "lpips": distance}
    return scores


class Judge:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(JUDGE)
        self.model = AutoModelForImageTextToText.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="cuda")

    def spellings(self, answer: str) -> set[int]:
        """The tokens that are the whole answer: " 5" is two, and its first one, a space, would fit any number."""

        words = {answer.lower(), answer.capitalize()}
        if answer in NUMBERS:
            words.add(str(NUMBERS.index(answer)))
        tokens = [self.processor.tokenizer.encode(lead + word, add_special_tokens=False) for word in words for lead in ("", " ")]
        return {found[0] for found in tokens if len(found) == 1}

    def probability(self, path: Path, question: str, answer: str) -> float:
        """How sure the model is of ``answer`` as its next token."""

        content = [{"type": "image", "image": str(path)}, {"type": "text", "text": f"{question} Reply with one word."}]
        inputs = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1]
        return float(logits.float().softmax(-1)[sorted(self.spellings(answer))].sum())


def prompt_scores(judge: Judge, found: dict[str, Path], questions: dict[str, list]) -> dict[str, dict[str, float]]:
    return {name: {"prompt": statistics.fmean(judge.probability(path, *asked) for asked in questions[re.sub(r"--?\d+$", "", name)])} for name, path in found.items()}


def sheet(name: str, columns: list[tuple[str, Path]], target: Path) -> None:
    images = [(label, Image.fromarray(pixels(path))) for label, path in columns]
    width = sum(image.width for _, image in images) + 8 * (len(images) - 1)
    canvas = Image.new("RGB", (width, max(image.height for _, image in images) + 28), "white")
    draw, x = ImageDraw.Draw(canvas), 0
    for label, image in images:
        draw.text((x + 6, 8), f"{label}  {name}", fill="black")
        canvas.paste(image, (x, 28))
        x += image.width + 8
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target)


def write_sheets(out: Path, reference: str, variants: list[str], target: Path, blind: bool) -> int:
    """One sheet per picture with every variant; ``blind``: per variant, in a random order against the reference."""

    if not blind:
        names = [name for name in pictures(out, reference) if all(name in pictures(out, variant) for variant in variants)]
        for name in names:
            sheet(name, [(variant, pictures(out, variant)[name]) for variant in [reference, *variants]], target / f"{name}.png")
        return len(names)
    key, order = {}, random.Random(len(variants))
    for variant in variants:
        for name, left, right in pairs(out, reference, variant):
            sides = [(reference, left), (variant, right)]
            order.shuffle(sides)
            file = f"{variant}/{name}.png"
            sheet(name, [("A", sides[0][1]), ("B", sides[1][1])], target / file)
            key[file] = {"A": sides[0][0], "B": sides[1][0]}
    (target / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return len(key)


def summary(scores: dict[str, dict[str, float]]) -> str:
    parts = []
    for metric in next(iter(scores.values()), {}):
        values = [score[metric] for score in scores.values()]
        worst = max(values) if metric == "lpips" else min(values)
        parts.append(f"{metric} median {statistics.median(values):.3f}, mean {statistics.fmean(values):.3f}, worst {worst:.3f}")
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("same", "prompt", "sheet"))
    parser.add_argument("out", type=Path, help="bench_models.py's folder")
    parser.add_argument("--reference", help="the variant to compare with (default: the results' first one)")
    parser.add_argument("--variants", nargs="*", help="default: every other one")
    parser.add_argument("--prompts", type=Path, default=HERE / "prompts.json")
    parser.add_argument("--sheets", type=Path, help="where 'sheet' writes")
    parser.add_argument("--blind", action="store_true")
    options = parser.parse_args(argv)
    rows = [json.loads(line) for line in (options.out / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    names = list(dict.fromkeys(row["variant"] for row in rows))
    reference = options.reference or names[0]
    variants = options.variants or [name for name in names if name != reference]
    if options.what == "sheet":
        target = options.sheets or options.out / "sheets"
        print(f"{write_sheets(options.out, reference, variants, target, options.blind)} sheets in {target}")
        return 0
    if options.what == "same":
        scores = {variant: same_scores(pairs(options.out, reference, variant)) for variant in variants}
    else:
        questions = {entry["id"]: entry["questions"] for entry in json.loads(options.prompts.read_text(encoding="utf-8"))}
        judge = Judge()
        scores = {variant: prompt_scores(judge, pictures(options.out, variant), questions) for variant in [reference, *variants]}
    (options.out / f"scores-{options.what}.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    for variant, found in scores.items():
        print(f"{variant} ({len(found)}): {summary(found)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
