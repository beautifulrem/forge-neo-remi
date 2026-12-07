"""The extensions that register into ControlNet (ControlNet-LLLite, IP-Adapter
and the forge_* preprocessor folders) load as the WebUI loads them, and what they register is offered by the unit widget's catalog; their
slider labels are translated (each extension's ``localizations/zh_CN.json``,
the control types in ControlNet's)."""

import ast
import json
import os
import subprocess
import sys

import pytest
import remi_port_harness as harness

EXTENSIONS = harness.REPO / "extensions-builtin"
SCRIPTS = [
    # Forge's order: extension folders alphabetically, ControlNet itself last
    "forge_legacy_preprocessors/scripts/legacy_preprocessors.py",
    "forge_preprocessor_inpaint/scripts/preprocessor_inpaint.py",
    "forge_preprocessor_reference/scripts/forge_reference.py",
    "forge_preprocessor_tile/scripts/preprocessor_tile.py",
    "sd_forge_controlllite/scripts/forge_controllllite.py",
    "sd_forge_ipadapter/scripts/forge_ipadapter.py",
    "sd_forge_controlnet/scripts/controlnet.py",
]

PROBE = """
import importlib.util, json, os, sys
from remi.testing import webui_state
with webui_state():
    for index, script in enumerate({scripts!r}):
        folder = os.path.dirname(os.path.dirname(script))
        sys.path.insert(0, folder)
        spec = importlib.util.spec_from_file_location(f"cn_ext_{{index}}", script)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    from lib_controlnet.unit_param import catalog
    from modules_forge.shared import supported_control_models, supported_preprocessors
    origin = {{name: type(p).__module__ for name, p in supported_preprocessors.items()}}
    result = {{
        "catalog": catalog(),
        "origin": origin,
        "control_models": [model.__name__ for model in supported_control_models],
    }}
print("RESULT " + json.dumps(result))
"""


@pytest.fixture(scope="module")
def loaded():
    scripts = [str(EXTENSIONS / script) for script in SCRIPTS]
    code = "import sys\nsys.argv = sys.argv[:1]\n" + PROBE.format(scripts=scripts)
    paths = [str(harness.REPO), str(harness.REPO / "modules_forge" / "packages"), str(EXTENSIONS / "forge_legacy_preprocessors")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    result = subprocess.run([sys.executable, "-c", code], cwd=harness.REPO, env=env, capture_output=True, text=True, timeout=900)
    line = next((line for line in result.stdout.splitlines() if line.startswith("RESULT ")), None)
    assert result.returncode == 0 and line, result.stdout[-2000:] + result.stderr[-4000:]
    return json.loads(line[len("RESULT ") :])


def test_their_preprocessors_and_patchers_are_offered(loaded):
    catalog = loaded["catalog"]
    names = [p["name"] for p in catalog["preprocessors"]]
    assert names[0] == "None" and names[1:] == sorted(names[1:])
    for name in ("canny", "depth_midas", "dw_openpose_full", "lineart_anime", "inpaint_only+lama", "reference_adain+attn", "tile_colorfix+sharp", "CLIP-ViT-H (IPAdapter)", "InsightFace (InstantID)"):
        assert name in names, name
    types = {entry["name"]: entry for entry in catalog["types"]}
    for tag in ("All", "Canny", "Depth", "OpenPose", "Inpaint", "Reference", "Tile", "IP-Adapter", "Instant-ID", "Region"):
        assert tag in types, tag
    assert "inpaint_only" in types["Inpaint"]["modules"] and types["Inpaint"]["default_module"] != "None"
    assert {"ControlLLLiteAnimaPatcher"} <= set(loaded["control_models"])
    assert any("IPAdapter" in name for name in loaded["control_models"])
    json.dumps(catalog, allow_nan=False)


CATALOGS = ("forge_legacy_preprocessors", "forge_preprocessor_reference", "forge_preprocessor_tile")


def folder_of(module: str) -> str | None:
    """The extension folder of a preprocessor class (the probe loads ``SCRIPTS[i]`` as ``cn_ext_<i>``)."""

    if not module.startswith("cn_ext_"):
        return None  # modules_forge (None, canny)
    return SCRIPTS[int(module.rpartition("_")[2])].partition("/")[0]


def test_their_slider_labels_are_translated(loaded):
    """Each extension's own labels in its catalog (the shared ones, e.g.
    "Resolution", in ControlNet's); no entry contradicts a shared catalog."""

    controlnet = json.loads((EXTENSIONS / "sd_forge_controlnet" / "localizations" / "zh_CN.json").read_text(encoding="utf8"))
    for p in loaded["catalog"]["preprocessors"]:
        folder = folder_of(loaded["origin"][p["name"]])
        path = EXTENSIONS / str(folder) / "localizations" / "zh_CN.json"
        own = json.loads(path.read_text(encoding="utf8")) if folder and path.is_file() else {}
        for spec in (p["resolution"], p["slider_1"], p["slider_2"]):
            if spec["visible"]:
                assert spec["label"] in own or spec["label"] in controlnet, (p["name"], spec["label"])
    for folder in CATALOGS:
        assert harness.catalog_conflicts(EXTENSIONS / folder) == [], folder


def test_no_ui_code_in_their_scripts():
    """Their scripts declare no A1111 UI (``ui()``, extension tabs)."""

    offenders = []
    for script in SCRIPTS:
        tree = ast.parse((EXTENSIONS / script).read_text(encoding="utf8"))
        offenders += [f"{script}: {cls.name}.ui" for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == "ui"]
        offenders += [f"{script}: on_ui_tabs" for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "on_ui_tabs"]
    assert offenders == []
    assert not (EXTENSIONS / "sd_forge_controlnet" / "javascript").exists() and not (EXTENSIONS / "sd_forge_controlnet" / "style.css").exists()


def test_midas_dpt_hybrid_remap_and_dynamic_forward(monkeypatch):
    """MiDaS DPT-Hybrid loads ISL checkpoints via HuggingFace DPT without timm and handles non-square sizes."""

    import torch

    monkeypatch.syspath_prepend(str(EXTENSIONS / "forge_legacy_preprocessors"))
    from annotator.midas import MiDaSInference, build_midas_dpt_hybrid, remap_midas_dpt_hybrid_state_dict

    model = build_midas_dpt_hybrid()
    hf_sd = model.state_dict()
    raw = {
        "pretrained.model.cls_token": torch.randn(1, 1, 768),
        "pretrained.model.pos_embed": torch.randn(1, 577, 768),
        "pretrained.model.patch_embed.proj.weight": torch.randn(768, 1024, 1, 1),
        "pretrained.model.patch_embed.proj.bias": torch.randn(768),
        "pretrained.model.patch_embed.backbone.stem.conv.weight": torch.randn(64, 3, 7, 7),
        "pretrained.model.patch_embed.backbone.stem.norm.weight": torch.randn(64),
        "pretrained.model.patch_embed.backbone.stem.norm.bias": torch.randn(64),
        "pretrained.model.norm.weight": torch.randn(768),
        "pretrained.model.norm.bias": torch.randn(768),
        "pretrained.model.head.weight": torch.randn(1000, 768),
        "pretrained.model.head.bias": torch.randn(1000),
    }
    for key, tensor in hf_sd.items():
        if key.startswith("dpt.embeddings.backbone.bit.encoder.stages."):
            parts = key.removeprefix("dpt.embeddings.backbone.bit.encoder.stages.").split(".")
            raw[f"pretrained.model.patch_embed.backbone.stages.{parts[0]}.blocks.{parts[2]}." + ".".join(parts[3:])] = torch.randn_like(tensor)
    for i in range(12):
        raw[f"pretrained.model.blocks.{i}.attn.qkv.weight"] = torch.randn(2304, 768)
        raw[f"pretrained.model.blocks.{i}.attn.qkv.bias"] = torch.randn(2304)
        for src, shape in (
            ("attn.proj.weight", (768, 768)),
            ("attn.proj.bias", (768,)),
            ("mlp.fc1.weight", (3072, 768)),
            ("mlp.fc1.bias", (3072,)),
            ("mlp.fc2.weight", (768, 3072)),
            ("mlp.fc2.bias", (768,)),
            ("norm1.weight", (768,)),
            ("norm1.bias", (768,)),
            ("norm2.weight", (768,)),
            ("norm2.bias", (768,)),
        ):
            raw[f"pretrained.model.blocks.{i}.{src}"] = torch.randn(shape)
    for stage in (3, 4):
        raw[f"pretrained.act_postprocess{stage}.0.project.0.weight"] = torch.randn(768, 1536)
        raw[f"pretrained.act_postprocess{stage}.0.project.0.bias"] = torch.randn(768)
        raw[f"pretrained.act_postprocess{stage}.3.weight"] = torch.randn(768, 768, 1, 1)
        raw[f"pretrained.act_postprocess{stage}.3.bias"] = torch.randn(768)
    raw["pretrained.act_postprocess4.4.weight"] = torch.randn(768, 768, 3, 3)
    raw["pretrained.act_postprocess4.4.bias"] = torch.randn(768)
    for idx, ch in enumerate((256, 512, 768, 768), 1):
        raw[f"scratch.layer{idx}_rn.weight"] = torch.randn(256, ch, 3, 3)
    for idx in (1, 2, 3, 4):
        raw[f"scratch.refinenet{idx}.out_conv.weight"] = torch.randn(256, 256, 1, 1)
        raw[f"scratch.refinenet{idx}.out_conv.bias"] = torch.randn(256)
        for r in (1, 2):
            for c in (1, 2):
                raw[f"scratch.refinenet{idx}.resConfUnit{r}.conv{c}.weight"] = torch.randn(256, 256, 3, 3)
                raw[f"scratch.refinenet{idx}.resConfUnit{r}.conv{c}.bias"] = torch.randn(256)
    for idx, shape in ((0, (128, 256, 3, 3)), (2, (32, 128, 3, 3)), (4, (1, 32, 1, 1))):
        raw[f"scratch.output_conv.{idx}.weight"] = torch.randn(shape)
        raw[f"scratch.output_conv.{idx}.bias"] = torch.randn(shape[0])

    remapped = remap_midas_dpt_hybrid_state_dict(raw)
    assert set(remapped) == set(hf_sd)
    model.load_state_dict(remapped, strict=True)
    model.eval()

    runner = MiDaSInference.__new__(MiDaSInference)
    torch.nn.Module.__init__(runner)
    runner.model = model
    out = runner(torch.randn(1, 3, 512, 384))
    assert out.shape == (1, 512, 384)
    assert torch.isfinite(out).all()
