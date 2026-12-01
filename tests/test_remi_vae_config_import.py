"""Building a VAE from a Diffusers config must not import the Diffusers class the config names while
``using_forge_operations`` has ``torch.nn`` patched: its module's ``nn.Conv3d`` subclasses (Diffusers'
``WanCausalConv3d``) were then defined on Forge's Conv3d, which skips weight initialisation, and every later
Diffusers Wan VAE in the process had uninitialised (NaN) weights. Runs in a fresh interpreter, since the
import happens once per process."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import json, os, sys, tempfile
    sys.argv = ["x"]
    sys.path.insert(0, "modules_forge/packages")
    import torch
    from backend import loader
    from backend.nn.wan_vae import WanVAE

    assert "diffusers.models.autoencoders.autoencoder_kl_wan" not in sys.modules
    # the Wan 2.1 VAE layout of Anima / Qwen-Image, whose config names AutoencoderKLQwenImage
    tiny = {"_class_name": "AutoencoderKLQwenImage", "attn_scales": [], "base_dim": 8, "dim_mult": [1, 2, 4, 4], "dropout": 0.0, "num_res_blocks": 1, "temporal_downsample": [False, True, True], "z_dim": 4}
    native = WanVAE(base_dim=8, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[], temporal_downsample=[False, True, True])
    folder = tempfile.mkdtemp()
    os.mkdir(os.path.join(folder, "vae"))
    with open(os.path.join(folder, "vae", "config.json"), "w", encoding="utf-8") as file:
        json.dump(tiny, file)
    vae = loader.load_huggingface_component(None, "vae", "diffusers", "AutoencoderKLWan", folder, native.state_dict())
    assert type(vae).__name__ == "WanVAE", type(vae)

    from backend.operations import ForgeOperations
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
    print("FORGE_BASE" if issubclass(WanCausalConv3d, ForgeOperations.Conv3d) else "TORCH_BASE")
    """
)


def test_a_vae_built_from_a_diffusers_config_leaves_diffusers_classes_alone():
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "commandline_args")}
    result = subprocess.run([sys.executable, "-c", SCRIPT], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().splitlines()[-1] == "TORCH_BASE"
