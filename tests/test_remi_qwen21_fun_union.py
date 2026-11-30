"""The released Qwen-Image-2.1-Fun-Controlnet-Union files (alibaba-pai and Comfy-Org repack)
carry ``control_img_in.bias``; the strict load must accept it and use it."""

import torch

from backend.nn.dit_control_patch import Qwen21FunControlNet


def test_control_img_in_bias_loads_and_is_used():
    ctrl = Qwen21FunControlNet(inner_dim=32, num_attention_heads=2, attention_head_dim=16, mlp_ratio=2, control_in_dim=17, latent_channels=8, num_base_layers=4, control_layers=[0, 2], proj_bias=True, img_in_bias=True)
    sd = {k: torch.randn_like(v) for k, v in ctrl.state_dict().items()}
    assert "control_img_in.bias" in sd
    reloaded = Qwen21FunControlNet.from_state_dict(sd, metadata={"control_num_base_layers": "4"})
    torch.testing.assert_close(reloaded.control_img_in.bias, sd["control_img_in.bias"])
    sd.pop("control_img_in.bias")
    assert Qwen21FunControlNet.from_state_dict(sd, metadata={"control_num_base_layers": "4"}).control_img_in.bias is None


def test_the_control_branch_runs_over_the_joint_stream():
    """VideoX-Fun runs the control blocks over the whole joint stream (prefix text tokens + target
    tokens, the prefix KV cache off) and adds the hints to all of it. The control hints for the
    target tokens of block 0 depend on the prompt; on the target tokens alone they did not."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from test_remi_dit_control_patch import _tiny_qwen21

    from backend.nn.dit_control_patch import FunControlNetUnionPatch

    dit = _tiny_qwen21(num_layers=4)
    torch.manual_seed(3)
    ctrl = Qwen21FunControlNet(inner_dim=32, num_attention_heads=2, attention_head_dim=16, mlp_ratio=2, control_in_dim=17, latent_channels=8, num_base_layers=4, control_layers=[0, 2], proj_bias=True, img_in_bias=True).eval()
    with torch.no_grad():
        for p in ctrl.parameters():
            p.normal_(0.0, 0.1)
    patch = FunControlNetUnionPatch(ctrl, torch.randn(1, 8, 4, 4))
    seen = []
    original = patch._apply_hint_to_output

    def record(output, hint):
        seen.append((hint.shape[1], output.shape[1], hint[:, -16:].clone()))
        return original(output, hint)

    patch._apply_hint_to_output = record
    patch.attach(dit)
    x, t = torch.randn(1, 8, 4, 4), torch.tensor([0.5])
    with torch.inference_mode():
        dit(x, t, torch.randn(1, 5, 16))
        dit(x, t, torch.randn(1, 5, 16))
    patch.detach()
    first, second = seen[0], seen[2]  # block 0's hint in each call
    assert first[0] == first[1]  # the hint spans the joint stream
    assert (first[2] - second[2]).abs().max().item() > 1e-4
