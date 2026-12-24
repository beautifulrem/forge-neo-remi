"""The layers the loader stores as INT8 or scaled FP8, model family by model family: the blocks' linear
layers, never the embedders, the modulation or the final layer."""

import pytest
import torch

from backend import operations
from backend.nn.anima_quant import quantize_int8_convrot_state_dict, scale_fp8_state_dict, should_keep_sensitive_weights_precise, should_quantize_on_load


def _flux2():
    from backend.nn.flux import IntegratedFluxTransformer2DModel

    return IntegratedFluxTransformer2DModel(
        in_channels=32,
        out_channels=32,
        patch_size=1,
        vec_in_dim=None,
        context_in_dim=64,
        hidden_size=256,
        mlp_ratio=3.0,
        num_heads=4,
        depth=1,
        depth_single_blocks=1,
        axes_dim=[16, 16, 16, 16],
        theta=2000,
        qkv_bias=False,
        guidance_embed=False,
        global_modulation=True,
        mlp_silu_act=True,
        ops_bias=False,
    )


FLUX_BLOCKS = {f"double_blocks.0.{stream}_{layer}.weight" for stream in ("img", "txt") for layer in ("attn.qkv", "attn.proj", "mlp.0", "mlp.2")} | {f"single_blocks.0.linear{n}.weight" for n in (1, 2)}

FAMILIES = {
    "Flux2Transformer2DModel": (_flux2, FLUX_BLOCKS),
}


@pytest.mark.parametrize("cls_name", FAMILIES)
def test_the_blocks_are_quantized_and_nothing_else(webui, cls_name):
    build, blocks = FAMILIES[cls_name]
    assert should_quantize_on_load("int8_convrot", cls_name, None, False, torch.bfloat16) is True
    # plain FP8 storage stays what it was: every weight in FP8
    assert should_keep_sensitive_weights_precise(cls_name, torch.float8_e4m3fn, torch.bfloat16) is False

    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.bfloat16, manual_cast_enabled=True):
        weights = {k: torch.zeros_like(v) for k, v in build().state_dict().items()}
    for quantize, dtype in ((quantize_int8_convrot_state_dict, torch.int8), (lambda sd, device: scale_fp8_state_dict(sd, fp8_matmul=False, device=device), torch.float8_e4m3fn)):
        sd = dict(weights)
        assert quantize(sd, device=torch.device("cpu")) == len(blocks)
        assert {k for k, v in sd.items() if v.dtype == dtype} == blocks
