from backend.utils import load_torch_file
from lama.modules import FFCResNetGenerator

_LAMA_KWARGS = {
    "input_nc": 4,
    "output_nc": 3,
    "ngf": 64,
    "n_downsampling": 3,
    "n_blocks": 18,
    "add_out_act": "sigmoid",
    "init_conv_kwargs": {"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
    "downsample_conv_kwargs": {"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
    "resnet_conv_kwargs": {"ratio_gin": 0.75, "ratio_gout": 0.75, "enable_lfu": False},
}


def load_checkpoint(path: str, map_location="cpu", strict=False):
    model = FFCResNetGenerator(**_LAMA_KWARGS)
    state = load_torch_file(path, device=map_location)
    model.load_state_dict(state, strict=strict)
    return model
