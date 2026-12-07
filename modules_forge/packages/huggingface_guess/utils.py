# reference: https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/utils.py
from backend.state_dict import state_dict_prefix_replace, transformers_convert


# model_list.py
def clip_text_transformers_convert(sd, prefix_from, prefix_to):
    sd = transformers_convert(sd, prefix_from, f"{prefix_to}text_model.", 32)

    tp = f"{prefix_from}text_projection.weight"
    if tp in sd:
        sd[f"{prefix_to}text_projection.weight"] = sd.pop(tp)

    tp = f"{prefix_from}text_projection"
    if tp in sd:
        sd[f"{prefix_to}text_projection.weight"] = sd.pop(tp).transpose(0, 1).contiguous()
    return sd


__all__ = ["clip_text_transformers_convert", "state_dict_prefix_replace"]
