import os
from annotator.annotator_path import models_path
from annotator.uniformer.upernet import inference_uniformer, init_uniformer_segmentor
from modules import devices

modeldir = os.path.join(models_path, "uniformer")
checkpoint_file = "https://huggingface.co/lllyasviel/ControlNet/resolve/main/annotator/ckpts/upernet_global_small.pth"
old_modeldir = os.path.dirname(os.path.realpath(__file__))
model = None


def unload_uniformer_model():
    global model
    if model is not None:
        model = model.cpu()


def apply_uniformer(img):
    global model
    device = devices.get_device_for("controlnet")
    if model is None:
        modelpath = os.path.join(modeldir, "upernet_global_small.pth")
        old_modelpath = os.path.join(old_modeldir, "upernet_global_small.pth")
        if os.path.exists(old_modelpath):
            modelpath = old_modelpath
        elif not os.path.exists(modelpath):
            from modules.modelloader import load_file_from_url
            load_file_from_url(checkpoint_file, model_dir=modeldir)

        model = init_uniformer_segmentor(modelpath, device=device)
    model = model.to(device)

    if device.type == "mps":
        # adaptive_avg_pool2d can fail on MPS, workaround with CPU
        import torch.nn.functional

        orig_adaptive_avg_pool2d = torch.nn.functional.adaptive_avg_pool2d

        def cpu_if_exception(input, *args, **kwargs):
            try:
                return orig_adaptive_avg_pool2d(input, *args, **kwargs)
            except Exception:
                return orig_adaptive_avg_pool2d(input.cpu(), *args, **kwargs).to(input.device)

        try:
            torch.nn.functional.adaptive_avg_pool2d = cpu_if_exception
            return inference_uniformer(model, img)
        finally:
            torch.nn.functional.adaptive_avg_pool2d = orig_adaptive_avg_pool2d
    return inference_uniformer(model, img)
