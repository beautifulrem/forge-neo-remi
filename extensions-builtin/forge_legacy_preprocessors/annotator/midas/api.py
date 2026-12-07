# based on https://github.com/isl-org/MiDaS

import os

import torch
import torch.nn as nn

from annotator.annotator_path import models_path
from .midas.dpt_depth import DPTDepthModel

base_model_path = os.path.join(models_path, "midas")
old_modeldir = os.path.dirname(os.path.realpath(__file__))
remote_model_path = "https://huggingface.co/lllyasviel/ControlNet/resolve/main/annotator/ckpts/dpt_hybrid-midas-501f0c75.pt"

ISL_PATHS = {
    "dpt_hybrid": os.path.join(base_model_path, "dpt_hybrid-midas-501f0c75.pt"),
}

OLD_ISL_PATHS = {
    "dpt_hybrid": os.path.join(old_modeldir, "dpt_hybrid-midas-501f0c75.pt"),
}


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


def load_model(model_type):
    if model_type != "dpt_hybrid":
        raise ValueError(f"model_type '{model_type}' not implemented")
    model_path = ISL_PATHS[model_type]
    old_model_path = OLD_ISL_PATHS[model_type]
    if os.path.exists(old_model_path):
        model_path = old_model_path
    elif not os.path.exists(model_path):
        from modules.modelloader import load_file_from_url

        load_file_from_url(remote_model_path, model_dir=base_model_path)

    model = DPTDepthModel(
        path=model_path,
        backbone="vitb_rn50_384",
        non_negative=True,
    )
    return model.eval(), None


class MiDaSInference(nn.Module):
    MODEL_TYPES_ISL = ["dpt_hybrid"]

    def __init__(self, model_type):
        super().__init__()
        assert model_type in self.MODEL_TYPES_ISL
        model, _ = load_model(model_type)
        self.model = model
        self.model.train = disabled_train

    def forward(self, x):
        with torch.no_grad():
            return self.model(x)
