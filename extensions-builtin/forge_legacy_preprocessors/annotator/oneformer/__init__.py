import os

from annotator.annotator_path import models_path
from modules import devices

from .api import PALETTES, make_oneformer_model, semantic_run


class OneformerDetector:
    model_dir = os.path.join(models_path, "oneformer")
    configs = {
        "coco": {
            "name": "150_16_swin_l_oneformer_coco_100ep.pth",
            "dataset": "coco",
            "num_labels": 133,
            "num_queries": 150,
            "short_edge": 800,
            "max_size": 1333,
        },
        "ade20k": {
            "name": "250_16_swin_l_oneformer_ade20k_160k.pth",
            "dataset": "ade20k",
            "num_labels": 150,
            "num_queries": 250,
            "short_edge": 640,
            "max_size": 2560,
        },
    }

    def __init__(self, config):
        self.model = None
        self.config = config
        self.device = devices.get_device_for("controlnet")

    def load_model(self):
        remote_model_path = "https://huggingface.co/lllyasviel/Annotators/resolve/main/" + self.config["name"]
        modelpath = os.path.join(self.model_dir, self.config["name"])
        if not os.path.exists(modelpath):
            from modules.modelloader import load_file_from_url

            load_file_from_url(remote_model_path, model_dir=self.model_dir)
        self.model = make_oneformer_model(
            modelpath,
            num_labels=self.config["num_labels"],
            num_queries=self.config["num_queries"],
            device=self.device,
        )

    def unload_model(self):
        if self.model is not None:
            self.model.cpu()

    def __call__(self, img):
        if self.model is None:
            self.load_model()

        self.model.to(self.device)
        return semantic_run(
            img,
            self.model,
            short_edge=self.config["short_edge"],
            max_size=self.config["max_size"],
            palette=PALETTES[self.config["dataset"]],
        )
