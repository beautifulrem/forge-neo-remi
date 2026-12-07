import os

from annotator.annotator_path import models_path
from annotator.util import AnnotatorModelMixin, load_model

from .api import PALETTES, make_oneformer_model, semantic_run


class OneformerDetector(AnnotatorModelMixin):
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
        super().__init__()
        self.config = config

    def load_model(self):
        name = self.config["name"]
        modelpath = load_model(name, "https://huggingface.co/lllyasviel/Annotators/resolve/main/" + name, self.model_dir)
        self.model = make_oneformer_model(
            modelpath,
            num_labels=self.config["num_labels"],
            num_queries=self.config["num_queries"],
            device=self.device,
        )

    def __call__(self, img):
        self.ensure_loaded()
        return semantic_run(
            img,
            self.model,
            short_edge=self.config["short_edge"],
            max_size=self.config["max_size"],
            palette=PALETTES[self.config["dataset"]],
        )
