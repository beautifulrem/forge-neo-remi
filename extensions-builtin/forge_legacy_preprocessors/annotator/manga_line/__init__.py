import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from annotator.annotator_path import models_path
from annotator.util import AnnotatorModelMixin, load_model, strip_module_prefix


class _bn_relu_conv(nn.Module):
    def __init__(self, in_filters, nb_filters, fw, fh, subsample=1, upsample=False):
        super().__init__()
        layers = [
            nn.BatchNorm2d(in_filters, eps=1e-3),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_filters, nb_filters, (fw, fh), stride=subsample, padding=(fw // 2, fh // 2), padding_mode="zeros"),
        ]
        if upsample:
            layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class _shortcut(nn.Module):
    def __init__(self, in_filters, nb_filters, subsample=1, upsample=False):
        super().__init__()
        self.process = (in_filters != nb_filters) if upsample else (in_filters != nb_filters or subsample != 1)
        if self.process:
            layers = [nn.Conv2d(in_filters, nb_filters, (1, 1), stride=subsample, padding_mode="zeros")]
            if upsample:
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.model = nn.Sequential(*layers)
        else:
            self.model = None

    def forward(self, x, y):
        return (self.model(x) + y) if self.process else (x + y)


class basic_block(nn.Module):
    def __init__(self, in_filters, nb_filters, init_subsample=1, upsample=False):
        super().__init__()
        self.conv1 = _bn_relu_conv(in_filters, nb_filters, 3, 3, subsample=init_subsample, upsample=upsample)
        self.residual = _bn_relu_conv(nb_filters, nb_filters, 3, 3)
        self.shortcut = _shortcut(in_filters, nb_filters, subsample=init_subsample, upsample=upsample)

    def forward(self, x):
        return self.shortcut(x, self.residual(self.conv1(x)))


class _residual_block(nn.Module):
    def __init__(self, in_filters, nb_filters, repetitions, is_first_layer=False, upsample=False):
        super().__init__()
        layers = []
        for i in range(repetitions):
            c_in = in_filters if i == 0 else nb_filters
            if upsample:
                layers.append(basic_block(c_in, nb_filters, upsample=(i == 0)))
            else:
                subsample = 2 if (i == repetitions - 1 and not is_first_layer) else 1
                layers.append(basic_block(c_in, nb_filters, init_subsample=subsample))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class res_skip(nn.Module):
    def __init__(self):
        super().__init__()
        for idx, (cin, cout, reps, first) in enumerate(
            ((1, 24, 2, True), (24, 48, 3, False), (48, 96, 5, False), (96, 192, 7, False), (192, 384, 12, False))
        ):
            setattr(self, f"block{idx}", _residual_block(cin, cout, reps, is_first_layer=first))

        for idx, (cin, cout, reps) in enumerate(((384, 192, 7), (192, 96, 5), (96, 48, 3), (48, 24, 2)), start=1):
            setattr(self, f"block{idx + 4}", _residual_block(cin, cout, reps, upsample=True))
            setattr(self, f"res{idx}", _shortcut(cout, cout))

        self.block9 = _residual_block(24, 16, 2, is_first_layer=True)
        self.conv15 = _bn_relu_conv(16, 1, 1, 1, subsample=1)

    def forward(self, x):
        downs = []
        h = x
        for idx in range(5):
            h = getattr(self, f"block{idx}")(h)
            downs.append(h)
        for idx in range(1, 5):
            h = getattr(self, f"res{idx}")(downs[4 - idx], getattr(self, f"block{idx + 4}")(h))
        return self.conv15(self.block9(h))


class MangaLineExtration(AnnotatorModelMixin):
    model_dir = os.path.join(models_path, "manga_line")

    def load_model(self):
        modelpath = load_model(
            "erika.pth",
            "https://huggingface.co/lllyasviel/Annotators/resolve/main/erika.pth",
            self.model_dir,
        )
        net = res_skip()
        net.load_state_dict(strip_module_prefix(torch.load(modelpath)))
        net.eval()
        self.model = net.to(self.device)

    def __call__(self, input_image):
        self.ensure_loaded()
        img = np.ascontiguousarray(cv2.cvtColor(input_image, cv2.COLOR_RGB2GRAY))
        with torch.no_grad():
            image_feed = rearrange(torch.from_numpy(img).float().to(self.device), "h w -> 1 1 h w")
            line = 255 - self.model(image_feed).cpu().numpy()[0, 0]
            return line.clip(0, 255).astype(np.uint8)
