from collections import OrderedDict

import torch
import torch.nn as nn


def make_layers(block, no_relu_layers):
    layers = []
    for layer_name, v in block.items():
        if "pool" in layer_name:
            layers.append((layer_name, nn.MaxPool2d(kernel_size=v[0], stride=v[1], padding=v[2])))
        else:
            layers.append((layer_name, nn.Conv2d(v[0], v[1], kernel_size=v[2], stride=v[3], padding=v[4])))
            if layer_name not in no_relu_layers:
                layers.append(("relu_" + layer_name, nn.ReLU(inplace=True)))
    return nn.Sequential(OrderedDict(layers))


def _stage_block(stage: int, in_c: int, out_c: int, suffix: str = "") -> OrderedDict:
    return OrderedDict(
        [
            (f"Mconv1_stage{stage}{suffix}", [in_c, 128, 7, 1, 3]),
            (f"Mconv2_stage{stage}{suffix}", [128, 128, 7, 1, 3]),
            (f"Mconv3_stage{stage}{suffix}", [128, 128, 7, 1, 3]),
            (f"Mconv4_stage{stage}{suffix}", [128, 128, 7, 1, 3]),
            (f"Mconv5_stage{stage}{suffix}", [128, 128, 7, 1, 3]),
            (f"Mconv6_stage{stage}{suffix}", [128, 128, 1, 1, 0]),
            (f"Mconv7_stage{stage}{suffix}", [128, out_c, 1, 1, 0]),
        ]
    )


_VGG_SHARED = [
    ("conv1_1", [3, 64, 3, 1, 1]),
    ("conv1_2", [64, 64, 3, 1, 1]),
    ("pool1_stage1", [2, 2, 0]),
    ("conv2_1", [64, 128, 3, 1, 1]),
    ("conv2_2", [128, 128, 3, 1, 1]),
    ("pool2_stage1", [2, 2, 0]),
    ("conv3_1", [128, 256, 3, 1, 1]),
    ("conv3_2", [256, 256, 3, 1, 1]),
    ("conv3_3", [256, 256, 3, 1, 1]),
    ("conv3_4", [256, 256, 3, 1, 1]),
    ("pool3_stage1", [2, 2, 0]),
    ("conv4_1", [256, 512, 3, 1, 1]),
    ("conv4_2", [512, 512, 3, 1, 1]),
]


class bodypose_model(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve exact upstream layer set (note: Mconv7_stage6_L2 keeps ReLU).
        no_relu_layers = {
            "conv5_5_CPM_L1",
            "conv5_5_CPM_L2",
            "Mconv7_stage2_L1",
            "Mconv7_stage2_L2",
            "Mconv7_stage3_L1",
            "Mconv7_stage3_L2",
            "Mconv7_stage4_L1",
            "Mconv7_stage4_L2",
            "Mconv7_stage5_L1",
            "Mconv7_stage5_L2",
            "Mconv7_stage6_L1",
        }
        block0 = OrderedDict(
            _VGG_SHARED + [("conv4_3_CPM", [512, 256, 3, 1, 1]), ("conv4_4_CPM", [256, 128, 3, 1, 1])]
        )
        self.model0 = make_layers(block0, no_relu_layers)

        blocks = {}
        for branch, out_c in ((1, 38), (2, 19)):
            blocks[f"block1_{branch}"] = OrderedDict(
                [
                    (f"conv5_1_CPM_L{branch}", [128, 128, 3, 1, 1]),
                    (f"conv5_2_CPM_L{branch}", [128, 128, 3, 1, 1]),
                    (f"conv5_3_CPM_L{branch}", [128, 128, 3, 1, 1]),
                    (f"conv5_4_CPM_L{branch}", [128, 512, 1, 1, 0]),
                    (f"conv5_5_CPM_L{branch}", [512, out_c, 1, 1, 0]),
                ]
            )
            for stage in range(2, 7):
                blocks[f"block{stage}_{branch}"] = _stage_block(stage, 185, out_c, suffix=f"_L{branch}")

        # Register model1_1..model6_1 then model1_2..model6_2 to match exact state_dict order.
        for branch in (1, 2):
            for stage in range(1, 7):
                setattr(self, f"model{stage}_{branch}", make_layers(blocks[f"block{stage}_{branch}"], no_relu_layers))

    def forward(self, x):
        out1 = self.model0(x)
        inp = out1
        for stage in range(1, 7):
            out_1 = getattr(self, f"model{stage}_1")(inp)
            out_2 = getattr(self, f"model{stage}_2")(inp)
            if stage < 6:
                inp = torch.cat([out_1, out_2, out1], 1)
        return out_1, out_2


class handpose_model(nn.Module):
    def __init__(self):
        super().__init__()
        no_relu_layers = {"conv6_2_CPM", *(f"Mconv7_stage{i}" for i in range(2, 7))}
        block1_0 = OrderedDict(
            _VGG_SHARED
            + [
                ("conv4_3", [512, 512, 3, 1, 1]),
                ("conv4_4", [512, 512, 3, 1, 1]),
                ("conv5_1", [512, 512, 3, 1, 1]),
                ("conv5_2", [512, 512, 3, 1, 1]),
                ("conv5_3_CPM", [512, 128, 3, 1, 1]),
            ]
        )
        block1_1 = OrderedDict([("conv6_1_CPM", [128, 512, 1, 1, 0]), ("conv6_2_CPM", [512, 22, 1, 1, 0])])
        self.model1_0 = make_layers(block1_0, no_relu_layers)
        self.model1_1 = make_layers(block1_1, no_relu_layers)
        for stage in range(2, 7):
            setattr(self, f"model{stage}", make_layers(_stage_block(stage, 150, 22), no_relu_layers))

    def forward(self, x):
        out1_0 = self.model1_0(x)
        out = self.model1_1(out1_0)
        for stage in range(2, 7):
            out = getattr(self, f"model{stage}")(torch.cat([out, out1_0], 1))
        return out
