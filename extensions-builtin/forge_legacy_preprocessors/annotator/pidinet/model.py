"""
Author: Zhuo Su, Wenzhe Liu
Date: Feb 18, 2021
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

nets = {"carv4": {f"layer{i}": op for i, op in enumerate(("cd", "ad", "rd", "cv") * 4)}}


def createConvFunc(op_type):
    assert op_type in ["cv", "cd", "ad", "rd"], f"unknown op type: {op_type}"
    if op_type == "cv":
        return F.conv2d

    if op_type == "cd":

        def func(x, weights, bias=None, stride=1, padding=0, dilation=1, groups=1):
            assert dilation in [1, 2], "dilation for cd_conv should be in 1 or 2"
            assert weights.size(2) == 3 and weights.size(3) == 3, "kernel size for cd_conv should be 3x3"
            assert padding == dilation, "padding for cd_conv set wrong"
            weights_c = weights.sum(dim=[2, 3], keepdim=True)
            yc = F.conv2d(x, weights_c, stride=stride, padding=0, groups=groups)
            return F.conv2d(x, weights, bias, stride=stride, padding=padding, dilation=dilation, groups=groups) - yc

        return func

    if op_type == "ad":

        def func(x, weights, bias=None, stride=1, padding=0, dilation=1, groups=1):
            assert dilation in [1, 2], "dilation for ad_conv should be in 1 or 2"
            assert weights.size(2) == 3 and weights.size(3) == 3, "kernel size for ad_conv should be 3x3"
            assert padding == dilation, "padding for ad_conv set wrong"
            shape = weights.shape
            w = weights.view(shape[0], shape[1], -1)
            weights_conv = (w - w[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]).view(shape)
            return F.conv2d(x, weights_conv, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)

        return func

    def func(x, weights, bias=None, stride=1, padding=0, dilation=1, groups=1):
        assert dilation in [1, 2], "dilation for rd_conv should be in 1 or 2"
        assert weights.size(2) == 3 and weights.size(3) == 3, "kernel size for rd_conv should be 3x3"
        padding = 2 * dilation
        shape = weights.shape
        buffer = weights.new_zeros(shape[0], shape[1], 25)
        w = weights.view(shape[0], shape[1], -1)
        buffer[:, :, [0, 2, 4, 10, 14, 20, 22, 24]] = w[:, :, 1:]
        buffer[:, :, [6, 7, 8, 11, 13, 16, 17, 18]] = -w[:, :, 1:]
        buffer[:, :, 12] = 0
        return F.conv2d(
            x, buffer.view(shape[0], shape[1], 5, 5), bias, stride=stride, padding=padding, dilation=dilation, groups=groups
        )

    return func


class Conv2d(nn.Module):
    def __init__(self, pdc, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super().__init__()
        if in_channels % groups != 0:
            raise ValueError("in_channels must be divisible by groups")
        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by groups")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.pdc = pdc

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        return self.pdc(input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class CSAM(nn.Module):
    """Compact Spatial Attention Module."""

    def __init__(self, channels):
        super().__init__()
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(channels, 4, kernel_size=1, padding=0)
        self.conv2 = nn.Conv2d(4, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.constant_(self.conv1.bias, 0)

    def forward(self, x):
        return x * self.sigmoid(self.conv2(self.conv1(self.relu1(x))))


class CDCM(nn.Module):
    """Compact Dilation Convolution based Module."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        for idx, d in enumerate((5, 7, 9, 11), start=1):
            setattr(self, f"conv2_{idx}", nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=d, padding=d, bias=False))
        nn.init.constant_(self.conv1.bias, 0)

    def forward(self, x):
        x = self.conv1(self.relu1(x))
        return self.conv2_1(x) + self.conv2_2(x) + self.conv2_3(x) + self.conv2_4(x)


class MapReduce(nn.Module):
    """Reduce feature maps into a single edge map."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1, padding=0)
        nn.init.constant_(self.conv.bias, 0)

    def forward(self, x):
        return self.conv(x)


class PDCBlock(nn.Module):
    def __init__(self, pdc, inplane, ouplane, stride=1):
        super().__init__()
        self.stride = stride
        if self.stride > 1:
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.shortcut = nn.Conv2d(inplane, ouplane, kernel_size=1, padding=0)
        self.conv1 = Conv2d(pdc, inplane, inplane, kernel_size=3, padding=1, groups=inplane, bias=False)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2d(inplane, ouplane, kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        if self.stride > 1:
            x = self.pool(x)
        y = self.conv2(self.relu2(self.conv1(x)))
        if self.stride > 1:
            x = self.shortcut(x)
        return y + x


class PiDiNet(nn.Module):
    def __init__(self, inplane, pdcs, dil=24, sa=True):
        super().__init__()
        assert sa and isinstance(dil, int)
        self.sa = sa
        self.dil = dil
        self.inplane = inplane
        self.init_block = Conv2d(pdcs[0], 3, inplane, kernel_size=3, padding=1)

        # Stage specs: (stage_idx, count, channel_mult, first_stride)
        self.fuseplanes = []
        pdc_idx = 1
        cur = inplane
        for stage, count, mult, first_stride in ((1, 3, 1, 1), (2, 4, 2, 2), (3, 4, 2, 2), (4, 4, 1, 2)):
            nxt = cur * mult
            for b in range(1, count + 1):
                c_in = cur if b == 1 else nxt
                stride = first_stride if b == 1 else 1
                setattr(self, f"block{stage}_{b}", PDCBlock(pdcs[pdc_idx], c_in, nxt, stride=stride))
                pdc_idx += 1
            cur = nxt
            self.fuseplanes.append(cur)
        self.inplane = cur

        # Register conv_reduces, attentions, dilations in exact checkpoint key order.
        self.conv_reduces = nn.ModuleList([MapReduce(dil) for _ in range(4)])
        self.attentions = nn.ModuleList([CSAM(dil) for _ in range(4)])
        self.dilations = nn.ModuleList([CDCM(fp, dil) for fp in self.fuseplanes])

        self.classifier = nn.Conv2d(4, 1, kernel_size=1)
        nn.init.constant_(self.classifier.weight, 0.25)
        nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x):
        H, W = x.size()[2:]
        cur = self.init_block(x)
        stage_outs = []
        for stage, count in ((1, 3), (2, 4), (3, 4), (4, 4)):
            for b in range(1, count + 1):
                cur = getattr(self, f"block{stage}_{b}")(cur)
            stage_outs.append(cur)

        outputs = [
            F.interpolate(
                self.conv_reduces[i](self.attentions[i](self.dilations[i](xi))),
                (H, W),
                mode="bilinear",
                align_corners=False,
            )
            for i, xi in enumerate(stage_outs)
        ]
        outputs.append(self.classifier(torch.cat(outputs, dim=1)))
        return [torch.sigmoid(r) for r in outputs]


def config_model(model):
    assert model in nets, f"unrecognized model, please choose from {list(nets.keys())}"
    return [createConvFunc(nets[model][f"layer{i}"]) for i in range(16)]


def pidinet():
    return PiDiNet(60, config_model("carv4"), dil=24, sa=True)
