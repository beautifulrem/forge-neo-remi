import torch.nn as nn
import torch.nn.init as init

from . import Resnext_torch


def _init_conv_bn_params(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            init.normal_(m.weight, std=0.01)
            if m.bias is not None:
                init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            init.constant_(m.weight, 1)
            init.constant_(m.bias, 0)


def resnext101_stride32x8d():
    return DepthNet(backbone="resnext101_32x8d", depth=101, upfactors=[2, 2, 2, 2])


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inchannels = [256, 512, 1024, 2048]
        self.midchannels = [256, 256, 256, 512]
        self.upfactors = [2, 2, 2, 2]
        self.outchannels = 1

        self.conv = FTB(inchannels=self.inchannels[3], midchannels=self.midchannels[3])
        self.conv1 = nn.Conv2d(self.midchannels[3], self.midchannels[2], kernel_size=3, padding=1, stride=1, bias=True)
        self.upsample = nn.Upsample(scale_factor=self.upfactors[3], mode="bilinear", align_corners=True)

        self.ffm2 = FFM(self.inchannels[2], self.midchannels[2], self.midchannels[2], upfactor=self.upfactors[2])
        self.ffm1 = FFM(self.inchannels[1], self.midchannels[1], self.midchannels[1], upfactor=self.upfactors[1])
        self.ffm0 = FFM(self.inchannels[0], self.midchannels[0], self.midchannels[0], upfactor=self.upfactors[0])

        self.outconv = AO(inchannels=self.midchannels[0], outchannels=self.outchannels, upfactor=2)
        _init_conv_bn_params(self)

    def forward(self, features):
        x_16 = self.upsample(self.conv1(self.conv(features[3])))
        x_8 = self.ffm2(features[2], x_16)
        x_4 = self.ffm1(features[1], x_8)
        x_2 = self.ffm0(features[0], x_4)
        return self.outconv(x_2)


class DepthNet(nn.Module):
    def __init__(self, backbone="resnext101_32x8d", depth=101, upfactors=None):
        super().__init__()
        self.backbone = backbone
        self.depth = depth
        self.pretrained = False
        self.inchannels = [256, 512, 1024, 2048]
        self.midchannels = [256, 256, 256, 512]
        self.upfactors = [2, 2, 2, 2] if upfactors is None else upfactors
        self.outchannels = 1
        self.encoder = Resnext_torch.resnext101_32x8d(pretrained=self.pretrained)

    def forward(self, x):
        return self.encoder(x)


class FTB(nn.Module):
    def __init__(self, inchannels, midchannels=512):
        super().__init__()
        self.in1 = inchannels
        self.mid = midchannels
        self.conv1 = nn.Conv2d(self.in1, self.mid, kernel_size=3, padding=1, stride=1, bias=True)
        self.conv_branch = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(self.mid, self.mid, kernel_size=3, padding=1, stride=1, bias=True),
            nn.BatchNorm2d(num_features=self.mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.mid, self.mid, kernel_size=3, padding=1, stride=1, bias=True),
        )
        self.relu = nn.ReLU(inplace=True)
        _init_conv_bn_params(self)

    def forward(self, x):
        x = self.conv1(x)
        return self.relu(x + self.conv_branch(x))


class FFM(nn.Module):
    def __init__(self, inchannels, midchannels, outchannels, upfactor=2):
        super().__init__()
        self.inchannels = inchannels
        self.midchannels = midchannels
        self.outchannels = outchannels
        self.upfactor = upfactor
        self.ftb1 = FTB(inchannels=self.inchannels, midchannels=self.midchannels)
        self.ftb2 = FTB(inchannels=self.midchannels, midchannels=self.outchannels)
        self.upsample = nn.Upsample(scale_factor=self.upfactor, mode="bilinear", align_corners=True)
        _init_conv_bn_params(self)

    def forward(self, low_x, high_x):
        return self.upsample(self.ftb2(self.ftb1(low_x) + high_x))


class AO(nn.Module):
    """Adaptive output module."""

    def __init__(self, inchannels, outchannels, upfactor=2):
        super().__init__()
        self.inchannels = inchannels
        self.outchannels = outchannels
        self.upfactor = upfactor
        self.adapt_conv = nn.Sequential(
            nn.Conv2d(self.inchannels, self.inchannels // 2, kernel_size=3, padding=1, stride=1, bias=True),
            nn.BatchNorm2d(num_features=self.inchannels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.inchannels // 2, self.outchannels, kernel_size=3, padding=1, stride=1, bias=True),
            nn.Upsample(scale_factor=self.upfactor, mode="bilinear", align_corners=True),
        )
        _init_conv_bn_params(self)

    def forward(self, x):
        return self.adapt_conv(x)
