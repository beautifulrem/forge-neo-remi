"""ResNeXt-101 32x8d feature backbone for LeReS via torchvision."""
import torchvision.models as _tv_models

__all__ = ["resnext101_32x8d"]


class _ResNeXtFeatures(_tv_models.ResNet):
    """Torchvision ResNet returning intermediate feature maps ``[layer1..layer4]``."""

    def __init__(self, **kwargs):
        super().__init__(_tv_models.resnet.Bottleneck, [3, 4, 23, 3], groups=32, width_per_group=8, **kwargs)
        del self.avgpool, self.fc

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f1, f2, f3, f4]


def resnext101_32x8d(pretrained=True, **kwargs):
    return _ResNeXtFeatures(**kwargs)
