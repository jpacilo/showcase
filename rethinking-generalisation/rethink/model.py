"""MiniGoogLeNet: the small Inception network of Zhang et al. (2017), Figure 3.

Three building blocks: a Conv module (conv -> batch norm -> ReLU), an
Inception module (1x1 and 3x3 Conv modules side by side, concatenated in the
channel dimension) and a Downsample module (stride-2 3x3 Conv module beside a
stride-2 3x3 max pool, concatenated).
"""

import torch
import torch.nn as nn


class ConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, batchnorm=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.batchnorm = nn.BatchNorm2d(out_channels) if batchnorm else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.batchnorm(self.conv(x)))


class InceptionModule(nn.Module):
    def __init__(self, in_channels, ch1, ch3, batchnorm=True):
        super().__init__()
        self.conv1x1 = ConvModule(in_channels, ch1, 1, 1, 0, batchnorm)
        # padding 1 keeps the 3x3 branch the same size as the 1x1 branch, so they concatenate
        self.conv3x3 = ConvModule(in_channels, ch3, 3, 1, 1, batchnorm)

    def forward(self, x):
        return torch.cat([self.conv1x1(x), self.conv3x3(x)], 1)


class DownsampleModule(nn.Module):
    def __init__(self, in_channels, ch3, batchnorm=True):
        super().__init__()
        self.conv3x3 = ConvModule(in_channels, ch3, 3, 2, 0, batchnorm)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        return torch.cat([self.conv3x3(x), self.maxpool(x)], 1)


# (name, kind, args) for every block after the stem, in order. Kept as data so
# the page's architecture table is generated from the same source as the model.
BLOCKS = [
    ("inception1", "inception", (32, 32)),
    ("inception2", "inception", (32, 48)),
    ("downsample1", "downsample", (80,)),
    ("inception3", "inception", (112, 48)),
    ("inception4", "inception", (96, 64)),
    ("inception5", "inception", (80, 80)),
    ("inception6", "inception", (48, 96)),
    ("downsample2", "downsample", (96,)),
    ("inception7", "inception", (176, 160)),
    ("inception8", "inception", (176, 160)),
]
STEM_CHANNELS = 96


class MiniGoogLeNet(nn.Module):
    def __init__(self, dropout=0.0, batchnorm=True, num_classes=10):
        super().__init__()
        self.conv1 = ConvModule(3, STEM_CHANNELS, 3, 1, 0, batchnorm)
        ch = STEM_CHANNELS
        for name, kind, args in BLOCKS:
            if kind == "inception":
                setattr(self, name, InceptionModule(ch, *args, batchnorm=batchnorm))
                ch = sum(args)
            else:
                setattr(self, name, DownsampleModule(ch, *args, batchnorm=batchnorm))
                ch = args[0] + ch  # conv branch + pooled input channels
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(ch, num_classes)

    def features(self, x):
        x = self.conv1(x)
        for name, _, _ in BLOCKS:
            x = getattr(self, name)(x)
        return self.global_avg_pool(x).flatten(1)

    def forward(self, x):
        return self.fc(self.dropout(self.features(x)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
