# The layers of this file come from MLLA (https://github.com/LeapLabTHU/MLLA).
# Copyright (c) 2024 LeapLabTHU, Dongchen Han
"""Convolutional layers around the stages: the stem and the downsampling between two stages."""

import torch.nn as nn


class ConvLayer(nn.Module):
    """Convolution, then an optional norm and an optional activation, [B, C, H, W] -> same form."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=0,
        groups=1,
        bias=True,
        norm=nn.BatchNorm2d,
        act=nn.ReLU,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=bias
        )
        self.norm = norm(out_channels) if norm else None
        self.act = act() if act else None

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class Stem(nn.Module):
    """Overlapping embedding of the patches of 4 x 4 pixels, [B, 3, 4H, 4W] -> [B, H, W, C]."""

    def __init__(self, in_channels, dim):
        super().__init__()
        half = dim // 2
        self.conv1 = ConvLayer(in_channels, half, stride=2, padding=1, bias=False)
        self.conv2 = nn.Sequential(
            ConvLayer(half, half, padding=1, bias=False),
            ConvLayer(half, half, padding=1, bias=False, act=None),
        )
        self.conv3 = nn.Sequential(
            ConvLayer(half, dim * 4, stride=2, padding=1, bias=False),
            ConvLayer(dim * 4, dim, kernel_size=1, bias=False, act=None),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x) + x
        return self.conv3(x).permute(0, 2, 3, 1)


class Downsampling(nn.Module):
    """Half the resolution and twice the channels, [B, H, W, C] -> [B, H / 2, W / 2, 2C]."""

    def __init__(self, dim, ratio=4):
        super().__init__()
        out_dim = 2 * dim
        hidden = out_dim * ratio
        self.conv = nn.Sequential(
            ConvLayer(dim, hidden, kernel_size=1, norm=None),
            ConvLayer(hidden, hidden, stride=2, padding=1, groups=hidden, norm=None),
            ConvLayer(hidden, out_dim, kernel_size=1, act=None),
        )

    def forward(self, x):
        return self.conv(x.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
