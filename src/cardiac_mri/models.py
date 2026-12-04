"""Segmentation networks. All return logits [B, 4, H, W].

* ``unet``        - Ronneberger et al. U-Net with batch norm (baseline)
* ``res_unet``    - residual encoder/decoder blocks, dropout and a dilated bottleneck
* ``resnet_unet`` - U-Net decoder on an ImageNet-pretrained ResNet-34 encoder (transfer learning)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class UNet(nn.Module):
    block = DoubleConv

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
        dilated_bottleneck: bool = False,
    ) -> None:
        super().__init__()
        widths = [base * 2**i for i in range(depth)]
        self.encoders = nn.ModuleList()
        prev = in_channels
        for w in widths:
            self.encoders.append(self.block(prev, w))
            prev = w
        bott = prev * 2
        if dilated_bottleneck:
            self.bottleneck = nn.Sequential(
                nn.Conv2d(prev, bott, 3, padding=2, dilation=2, bias=False),
                nn.BatchNorm2d(bott),
                nn.ReLU(True),
                nn.Dropout2d(dropout) if dropout else nn.Identity(),
                nn.Conv2d(bott, bott, 3, padding=4, dilation=4, bias=False),
                nn.BatchNorm2d(bott),
                nn.ReLU(True),
            )
        else:
            self.bottleneck = self.block(prev, bott, dropout)
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        prev = bott
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(prev, w, 2, stride=2))
            self.decoders.append(self.block(2 * w, w))
            prev = w
        self.head = nn.Conv2d(prev, num_classes, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = dec(torch.cat([up(x), skip], 1))
        return self.head(x)


class ResUNet(UNet):
    block = ResBlock

    def __init__(
        self, in_channels: int = 1, num_classes: int = 4, base: int = 32, depth: int = 4, dropout: float = 0.1
    ) -> None:
        super().__init__(in_channels, num_classes, base, depth, dropout, dilated_bottleneck=True)


class ResNetUNet(nn.Module):
    """U-Net whose encoder is torchvision's ResNet-34 (optionally ImageNet-pretrained)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 4, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        enc = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.in_channels = in_channels
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # /2, 64
        self.pool = enc.maxpool  # /4
        self.layers = nn.ModuleList([enc.layer1, enc.layer2, enc.layer3, enc.layer4])  # 64,128,256,512 @ /4../32
        self.dec4 = self._up(512, 256, 256)
        self.dec3 = self._up(256, 128, 128)
        self.dec2 = self._up(128, 64, 64)
        self.dec1 = self._up(64, 64, 64)
        self.dec0 = self._up(64, 0, 32)
        self.head = nn.Conv2d(32, num_classes, 1)

    @staticmethod
    def _up(in_c, skip_c, out_c):
        return nn.ModuleDict(
            {"up": nn.ConvTranspose2d(in_c, in_c, 2, stride=2), "conv": DoubleConv(in_c + skip_c, out_c)}
        )

    @staticmethod
    def _decode(block, x, skip=None):
        x = block["up"](x)
        return block["conv"](torch.cat([x, skip], 1) if skip is not None else x)

    def forward(self, x):
        # Inputs are z-scored grayscale (roughly ImageNet-normalised scale); copy to 3 channels.
        x = x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x
        s0 = self.stem(x)  # /2
        s1 = self.layers[0](self.pool(s0))  # /4
        s2 = self.layers[1](s1)  # /8
        s3 = self.layers[2](s2)  # /16
        s4 = self.layers[3](s3)  # /32
        d = self._decode(self.dec4, s4, s3)
        d = self._decode(self.dec3, d, s2)
        d = self._decode(self.dec2, d, s1)
        d = self._decode(self.dec1, d, s0)
        d = self._decode(self.dec0, d)
        return self.head(d)


def build_model(name: str, **kwargs) -> nn.Module:
    models = {"unet": UNet, "res_unet": ResUNet, "resnet_unet": ResNetUNet}
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from {sorted(models)}")
    return models[name](**kwargs)
