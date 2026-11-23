from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class DownBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool3d(kernel_size=2),
            ConvBlock3D(in_channels, out_channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class UpBlock3D(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.block = ConvBlock3D(out_channels + skip_channels, out_channels)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        inputs = F.interpolate(
            inputs,
            size=skip.shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        inputs = self.reduce(inputs)
        return self.block(torch.cat([skip, inputs], dim=1))


class UNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 24,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        self.depth = int(depth)

        channels = [base_channels * (2**level) for level in range(depth + 1)]
        channels = [min(channel, 384) for channel in channels]

        self.stem = ConvBlock3D(in_channels, channels[0])
        self.down_blocks = nn.ModuleList(
            [
                DownBlock3D(channels[level], channels[level + 1])
                for level in range(depth)
            ]
        )
        self.up_blocks = nn.ModuleList(
            [
                UpBlock3D(
                    channels[level + 1],
                    channels[level],
                    channels[level],
                )
                for level in reversed(range(depth))
            ]
        )
        self.head = nn.Conv3d(channels[0], out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        skips = []
        features = self.stem(inputs)
        skips.append(features)
        for down in self.down_blocks:
            features = down(features)
            skips.append(features)

        features = skips[-1]
        for level, up in enumerate(self.up_blocks):
            skip = skips[-2 - level]
            features = up(features, skip)
        return self.head(features)


class ConvBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class UNet2D(nn.Module):
    """2D U-Net for 2.5D training: ``in_channels`` = number of stacked slices."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        self.depth = int(depth)
        channels = [min(base_channels * (2**level), 384) for level in range(depth + 1)]

        self.stem = ConvBlock2D(in_channels, channels[0])
        self.down_blocks = nn.ModuleList(
            [
                nn.Sequential(nn.MaxPool2d(2), ConvBlock2D(channels[i], channels[i + 1]))
                for i in range(depth)
            ]
        )
        self.up_blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "reduce": nn.Conv2d(channels[i + 1], channels[i], kernel_size=1),
                        "block": ConvBlock2D(channels[i] * 2, channels[i]),
                    }
                )
                for i in reversed(range(depth))
            ]
        )
        self.head = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        skips = [self.stem(inputs)]
        features = skips[0]
        for down in self.down_blocks:
            features = down(features)
            skips.append(features)

        features = skips[-1]
        for level, up in enumerate(self.up_blocks):
            skip = skips[-2 - level]
            features = F.interpolate(
                features, size=skip.shape[2:], mode="bilinear", align_corners=False
            )
            features = up["reduce"](features)
            features = up["block"](torch.cat([skip, features], dim=1))
        return self.head(features)


def build_model(config: dict) -> nn.Module:
    arch = str(config.get("arch", "unet3d")).lower()
    if arch in ("unet3d", "3d"):
        return UNet3D(
            in_channels=int(config.get("in_channels", 1)),
            out_channels=int(config.get("out_channels", 1)),
            base_channels=int(config.get("base_channels", 24)),
            depth=int(config.get("depth", 4)),
        )
    if arch in ("unet2d", "2d", "2.5d", "2p5d"):
        return UNet2D(
            in_channels=int(config.get("in_channels", 3)),
            out_channels=int(config.get("out_channels", 1)),
            base_channels=int(config.get("base_channels", 32)),
            depth=int(config.get("depth", 4)),
        )
    raise ValueError(f"unknown architecture {arch!r}; use unet3d or unet2d")
