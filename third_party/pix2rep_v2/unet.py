# 2D U-Net backbone of Pix2Rep-v2 (pixel-level self-supervised representations
# of cardiac MRI).
#
# Copied from https://github.com/BioMedTP/pix2rep-v2, files
# pix2repv2/models/unet.py and pix2repv2/models/layers.py at commit
# 9cdd2151a6e3754767e641614c9d50cf8ad3167a, under the Apache License 2.0 (see
# LICENSE in this directory). Changes: only UNet, its blocks and
# get_norm_layer are kept, in one file; the 3D variants are removed.
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_norm_layer(norm_type: str, num_channels: int, ndim: int = 2) -> nn.Module:
    if norm_type == "batch":
        if ndim == 3:
            return nn.BatchNorm3d(num_channels)
        else:
            return nn.BatchNorm2d(num_channels)
    elif norm_type == "group":
        return nn.GroupNorm(num_groups=32, num_channels=num_channels)
    elif norm_type == "instance":
        if ndim == 3:
            return nn.InstanceNorm3d(num_channels, affine=True)
        else:
            return nn.InstanceNorm2d(num_channels, affine=True)
    elif norm_type == "none":
        return nn.Identity()
    else:
        raise ValueError(f"Unknown norm type: {norm_type}")


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels_repr: int | None,
        init_filters: int = 64,
        norm: str = "batch",
        bilinear: bool = False,
    ):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.norm = norm
        self.bilinear = bilinear
        # Attribute to know the number of output channels of the deep representation
        # to be used in the projection head
        if out_channels_repr is None:
            self.n_feature_maps = init_filters
        else:
            self.n_feature_maps = out_channels_repr

        self.inc = DoubleConv(in_channels, init_filters, norm)
        self.down1 = Down(init_filters, init_filters * 2, norm)
        self.down2 = Down(init_filters * 2, init_filters * 4, norm)
        self.down3 = Down(init_filters * 4, init_filters * 8, norm)
        self.down4 = Down(init_filters * 8, init_filters * 16, norm)
        factor = 2 if bilinear else 1
        self.down5 = Down(init_filters * 16, init_filters * 32 // factor, norm)
        self.up1 = Up(init_filters * 32, init_filters * 16 // factor, norm, bilinear)
        self.up2 = Up(init_filters * 16, init_filters * 8 // factor, norm, bilinear)
        self.up3 = Up(init_filters * 8, init_filters * 4 // factor, norm, bilinear)
        self.up4 = Up(init_filters * 4, init_filters * 2 // factor, norm, bilinear)
        if out_channels_repr is not None:
            self.up5 = Up(init_filters * 2, out_channels_repr, norm, bilinear)
        else:
            # Default U-Net behavior: output same number of channels as first layer
            self.up5 = Up(init_filters * 2, init_filters, norm, bilinear)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.down5(x5)
        x = self.up1(x6, x5)
        x = self.up2(x, x4)
        x = self.up3(x, x3)
        x = self.up4(x, x2)
        x = self.up5(x, x1)
        return x


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm: str, ndim: int = 2):
        super().__init__()
        # store the convolution and RELU layers
        if ndim == 2:
            conv = nn.Conv2d
        elif ndim == 3:
            conv = nn.Conv3d
        else:
            raise ValueError(f"ndim must be 2 or 3, got {ndim}")

        self.double_conv = nn.Sequential(
            conv(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            # Conv2d_WS(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            get_norm_layer(norm, out_channels, ndim),
            nn.ReLU(inplace=True),
            conv(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            # Conv2d_WS(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            get_norm_layer(norm, out_channels, ndim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str,
        maxpool_kernel_size: int | tuple[int] = 2,
        ndim: int = 2,
    ):
        super().__init__()
        if ndim == 2:
            maxpool = nn.MaxPool2d
        elif ndim == 3:
            maxpool = nn.MaxPool3d
        else:
            raise ValueError(f"ndim must be 2 or 3, got {ndim}")

        self.maxpool_conv = nn.Sequential(
            maxpool(kernel_size=maxpool_kernel_size),
            DoubleConv(in_channels, out_channels, norm, ndim),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str,
        bilinear: bool = True,
        ndim: int = 2,
    ):
        super().__init__()
        self.ndim = ndim

        if self.ndim == 2:
            convtranspose = nn.ConvTranspose2d
            up_mode = "bilinear"
        elif self.ndim == 3:
            convtranspose = nn.ConvTranspose3d
            up_mode = "trilinear"
        else:
            raise ValueError(f"ndim must be 2 or 3, got {self.ndim}")

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode=up_mode, align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, norm, self.ndim)
        else:
            self.up = convtranspose(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2,
            )
            self.conv = DoubleConv(in_channels, out_channels, norm, self.ndim)

    def forward(self, x1, x2):
        # input is (1, C, H, W)
        x1 = self.up(x1)
        if self.ndim == 2:
            diffY = x2.shape[2] - x1.shape[2]
            diffX = x2.shape[3] - x1.shape[3]
            x1 = F.pad(
                x1,
                [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2],
            )

        else:  # 3D
            diffZ = x2.shape[2] - x1.shape[2]
            diffY = x2.shape[3] - x1.shape[3]
            diffX = x2.shape[4] - x1.shape[4]

            x1 = F.pad(
                x1,
                [
                    diffX // 2,
                    diffX - diffX // 2,
                    diffY // 2,
                    diffY - diffY // 2,
                    diffZ // 2,
                    diffZ - diffZ // 2,
                ],
            )

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)
