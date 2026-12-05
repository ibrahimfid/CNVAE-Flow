import torch
import torch.nn as nn

from arch.nvae.encoder import EncoderResidualCell

class Encoder(nn.Module):
    """
    Mask autoencoder encoder.

    Maps a mask in [-1, 1] of shape in_channelsx128x128 to the mean and log
    variance of a diagonal Gaussian, each z_channelsx16x16.
    """

    def __init__(
        self,
        in_channels: int=4,
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
    ):
        super().__init__()

        modules = [nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)]

        for c_in, c_out in zip(channels, channels[1:] + channels[-1:]):
            modules.append(nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False))
            modules.append(EncoderResidualCell(c_out))

        modules.append(nn.ELU())
        modules.append(nn.Conv2d(channels[-1], 2 * z_channels, kernel_size=1))

        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = torch.chunk(self.net(x), 2, dim=1)
        return mu, logvar
