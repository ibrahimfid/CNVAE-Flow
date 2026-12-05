import torch
import torch.nn as nn

from arch.nvae.encoder import EncoderResidualCell

class Decoder(nn.Module):
    """
    Mask autoencoder decoder, mirror of Encoder.

    Maps a latent of shape z_channelsx16x16 to class logits of shape
    out_channelsx128x128.
    """

    def __init__(
        self,
        out_channels: int=4,
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
    ):
        super().__init__()

        channels = channels[::-1]
        modules = [nn.Conv2d(z_channels, channels[0], kernel_size=3, padding=1)]

        for c_in, c_out in zip(channels[:1] + channels, channels):
            modules.append(EncoderResidualCell(c_in))
            modules.append(nn.Upsample(scale_factor=2, mode="nearest"))
            modules.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False))

        # Same head as the conditional coder in CNVAE
        modules.append(nn.ELU())
        modules.append(nn.Conv2d(channels[-1], out_channels, kernel_size=3, padding=1))

        self.net = nn.Sequential(*modules)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
