import torch.nn as nn

from arch.context_flow.data import CONTEXT_CHANNELS
from arch.latent_flow.latent_flow import LatentFlow

class ContextFlow(LatentFlow):
    """
    Rectified flow of LatentFlow conditioned on the pixels of the slice, its
    two neighbours and the phase. Only the first convolution of the encoder
    differs; the scans have the CONTEXT_CHANNELS channels of add_context.
    """

    def __init__(
        self,
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
        cond_channels: list[int]=[32, 64, 64],
        lr: float=2e-4,
        max_epochs: int=100,
    ):
        super().__init__("flow", z_channels, channels, cond_channels, lr, max_epochs)

        self.encoder.net[0] = nn.Conv2d(CONTEXT_CHANNELS, cond_channels[0], kernel_size=3, padding=1)
