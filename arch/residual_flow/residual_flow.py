import torch
import torch.nn as nn

from arch.context_flow.data import CONTEXT_CHANNELS
from arch.latent_flow.latent_flow import LatentFlow
from arch.latent_flow.unet import LatentUNet

class ResidualFlow(LatentFlow):
    """
    Rectified flow of LatentFlow from a regressed latent instead of noise:
    x0 = z_reg + sigma * eps with eps ~ N(0, I). The network is conditioned on
    the features of the MRI slice concatenated with z_reg. The scans of
    LatentFlow are pairs (scan, z_reg) here, both in normalised units.

    With @context, the scan has the channels of arch/context_flow.
    """

    def __init__(
        self,
        sigma: float,
        context: bool=False,
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
        cond_channels: list[int]=[32, 64, 64],
        lr: float=2e-4,
        max_epochs: int=100,
    ):
        super().__init__("flow", z_channels, channels, cond_channels, lr, max_epochs)

        if context:
            self.encoder.net[0] = nn.Conv2d(CONTEXT_CHANNELS, cond_channels[0], kernel_size=3, padding=1)
        self.unet = LatentUNet(z_channels, cond_channels[-1] + z_channels, channels)

    def condition(self, scans: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        scan, z_reg = scans
        return torch.cat([super().condition(scan), z_reg], dim=1)

    def source(self, scans: tuple[torch.Tensor, torch.Tensor], noise: torch.Tensor) -> torch.Tensor:
        return scans[1] + self.hparams.sigma * noise

    @torch.no_grad()
    def sample(
        self,
        scans: tuple[torch.Tensor, torch.Tensor],
        steps: int=20,
        generator: torch.Generator | None=None,
    ) -> torch.Tensor:
        """As LatentFlow.sample, with the noise drawn in the same order."""
        z_reg = scans[1]
        cond = self.condition(scans)
        x = self.source(scans, torch.randn(z_reg.shape, generator=generator).to(z_reg.device))
        for i in range(steps):
            t = torch.full((z_reg.shape[0],), i / steps, device=z_reg.device)
            x = x + self.velocity(cond, x, t) / steps
        return x
