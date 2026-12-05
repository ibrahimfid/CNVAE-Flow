import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    # Sinusoidal embedding (Vaswani et al., 2017) of t in [0, 1] scaled to [0, 1000]
    freqs = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    args = 1000 * t[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)

class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, emb_dim: int | None=None):
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb = nn.Linear(emb_dim, out_channels) if emb_dim else None
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None=None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class ConditionEncoder(nn.Module):
    """
    Maps an MRI slice in [-1, 1] of shape 1x128x128 to channels[-1]x16x16
    features, with one stride-2 convolution per entry of @channels.
    """

    def __init__(self, channels: list[int]=[32, 64, 64]):
        super().__init__()

        modules = [nn.Conv2d(1, channels[0], kernel_size=3, padding=1)]

        for c_in, c_out in zip(channels, channels[1:] + channels[-1:]):
            modules.append(nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1))
            modules.append(ResBlock(c_out, c_out))

        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class LatentUNet(nn.Module):
    """
    U-Net on z_channelsx16x16 latents, one residual block per level, with
    average-pooling down and nearest upsampling to 16 / 2^(len(channels) - 1).

    With @flow, the input is the noisy latent x_t concatenated with the
    condition features, and t enters every block through a sinusoidal
    embedding. Without, the input is the condition features alone and there is
    no time embedding.
    """

    def __init__(
        self,
        z_channels: int=4,
        cond_channels: int=64,
        channels: list[int]=[64, 128, 256],
        flow: bool=True,
    ):
        super().__init__()

        self.flow = flow
        self.time_dim = channels[0]
        emb_dim = 4 * channels[0] if flow else None

        if flow:
            self.time_mlp = nn.Sequential(
                nn.Linear(self.time_dim, emb_dim),
                nn.SiLU(),
                nn.Linear(emb_dim, emb_dim),
            )

        self.stem = nn.Conv2d(cond_channels + (z_channels if flow else 0), channels[0], kernel_size=3, padding=1)

        self.down = nn.ModuleList()
        for c_in, c_out in zip(channels[:1] + channels[:-1], channels):
            self.down.append(ResBlock(c_in, c_out, emb_dim))

        self.mid = ResBlock(channels[-1], channels[-1], emb_dim)

        self.up = nn.ModuleList()
        c_in = channels[-1]
        for c in reversed(channels):
            self.up.append(ResBlock(c_in + c, c, emb_dim))
            c_in = c

        self.norm = nn.GroupNorm(8, channels[0])
        self.out = nn.Conv2d(channels[0], z_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        cond: torch.Tensor,
        x_t: torch.Tensor | None=None,
        t: torch.Tensor | None=None,
    ) -> torch.Tensor:
        if self.flow:
            h = self.stem(torch.cat([x_t, cond], dim=1))
            emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        else:
            h = self.stem(cond)
            emb = None

        skips = []
        for i, block in enumerate(self.down):
            if i > 0:
                h = F.avg_pool2d(h, 2)
            h = block(h, emb)
            skips.append(h)

        h = self.mid(h, emb)

        for i, block in enumerate(self.up):
            if i > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = block(torch.cat([h, skips.pop()], dim=1), emb)

        return self.out(F.silu(self.norm(h)))
