import copy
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

class LatentConditionEncoder(nn.Module):
    """
    Maps a normalised Stable Diffusion latent of the MRI slice, of shape
    in_channelsx16x16, to channelsx16x16 features.
    """

    def __init__(self, in_channels: int=4, channels: int=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            ResBlock(channels, channels),
            ResBlock(channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class LatentUNet(nn.Module):
    """
    U-Net on z_channelsx16x16 latents, one residual block per level, with
    average-pooling down and nearest upsampling to 16 / 2^(len(channels) - 1).

    With @flow (flow and diffusion objectives), the input is the noisy latent
    x_t concatenated with the condition features, if any (cond_channels > 0),
    and t enters every block through a sinusoidal embedding. Without, the
    input is the condition features alone and there is no time embedding.

    @control, from ControlBranch, holds one residual per down block and one
    for the middle block, added to the skip connections and to the output of
    the middle block.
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
        control: list[torch.Tensor] | None=None,
    ) -> torch.Tensor:
        if self.flow:
            h = self.stem(x_t if cond is None else torch.cat([x_t, cond], dim=1))
            emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        else:
            h = self.stem(cond)
            emb = None

        skips = []
        for i, block in enumerate(self.down):
            if i > 0:
                h = F.avg_pool2d(h, 2)
            h = block(h, emb)
            skips.append(h if control is None else h + control[i])

        h = self.mid(h, emb)
        if control is not None:
            h = h + control[-1]

        for i, block in enumerate(self.up):
            if i > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = block(torch.cat([h, skips.pop()], dim=1), emb)

        return self.out(F.silu(self.norm(h)))

def zero_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv

class ControlBranch(nn.Module):
    """
    ControlNet (Zhang et al., 2023) for a LatentUNet without condition: a
    trainable copy of its time embedding, stem, down blocks and middle block.
    The condition features are added to the output of the stem, and each
    block output gives a residual for the locked U-Net, both through
    zero-initialised 1x1 convolutions, so that the locked U-Net is unchanged
    at initialisation.
    """

    def __init__(self, unet: LatentUNet, cond_channels: int):
        super().__init__()

        assert unet.flow
        self.time_dim = unet.time_dim
        self.time_mlp = copy.deepcopy(unet.time_mlp)
        self.stem = copy.deepcopy(unet.stem)
        self.down = copy.deepcopy(unet.down)
        self.mid = copy.deepcopy(unet.mid)

        self.hint = zero_conv(cond_channels, unet.stem.out_channels)
        self.zero = nn.ModuleList([
            zero_conv(block.conv2.out_channels, block.conv2.out_channels)
            for block in list(self.down) + [self.mid]
        ])

    def copy_from(self, unet: LatentUNet):
        for name in ("time_mlp", "stem", "down", "mid"):
            getattr(self, name).load_state_dict(getattr(unet, name).state_dict())

    def forward(self, cond: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> list[torch.Tensor]:
        emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        h = self.stem(x_t) + self.hint(cond)

        out = []
        for i, block in enumerate(self.down):
            if i > 0:
                h = F.avg_pool2d(h, 2)
            h = block(h, emb)
            out.append(self.zero[i](h))

        out.append(self.zero[-1](self.mid(h, emb)))
        return out
