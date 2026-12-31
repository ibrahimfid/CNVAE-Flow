import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from arch.latent_flow.unet import ConditionEncoder, LatentUNet, ResBlock
from utils.const import MASK_NUM_CLASSES

LATENT_WIDTH = 16

class Stage(nn.Sequential):
    """Residual blocks at one resolution, the first one changing the number of channels."""

    def __init__(self, in_channels: int, out_channels: int, blocks: int=2):
        super().__init__(ResBlock(in_channels, out_channels), *(ResBlock(out_channels, out_channels) for _ in range(blocks - 1)))

def up(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2, mode="nearest")

class Head(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(nn.GroupNorm(8, in_channels), nn.SiLU(), nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))

class MaskCodec(nn.Module):
    """
    Autoencoder of masks, 4x128x128 to z_channelsx16x16 and back, trained with
    noise of standard deviation @noise on the normalised latents. The
    normalisation is estimated on the training masks by fit_stats.
    """

    def __init__(self, z_channels: int=4, channels: tuple[int, ...]=(32, 64, 128), width: int=256, noise: float=0.3):
        super().__init__()
        self.z_channels, self.noise = z_channels, noise

        down = [nn.Conv2d(MASK_NUM_CLASSES, channels[0], kernel_size=3, padding=1)]
        for c_in, c_out in zip(channels, (*channels[1:], width)):
            down += [Stage(c_in, c_in, 1), nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1)]
        self.encoder = nn.Sequential(*down, Stage(width, width), Head(width, z_channels))

        rise = [nn.Conv2d(z_channels, width, kernel_size=3, padding=1), Stage(width, width, 3)]
        for c_in, c_out in zip((width, *channels[:0:-1]), channels[::-1]):
            rise += [nn.Upsample(scale_factor=2, mode="nearest"), Stage(c_in, c_out, 1)]
        self.decoder = nn.Sequential(*rise, Head(channels[0], MASK_NUM_CLASSES))

        self.register_buffer("mean", torch.zeros(1, z_channels, 1, 1))
        self.register_buffer("std", torch.ones(1, z_channels, 1, 1))

    def encode(self, labels: torch.Tensor) -> torch.Tensor:
        """Normalised latents of label maps (N, W, W)."""
        onehot = F.one_hot(labels.long(), MASK_NUM_CLASSES).permute(0, 3, 1, 2).float()
        return (self.encoder(2 * onehot - 1) - self.mean) / self.std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z * self.std + self.mean)

    def loss(self, labels: torch.Tensor) -> torch.Tensor:
        z = self.encode(labels)
        # The noise follows the scale of the latents, not normalised during the training
        scale = z.detach().std((0, 2, 3), keepdim=True)
        return segmentation_loss(self.decode(z + self.noise * scale * torch.randn_like(z)), labels) + 1e-4 * z.square().mean()

    @torch.no_grad()
    def fit_stats(self, labels: torch.Tensor):
        assert (self.mean == 0).all() and (self.std == 1).all()
        z = torch.cat([self.encode(x).float() for x in labels.split(256)])
        self.mean.copy_(z.mean((0, 2, 3), keepdim=True))
        self.std.copy_(z.std((0, 2, 3), keepdim=True))

def segmentation_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy averaged over the pixels plus one minus the soft Dice of the batch, mean of RV, MYO and LV."""
    logits, labels = logits.float(), labels.long()
    probs = logits.softmax(1)[:, 1:]
    onehot = F.one_hot(labels, MASK_NUM_CLASSES).permute(0, 3, 1, 2)[:, 1:].float()
    overlap = 2 * (probs * onehot).sum((0, 2, 3)) + 1
    return F.cross_entropy(logits, labels) + 1 - (overlap / (probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1)).mean()

class FeatureNet(nn.Module):
    """
    U-Net encoder of the MRI slice from 128x128 to 4x4, with a decoder back to
    16x16. Returns the features at 16x16, computed once per slice whatever the
    number of samples and steps, and the skips at 32x32, 64x64 and 128x128.
    """

    def __init__(self, channels: tuple[int, ...]=(32, 64, 128, 256, 256, 256), blocks: tuple[int, ...]=(1, 1, 2, 2, 2, 2)):
        super().__init__()
        self.out_channels, self.skip_channels = channels[3], channels[2::-1]
        self.stem = nn.Conv2d(1, channels[0], kernel_size=3, padding=1)
        self.down = nn.ModuleList(Stage(c_in, c_out, n) for c_in, c_out, n in zip((channels[0], *channels), channels, blocks))
        self.rise = nn.ModuleList(Stage(c_in + c_out, c_out) for c_in, c_out in zip(channels[:3:-1], channels[-2:2:-1]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h, skips = self.stem(x), []
        for i, stage in enumerate(self.down):
            h = stage(F.avg_pool2d(h, 2) if i else h)
            skips.append(h)
        skips.pop()
        for stage in self.rise:
            h = stage(torch.cat([up(h), skips.pop()], 1))
        return h, skips

class SegUNet(nn.Module):
    """Direct segmentation with the FeatureNet of SegFlow and a decoder with skip connections: the control without latent space."""

    def __init__(self):
        super().__init__()
        self.features = FeatureNet()
        c = self.features.out_channels
        stages = []
        for skip in self.features.skip_channels:
            stages.append(Stage(c + skip, skip, 1))
            c = skip
        self.rise, self.head = nn.ModuleList(stages), Head(c, MASK_NUM_CLASSES)

    def forward(self, scans: torch.Tensor) -> torch.Tensor:
        h, skips = self.features(2 * scans - 1)
        for stage in self.rise:
            h = stage(torch.cat([up(h), skips.pop()], 1))
        return self.head(h)

    def loss(self, scans: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return segmentation_loss(self(scans), labels)

    def probs(self, scans: torch.Tensor, steps: int=1, samples: int=1, generator: torch.Generator | None=None) -> torch.Tensor:
        return self(scans).float().softmax(1)

class SegFlow(nn.Module):
    """
    Conditional generator of the latents of a frozen MaskCodec.

    objective="flow" is the rectified flow and objective="diffusion" the
    v-prediction with a cosine schedule of arch.latent_flow, with t = 0 for
    the noise and t = 1 for the latent. In both cases the output of the
    network gives an estimate of the clean latent at any t.

    The loss is the MSE of the velocity plus @decoded times the segmentation
    loss of the decoded estimate. A share @start of the batch is drawn at
    t = 0, where the estimate is the prediction in one step.

    encoder="small" is the condition encoder of LatentFlow.
    """

    def __init__(self, codec: MaskCodec, objective: str="flow", encoder: str="unet", decoded: float=1.0, start: float=0.5):
        super().__init__()
        assert objective in ("flow", "diffusion") and encoder in ("unet", "small")
        self.codec = codec.requires_grad_(False)
        self.objective, self.decoded, self.start = objective, decoded, start
        self.features = FeatureNet() if encoder == "unet" else ConditionEncoder([32, 64, 64])
        cond = self.features.out_channels if encoder == "unet" else 64
        self.head = LatentUNet(codec.z_channels, cond, [128, 192, 256] if encoder == "unet" else [64, 128, 256])

    def condition(self, scans: torch.Tensor) -> torch.Tensor:
        h = self.features(2 * scans - 1)
        return h[0] if isinstance(h, tuple) else h

    def path(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Weights of the noise and of the latent in x_t."""
        if self.objective == "flow":
            return 1 - t, t
        return torch.cos(0.5 * math.pi * t), torch.sin(0.5 * math.pi * t)

    def estimate(self, x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Noise and clean latent implied by the output @v of the network at x_t."""
        a, b = self.path(t)
        if self.objective == "flow":
            return x_t - b * v, x_t + a * v
        return a * x_t - b * v, b * x_t + a * v

    def loss(self, scans: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x1 = self.codec.encode(labels).float()
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), device=x1.device)
        t = torch.where(torch.rand_like(t) < self.start, 0, t)
        t_ = t[:, None, None, None]
        a, b = self.path(t_)
        x_t = a * x0 + b * x1
        target = x1 - x0 if self.objective == "flow" else a * x1 - b * x0

        v = self.head(self.condition(scans), x_t, t).float()
        loss = F.mse_loss(v, target)
        if self.decoded > 0:
            loss = loss + self.decoded * segmentation_loss(self.codec.decode(self.estimate(x_t, v, t_)[1]), labels)
        return loss

    def sample(self, scans: torch.Tensor, steps: int=1, samples: int=1, generator: torch.Generator | None=None) -> torch.Tensor:
        """
        Normalised latents (N * @samples, ...) after @steps network evaluations.
        @generator is a CPU generator for the initial noise.
        """
        cond = self.condition(scans).repeat_interleave(samples, 0)
        x = torch.randn(len(cond), self.codec.z_channels, LATENT_WIDTH, LATENT_WIDTH, generator=generator).to(scans.device)
        times = torch.linspace(0, 1, steps + 1, device=scans.device)
        for t, after in zip(times, times[1:]):
            x0, x1 = self.estimate(x, self.head(cond, x, t.expand(len(x))).float(), t)
            a, b = self.path(after)
            x = a * x0 + b * x1
        return x

    def probs(self, scans: torch.Tensor, steps: int=1, samples: int=1, generator: torch.Generator | None=None) -> torch.Tensor:
        """Mean over the samples of the softmax probabilities (N, 4, W, W)."""
        p = self.codec.decode(self.sample(scans, steps, samples, generator)).float().softmax(1)
        return p.view(len(scans), samples, *p.shape[1:]).mean(1)

def build(hparams: dict) -> nn.Module:
    """Model from the arguments saved in a checkpoint."""
    kind = hparams["kind"]
    if kind == "codec":
        return MaskCodec(noise=hparams["noise"])
    if kind == "unet":
        return SegUNet()
    return SegFlow(MaskCodec(noise=hparams["noise"]), kind, hparams["encoder"], hparams["decoded"], hparams["start"])

def load(path: str, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build(checkpoint["hparams"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
