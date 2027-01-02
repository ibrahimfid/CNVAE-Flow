import torch
import torch.nn as nn
import torch.nn.functional as F

from arch.cnvae.cnvae import CNVAE
from arch.cnvae.decoder import DecoderCombinerCell
from arch.nvae.distribution import Normal
from arch.nvae.encoder import EncoderCombinerCell, ExtendedEncoderCombinerCell
from arch.seg_cnvae.spectral import JointSpectralNorm
from arch.seg_flow.model import FeatureNet, Head, segmentation_loss, up
from utils.const import CARDIAC_WIDTH, MASK_NUM_CLASSES

PIXELS = CARDIAC_WIDTH ** 2
# Latent groups of the baseline at 16x16, 8x8 and 4x4
GROUPS = [4, 2, 1]

class ImagePyramid(FeatureNet):
    """FeatureNet of arch.seg_flow, @narrow times thinner, with outputs of @out_channels channels at 16x16, 8x8 and 4x4."""

    def __init__(self, out_channels: tuple[int, int, int], narrow: int=1):
        super().__init__(tuple(c // narrow for c in (32, 64, 128, 256, 256, 256)))
        # The three resolutions have the same number of channels in FeatureNet
        self.heads = nn.ModuleList(Head(self.out_channels, c) for c in out_channels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, skips = self.stem(x), []
        for i, stage in enumerate(self.down):
            h = stage(F.avg_pool2d(h, 2) if i else h)
            skips.append(h)
        maps = [skips.pop()]
        for stage in self.rise:
            maps.append(stage(torch.cat([up(maps[-1]), skips.pop()], 1)))
        return [head(h) for head, h in zip(self.heads, maps[::-1])]

def balanced(kl: torch.Tensor, gamma: float) -> torch.Tensor:
    """Sum over the groups of the KL (N, G), with the warm-up weight @gamma and the balance of NVAE during the warm-up."""
    if gamma < 1:
        weight = kl.detach().abs().mean(0) + 0.01
        kl = kl * weight / weight.mean()
    return gamma * kl.mean(0).sum()

class Scaled(nn.Module):
    """
    @conv times a learned number that starts at @gain. With @log, its
    logarithm is learned, so that it cannot reach 0, where @conv would no
    longer learn.
    """

    def __init__(self, conv: nn.Module, gain: float, log: bool=False):
        super().__init__()
        gain = torch.tensor(float(gain))
        self.conv, self.log, self.gain = conv, log, nn.Parameter(gain.log() if log else gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.gain.exp() if self.log else self.gain) * self.conv(x)

class SegCNVAE(nn.Module):
    """
    CNVAE of the baseline (same decoder, latent groups and mask encoder) with
    changes that can be switched on one by one.

    @prior is the weight of the segmentation loss of the masks decoded from
    the means of the conditional prior. This is the path used at test time,
    which the ELBO never trains as a whole: its decoder only sees latents
    drawn from the posterior, which knows the reference mask.

    @steer=True gives the gradient of this loss to the image side only (image
    encoder and its projections). The decoder is then trained by the ELBO
    alone, on latents of real masks, and the image learns to drive it.
    Otherwise the decoder can learn a second code for the test-time path.
    The decoder must have learned the masks first: driven from the first
    step, the latents of the image leave the range of Normal and no longer
    learn.

    @mixed=True replaces half of the slices of the test-time path: each of
    their latent groups comes from the posterior or from the prior, at
    random. The latents of the mask and of the image must then work together
    in the decoder, which excludes two separate codes, and the prior is also
    trained after groups of its own.

    @net is a trained CNVAE of the baseline whose weights are taken.

    @posterior=False removes the mask encoder and the ELBO. The network is
    then a deterministic one, trained on the test-time path only.

    @encoder="small" is the image encoder of the baseline, "unet" the
    multi-scale one of arch.seg_flow and "light" the same with half of the
    channels. @channels is the width of the decoder at 128x128 (4 in the
    baseline).

    @gain multiplies the outputs of the layers that give the means and log
    sigmas of the latents by a learned number that starts at this value.
    These layers cannot start near zero, because of the spectral
    normalisation: in the baseline (None) the first means reach 50 and the
    first KL 1e7. With a small gain all the distributions start near N(0, 1).
    @log_gain learns the logarithm of these numbers.
    """

    def __init__(self, encoder: str="unet", channels: int=4, prior: float=1.0, posterior: bool=True, beta: float=3.0, steer: bool=False, mixed: bool=False, net: CNVAE | None=None, gain: float | None=None, log_gain: bool=False):
        super().__init__()
        assert encoder in ("small", "light", "unet") and (posterior or prior > 0) and not ((steer or mixed) and not (posterior and prior > 0))
        net = net or CNVAE(initial_channels=channels, num_groups_per_layer=GROUPS, spectral_norm=True)
        assert net.hparams.initial_channels == channels and net.hparams.num_groups_per_layer == GROUPS
        self.prior, self.beta, self.steer, self.mixed = prior, beta, steer, mixed
        self.decoder, self.coder = net.decoder, net.conditional_coder

        image = net.get_image_encoder()
        self.combiners = nn.ModuleList(cell for cell in image.tower if isinstance(cell, EncoderCombinerCell))
        self.samplers = image.samplers
        if encoder == "small":
            self.stem, self.image = net.get_image_stem(), image
        else:
            self.stem, self.image = None, ImagePyramid(tuple(8 * channels * 2 ** i for i in range(3)), narrow=2 if encoder == "light" else 1)
        self.mask_stem, self.mask = (net.get_mask_stem(), net.get_mask_encoder()) if posterior else (None, None)
        if not posterior:
            del self.decoder.top_combiner_cell, self.decoder.top_sampler

        # The weights of one JointSpectralNorm share parameters, so the image side has its own with @steer
        side = {m for part in self.image_side() for m in part.modules()} if steer else set()
        convs = [m for m in self.modules() if hasattr(m, "parametrizations")]
        self.norm = JointSpectralNorm([m for m in convs if m not in side])
        self.image_norm = JointSpectralNorm([m for m in convs if m in side]) if steer else None
        if gain is not None:
            for samplers in (self.samplers, self.decoder.samplers, *([self.mask.samplers] if posterior else [])):
                for i, conv in enumerate(samplers):
                    samplers[i] = Scaled(conv, gain, log_gain)
            if posterior:
                self.decoder.top_sampler = Scaled(self.decoder.top_sampler, gain, log_gain)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                # A counter on the GPU, without use when the momentum is fixed
                m.num_batches_tracked = None

    def image_side(self) -> list[nn.Module]:
        return [m for m in (self.stem, self.image, self.combiners, self.samplers) if m is not None]

    def write_weights(self):
        self.norm.write()
        if self.image_norm is not None:
            self.image_norm.write()

    def freeze_mask_side(self):
        """Keeps the decoder and the mask encoder as they are, weights and statistics. Needs @steer."""
        assert self.steer
        side = {id(m) for part in (*self.image_side(), self.image_norm) for m in part.modules()}
        for m in self.modules():
            if id(m) not in side and m is not self:
                m.eval()
                for p in m.parameters(recurse=False):
                    p.requires_grad_(False)

    def encode_image(self, scans: torch.Tensor) -> list[torch.Tensor]:
        """Features of the 7 latent groups, from the coarsest to the finest."""
        x = 2 * scans - 1
        if self.stem is not None:
            top, xs, _ = self.image(self.stem(x))
            return [top, *xs[::-1]]
        h16, h8, h4 = self.image(x)
        return [h4, *[h8] * GROUPS[1], *[h16] * GROUPS[0]]

    def encode_mask(self, labels: torch.Tensor) -> list[torch.Tensor]:
        onehot = F.one_hot(labels.long(), MASK_NUM_CLASSES).permute(0, 3, 1, 2).float()
        top, ys, _ = self.mask(self.mask_stem(2 * onehot - 1))
        return [top, *ys[::-1]]

    def decode(self, xs: list[torch.Tensor], ys: list[torch.Tensor] | None=None, sample: bool=False, use: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """
        Logits, KL of the posterior to the conditional prior and KL of the
        conditional prior to the unconditional one, both (N, 7).

        With @ys, the first len(ys[0]) elements of the batch receive a sample
        of the posterior, in the groups where @use (len(ys[0]), 7) is true if
        it is given. The others receive the mean of the conditional prior, or
        a sample of it with @sample. All the paths are in one batch,
        so that the batch normalisation sees the same mixture everywhere.
        """
        n = 0 if ys is None else len(ys[0])
        d, kls_q, kls_p, i = self.decoder, [], [], 0
        split = lambda t: torch.chunk(t.float(), 2, dim=1)
        combiners = None if ys is None else [c for c in self.mask.tower if isinstance(c, ExtendedEncoderCombinerCell)][::-1]
        h = d.top_prior.unsqueeze(0).expand(len(xs[0]), -1, -1, -1)
        for cell in d.tower:
            if not isinstance(cell, DecoderCombinerCell):
                h = cell(h)
                continue
            if i == 0:
                mu, logsig = split(self.samplers[-1](xs[0]))
                base = Normal(torch.zeros_like(mu), torch.zeros_like(mu))
            else:
                mu0, logsig0 = split(d.samplers[i - 1](h))
                dmu, dlogsig = split(self.samplers[-1 - i](self.combiners[-i](xs[i], h)))
                mu, logsig, base = mu0 + dmu, logsig0 + dlogsig, Normal(mu0, logsig0)
            p = Normal(mu, logsig)
            z = p.sample(deterministic=not sample)
            if n:
                if i == 0:
                    dmu, dlogsig = split(d.top_sampler(d.top_combiner_cell(ys[0], xs[0][:n])))
                else:
                    dmu, dlogsig = split(self.mask.samplers[-1 - i](combiners[i - 1](ys[i], xs[i][:n], h[:n])))
                q = Normal(mu[:n] + dmu, logsig[:n] + dlogsig)
                kls_q.append(q.kl(Normal(mu[:n], logsig[:n])).sum((1, 2, 3)))
                zq = q.sample() if use is None else torch.where(use[:, i, None, None, None], q.sample(), z[:n])
                z = torch.cat([zq, z[n:]])
            kls_p.append(p.kl(base).sum((1, 2, 3)))
            h = cell(h, z)
            i += 1
        logits = self.coder(d.postprocess(h))
        return logits, torch.stack(kls_q, 1) if n else None, torch.stack(kls_p, 1)

    def losses(self, scans: torch.Tensor, labels: torch.Tensor, gamma: float=1.0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        ELBO of the baseline divided by the number of pixels, and @prior times
        the segmentation loss (cross-entropy and Dice) of the test-time path.
        None for a loss that is not used. @gamma is the warm-up weight of the
        KL terms.
        """
        self.write_weights()
        xs = self.encode_image(scans)
        if self.mask is None:
            return None, self.prior * segmentation_loss(self.decode(xs)[0], labels)

        n = len(scans)
        if self.prior > 0:
            xs = [torch.cat([x, x]) for x in xs]
        ys, use, m = self.encode_mask(labels), None, n // 2 if self.mixed else 0
        if m:
            ys = [torch.cat([y, y[:m]]) for y in ys]
            # A share of the groups drawn for each slice, so that nearly pure paths are seen too
            use = torch.rand(n + m, 7, device=scans.device) < torch.rand(n + m, 1, device=scans.device)
            use[:n] = True
        logits, kl_q, kl_p = self.decode(xs, ys, use=use)
        elbo = F.cross_entropy(logits[:n].float(), labels.long(), reduction="sum") / n + self.beta * balanced(kl_q[:n], gamma) + balanced(kl_p[:n], gamma)
        if m:
            elbo = elbo + m / n * self.beta * balanced(kl_q[n:], gamma)
        return elbo / PIXELS, self.prior * segmentation_loss(logits[n:], labels) if self.prior > 0 else None

    def backward(self, elbo: torch.Tensor | None, path: torch.Tensor | None, weight: float=1.0) -> torch.Tensor:
        """Accumulates the gradients of the two losses, @weight times for @path. Returns both losses, 0 for None."""
        if self.steer:
            if weight > 0:
                side = [*self.image_side(), self.image_norm]
                (weight * path).backward(inputs=list(dict.fromkeys(p for m in side for p in m.parameters())), retain_graph=True)
            elbo.backward()
        else:
            sum(x for x in (elbo, None if path is None else weight * path) if x is not None).backward()
        zero = torch.zeros((), device=self.decoder.top_prior.device)
        return torch.stack([zero if x is None else x.detach() for x in (elbo, path)])

    def probs(self, scans: torch.Tensor, steps: int=1, samples: int=1, generator: torch.Generator | None=None) -> torch.Tensor:
        """Probabilities (N, 4, W, W) from the means of the conditional prior. The other arguments are those of SegFlow, without effect."""
        self.write_weights()
        return self.decode(self.encode_image(scans))[0].float().softmax(1)

def build(hparams: dict, net: CNVAE | None=None) -> SegCNVAE:
    """Model from the arguments saved in a checkpoint, with the weights of @net if it is given."""
    return SegCNVAE(hparams["encoder"], hparams["channels"], hparams["prior"], not hparams["no_posterior"], hparams["beta"], hparams.get("steer", False), hparams.get("mixed", False), net, hparams.get("gain"), hparams.get("log_gain", False))

def load(path: str, device: torch.device) -> tuple[SegCNVAE, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build(checkpoint["hparams"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
