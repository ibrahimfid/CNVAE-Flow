import argparse
import os
import time
from contextlib import contextmanager
from typing import Iterator
import torch

import arch.cnvae.decoder
from arch.cnvae.cnvae import CNVAE
from arch.latent_flow.data import denormalise, load_stats
from arch.latent_flow.latent_flow import LATENT_WIDTH, LatentFlow
from arch.mask_ae.mask_ae import MaskAE
from arch.nvae.distribution import Normal
from arch.patient_cv.data import get_folds, load_slices, select
from arch.patient_cv.train import trained_patients
from utils.const import SEED
from utils.utils import setup_device

STEPS = 20
# The softmax sums of the samples are kept by k mod PARTS, so that the mean of
# any mixture of two or three models with alternating samples can be formed
PARTS = 6
# Latent widths of the CNVAE whose noise is shared by the slices of a volume
SHARED = {"indep": (), "volume4": (4,), "volume8": (4, 8), "volume": (4, 8, 16)}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "kind",
        type=str,
        choices=["latent", "cnvae"],
        help="Latent generator (flow or diffusion) or pixel CNVAE.",
    )

    parser.add_argument(
        "--fold",
        type=int,
        help="Fold whose held-out patients are sampled.",
        required=True,
    )

    parser.add_argument(
        "--model_path",
        type=str,
        help="Checkpoint of the generator.",
        required=True,
    )

    parser.add_argument(
        "--ae_path",
        type=str,
        help="Checkpoint of the autoencoder of the fold (latent only).",
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of the latents of the fold (latent only).",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=SHARED.keys(),
        help="Independent noise for each slice, or noise shared by the slices of a volume: at all levels, or for the CNVAE at 4x4, or at 4x4 and 8x8.",
        default="indep",
    )

    parser.add_argument(
        "--samples",
        type=int,
        help="Number of samples per slice.",
        default=32,
    )

    parser.add_argument(
        "--slices",
        type=int,
        help="First held-out slices only (dry run).",
    )

    parser.add_argument(
        "--out",
        type=str,
        help="Output file.",
        required=True,
    )

    return parser.parse_args()

def draw_noise(
    volumes: torch.Tensor,
    k: int,
    shapes: list[tuple[int, int, int]],
    shared: tuple[int, ...],
    seed: int,
) -> list[torch.Tensor]:
    """
    One (N, @k, C, H, W) standard normal tensor per entry of @shapes. For the
    widths in @shared, all slices of a volume take the noise of its first
    slice; the other tensors do not depend on @shared.
    """
    generator = torch.Generator().manual_seed(seed)
    first = torch.stack([(volumes == v).nonzero()[0, 0] for v in volumes])

    out = []
    for shape in shapes:
        eps = torch.randn(len(volumes), k, *shape, generator=generator)
        out.append(eps[first] if shape[-1] in shared else eps)
    return out

@contextmanager
def fixed_noise(noise: list[torch.Tensor]) -> Iterator[None]:
    """
    CNVAE.inference draws mu + sigma * eps from the conditional priors, with
    eps the entries of @noise in the order of the latent groups, in place of
    the mean mu that it always asks for.
    """
    queue = iter(noise)

    class Sampled(Normal):
        def sample(self, deterministic: bool=False) -> torch.Tensor:
            return self.mu + self.sigma * next(queue).to(self.mu)

    arch.cnvae.decoder.Normal = Sampled
    try:
        yield
        assert next(queue, None) is None
    finally:
        arch.cnvae.decoder.Normal = Normal

def cnvae_shapes(model: CNVAE) -> list[tuple[int, int, int]]:
    """Shapes of the latent groups in the order of the decoder, from the top."""
    shapes = []
    for layer in reversed(range(model.num_layers)):
        w = model._get_latent_dim(layer)
        shapes += model.hparams.num_groups_per_layer[layer] * [(model.hparams.z_channels, w, w)]
    return shapes

def sample_latent(model: LatentFlow, scans: torch.Tensor, x0: torch.Tensor, steps: int=STEPS) -> torch.Tensor:
    """LatentFlow.sample from the given initial noise @x0."""
    assert model.hparams.source == "noise" and not model.is_regression
    model.source = lambda scans, noise: x0
    try:
        return model.sample(scans, steps)
    finally:
        del model.source

class Generator:
    """Generator of a fold: softmax probabilities of samples from given noise."""

    def __init__(self, kind: str, model_path: str, device: torch.device, ae_path: str | None=None, latents: str | None=None):
        self.device = device
        self.latent = kind == "latent"
        if self.latent:
            self.model = LatentFlow.load_from_checkpoint(model_path, map_location=device).eval()
            self.ae = MaskAE.load_from_checkpoint(ae_path, map_location=device).eval()
            self.stats = load_stats(latents)
            self.shapes = [(self.model.hparams.z_channels, LATENT_WIDTH, LATENT_WIDTH)]
        else:
            self.model = CNVAE.load_from_checkpoint(model_path, map_location=device).eval()
            self.shapes = cnvae_shapes(self.model)

    @torch.no_grad()
    def probs(self, scans: torch.Tensor, noise: list[torch.Tensor]) -> torch.Tensor:
        """(B, C, H, W) scans and (B, K, ...) noise to (B, K, 4, H, W)."""
        b, k = noise[0].shape[:2]
        x = scans.to(self.device).repeat_interleave(k, dim=0)
        noise = [e.flatten(0, 1).to(self.device) for e in noise]
        if self.latent:
            z = sample_latent(self.model, x, noise[0])
            logits = self.ae.decode(denormalise(z, self.stats))
        else:
            with fixed_noise(noise):
                logits = self.model.inference(x)
        return torch.softmax(logits, dim=1).view(b, k, *logits.shape[1:])

def summarise(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    From (B, K, 4, H, W): pixels of RV, MYO and LV in each sample (B, K, 3),
    labels of the mean of the samples (B, H, W), and the sums of the samples
    of equal k mod PARTS (B, PARTS, 4, H, W).
    """
    labels = probs.argmax(2)
    areas = torch.stack([(labels == c).sum((2, 3)) for c in (1, 2, 3)], dim=2)
    parts = torch.stack([probs[:, i::PARTS].sum(1) for i in range(PARTS)], dim=1)
    return areas.int().cpu(), parts.sum(1).argmax(1).to(torch.uint8).cpu(), parts.half().cpu()

def check_fold(kind: str, fold: dict[str, list[int]], model_path: str, ae_path: str | None=None, latents: str | None=None):
    """The models were trained on the training and validation patients of @fold only."""
    seen = {part: fold[part] for part in ("train", "val")}
    assert not set(fold["held"]) & set(seen["train"] + seen["val"])

    if kind == "cnvae":
        assert trained_patients(model_path) == seen
        return

    # The generator was trained on these latents, encoded by this autoencoder
    assert trained_patients(ae_path) == seen
    root = torch.load(model_path, map_location="cpu", weights_only=False)["datamodule_hyper_parameters"]["root"]
    assert os.path.samefile(root, latents)
    with open(os.path.join(latents, "ae_path.txt")) as f:
        assert os.path.samefile(f.read(), ae_path)
    for part, patients in seen.items():
        assert torch.load(os.path.join(latents, f"{part}.pt"), weights_only=True)["patients"].tolist() == patients

def main(flags: argparse.Namespace):
    assert flags.samples >= PARTS and (flags.kind == "cnvae" or flags.mode in ("indep", "volume"))
    device = setup_device()
    print(f"Device: {device}")

    slices = load_slices()
    fold = get_folds(slices)[flags.fold]
    check_fold(flags.kind, fold, flags.model_path, flags.ae_path, flags.latents)
    held = {k: v[:flags.slices] for k, v in select(slices, fold["held"]).items()}

    generator = Generator(flags.kind, flags.model_path, device, flags.ae_path, flags.latents)
    noise = draw_noise(held["volume"], flags.samples, generator.shapes, SHARED[flags.mode], SEED + flags.fold)
    stds = [e.std().item() for e in noise]
    print(f"{len(held['z'])} slices, noise std " + ", ".join(f"{s:.4f}" for s in stds))
    assert flags.slices or all(abs(s - 1) < 0.02 for s in stds)

    start = time.time()
    out = [
        summarise(generator.probs(scans, [e[b] for e in noise]))
        for b, scans in zip(torch.arange(len(held["z"])).split(4), held["scans"].split(4))
    ]
    print(f"{time.time() - start:.0f} s")

    areas, labels, parts = (torch.cat(x) for x in zip(*out))
    os.makedirs(os.path.dirname(flags.out), exist_ok=True)
    torch.save({
        "areas": areas,
        "labels": labels,
        **({"parts": parts} if flags.mode == "indep" else {}),
        **{k: held[k] for k in ("patient", "phase", "z")},
        "flags": vars(flags),
    }, flags.out)

if __name__ == "__main__":
    main(parse_args())
