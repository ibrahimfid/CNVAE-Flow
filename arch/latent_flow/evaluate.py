import argparse
import os
import time
from typing import Callable
import numpy as np
import torch
import torch.nn.functional as F

from arch.latent_cnvae.latent_cnvae import LatentCNVAE
from arch.latent_flow.data import LATENTS_PATH, denormalise, load_scan_latents, load_stats
from arch.latent_flow.latent_flow import LatentFlow
from arch.mask_ae.mask_ae import MaskAE
from arch.mask_ae.postprocess import postprocess
from arch.mask_ae.train import AE_PATH
from utils.anatomical_validity_checker import AnatomicalValidityChecker
from utils.const import SEED
from utils.eval import compute_dice_score
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow_path",
        type=str,
        nargs="+",
        help="Paths to LatentFlow checkpoints trained with --objective flow or diffusion.",
        default=[],
    )

    parser.add_argument(
        "--regression_path",
        type=str,
        help="Path to a LatentFlow checkpoint trained with --objective regression.",
    )

    parser.add_argument(
        "--cnvae_path",
        type=str,
        help="Path to a LatentCNVAE checkpoint.",
    )

    parser.add_argument(
        "--ae_path",
        type=str,
        help="Path to the mask autoencoder checkpoint used to encode the latents.",
        default=AE_PATH,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of test.pt and stats.pt from arch/mask_ae/encode.py, and scan_latents.pt for models conditioned on Stable Diffusion latents.",
        default=LATENTS_PATH,
    )

    parser.add_argument(
        "--steps",
        type=int,
        help="Number of Euler (flow) or DDIM (diffusion) steps.",
        default=20,
    )

    parser.add_argument(
        "--samples",
        type=int,
        help="Number of flow samples whose softmax probabilities are averaged.",
        default=8,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        help="Number of MRI slices per batch, for generation and timing.",
        default=8,
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Seed of the flow noise.",
        default=SEED,
    )

    return parser.parse_args()

def to_onehot(labels: torch.Tensor) -> torch.Tensor:
    # (N, H, W) -> (N, 4, H, W)
    return F.one_hot(labels, num_classes=4).permute(0, 3, 1, 2).float()

def is_valid(labels: torch.Tensor) -> bool:
    return AnatomicalValidityChecker(to_onehot(labels[None])[0]).count_violations() == 0

def evaluate(pred: torch.Tensor, gt: torch.Tensor, volumes: torch.Tensor) -> dict:
    """
    3D Dice per volume, computed as in CNVAE.test_step and averaged over
    volumes, and per-slice anatomical validity. @pred and @gt are (N, H, W)
    labels; @volumes gives the volume of each slice.
    """
    dice = []
    for v in volumes.unique():
        idx = volumes == v
        mean, per_class = compute_dice_score(
            to_onehot(gt[idx]),
            to_onehot(pred[idx]),
            torch.device("cpu"),
            is_3d=True,
            dice_per_class=True,
        )
        dice.append([mean.item()] + [d.item() for d in per_class])

    valid = [is_valid(s) for s in pred]
    return {
        "dice": 100 * np.mean(dice, axis=0),
        "valid": 100 * np.mean(valid),
        "invalid": len(valid) - sum(valid),
    }

def predict(
    probs: Callable[[slice], torch.Tensor],
    num_slices: int,
    batch_size: int,
    generator: torch.Generator | None=None,
) -> tuple[torch.Tensor, float]:
    """
    Labels from @probs over consecutive batches, and the median time per full
    batch in ms, after one warm-up batch. The time includes the transfer of
    the labels to the CPU, which waits for the device. The state of
    @generator is restored after the warm-up.
    """
    batches = [slice(i, min(i + batch_size, num_slices)) for i in range(0, num_slices, batch_size)]
    state = generator.get_state() if generator is not None else None
    probs(batches[0]).argmax(1).cpu()
    if generator is not None:
        generator.set_state(state)

    labels, times = [], []
    for b in batches:
        start = time.perf_counter()
        labels.append(probs(b).argmax(1).cpu())
        if b.stop - b.start == batch_size:
            times.append(time.perf_counter() - start)

    return torch.cat(labels), 1000 * float(np.median(times))

def report(name: str, r: dict, ms: float | None=None):
    d = r["dice"]
    t = f"{ms:.1f}" if ms is not None else ""
    print(f"| {name} | {d[0]:.2f} | {d[1]:.2f} | {d[2]:.2f} | {d[3]:.2f} | {r['valid']:.2f} | {r['invalid']} | {t} |")

@torch.no_grad()
def main(flags: argparse.Namespace):
    assert flags.flow_path or flags.regression_path or flags.cnvae_path

    device = setup_device()
    print(f"Device: {device}")

    test = torch.load(os.path.join(flags.latents, "test.pt"), weights_only=True)
    stats = load_stats(flags.latents)
    scans = test["scans"]
    gt = test["masks"].argmax(1)
    volumes = test["volumes"]

    ae = MaskAE.load_from_checkpoint(flags.ae_path, map_location=device).eval()
    generator = torch.Generator()

    def decode(z: torch.Tensor) -> torch.Tensor:
        return torch.softmax(ae.decode(denormalise(z, stats)), dim=1)

    # Written by arch/sd_vae/encode_scans.py, for the models on scan latents
    sd_path = os.path.join(flags.latents, "scan_latents.pt")
    sd_scans = load_scan_latents(flags.latents)["test"] if os.path.exists(sd_path) else None

    def inputs(model: LatentFlow) -> torch.Tensor:
        if model.hparams.condition == "sd":
            assert sd_scans is not None
            return sd_scans
        return scans

    methods = {
        "mask AE reconstruction": lambda b: torch.softmax(ae.decode(test["latents"][b].to(device)), dim=1),
    }

    def add_generator(name: str, model: LatentFlow):
        x = inputs(model)

        def mean(b: slice) -> torch.Tensor:
            xb = x[b].to(device).repeat_interleave(flags.samples, dim=0)
            p = decode(model.sample(xb, flags.steps, generator))
            return p.view(-1, flags.samples, *p.shape[1:]).mean(1)

        methods[f"{name}, 1 sample"] = lambda b: decode(model.sample(x[b].to(device), flags.steps, generator))
        methods[f"{name}, mean of {flags.samples}"] = mean

    for path in flags.flow_path:
        model = LatentFlow.load_from_checkpoint(path, map_location=device).eval()
        assert not model.is_regression
        # Paths are <logs>/latent_flow_acdc/<model_name>/checkpoints/<file>
        add_generator(f"{model.hparams.objective} {path.split('/')[-3]}", model)

    if flags.regression_path:
        regression = LatentFlow.load_from_checkpoint(flags.regression_path, map_location=device).eval()
        assert regression.is_regression
        x = inputs(regression)
        methods["regression"] = lambda b: decode(regression.sample(x[b].to(device)))

    if flags.cnvae_path:
        assert sd_scans is not None
        cnvae = LatentCNVAE.load_from_checkpoint(flags.cnvae_path, map_location=device).eval()
        methods["latent CNVAE"] = lambda b: decode(cnvae.inference(sd_scans[b].to(device)))

    print(f"Test: {len(gt)} slices, {volumes.unique().numel()} volumes; "
          f"{flags.steps} steps; batch size {flags.batch_size}")
    print("\n| masks | Dice | RV | MYO | LV | AV slice | invalid | ms / batch |")
    print("|---|---|---|---|---|---|---|---|")

    for name, probs in methods.items():
        generator.manual_seed(flags.seed)

        pred, ms = predict(probs, len(gt), flags.batch_size, generator)
        report(name, evaluate(pred, gt, volumes), ms)

        post = torch.from_numpy(np.stack([postprocess(s) for s in pred.numpy()]))
        report(name + " + post", evaluate(post, gt, volumes))

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
