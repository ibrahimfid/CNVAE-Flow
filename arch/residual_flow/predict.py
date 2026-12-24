import argparse
import os
import torch

from arch.latent_flow.data import load_stats, normalise
from arch.latent_flow.latent_flow import LatentFlow
from arch.residual_flow.data import FOLDS, patient_folds
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold_paths",
        type=str,
        nargs=FOLDS,
        help="Checkpoints of arch/residual_flow/regression.py trained with --fold 0 to 4, in this order.",
    )

    parser.add_argument(
        "--full_path",
        type=str,
        help="Checkpoint trained without --fold.",
        required=True,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of {split}.pt, train_hflip.pt and stats.pt.",
        required=True,
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        help="Output directory of the regressed latents, normalised: train.pt, train_hflip.pt (out-of-fold), val.pt or test.pt, and sigma.pt.",
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["train", "test"],
        help="train: out-of-fold predictions of the training split, sigma, and predictions of the validation split. test: test split only.",
        default="train",
    )

    return parser.parse_args()

def load_regression(path: str, fold: int | None, device: torch.device) -> LatentFlow:
    data = torch.load(path, map_location="cpu", weights_only=False)["datamodule_hyper_parameters"]
    assert data["fold"] == fold, f"{path} was trained with fold {data['fold']}, not {fold}"
    model = LatentFlow.load_from_checkpoint(path, map_location=device).eval()
    assert model.is_regression
    return model

def predict(model: LatentFlow, scans: torch.Tensor, batch_size: int=64) -> torch.Tensor:
    return torch.cat([model.sample(x.to(model.device)).cpu() for x in scans.split(batch_size)])

def rms(x: torch.Tensor) -> float:
    return x.square().mean().sqrt().item()

def main(flags: argparse.Namespace):
    device = setup_device()
    print(f"Device: {device}")

    os.makedirs(flags.out_dir, exist_ok=True)
    stats = load_stats(flags.latents)

    def load(name: str) -> dict[str, torch.Tensor]:
        return torch.load(os.path.join(flags.latents, f"{name}.pt"), weights_only=True)

    full = load_regression(flags.full_path, None, device)
    split = "test" if flags.split == "test" else "val"
    data = load(split)
    z_reg = predict(full, data["scans"])
    torch.save(z_reg, os.path.join(flags.out_dir, f"{split}.pt"))
    if flags.split == "test":
        return
    print(f"val, full regression: RMS error {rms(z_reg - normalise(data['latents'], stats)):.4f}")

    train = load("train")
    scans = train["scans"]
    folds = patient_folds(scans, train["volumes"])
    out = {name: torch.full_like(train["latents"], torch.nan) for name in ("train", "train_hflip")}
    for k, path in enumerate(flags.fold_paths):
        model, idx = load_regression(path, k, device), folds == k
        out["train"][idx] = predict(model, scans[idx])
        out["train_hflip"][idx] = predict(model, scans[idx].flip(-1))

    sigma = {}
    for name, z in out.items():
        assert not z.isnan().any()
        sigma[name] = rms(z - normalise(load(name)["latents"], stats))
        torch.save(z, os.path.join(flags.out_dir, f"{name}.pt"))
        print(f"{name}, out of fold: RMS error {sigma[name]:.4f}")
    print(f"train, full regression (in sample): RMS error {rms(predict(full, scans) - normalise(train['latents'], stats)):.4f}")

    # The source of the flow uses the unflipped value
    torch.save({"sigma": sigma["train"], "sigma_hflip": sigma["train_hflip"]}, os.path.join(flags.out_dir, "sigma.pt"))

if __name__ == "__main__":
    main(parse_args())
