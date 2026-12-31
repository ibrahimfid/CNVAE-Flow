import argparse
import os
import torch

from arch.patient_cv.data import get_folds, load_slices, select
from arch.seg_flow.model import load
from utils.const import SEED
from utils.utils import setup_device

# Axes of the flips of the augmentation: none, horizontal, vertical, both
FLIPS = ((), (-1,), (-2,), (-2, -1))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_paths", type=str, nargs="+", help="Files model.pt of one fold, averaged with equal weights.", required=True)
    parser.add_argument("--out", type=str, help="Output file.", required=True)
    parser.add_argument("--fold", type=int, help="Fold of the models.", required=True)
    parser.add_argument("--part", type=str, choices=["val", "held"], help="Patients of the fold to segment.", required=True)

    return parser.parse_args()

@torch.no_grad()
def mean_probs(models: list[torch.nn.Module], scans: torch.Tensor, flips: tuple[tuple[int, ...], ...]=FLIPS[:1], generator: torch.Generator | None=None) -> torch.Tensor:
    """Mean probabilities (N, 4, W, W) of the models over the flipped views of @scans, one sample in one step each."""
    views = [model.probs(scans.flip(axes), 1, 1, generator).flip(axes) for model in models for axes in flips]
    return torch.stack(views).mean(0)

def main(flags: argparse.Namespace):
    device = setup_device()
    slices = load_slices()
    fold = get_folds(slices)[flags.fold]
    data = select(slices, fold[flags.part])

    models = []
    for path in flags.model_paths:
        model, checkpoint = load(path, device)
        assert checkpoint["patients"] == {part: fold[part] for part in ("train", "val")}
        models.append(model)

    labels = {}
    for name, flips in (("mean", FLIPS[:1]), ("mean, flips", FLIPS)):
        generator, out = torch.Generator().manual_seed(SEED), []
        for x in data["scans"].split(32):
            with torch.autocast(device.type, dtype=torch.bfloat16):
                out.append(mean_probs(models, x.to(device), flips, generator).argmax(1).to(torch.uint8).cpu())
        labels[name] = torch.cat(out)
    os.makedirs(os.path.dirname(flags.out), exist_ok=True)
    torch.save({"labels": labels, **{k: data[k] for k in ("patient", "phase", "z")}, "model_paths": flags.model_paths}, flags.out + ".tmp")
    os.replace(flags.out + ".tmp", flags.out)
    print(f"{flags.out}: {len(data['z'])} slices", flush=True)

if __name__ == "__main__":
    main(parse_args())
