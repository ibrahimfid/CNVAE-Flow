import argparse
import os
import torch

from arch.patient_cv.data import get_folds, load_slices, select
from arch.seg_flow.model import load
from arch.seg_flow.train import predict
from utils.utils import setup_device

# Network evaluations and samples per slice, for the generators
SETTINGS = ((1, 1), (2, 1), (20, 1), (1, 8), (2, 8), (20, 8))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_paths", type=str, nargs="+", help="Files model.pt of one fold.", required=True)
    parser.add_argument("--outs", type=str, nargs="+", help="Output file of each model. Existing files are skipped.", required=True)
    parser.add_argument("--fold", type=int, help="Fold of the models.", required=True)
    parser.add_argument("--part", type=str, choices=["val", "held"], help="Patients of the fold to segment.", required=True)

    return parser.parse_args()

def main(flags: argparse.Namespace):
    assert len(flags.model_paths) == len(flags.outs) == len(set(flags.outs))
    device = setup_device()
    slices = load_slices()
    fold = get_folds(slices)[flags.fold]
    data = select(slices, fold[flags.part])
    assert not set(fold["held"]) & set(fold["train"] + fold["val"])

    for path, out in zip(flags.model_paths, flags.outs):
        if os.path.exists(out):
            continue
        model, checkpoint = load(path, device)
        assert checkpoint["patients"] == {part: fold[part] for part in ("train", "val")}
        settings = ((1, 1),) if checkpoint["hparams"]["kind"] == "unet" else SETTINGS
        labels = {f"{steps}x{samples}": predict(model, data["scans"], steps, samples) for steps, samples in settings}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save({"labels": labels, **{k: data[k] for k in ("patient", "phase", "z")}, "model_path": path}, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(f"{out}: {len(data['z'])} slices", flush=True)

if __name__ == "__main__":
    main(parse_args())
