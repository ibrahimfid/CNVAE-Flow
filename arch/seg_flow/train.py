import argparse
import copy
import json
import os
import time
import numpy as np
import torch

from arch.patient_cv.data import get_folds, load_slices, select
from arch.seg_flow.augment import augment
from arch.seg_flow.model import build, load
from utils.const import SEED
from utils.utils import setup_device

EMA = 0.999
WARMUP = 500

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("kind", type=str, choices=["codec", "flow", "diffusion", "unet"], help="Mask autoencoder, latent generator, or control U-Net.")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--fold", type=int, help="Fold of arch/patient_cv whose held-out patients are left out.")
    data.add_argument("--official", type=str, help="Directory of train.pt and val.pt from arch/mask_ae/encode.py: the slices of ACDCDataModule, for the models evaluated on the official test split.")
    parser.add_argument("--out", type=str, help="Output directory: model.pt and history.json.", required=True)
    parser.add_argument("--codec", type=str, help="model.pt of the autoencoder of the fold (flow and diffusion).")
    parser.add_argument("--steps", type=int, help="Number of optimiser steps.", default=12000)
    parser.add_argument("--batch_size", type=int, help="Slices per step.", default=32)
    parser.add_argument("--lr", type=float, help="Highest learning rate of AdamW.", default=5e-4)
    parser.add_argument("--noise", type=float, help="Latent noise in the training of the autoencoder.", default=0.3)
    parser.add_argument("--encoder", type=str, choices=["unet", "small"], help="Condition encoder: multi-scale, or that of LatentFlow.", default="unet")
    parser.add_argument("--decoded", type=float, help="Weight of the segmentation loss of the decoded estimate.", default=1.0)
    parser.add_argument("--start", type=float, help="Share of the batch at t = 0.", default=0.5)
    parser.add_argument("--flip_only", action="store_true", help="Horizontal flips only, the augmentation of the baseline.")
    parser.add_argument("--seed", type=int, help="Seed of the weights, batches and augmentation. This does not affect the folds.", default=SEED)

    return parser.parse_args()

def volume_dice(labels: torch.Tensor, reference: torch.Tensor, volume: torch.Tensor) -> np.ndarray:
    """3D Dice (V, 3) of RV, MYO and LV in %, 100 for a class absent from both."""
    v = torch.unique(volume, return_inverse=True)[1]
    out = []
    for c in (1, 2, 3):
        p, r = labels == c, reference == c
        i, s = (torch.zeros(int(v.max()) + 1, dtype=torch.float64).index_add_(0, v, x.flatten(1).sum(1).double()) for x in (p & r, p.int() + r.int()))
        out.append(torch.where(s > 0, 2 * i / s.clamp(min=1), 1.0))
    return 100 * torch.stack(out, 1).numpy()

@torch.no_grad()
def predict(model: torch.nn.Module, scans: torch.Tensor, steps: int=1, samples: int=1, batch_size: int=32) -> torch.Tensor:
    """Label maps of @scans on the CPU, from the mean of the samples."""
    generator = torch.Generator().manual_seed(SEED)
    device = next(model.parameters()).device
    out = []
    for x in scans.split(batch_size):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out.append(model.probs(x.to(device), steps, samples, generator).argmax(1).to(torch.uint8).cpu())
    return torch.cat(out)

@torch.no_grad()
def validate(model: torch.nn.Module, kind: str, val: dict[str, torch.Tensor]) -> dict[str, float]:
    if kind == "codec":
        device = next(model.parameters()).device
        labels = {"dice": torch.cat([model.decode(model.encode(x.to(device))).argmax(1).to(torch.uint8).cpu() for x in val["labels"].split(64)])}
    else:
        labels = {"dice": predict(model, val["scans"])}
        if kind != "unet":
            labels["dice_20_steps"] = predict(model, val["scans"], steps=20)
    return {k: float(volume_dice(x, val["labels"], val["volume"]).mean()) for k, x in labels.items()}

def load_data(flags: argparse.Namespace) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Training slices, slices of the logged Dice, and what is saved in the checkpoints to recognise them."""
    if flags.official is None:
        slices = load_slices()
        fold = get_folds(slices)[flags.fold]
        return *(select(slices, fold[part]) for part in ("train", "val")), {part: fold[part] for part in ("train", "val")}
    # The file of the test split, in the same directory, is not read
    parts = [torch.load(os.path.join(flags.official, f"{part}.pt"), map_location="cpu", weights_only=True) for part in ("train", "val")]
    train, val = ({"scans": d["scans"].float(), "labels": d["masks"].argmax(1).to(torch.uint8), "volume": d["volumes"]} for d in parts)
    return train, val, {"train": f"official, {len(train['scans'])} slices", "val": f"official, {len(val['scans'])} slices"}

def main(flags: argparse.Namespace):
    if os.path.exists(os.path.join(flags.out, "model.pt")):
        raise FileExistsError(f"{flags.out} already holds a model.")
    os.makedirs(flags.out, exist_ok=True)
    device = setup_device()
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(flags.seed)

    train, val, patients = load_data(flags)
    scans, labels = train["scans"].to(device), train["labels"].to(device)

    hparams = vars(flags).copy()
    model = build(hparams)
    if flags.kind in ("flow", "diffusion"):
        codec, saved = load(flags.codec, torch.device("cpu"))
        assert saved["patients"] == patients
        hparams["noise"] = saved["hparams"]["noise"]
        model.codec.load_state_dict(codec.state_dict())
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    average = copy.deepcopy(model).eval().requires_grad_(False)
    averaged = [p for p, q in zip(average.parameters(), model.parameters()) if q.requires_grad]
    print(f"{flags.kind}, {'official split' if flags.fold is None else f'fold {flags.fold}'}: {sum(p.numel() for p in params):,} trained parameters, {len(scans)} slices")

    optimiser = torch.optim.AdamW(params, lr=flags.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, flags.lr, total_steps=flags.steps, pct_start=min(0.3, WARMUP / flags.steps))
    history, running, start = [], 0.0, time.time()
    every = max(1, flags.steps // 10)

    for step in range(1, flags.steps + 1):
        idx = torch.randint(len(scans), (flags.batch_size,), device=device)
        x, y = scans[idx], labels[idx]
        if flags.flip_only:
            if torch.rand(()) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
        else:
            x, y = augment(x, y)

        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = model.loss(y) if flags.kind == "codec" else model.loss(x, y)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, params, 1 - min(EMA, step / (step + 10)))
        running += loss.detach()

        if step % every == 0:
            mean = running.item() / every
            assert np.isfinite(mean), f"loss {mean} at step {step}"
            history.append({"step": step, "loss": mean, **validate(average, flags.kind, val), "seconds": round(time.time() - start, 1)})
            running = 0.0
            print(json.dumps(history[-1]), flush=True)

    if flags.kind == "codec":
        average.fit_stats(torch.cat([labels, *(augment(scans, labels)[1] for _ in range(4))]))
    # No choice of a checkpoint: the average at the last step is the model
    torch.save({"model": average.state_dict(), "hparams": hparams, "patients": patients}, os.path.join(flags.out, "model.tmp"))
    os.replace(os.path.join(flags.out, "model.tmp"), os.path.join(flags.out, "model.pt"))
    with open(os.path.join(flags.out, "history.json"), "w") as f:
        json.dump({"flags": hparams, "history": history}, f, indent=1)

if __name__ == "__main__":
    main(parse_args())
