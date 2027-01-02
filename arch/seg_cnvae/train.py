import argparse
import copy
import json
import os
import time
import numpy as np
import torch

from arch.cnvae.cnvae import CNVAE
from arch.seg_cnvae.model import build
from arch.seg_flow.augment import augment
from arch.seg_flow.train import WARMUP, load_data, validate
from utils.const import SEED
from utils.utils import setup_device

# That of arch.seg_flow for half as many steps of twice as many slices
EMA = 0.998
# Share of the steps with a growing weight of the loss of the prior means, after --prior_start
PRIOR_WARMUP = 0.1

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--fold", type=int, help="Fold of arch/patient_cv whose held-out patients are left out.")
    data.add_argument("--official", type=str, help="Directory of train.pt and val.pt from arch/mask_ae/encode.py: the slices of ACDCDataModule.")
    parser.add_argument("--out", type=str, help="Output directory: model.pt and history.json.", required=True)
    parser.add_argument("--encoder", type=str, choices=["unet", "light", "small"], help="Image encoder: multi-scale, the same with half of the channels, or that of the baseline.", default="unet")
    parser.add_argument("--channels", type=int, help="Channels of the decoder at 128x128. The baseline has 4.", default=4)
    parser.add_argument("--prior", type=float, help="Weight of the segmentation loss of the masks decoded from the prior means.", default=1.0)
    parser.add_argument("--prior_start", type=float, help="Share of the steps before the loss of the prior means. With 0, it has its full weight from the first step.", default=0.0)
    parser.add_argument("--steer", action="store_true", help="The loss of the prior means trains the image side only, not the decoder.")
    parser.add_argument("--mixed", action="store_true", help="Half of the slices of the test-time path mix groups of the posterior and of the prior.")
    parser.add_argument("--init", type=str, help="Checkpoint of arch/cnvae on the same patients. Its image side is trained further, the rest is frozen. Needs --encoder small and --steer.")
    parser.add_argument("--no_posterior", action="store_true", help="No mask encoder and no ELBO: the test-time path alone.")
    parser.add_argument("--beta", type=float, help="Weight of the KL of the posterior to the conditional prior.", default=3.0)
    parser.add_argument("--kl_warmup", type=float, help="Share of the steps with a growing weight of the KL terms. With 0, they have their full weight from the first step.", default=0.2)
    parser.add_argument("--gain", type=float, help="First value of the learned gain of the layers that give the latents. Without it, no gain, as in the baseline.")
    parser.add_argument("--log_gain", action="store_true", help="Learn the logarithm of the gain of --gain, which then cannot reach 0.")
    parser.add_argument("--flip_only", action="store_true", help="Horizontal flips only, the augmentation of the baseline.")
    parser.add_argument("--steps", type=int, help="Number of optimiser steps.", default=6000)
    parser.add_argument("--batch_size", type=int, help="Slices per step.", default=64)
    parser.add_argument("--lr", type=float, help="Highest learning rate of AdamW.", default=1e-3)
    parser.add_argument("--seed", type=int, help="Seed of the weights, batches and augmentation. This does not affect the folds.", default=SEED)

    return parser.parse_args()

@torch.no_grad()
def update_average(average: torch.nn.Module, model: torch.nn.Module, decay: float):
    """
    Moving average of the parameters and of the statistics of the batch
    normalisation. The singular vectors of the spectral normalisation are
    copied.
    """
    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - decay)
    moving, copied = ([], []), ([], [])
    for (name, a), b in zip(average.named_buffers(), model.buffers()):
        for x, y in zip(moving if name.endswith(("running_mean", "running_var")) else copied, (a, b)):
            x.append(y)
    torch._foreach_lerp_(*moving, 1 - decay)
    torch._foreach_copy_(*copied)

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
    model = build(hparams, CNVAE.load_from_checkpoint(flags.init, map_location="cpu") if flags.init else None).to(device).train()
    if flags.init:
        assert flags.encoder == "small" and flags.steer
        model.freeze_mask_side()
    params = [p for p in model.parameters() if p.requires_grad]
    average = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"CNVAE, {'official split' if flags.fold is None else f'fold {flags.fold}'}: {sum(p.numel() for p in params):,} parameters, {len(scans)} slices")

    optimiser = torch.optim.AdamW(params, lr=flags.lr, weight_decay=0.01, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, flags.lr, total_steps=flags.steps, pct_start=min(0.3, WARMUP / flags.steps))
    history, running, start = [], torch.zeros(2, device=device), time.time()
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
            losses = model.losses(x, y, gamma=min(1.0, step / max(1.0, flags.kl_warmup * flags.steps)))
        optimiser.zero_grad(set_to_none=True)
        weight = 1.0 if flags.prior_start == 0 else min(1.0, max(0.0, (step / flags.steps - flags.prior_start) / PRIOR_WARMUP))
        running += model.backward(*losses, weight)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        schedule.step()
        update_average(average, model, min(EMA, step / (step + 10)))

        if step % every == 0:
            elbo, path = (running / every).tolist()
            assert np.isfinite(elbo + path), f"losses {elbo} and {path} at step {step}"
            history.append({"step": step, "elbo": elbo, "prior": path, **validate(average, "unet", val), "seconds": round(time.time() - start, 1)})
            running.zero_()
            print(json.dumps(history[-1]), flush=True)

    # No choice of a checkpoint: the average at the last step is the model
    torch.save({"model": average.state_dict(), "hparams": hparams, "patients": patients}, os.path.join(flags.out, "model.tmp"))
    os.replace(os.path.join(flags.out, "model.tmp"), os.path.join(flags.out, "model.pt"))
    with open(os.path.join(flags.out, "history.json"), "w") as f:
        json.dump({"flags": hparams, "history": history}, f, indent=1)

if __name__ == "__main__":
    main(parse_args())
