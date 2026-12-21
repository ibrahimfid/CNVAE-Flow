"""
Predictions on the validation slices of ~/notes/pack/data/slices.npz for the
segmentation page: pixel-conditioned flow on the sd-finetune latents (epoch 199,
mean of 8, 20 Euler steps) and latent CNVAE (epoch 150). The pixel CNVAE
predictions are read from the same npz. Inference only.

The full validation split is predicted with the protocol of val_report.py
(flow) and sd/val_generators.py (latent CNVAE), and the metrics are compared
with the stored JSON before the slices are kept. Run from the repository root:
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 python site/export_slices.py
Writes runs/site/slices.npz.
"""
import json
import os

import numpy as np
import torch

from arch.latent_cnvae.latent_cnvae import LatentCNVAE
from arch.latent_flow.data import denormalise, load_scan_latents, load_stats
from arch.latent_flow.evaluate import evaluate, is_valid, predict
from arch.latent_flow.latent_flow import LatentFlow
from arch.mask_ae.mask_ae import MaskAE
from arch.mask_ae.postprocess import postprocess
from utils.const import SEED
from utils.utils import setup_device

NOTES = os.path.expanduser("~/notes")
LATENTS = "runs/latents/sd-finetune"
AE = "runs/mask_ae_acdc/sd-finetune/checkpoints/epoch=9-step=2140.ckpt"
FLOW = "runs/latent_flow_acdc/sd-finetune-flow/checkpoints/every-epoch=199-step=5400.ckpt"
CNVAE = "runs/latent_cnvae_acdc/sd-finetune-cnvae/checkpoints/epoch=150-step=32314.ckpt"
STEPS, SAMPLES, BATCH = 20, 8, 8

device = setup_device()
pack = np.load(os.path.join(NOTES, "pack/data/slices.npz"))
idx = pack["idx"]
val = torch.load(os.path.join(LATENTS, "val.pt"), weights_only=True)
stats = load_stats(LATENTS)
sd_scans = load_scan_latents(LATENTS)["val"]
scans, gt, volumes = val["scans"], val["masks"].argmax(1), val["volumes"]
assert np.array_equal(scans[idx].numpy(), pack["scans"]) and np.array_equal(gt[idx].numpy(), pack["gt"])

ae = MaskAE.load_from_checkpoint(AE, map_location=device).eval()
generator = torch.Generator()

def decode(z):
    return torch.softmax(ae.decode(denormalise(z, stats).to(device)), dim=1)

def check(name, pred, ref):
    raw = evaluate(pred, gt, volumes)
    post = evaluate(torch.from_numpy(np.stack([postprocess(s) for s in pred.numpy()])), gt, volumes)
    got = (round(float(raw["dice"][0]), 2), int(raw["invalid"]), int(post["invalid"]))
    want = (round(ref["dice"][0], 2), ref["invalid"], ref["invalid_post"])
    print(f"{name}: Dice, invalid raw, invalid post = {got}; stored {want}")
    return got == want

@torch.no_grad()
def main():
    flow = LatentFlow.load_from_checkpoint(FLOW, map_location=device).eval()
    assert flow.is_flow and flow.hparams.condition != "sd"

    def flow_probs(b):
        x = scans[b].to(device).repeat_interleave(SAMPLES, dim=0)
        p = decode(flow.sample(x, STEPS, generator))
        return p.view(-1, SAMPLES, *p.shape[1:]).mean(1)

    # val_report.py does not pass the generator to predict: the warm-up batch consumes noise
    generator.manual_seed(SEED)
    flow_pred, _ = predict(flow_probs, len(gt), BATCH)
    stored = json.load(open(os.path.join(NOTES, "sweep/sd-finetune.json")))["flow"]
    ok_flow = check("flow", flow_pred, next(r for r in stored if r["epoch"] == 199))

    cnvae = LatentCNVAE.load_from_checkpoint(CNVAE, map_location=device).eval()
    generator.manual_seed(SEED)
    cnvae_pred, _ = predict(lambda b: decode(cnvae.inference(sd_scans[b].to(device))), len(gt), BATCH, generator)
    stored = json.load(open(os.path.join(NOTES, "sd/val/sd-finetune.json")))["runs"]["sd-finetune-cnvae"]
    ok_cnvae = check("latent CNVAE", cnvae_pred, next(r for r in stored if r["epoch"] == 150))

    out = {"idx": idx, "n_random": pack["n_random"], "scans": pack["scans"], "gt": pack["gt"],
           "volumes": volumes[idx].numpy(), "eds": val["eds"][idx].numpy(),
           "reproduced": np.array([ok_flow, ok_cnvae])}
    preds = {"cnvae": pack["cnvae"], "sd_flow": flow_pred[idx].numpy(), "latent_cnvae": cnvae_pred[idx].numpy()}
    for k, p in preds.items():
        out[f"{k}_raw"] = p.astype(np.int64)
        out[f"{k}_post"] = np.stack([postprocess(m) for m in p]).astype(np.int64)
    for k in [k for k in out if k == "gt" or k.endswith(("_raw", "_post"))]:
        out[f"valid_{k}"] = np.array([is_valid(torch.as_tensor(m)) for m in out[k]])
    assert np.array_equal(out["valid_cnvae_raw"], pack["valid_cnvae"])
    os.makedirs("runs/site", exist_ok=True)
    np.savez_compressed("runs/site/slices.npz", **out)

main()
