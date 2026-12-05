import argparse
import os
import lightning as L
import torch

from arch.mask_ae.mask_ae import MaskAE
from data_modules.acdc import ACDCDataModule
from utils.const import SEED
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to mask autoencoder checkpoint.",
        required=True,
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        help="Output directory for {train,val,test}.pt and stats.pt.",
        default="runs/latents",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        help="Batch size for encoding.",
        default=64,
    )

    return parser.parse_args()

@torch.no_grad()
def encode_split(
    model: MaskAE,
    scans: torch.Tensor,
    masks: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    """
    Posterior means of @masks, with the scans and masks in the same order.
    Masks are stored one-hot as uint8 (exact, 4x smaller than float32).
    """
    assert not model.training
    assert scans.shape[0] == masks.shape[0]

    latents = torch.cat([
        model.encode(masks[i:i + batch_size].to(device)).cpu()
        for i in range(0, masks.shape[0], batch_size)
    ])

    # Clone: the train and val tensors are views of the shuffled full set, and
    # torch.save would otherwise write the whole storage
    return {
        "latents": latents,
        "scans": scans.float().cpu().clone(),
        "masks": masks.to(torch.uint8).cpu(),
    }

def latent_stats(latents: torch.Tensor) -> dict[str, torch.Tensor]:
    # (N, C, H, W) -> per-channel statistics, shape (C,)
    return {
        "mean": latents.mean(dim=[0, 2, 3]),
        "std": latents.std(dim=[0, 2, 3]),
    }

def main(flags: argparse.Namespace):
    device = setup_device()
    print(f"Device: {device}")

    # Seeding order as in arch/mask_ae/train.py, so that the split is identical
    L.seed_everything(SEED)

    data_module = ACDCDataModule(augment=False)

    model = MaskAE.load_from_checkpoint(flags.model_path, map_location=device).eval()

    os.makedirs(flags.out_dir, exist_ok=True)

    for split in ("train", "val", "test"):
        data = getattr(data_module, f"data_{split}")
        out = encode_split(model, data.scans, data.masks, device, flags.batch_size)
        torch.save(out, os.path.join(flags.out_dir, f"{split}.pt"))
        print(f"{split}: latents {tuple(out['latents'].shape)}")

        if split == "train":
            stats = latent_stats(out["latents"])
            torch.save(stats, os.path.join(flags.out_dir, "stats.pt"))

    for c, (mean, std) in enumerate(zip(stats["mean"], stats["std"])):
        print(f"train channel {c}: mean {mean:.4f}, std {std:.4f}")

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
