import argparse
import os
import torch

from arch.latent_flow.data import LATENTS_PATH
from arch.mask_ae.encode import latent_stats
from arch.sd_vae.sd_vae import SDEncoder, load_pretrained, scans_to_rgb
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of {train,val,test}.pt from arch/mask_ae/encode.py; scan_latents.pt is written there.",
        default=LATENTS_PATH,
    )

    parser.add_argument(
        "--sd_path",
        type=str,
        help="Safetensors file of the Stable Diffusion autoencoder. Downloaded from the Hugging Face Hub if not set.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        help="Batch size for encoding.",
        default=64,
    )

    return parser.parse_args()

@torch.no_grad()
def encode_scans(
    encoder: SDEncoder,
    scans: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    # (N, 1, 128, 128) in [0, 1] -> posterior means (N, 4, 16, 16)
    return torch.cat([
        encoder(scans_to_rgb(scans[i:i + batch_size].to(device)))[0].cpu()
        for i in range(0, scans.shape[0], batch_size)
    ])

def main(flags: argparse.Namespace):
    device = setup_device()
    print(f"Device: {device}")

    encoder = SDEncoder()
    load_pretrained(encoder, flags.sd_path)
    encoder = encoder.to(device).eval()

    out = {}
    for split in ("train", "val", "test"):
        scans = torch.load(os.path.join(flags.latents, f"{split}.pt"), weights_only=True)["scans"]
        out[split] = encode_scans(encoder, scans, device, flags.batch_size)
        if split == "train":
            # Latents of the flipped scans, the counterpart of train_hflip.pt
            out["train_hflip"] = encode_scans(encoder, scans.flip(-1), device, flags.batch_size)
        print(f"{split}: scan latents {tuple(out[split].shape)}")

    out |= latent_stats(out["train"])
    torch.save(out, os.path.join(flags.latents, "scan_latents.pt"))

    for c, (mean, std) in enumerate(zip(out["mean"], out["std"])):
        print(f"train channel {c}: mean {mean:.4f}, std {std:.4f}")

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
