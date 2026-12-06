import argparse
import os
import torch

from arch.mask_ae.encode import encode_split
from arch.mask_ae.mask_ae import MaskAE
from arch.mask_ae.train import AE_PATH
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to the mask autoencoder checkpoint that produced train.pt.",
        default=AE_PATH,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of train.pt from arch/mask_ae/encode.py; train_hflip.pt is written there.",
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
def encode_flip(
    model: MaskAE,
    train: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    """
    Posterior means of the horizontally flipped training masks, in the order of
    train.pt. This is the only augmentation of ACDCDataModule (augment=True):
    RandomHorizontalFlip, which equals flip(-1), applied jointly to scan and
    mask. The scans are flipped at load time and not stored.
    """
    masks = train["masks"].float()
    scans = train["scans"]

    # Guards against a checkpoint other than the one that wrote train.pt
    latents = encode_split(model, scans, masks, device, batch_size)["latents"]
    torch.testing.assert_close(latents, train["latents"], rtol=1e-4, atol=1e-4)

    out = encode_split(model, scans, masks.flip(-1), device, batch_size)
    return {"latents": out["latents"]}

def main(flags: argparse.Namespace):
    device = setup_device()
    print(f"Device: {device}")

    model = MaskAE.load_from_checkpoint(flags.model_path, map_location=device).eval()
    train = torch.load(os.path.join(flags.latents, "train.pt"), weights_only=True)

    out = encode_flip(model, train, device, flags.batch_size)
    torch.save(out, os.path.join(flags.latents, "train_hflip.pt"))
    print(f"train_hflip: latents {tuple(out['latents'].shape)}")

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
