import argparse
import os
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from arch.mask_ae.mask_ae import MaskAE
from arch.sd_vae.sd_vae import load_pretrained
from utils.const import LOGS_PATH, SEED
from data_modules.acdc import ACDCDataModule
from utils.utils import setup_device

# Not in utils.const.ACDC.DIR to leave existing files untouched
MASK_AE_DIR = "mask_ae_acdc"

# Reference autoencoder: adam-kl-1e-6-e100, best by loss/val
AE_PATH = "runs/mask_ae_acdc/adam-kl-1e-6-e100/checkpoints/epoch=71-step=15408.ckpt"

def parse_args() -> argparse.Namespace:
    def list_int(arg: str) -> list[int]:
        return list(map(int, arg.split(",")))

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        help="Max number of epochs.",
        default=100,
    )

    parser.add_argument(
        "--z_channels",
        "--latent_channels",
        type=int,
        help="Number of latent channels at 16x16.",
        default=4,
    )

    parser.add_argument(
        "--channels",
        type=list_int,
        help="Encoder channels at 64x64, 32x32 and 16x16; the decoder mirrors them.",
        default=[64, 128, 256],
    )

    parser.add_argument(
        "--kl_weight",
        type=float,
        help="Weight of KL(q || N(0, I)). 0 gives a deterministic autoencoder.",
        default=1e-6,
    )

    parser.add_argument(
        "--latent_noise",
        type=float,
        help="Std of the Gaussian noise added to the latent during training, relative to the per-channel std of the batch of posterior means.",
        default=0.0,
    )

    parser.add_argument(
        "--arch",
        type=str,
        choices=["conv", "sd"],
        help="Convolutional autoencoder, or the Stable Diffusion autoencoder initialised from its pretrained weights.",
        default="conv",
    )

    parser.add_argument(
        "--sd_path",
        type=str,
        help="Safetensors file of the Stable Diffusion autoencoder. Downloaded from the Hugging Face Hub if not set.",
    )

    parser.add_argument(
        "--freeze_encoder",
        action=argparse.BooleanOptionalAction,
        help="If set, train the decoder only.",
        default=False,
    )

    parser.add_argument(
        "--lr",
        type=float,
        help="Initial Adam learning rate, annealed to a tenth of it with a cosine schedule.",
        default=1e-4,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        help="Batch size.",
        default=8,
    )

    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        help="If set, augment training data with random flips.",
        default=False,
    )

    parser.add_argument(
        "--model_name",
        type=str,
        help="Directory name of saved model checkpoints and metadata.",
    )

    parser.add_argument(
        "--logs",
        type=str,
        help="Root save directory for logs.",
        default=LOGS_PATH,
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for train reproducibility. This only affects training, not data split.",
        default=SEED,
    )

    return parser.parse_args()

def main(flags: argparse.Namespace):
    if flags.model_name:
        model_dir = os.path.join(flags.logs, MASK_AE_DIR, flags.model_name)

        if os.path.exists(model_dir):
            raise FileExistsError(f"Model {flags.model_name} already exists.")

    device = setup_device()
    print(f"Device: {device}")

    # Seeding order as in arch/cnvae/train.py, so that the split is identical
    L.seed_everything(SEED)

    data_module = ACDCDataModule(
        batch_size=flags.batch_size,
        augment=flags.augment,
    )

    L.seed_everything(flags.seed)

    model = MaskAE(
        num_classes=data_module.data_test.num_classes,
        z_channels=flags.z_channels,
        channels=flags.channels,
        kl_weight=flags.kl_weight,
        latent_noise=flags.latent_noise,
        max_epochs=flags.epochs,
        arch=flags.arch,
        lr=flags.lr,
        freeze_encoder=flags.freeze_encoder,
    )

    if flags.arch == "sd":
        load_pretrained(model.encoder, flags.sd_path)
        load_pretrained(model.decoder, flags.sd_path)

    trainer = L.Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=flags.epochs,
        logger=TensorBoardLogger(
            save_dir=flags.logs,
            name=MASK_AE_DIR,
            version=flags.model_name if flags.model_name else None,
            default_hp_metric=False,
        ),
        callbacks=[
            ModelCheckpoint(monitor="loss/val", mode="min", save_last=True),
            LearningRateMonitor("epoch"),
        ]
    )

    trainer.fit(model, data_module)

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
