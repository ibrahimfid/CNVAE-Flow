import argparse
import os
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from arch.latent_flow.data import LATENTS_PATH, LatentDataModule
from arch.latent_flow.latent_flow import LatentFlow
from utils.const import LOGS_PATH, SEED
from utils.utils import setup_device

LATENT_FLOW_DIR = "latent_flow_acdc"

def parse_args() -> argparse.Namespace:
    def list_int(arg: str) -> list[int]:
        return list(map(int, arg.split(",")))

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--objective",
        type=str,
        choices=["flow", "regression"],
        help="Rectified flow, or direct regression of the latent from the MRI.",
        default="flow",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        help="Max number of epochs.",
        default=100,
    )

    parser.add_argument(
        "--channels",
        type=list_int,
        help="U-Net channels at 16x16, 8x8 and 4x4.",
        default=[64, 128, 256],
    )

    parser.add_argument(
        "--cond_channels",
        type=list_int,
        help="MRI encoder channels at 128x128, 64x64 and 32x32; the last is also used at 16x16.",
        default=[32, 64, 64],
    )

    parser.add_argument(
        "--lr",
        type=float,
        help="Initial Adam learning rate, annealed to 1e-5 with a cosine schedule.",
        default=2e-4,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        help="Batch size.",
        default=64,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of {train,val}.pt and stats.pt from arch/mask_ae/encode.py.",
        default=LATENTS_PATH,
    )

    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        help="If set, flip training pairs horizontally with probability 0.5, as the CNVAE --augment.",
        default=False,
    )

    parser.add_argument(
        "--checkpoint_every",
        type=int,
        help="Also keep a checkpoint every this many epochs, in addition to the best and the last.",
        default=25,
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
        help="Seed for train reproducibility. The validation noise is always drawn with the default seed.",
        default=SEED,
    )

    return parser.parse_args()

def main(flags: argparse.Namespace):
    if flags.model_name:
        model_dir = os.path.join(flags.logs, LATENT_FLOW_DIR, flags.model_name)

        if os.path.exists(model_dir):
            raise FileExistsError(f"Model {flags.model_name} already exists.")

    device = setup_device()
    print(f"Device: {device}")

    data_module = LatentDataModule(flags.latents, flags.batch_size, flags.augment)

    L.seed_everything(flags.seed)

    model = LatentFlow(
        objective=flags.objective,
        z_channels=data_module.stats["mean"].numel(),
        channels=flags.channels,
        cond_channels=flags.cond_channels,
        lr=flags.lr,
        max_epochs=flags.epochs,
    )

    trainer = L.Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=flags.epochs,
        log_every_n_steps=10,
        logger=TensorBoardLogger(
            save_dir=flags.logs,
            name=LATENT_FLOW_DIR,
            version=flags.model_name if flags.model_name else None,
            default_hp_metric=False,
        ),
        callbacks=[
            ModelCheckpoint(monitor="loss/val", mode="min", save_last=True),
            # Distinct prefix: a shared name with the best checkpoint would be
            # deleted when the best moves on
            ModelCheckpoint(
                filename="every-{epoch}-{step}",
                every_n_epochs=flags.checkpoint_every,
                save_top_k=-1,
            ),
            LearningRateMonitor("epoch"),
        ]
    )

    trainer.fit(model, data_module)

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
