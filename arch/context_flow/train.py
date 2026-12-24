import argparse
import os
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from arch.context_flow.context_flow import ContextFlow
from arch.context_flow.data import ContextDataModule
from arch.latent_flow.data import LATENTS_PATH
from utils.const import LOGS_PATH, SEED
from utils.utils import setup_device

CONTEXT_FLOW_DIR = "context_flow_acdc"

def base_parser() -> argparse.ArgumentParser:
    """Flags shared with arch/residual_flow, with the defaults of arch/latent_flow/train.py."""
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
        required=True,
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

    return parser

def check_new(flags: argparse.Namespace, dir: str):
    if os.path.exists(os.path.join(flags.logs, dir, flags.model_name)):
        raise FileExistsError(f"Model {flags.model_name} already exists.")

def get_trainer(flags: argparse.Namespace, dir: str) -> L.Trainer:
    # Same trainer and callbacks as arch/latent_flow/train.py
    return L.Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=flags.epochs,
        log_every_n_steps=10,
        logger=TensorBoardLogger(
            save_dir=flags.logs,
            name=dir,
            version=flags.model_name,
            default_hp_metric=False,
        ),
        callbacks=[
            ModelCheckpoint(monitor="loss/val", mode="min", save_last=True),
            ModelCheckpoint(
                filename="every-{epoch}-{step}",
                every_n_epochs=flags.checkpoint_every,
                save_top_k=-1,
            ),
            LearningRateMonitor("epoch"),
        ]
    )

def main(flags: argparse.Namespace):
    check_new(flags, CONTEXT_FLOW_DIR)
    print(f"Device: {setup_device()}")

    data_module = ContextDataModule(flags.latents, flags.batch_size, flags.augment)

    L.seed_everything(flags.seed)

    model = ContextFlow(
        z_channels=data_module.stats["mean"].numel(),
        channels=flags.channels,
        cond_channels=flags.cond_channels,
        lr=flags.lr,
        max_epochs=flags.epochs,
    )

    get_trainer(flags, CONTEXT_FLOW_DIR).fit(model, data_module)

if __name__ == "__main__":
    main(base_parser().parse_args())
