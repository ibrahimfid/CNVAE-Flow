import argparse
import os
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from arch.latent_cnvae.latent_cnvae import LatentCNVAE
from arch.latent_flow.data import LATENTS_PATH, LatentDataModule
from arch.nvae.utils import ID_TO_ARCH
from utils.const import LOGS_PATH, SEED
from utils.utils import setup_device

LATENT_CNVAE_DIR = "latent_cnvae_acdc"

def parse_args() -> argparse.Namespace:
    def list_float(arg: str) -> list[float]:
        return list(map(float, arg.split(",")))

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        help="Max number of epochs.",
        default=200,
    )

    parser.add_argument(
        "--arch",
        type=str,
        help="Groups per layer, from ID_TO_ARCH in arch/nvae/utils.py; the initial downsample factor is always 1.",
        choices=ID_TO_ARCH.keys(),
        default="default",
    )

    parser.add_argument(
        "--projected_channels",
        type=int,
        help="Number of channels the latents are projected to by the stems, at 16x16.",
        default=32,
    )

    parser.add_argument(
        "--z_channels",
        type=int,
        help="Number of channels of the CNVAE latent variables at each layer.",
        default=20,
    )

    parser.add_argument(
        "--recon_sigma",
        type=float,
        help="Standard deviation of the Gaussian likelihood of the normalised mask latent.",
        default=0.1,
    )

    parser.add_argument(
        "--warmup_steps",
        type=int,
        help="Number of steps for KL divergence linear deterministic warmup.",
        default=6420,
    )

    parser.add_argument(
        "--betas",
        type=list_float,
        help="Weights of KL(q || p_cond) for each layer, shallowest first.",
        default=[3.0, 3.0, 3.0],
    )

    parser.add_argument(
        "--cbetas",
        type=list_float,
        help="Weights of KL(p_cond || p_uncond) for each layer, shallowest first.",
        default=[1.0, 1.0, 1.0],
    )

    parser.add_argument(
        "--zero_top_prior",
        action=argparse.BooleanOptionalAction,
        help="If set, the decoder starts from a fixed zero 4x4 grid instead of a learned one.",
        default=False,
    )

    parser.add_argument(
        "--spectral_norm",
        action=argparse.BooleanOptionalAction,
        help="If set, apply PyTorch spectral normalisation to every convolution.",
        default=False,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        help="Batch size.",
        default=8,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of {train,val}.pt, stats.pt and scan_latents.pt.",
        default=LATENTS_PATH,
    )

    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        help="If set, flip training pairs horizontally with probability 0.5, as the CNVAE --augment.",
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
        help="Seed for train reproducibility. The validation noise is always drawn with the default seed.",
        default=SEED,
    )

    return parser.parse_args()

def main(flags: argparse.Namespace):
    if flags.model_name:
        model_dir = os.path.join(flags.logs, LATENT_CNVAE_DIR, flags.model_name)

        if os.path.exists(model_dir):
            raise FileExistsError(f"Model {flags.model_name} already exists.")

    device = setup_device()
    print(f"Device: {device}")

    data_module = LatentDataModule(flags.latents, flags.batch_size, flags.augment, scans="sd")

    L.seed_everything(flags.seed)

    arch_config = ID_TO_ARCH[flags.arch]

    model = LatentCNVAE(
        recon_sigma=flags.recon_sigma,
        out_channels=data_module.stats["mean"].numel(),
        initial_channels=flags.projected_channels,
        z_channels=flags.z_channels,
        num_groups_per_layer=arch_config["num_groups_per_layer"],
        is_layer_shared=arch_config["is_layer_shared"],
        max_epochs=flags.epochs,
        cbeta_per_layer=flags.cbetas,
        beta_per_layer=flags.betas,
        kl_warmup_steps=flags.warmup_steps,
        zero_top_prior=flags.zero_top_prior,
        spectral_norm=flags.spectral_norm,
    )

    trainer = L.Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=flags.epochs,
        logger=TensorBoardLogger(
            save_dir=flags.logs,
            name=LATENT_CNVAE_DIR,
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
