import argparse
import os
import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from arch.cnvae.cnvae import CNVAE
from arch.latent_flow.data import LatentDataModule
from arch.latent_flow.latent_flow import LatentFlow
from arch.mask_ae.encode import encode_split, latent_stats
from arch.mask_ae.encode_flip import encode_flip
from arch.mask_ae.mask_ae import MaskAE
from arch.nvae.utils import ID_TO_ARCH
from arch.patient_cv.data import FoldDataModule
from utils.const import LOGS_PATH, SEED
from utils.utils import setup_device

PATIENT_CV_DIR = "patient_cv_acdc"
EPOCHS = {"ae": 100, "flow": 400, "diffusion": 400, "cnvae": 200}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "kind",
        type=str,
        choices=["ae", "encode", "flow", "diffusion", "cnvae"],
        help="Model to train, or encoding of the masks of the fold with its autoencoder.",
    )

    parser.add_argument(
        "--fold",
        type=int,
        help="Fold whose held-out patients are left out.",
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        help="Max number of epochs. Defaults to that of the runs on the official split.",
    )

    parser.add_argument(
        "--ae_path",
        type=str,
        help="Checkpoint of the autoencoder of the fold (encode only).",
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of {train,val,train_hflip,stats}.pt of the fold, written by encode and read by flow and diffusion.",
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
        help="Seed for train reproducibility. This does not affect the folds.",
        default=SEED,
    )

    return parser.parse_args()

def get_model(kind: str, epochs: int) -> L.LightningModule:
    """Models with the hyperparameters of their runs on the official split."""
    if kind == "ae":
        return MaskAE(latent_noise=0.3, max_epochs=epochs)
    if kind in ("flow", "diffusion"):
        return LatentFlow(kind, max_epochs=epochs)

    config = ID_TO_ARCH["default"]
    return CNVAE(
        initial_channels=4,
        num_groups_per_layer=config["num_groups_per_layer"],
        is_layer_shared=config["is_layer_shared"],
        initial_downsample_factor=config["initial_downsample_factor"],
        max_epochs=epochs,
        cbeta_per_layer=[1.0, 1.0, 1.0],
        beta_per_layer=[3.0, 3.0, 3.0],
        kl_warmup_steps=6420,
        spectral_norm=True,
    )

def trained_patients(path: str) -> dict[str, list[int]]:
    """Training and validation patients of a checkpoint trained with FoldDataModule."""
    return torch.load(path, map_location="cpu", weights_only=False)["datamodule_hyper_parameters"]["patients"]

def encode_fold(ae_path: str, data_module: FoldDataModule, root: str, device: torch.device):
    """
    Latents of the training and validation masks of a fold, in the files read
    by LatentDataModule. The held-out masks are never encoded.
    """
    assert trained_patients(ae_path) == data_module.patients
    model = MaskAE.load_from_checkpoint(ae_path, map_location=device).eval()
    os.makedirs(root, exist_ok=True)

    for split, data in (("train", data_module.data_train), ("val", data_module.data_val)):
        out = encode_split(model, data.scans, data.masks, device, batch_size=64)
        out["patients"] = torch.tensor(data_module.patients[split])
        torch.save(out, os.path.join(root, f"{split}.pt"))
        print(f"{split}: latents {tuple(out['latents'].shape)}")

        if split == "train":
            stats = latent_stats(out["latents"])
            with open(os.path.join(root, "ae_path.txt"), "w") as f:
                f.write(os.path.realpath(ae_path))
            torch.save(stats, os.path.join(root, "stats.pt"))
            torch.save(encode_flip(model, out, device, batch_size=64), os.path.join(root, "train_hflip.pt"))
            print(f"mean {stats['mean'].tolist()}, std {stats['std'].tolist()}")

def get_trainer(flags: argparse.Namespace, epochs: int) -> L.Trainer:
    return L.Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=epochs,
        # Less than the number of steps per epoch at batch size 64
        log_every_n_steps=10,
        logger=TensorBoardLogger(
            save_dir=flags.logs,
            name=PATIENT_CV_DIR,
            version=flags.model_name,
            default_hp_metric=False,
        ),
        callbacks=[
            ModelCheckpoint(monitor="loss/val", mode="min", save_last=True),
            LearningRateMonitor("epoch"),
        ]
    )

def main(flags: argparse.Namespace):
    device = setup_device()
    print(f"Device: {device}")

    if flags.kind == "encode":
        encode_fold(flags.ae_path, FoldDataModule(flags.fold), flags.latents, device)
        return

    if os.path.exists(os.path.join(flags.logs, PATIENT_CV_DIR, flags.model_name)):
        raise FileExistsError(f"Model {flags.model_name} already exists.")

    if flags.kind in ("flow", "diffusion"):
        data_module = LatentDataModule(flags.latents, augment=True)
    else:
        data_module = FoldDataModule(flags.fold, augment=True)

    L.seed_everything(flags.seed)
    epochs = flags.epochs or EPOCHS[flags.kind]
    get_trainer(flags, epochs).fit(get_model(flags.kind, epochs), data_module)

if __name__ == "__main__":
    main(parse_args())
