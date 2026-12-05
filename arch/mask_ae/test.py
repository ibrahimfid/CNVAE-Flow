import argparse
import os
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger

from arch.mask_ae.mask_ae import MaskAE
from arch.mask_ae.train import MASK_AE_DIR
from utils.const import LOGS_PATH, SEED
from data_modules.acdc import ACDC3DDataModule
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to model checkpoint.",
        required=True,
    )

    parser.add_argument(
        "--logs",
        type=str,
        help="Root save directory for logs.",
        default=LOGS_PATH,
    )

    return parser.parse_args()

def main(flags: argparse.Namespace):
    device = setup_device()
    print(f"Device: {device}")

    L.seed_everything(SEED)

    data_module = ACDC3DDataModule()

    L.seed_everything(SEED)

    model = MaskAE.load_from_checkpoint(flags.model_path)

    # <logs>/<MASK_AE_DIR>/<model_name>/checkpoints/<file>.ckpt
    model_name = os.path.basename(os.path.dirname(os.path.dirname(flags.model_path)))

    trainer = L.Trainer(
        accelerator="auto",
        devices="auto",
        logger=TensorBoardLogger(
            save_dir=flags.logs,
            name=MASK_AE_DIR,
            version=model_name,
            default_hp_metric=False,
        ),
    )

    trainer.test(model, data_module)

if __name__ == "__main__":
    flags = parse_args()
    main(flags)
