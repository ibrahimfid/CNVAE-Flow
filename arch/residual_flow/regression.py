import argparse
import lightning as L

from arch.context_flow.train import base_parser, check_new, get_trainer
from arch.latent_flow.latent_flow import LatentFlow
from arch.residual_flow.data import FOLDS, FoldDataModule
from utils.utils import setup_device

REGRESSION_DIR = "residual_regression_acdc"

def parse_args() -> argparse.Namespace:
    parser = base_parser()

    parser.add_argument(
        "--fold",
        type=int,
        choices=range(FOLDS),
        help="Leave out the patients of this fold. If not set, train on the whole training split.",
    )

    return parser.parse_args()

def main(flags: argparse.Namespace):
    check_new(flags, REGRESSION_DIR)
    print(f"Device: {setup_device()}")

    data_module = FoldDataModule(flags.latents, flags.batch_size, flags.augment, flags.fold)

    L.seed_everything(flags.seed)

    model = LatentFlow(
        objective="regression",
        z_channels=data_module.stats["mean"].numel(),
        channels=flags.channels,
        cond_channels=flags.cond_channels,
        lr=flags.lr,
        max_epochs=flags.epochs,
    )

    get_trainer(flags, REGRESSION_DIR).fit(model, data_module)

if __name__ == "__main__":
    main(parse_args())
