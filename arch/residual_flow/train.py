import argparse
import os
import lightning as L
import torch

from arch.context_flow.train import base_parser, check_new, get_trainer
from arch.residual_flow.data import ResidualDataModule
from arch.residual_flow.residual_flow import ResidualFlow
from utils.utils import setup_device

RESIDUAL_FLOW_DIR = "residual_flow_acdc"

def parse_args() -> argparse.Namespace:
    parser = base_parser()

    parser.add_argument(
        "--regression",
        type=str,
        help="Directory of the regressed latents and sigma.pt from arch/residual_flow/predict.py.",
        required=True,
    )

    parser.add_argument(
        "--context",
        action="store_true",
        help="Also condition on the neighbouring slices and the phase, as arch/context_flow.",
    )

    return parser.parse_args()

def main(flags: argparse.Namespace):
    assert flags.augment
    check_new(flags, RESIDUAL_FLOW_DIR)
    print(f"Device: {setup_device()}")

    data_module = ResidualDataModule(flags.latents, flags.regression, flags.batch_size, flags.context)
    sigma = torch.load(os.path.join(flags.regression, "sigma.pt"), weights_only=True)["sigma"]
    print(f"sigma: {sigma:.4f}")

    L.seed_everything(flags.seed)

    model = ResidualFlow(
        sigma=sigma,
        context=flags.context,
        z_channels=data_module.stats["mean"].numel(),
        channels=flags.channels,
        cond_channels=flags.cond_channels,
        lr=flags.lr,
        max_epochs=flags.epochs,
    )

    get_trainer(flags, RESIDUAL_FLOW_DIR).fit(model, data_module)

if __name__ == "__main__":
    main(parse_args())
