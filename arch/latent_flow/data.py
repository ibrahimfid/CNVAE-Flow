import os
import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.const import SEED

LATENTS_PATH = "runs/latents"

def load_stats(root: str) -> dict[str, torch.Tensor]:
    return torch.load(os.path.join(root, "stats.pt"), weights_only=True)

def normalise(z: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    mean = stats["mean"].to(z).view(1, -1, 1, 1)
    std = stats["std"].to(z).view(1, -1, 1, 1)
    return (z - mean) / std

def denormalise(z: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    mean = stats["mean"].to(z).view(1, -1, 1, 1)
    std = stats["std"].to(z).view(1, -1, 1, 1)
    return z * std + mean

class LatentDataModule(L.LightningDataModule):
    """
    Scans and normalised mask latents written by arch/mask_ae/encode.py, for
    the train and val splits. Training batches are (scans, latents).
    Validation batches are (scans, latents, x0, t) with the noise x0 and time t
    drawn once, so that the validation loss of the flow is deterministic.
    """

    def __init__(self, root: str=LATENTS_PATH, batch_size: int=64):
        super().__init__()

        self.batch_size = batch_size
        self.stats = load_stats(root)

        train = torch.load(os.path.join(root, "train.pt"), weights_only=True)
        val = torch.load(os.path.join(root, "val.pt"), weights_only=True)

        self.data_train = TensorDataset(train["scans"], normalise(train["latents"], self.stats))

        latents = normalise(val["latents"], self.stats)
        generator = torch.Generator().manual_seed(SEED)
        x0 = torch.randn(latents.shape, generator=generator)
        t = torch.rand(latents.shape[0], generator=generator)
        self.data_val = TensorDataset(val["scans"], latents, x0, t)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.data_train, batch_size=self.batch_size, shuffle=shuffle)

    def val_dataloader(self, shuffle=False):
        return DataLoader(self.data_val, batch_size=self.batch_size, shuffle=shuffle)
