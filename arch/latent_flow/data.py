import os
import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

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

class FlipDataset(Dataset):
    """
    Each item is (scan, z) or, with probability 0.5, the flipped scan and the
    latent of the flipped mask, as RandomHorizontalFlip in ACDCDataset.
    """

    def __init__(self, scans: torch.Tensor, latents: torch.Tensor, latents_flip: torch.Tensor):
        assert scans.shape[0] == latents.shape[0] and latents.shape == latents_flip.shape
        self.scans = scans
        self.latents = latents
        self.latents_flip = latents_flip

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(()) < 0.5:
            return self.scans[idx].flip(-1), self.latents_flip[idx]
        return self.scans[idx], self.latents[idx]

class LatentDataModule(L.LightningDataModule):
    """
    Scans and normalised mask latents written by arch/mask_ae/encode.py, for
    the train and val splits. Training batches are (scans, latents).
    Validation batches are (scans, latents, x0, t) with the noise x0 and time t
    drawn once, so that the validation loss of the flow is deterministic.
    With @augment, training uses train_hflip.pt from arch/mask_ae/encode_flip.py.
    Both are normalised with the statistics of the unflipped training latents.
    """

    def __init__(self, root: str=LATENTS_PATH, batch_size: int=64, augment: bool=False):
        super().__init__()
        # Records root and augment in hparams.yaml and the checkpoints
        self.save_hyperparameters()

        self.batch_size = batch_size
        self.stats = load_stats(root)

        train = torch.load(os.path.join(root, "train.pt"), weights_only=True)
        val = torch.load(os.path.join(root, "val.pt"), weights_only=True)

        latents = normalise(train["latents"], self.stats)
        if augment:
            flip = torch.load(os.path.join(root, "train_hflip.pt"), weights_only=True)
            self.data_train = FlipDataset(train["scans"], latents, normalise(flip["latents"], self.stats))
        else:
            self.data_train = TensorDataset(train["scans"], latents)

        latents = normalise(val["latents"], self.stats)
        generator = torch.Generator().manual_seed(SEED)
        x0 = torch.randn(latents.shape, generator=generator)
        t = torch.rand(latents.shape[0], generator=generator)
        self.data_val = TensorDataset(val["scans"], latents, x0, t)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.data_train, batch_size=self.batch_size, shuffle=shuffle)

    def val_dataloader(self, shuffle=False):
        return DataLoader(self.data_val, batch_size=self.batch_size, shuffle=shuffle)
