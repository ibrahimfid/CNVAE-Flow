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

def load_scan_latents(root: str) -> dict[str, torch.Tensor]:
    """
    Stable Diffusion latents of the scans of each split, normalised with the
    statistics of the training split.
    """
    sd = torch.load(os.path.join(root, "scan_latents.pt"), weights_only=True)
    return {
        split: normalise(sd[split], sd)
        for split in ("train", "val", "test", "train_hflip")
    }

class FlipDataset(Dataset):
    """
    Each item is (scan, z) or, with probability 0.5, the flipped scan and the
    latent of the flipped mask, as RandomHorizontalFlip in ACDCDataset.
    @scans_flip replaces the flipped scans, for scans given as latents.
    """

    def __init__(
        self,
        scans: torch.Tensor,
        latents: torch.Tensor,
        latents_flip: torch.Tensor,
        scans_flip: torch.Tensor | None=None,
    ):
        assert scans.shape[0] == latents.shape[0] and latents.shape == latents_flip.shape
        self.scans = scans
        self.latents = latents
        self.latents_flip = latents_flip
        self.scans_flip = scans_flip

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(()) < 0.5:
            scan = self.scans[idx].flip(-1) if self.scans_flip is None else self.scans_flip[idx]
            return scan, self.latents_flip[idx]
        return self.scans[idx], self.latents[idx]

class LatentDataModule(L.LightningDataModule):
    """
    Scans and normalised mask latents written by arch/mask_ae/encode.py, for
    the train and val splits. Training batches are (scans, latents).
    Validation batches are (scans, latents, x0, t) with the noise x0 and time t
    drawn once, so that the validation loss of the flow is deterministic.
    With @augment, training uses train_hflip.pt from arch/mask_ae/encode_flip.py.
    Both are normalised with the statistics of the unflipped training latents.
    With scans="sd", the scans are replaced by their normalised Stable
    Diffusion latents from arch/sd_vae/encode_scans.py.
    """

    def __init__(
        self,
        root: str=LATENTS_PATH,
        batch_size: int=64,
        augment: bool=False,
        scans: str="pixels",
    ):
        super().__init__()
        # Records root and augment in hparams.yaml and the checkpoints
        self.save_hyperparameters()

        self.batch_size = batch_size
        self.stats = load_stats(root)

        assert scans in ("pixels", "sd")
        train = torch.load(os.path.join(root, "train.pt"), weights_only=True)
        val = torch.load(os.path.join(root, "val.pt"), weights_only=True)

        scans_flip = None
        if scans == "sd":
            sd = load_scan_latents(root)
            train["scans"], val["scans"], scans_flip = sd["train"], sd["val"], sd["train_hflip"]

        latents = normalise(train["latents"], self.stats)
        if augment:
            flip = torch.load(os.path.join(root, "train_hflip.pt"), weights_only=True)
            latents_flip = normalise(flip["latents"], self.stats)
            self.data_train = FlipDataset(train["scans"], latents, latents_flip, scans_flip)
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
