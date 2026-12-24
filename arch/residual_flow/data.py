import os
import torch
from torch.utils.data import Dataset, StackDataset, Subset

from arch.context_flow.data import load_context
from arch.latent_flow.data import LATENTS_PATH, LatentDataModule
from utils.const import SEED

FOLDS = 5

def patient_folds(scans: torch.Tensor, volumes: torch.Tensor) -> torch.Tensor:
    """
    Fold in [0, FOLDS) of each slice, the same for all slices of a patient.
    Patients that share an identical, non-constant scan are the same
    acquisition under two numbers (074 and 076 in ACDC) and get the same fold.
    """
    patients = volumes // 2
    owner = {}
    for scan, p in zip(scans, patients.tolist()):
        if scan.max() > scan.min():
            q = owner.setdefault(scan.numpy().tobytes(), p)
            if q != p:
                patients = torch.where(patients == p, patients.new_tensor(q), patients)

    ids = patients.unique()
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(SEED))
    fold = torch.empty(int(ids.max()) + 1, dtype=torch.long)
    fold[ids[order]] = torch.arange(len(ids)) % FOLDS
    return fold[patients]

class FoldDataModule(LatentDataModule):
    """LatentDataModule without the patients of @fold in the training split, if not None."""

    def __init__(
        self,
        root: str=LATENTS_PATH,
        batch_size: int=64,
        augment: bool=False,
        fold: int | None=None,
    ):
        super().__init__(root, batch_size, augment)

        if fold is not None:
            train = torch.load(os.path.join(root, "train.pt"), weights_only=True)
            folds = patient_folds(train["scans"], train["volumes"])
            self.data_train = Subset(self.data_train, (folds != fold).nonzero()[:, 0].tolist())

def load_inputs(root: str, regression: str, split: str, context: bool=False) -> list[torch.Tensor]:
    """
    Scans of a split, with their context if @context, and the regressed latents
    written by arch/residual_flow/predict.py in @regression.
    """
    if context:
        scans = load_context(root, split)
    else:
        scans = torch.load(os.path.join(root, f"{split}.pt"), weights_only=True)["scans"]
    z_reg = torch.load(os.path.join(regression, f"{split}.pt"), weights_only=True)
    assert len(scans) == len(z_reg)
    return [scans, z_reg]

class ResidualFlipDataset(Dataset):
    """FlipDataset whose items are ((scan, z_reg), z)."""

    def __init__(
        self,
        scans: torch.Tensor,
        z_reg: torch.Tensor,
        z_reg_flip: torch.Tensor,
        latents: torch.Tensor,
        latents_flip: torch.Tensor,
    ):
        assert len(scans) == len(z_reg) and z_reg.shape == z_reg_flip.shape == latents.shape == latents_flip.shape
        self.scans = scans
        self.z_reg = z_reg
        self.z_reg_flip = z_reg_flip
        self.latents = latents
        self.latents_flip = latents_flip

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, idx: int) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if torch.rand(()) < 0.5:
            return (self.scans[idx].flip(-1), self.z_reg_flip[idx]), self.latents_flip[idx]
        return (self.scans[idx], self.z_reg[idx]), self.latents[idx]

class ResidualDataModule(LatentDataModule):
    """
    LatentDataModule, always with flips, whose scans are the pairs (scan,
    regressed latent). The regressed latents of the training split are
    out-of-fold. The validation noise and times are those of LatentDataModule.
    """

    def __init__(
        self,
        root: str,
        regression: str,
        batch_size: int=64,
        context: bool=False,
    ):
        super().__init__(root, batch_size, augment=True)

        scans, z_reg = load_inputs(root, regression, "train", context)
        z_reg_flip = torch.load(os.path.join(regression, "train_hflip.pt"), weights_only=True)
        self.data_train = ResidualFlipDataset(
            scans, z_reg, z_reg_flip, self.data_train.latents, self.data_train.latents_flip,
        )
        inputs = StackDataset(*load_inputs(root, regression, "val", context))
        self.data_val = StackDataset(inputs, *self.data_val.tensors[1:])
