import argparse
import json
import os
import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.acdc import ACDCDataset
from utils.const import ACDC, MASK_NUM_CLASSES, SEED

NUM_FOLDS = 5
# Same acquisition under two patient numbers
TWINS = (74, 76)

def load_slices() -> dict[str, torch.Tensor]:
    """
    All slices of the 100 training patients, ordered by patient, phase (ED
    then ES) and position. "scans" is (N, 1, H, W) in [0, 1] and "labels" is
    (N, H, W). "volume" is 2 (patient - 1) + phase, "z" the position in the
    stack, "size" the number of slices of the stack and "ml" the volume of one
    pixel. The affine written by the preprocessing holds the spacing after the
    crop and the resize. The test file is not read.
    """
    subjects = torch.load(ACDC.TRAIN_PATH, map_location="cpu", weights_only=False)
    out = {k: [] for k in ("scans", "labels", "patient", "phase", "z", "size", "condition", "ml")}

    for p, s in enumerate(subjects, start=1):
        for phase, (scan, mask) in enumerate(((s.ed_scan, s.ed_mask), (s.es_scan, s.es_mask))):
            assert scan.shape == mask.shape
            n = scan.shape[-1]
            out["scans"].append(scan.data.permute(3, 0, 1, 2).float())
            out["labels"].append(mask.data[0].permute(2, 0, 1).to(torch.uint8))
            out["z"].append(torch.arange(n))
            out["ml"].append(torch.full((n,), float(np.prod(mask.spacing)) / 1000, dtype=torch.float64))
            for key, value in (("patient", p), ("phase", phase), ("size", n), ("condition", ACDC.condition_to_idx[s.condition])):
                out[key].append(torch.full((n,), value))

    out = {k: torch.cat(v) for k, v in out.items()}
    out["volume"] = 2 * (out["patient"] - 1) + out["phase"]
    return out

def make_folds(conditions: dict[int, int], seed: int=SEED) -> list[dict[str, list[int]]]:
    """
    Partition of the patients in NUM_FOLDS folds with the same number of
    patients of each condition. In each fold, "held" is the held-out part,
    "val" has two other patients per condition for the choice of the
    checkpoint and "train" has the rest. TWINS are never separated.
    @conditions maps each patient to its condition.
    """
    rng = np.random.default_rng(seed)
    folds = [{"train": [], "val": [], "held": []} for _ in range(NUM_FOLDS)]

    for c in sorted(set(conditions.values())):
        patients = rng.permutation([p for p in sorted(conditions) if conditions[p] == c])
        rows = patients.reshape(NUM_FOLDS, -1)

        if TWINS[0] in rows:
            row = np.flatnonzero((rows == TWINS[0]).any(1))[0]
            if TWINS[1] not in rows[row]:
                col = np.flatnonzero(rows[row] != TWINS[0])[0]
                rows[rows == TWINS[1]] = rows[row, col]
                rows[row, col] = TWINS[1]

        for k, fold in enumerate(folds):
            others = np.delete(rows, k, axis=0).ravel()
            val = rng.choice(others, 2, replace=False)
            while np.isin(TWINS, val).sum() == 1:
                val = rng.choice(others, 2, replace=False)
            fold["held"] += rows[k].tolist()
            fold["val"] += val.tolist()
            fold["train"] += np.setdiff1d(others, val).tolist()

    return [{part: sorted(p) for part, p in fold.items()} for fold in folds]

def get_folds(slices: dict[str, torch.Tensor]) -> list[dict[str, list[int]]]:
    return make_folds(dict(zip(slices["patient"].tolist(), slices["condition"].tolist())))

def select(slices: dict[str, torch.Tensor], patients: list[int]) -> dict[str, torch.Tensor]:
    idx = torch.isin(slices["patient"], torch.tensor(patients))
    return {k: v[idx] for k, v in slices.items()}

def one_hot_masks(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels.long(), MASK_NUM_CLASSES).permute(0, 3, 1, 2).float()

class FoldDataModule(L.LightningDataModule):
    """
    Slices of the training and validation patients of one fold, in the format
    of ACDCDataModule. The held-out patients are not kept.
    """

    def __init__(self, fold: int, batch_size: int=8, augment: bool=False):
        super().__init__()

        self.batch_size = batch_size
        slices = load_slices()
        self.patients = {part: get_folds(slices)[fold][part] for part in ("train", "val")}
        # The patients are saved in the checkpoints and checked before sampling
        self.save_hyperparameters({"fold": fold, "batch_size": batch_size, "augment": augment, "patients": self.patients})
        self.data_train = self._dataset(select(slices, self.patients["train"]), augment)
        self.data_val = self._dataset(select(slices, self.patients["val"]), False)

    def _dataset(self, s: dict[str, torch.Tensor], augment: bool) -> ACDCDataset:
        return ACDCDataset(s["scans"], one_hot_masks(s["labels"]), s["condition"].float(), (s["phase"] == 0).float(), augment=augment)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.data_train, batch_size=self.batch_size, shuffle=shuffle)

    def val_dataloader(self, shuffle=False):
        return DataLoader(self.data_val, batch_size=self.batch_size, shuffle=shuffle)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, help="JSON file of the folds.", required=True)
    flags = parser.parse_args()

    slices = load_slices()
    folds = get_folds(slices)
    os.makedirs(os.path.dirname(flags.out), exist_ok=True)
    with open(flags.out, "w") as f:
        json.dump({"seed": SEED, "folds": folds}, f)

    for k, fold in enumerate(folds):
        print(f"fold {k}: " + ", ".join(f"{part} {len(p)} patients, {len(select(slices, p)['z'])} slices" for part, p in fold.items()))
