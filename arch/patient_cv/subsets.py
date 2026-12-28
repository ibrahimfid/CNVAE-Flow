import argparse
import os
import shutil
import numpy as np
import torch

from arch.patient_cv.data import TWINS, get_folds, load_slices, select
from utils.const import SEED

# Partitions of the training patients of a fold in two halves; the halves of
# the first ones are split again in two quarters
NUM_PARTITIONS = 4
NUM_QUARTERED = 2

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold",
        type=int,
        help="Fold whose training patients are split.",
        required=True,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of the latents of the fold. The subset <name> is written in <latents>-<name>.",
        required=True,
    )

    return parser.parse_args()

def make_quarters(conditions: dict[int, int], rng: np.random.Generator, first: int) -> list[list[int]]:
    """
    Random partition of the patients in four quarters, with 3 or 4 of the 14
    patients of each condition. The two first and the two last quarters are
    halves with 7 patients of each condition. TWINS are never separated.
    @conditions maps each patient to its condition; @first chooses which
    quarters are the larger ones for the first condition.
    """
    quarters = [[] for _ in range(4)]
    for i, c in enumerate(sorted(set(conditions.values()))):
        patients = rng.permutation([p for p in sorted(conditions) if conditions[p] == c])
        assert len(patients) == 14
        sizes = (3, 4, 3, 4) if (i + first) % 2 == 0 else (4, 3, 4, 3)
        quarter = np.repeat(np.arange(4), sizes)

        a, b = (np.flatnonzero(patients == p) for p in TWINS)
        assert len(a) == len(b)
        if len(a) and quarter[a[0]] != quarter[b[0]]:
            # The second twin takes the place of another patient of the quarter of the first
            other = np.flatnonzero((quarter == quarter[a[0]]) & (patients != TWINS[0]))[0]
            patients[[b[0], other]] = patients[[other, b[0]]]

        for q in range(4):
            quarters[q] += patients[quarter == q].tolist()
    return [sorted(q) for q in quarters]

def make_subsets(conditions: dict[int, int], fold: int, seed: int=SEED) -> dict[str, list[int]]:
    """
    Subsets of the training patients of a fold: halves h<p>a and h<p>b of the
    partition p, and quarters q<p>a, q<p>b (of h<p>a), q<p>c and q<p>d (of h<p>b).
    """
    rng = np.random.default_rng((seed, fold))
    out = {}
    for p in range(1, NUM_PARTITIONS + 1):
        quarters = make_quarters(conditions, rng, p)
        out[f"h{p}a"], out[f"h{p}b"] = (sorted(quarters[i] + quarters[i + 1]) for i in (0, 2))
        if p <= NUM_QUARTERED:
            out.update({f"q{p}{x}": q for x, q in zip("abcd", quarters)})
    return out

def get_subsets(slices: dict[str, torch.Tensor], fold: int) -> dict[str, list[int]]:
    condition = dict(zip(slices["patient"].tolist(), slices["condition"].tolist()))
    return make_subsets({p: condition[p] for p in get_folds(slices)[fold]["train"]}, fold)

def write_subset(latents: str, out: str, patient: torch.Tensor, patients: list[int]):
    """
    Latents of the fold in @latents restricted to the training slices of
    @patients, in the files read by LatentDataModule. @patient is the patient
    of each training slice. The validation patients, the autoencoder and the
    normalisation are those of the fold.
    """
    keep = torch.isin(patient, torch.tensor(patients))
    assert sorted(patient[keep].unique().tolist()) == patients
    os.makedirs(out, exist_ok=True)

    for name, idx in (("train", keep), ("train_hflip", keep), ("val", slice(None))):
        data = torch.load(os.path.join(latents, f"{name}.pt"), weights_only=True)
        if name != "val":
            assert len(data["latents"]) == len(patient)
        saved = {k: data[k][idx].clone() for k in ("latents", "scans") if k in data}
        if name == "train":
            saved["patients"] = torch.tensor(patients)
        elif name == "val":
            saved["patients"] = data["patients"]
        torch.save(saved, os.path.join(out, f"{name}.pt"))

    for name in ("stats.pt", "ae_path.txt"):
        shutil.copyfile(os.path.join(latents, name), os.path.join(out, name))

def main(flags: argparse.Namespace):
    slices = load_slices()
    train = get_folds(slices)[flags.fold]["train"]
    assert torch.load(os.path.join(flags.latents, "train.pt"), weights_only=True, mmap=True)["patients"].tolist() == train
    patient = select(slices, train)["patient"]

    for name, patients in get_subsets(slices, flags.fold).items():
        write_subset(flags.latents, f"{flags.latents}-{name}", patient, patients)
        print(f"{name}: {len(patients)} patients, {torch.isin(patient, torch.tensor(patients)).sum()} slices")

if __name__ == "__main__":
    main(parse_args())
