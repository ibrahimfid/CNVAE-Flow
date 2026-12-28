import argparse
import os
import time
import torch

from arch.latent_flow.latent_flow import LatentFlow
from arch.patient_cv.data import get_folds, load_slices, select
from arch.patient_cv.sample import Generator, draw_noise
from arch.patient_cv.train import trained_patients
from utils.const import SEED
from utils.utils import setup_device

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold",
        type=int,
        help="Fold of the models.",
        required=True,
    )

    parser.add_argument(
        "--part",
        type=str,
        choices=["held", "train", "val"],
        help="Patients of the fold to sample.",
        default="held",
    )

    parser.add_argument(
        "--ae_path",
        type=str,
        help="Checkpoint of the autoencoder of the fold.",
        required=True,
    )

    parser.add_argument(
        "--model_paths",
        type=str,
        nargs="+",
        help="Checkpoints of latent generators trained on the fold or on a subset of its training patients.",
        required=True,
    )

    parser.add_argument(
        "--outs",
        type=str,
        nargs="+",
        help="Output file of each model. Existing files are skipped.",
        required=True,
    )

    parser.add_argument(
        "--samples",
        type=int,
        help="Number of samples per slice.",
        default=32,
    )

    parser.add_argument(
        "--slices",
        type=int,
        help="First slices only (dry run).",
    )

    return parser.parse_args()

def latents_of(model_path: str) -> str:
    """Directory of the latents that a generator was trained on."""
    return torch.load(model_path, map_location="cpu", weights_only=False)["datamodule_hyper_parameters"]["root"]

def check_model(fold: dict[str, list[int]], ae_path: str, latents: str) -> list[int]:
    """
    The autoencoder is that of @fold, and the generator trained on @latents saw
    training and validation patients of @fold only. Returns its training patients.
    """
    seen = {part: fold[part] for part in ("train", "val")}
    assert not set(fold["held"]) & set(seen["train"] + seen["val"])
    assert trained_patients(ae_path) == seen
    with open(os.path.join(latents, "ae_path.txt")) as f:
        assert os.path.samefile(f.read(), ae_path)

    patients = {part: torch.load(os.path.join(latents, f"{part}.pt"), weights_only=True, mmap=True)["patients"].tolist() for part in seen}
    assert patients["val"] == seen["val"] and set(patients["train"]) <= set(seen["train"])
    return patients["train"]

def sample_model(generator: Generator, scans: torch.Tensor, noise: torch.Tensor, batch_size: int=4) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixels of RV, MYO and LV in each sample (N, K, 3), and mean of the softmax probabilities (N, 4, H, W)."""
    areas, means = [], []
    for x, e in zip(scans.split(batch_size), noise.split(batch_size)):
        probs = generator.probs(x, [e])
        labels = probs.argmax(2)
        areas.append(torch.stack([(labels == c).sum((2, 3)) for c in (1, 2, 3)], dim=2).int().cpu())
        means.append(probs.mean(1).half().cpu())
    return torch.cat(areas), torch.cat(means)

def main(flags: argparse.Namespace):
    assert len(flags.model_paths) == len(flags.outs) == len(set(flags.outs))
    device = setup_device()
    print(f"Device: {device}")

    slices = load_slices()
    fold = get_folds(slices)[flags.fold]
    data = {k: v[:flags.slices] for k, v in select(slices, fold[flags.part]).items()}
    noise = None

    for path, out in zip(flags.model_paths, flags.outs):
        if os.path.exists(out):
            print(f"skip: {out} exists")
            continue

        start = time.time()
        latents = latents_of(path)
        patients = check_model(fold, flags.ae_path, latents)
        assert LatentFlow.load_from_checkpoint(path, map_location="cpu").hparams.objective in ("flow", "diffusion")
        generator = Generator("latent", path, device, flags.ae_path, latents)
        if noise is None:
            # The noise of arch/patient_cv/sample.py, the same for all models
            noise, = draw_noise(data["volume"], flags.samples, generator.shapes, (), SEED + flags.fold)

        areas, mean = sample_model(generator, data["scans"], noise)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save({
            "areas": areas,
            # Only the held-out patients need mean masks
            **({"mean": mean} if flags.part == "held" else {}),
            **{k: data[k] for k in ("patient", "phase", "z")},
            "trained": torch.tensor(patients),
            "model_path": path,
            "flags": {k: v for k, v in vars(flags).items() if k not in ("model_paths", "outs")},
        }, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(f"{os.path.basename(out)}: trained on {len(patients)} patients, {len(data['z'])} slices, {time.time() - start:.0f} s", flush=True)

if __name__ == "__main__":
    main(parse_args())
