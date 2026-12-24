import argparse
import os
import pytest
import torch
import torch.nn as nn

from arch.context_flow import data as context_data
from arch.context_flow.data import CONTEXT_CHANNELS
from arch.latent_flow.data import LatentDataModule, normalise
from arch.residual_flow.data import FOLDS, FoldDataModule, ResidualDataModule, patient_folds
from arch.residual_flow.predict import main as predict
from arch.residual_flow.regression import REGRESSION_DIR, main as train_regression
from arch.residual_flow.residual_flow import ResidualFlow
from arch.residual_flow.train import RESIDUAL_FLOW_DIR, main as train

PATIENTS, SLICES = 10, 2

def write_split(root) -> dict[str, torch.Tensor]:
    """ED and ES volumes of SLICES slices per patient, shuffled as arch/mask_ae/encode.py."""
    volumes = torch.arange(2 * PATIENTS).repeat_interleave(SLICES)
    order = torch.randperm(len(volumes))
    volumes = volumes[order]
    latents = 3 + 2 * torch.randn(len(volumes), 4, 16, 16)
    data = {"scans": torch.rand(len(volumes), 1, 128, 128), "volumes": volumes, "eds": volumes % 2 == 0, "latents": latents}
    for split in ("train", "val", "test"):
        torch.save(data, root / f"{split}.pt")
    torch.save({"latents": latents - 1}, root / "train_hflip.pt")
    torch.save({"mean": latents.mean(dim=[0, 2, 3]), "std": latents.std(dim=[0, 2, 3])}, root / "stats.pt")
    return data

def test_folds_are_by_patient(tmp_path):
    torch.manual_seed(0)
    data = write_split(tmp_path)
    scans, patients = data["scans"], data["volumes"] // 2
    # Constant slices do not link patients, a shared scan does
    a, b, c = ((patients == p).nonzero()[:, 0] for p in (3, 7, 8))
    scans[a[0]] = scans[c[0]] = 0
    scans[a[1]] = scans[b[1]]

    folds = patient_folds(scans, data["volumes"])
    assert set(folds.tolist()) == set(range(FOLDS))
    for p in range(PATIENTS):
        assert folds[patients == p].unique().numel() == 1
    assert folds[a[0]] == folds[b[0]]
    assert torch.equal(folds, patient_folds(scans, data["volumes"]))

def test_fold_is_left_out(tmp_path):
    torch.manual_seed(0)
    data = write_split(tmp_path)
    folds = patient_folds(data["scans"], data["volumes"])
    for k in range(FOLDS):
        dm = FoldDataModule(str(tmp_path), 4, True, k)
        kept = torch.tensor(dm.data_train.indices)
        assert set(kept.tolist()) == set((folds != k).nonzero()[:, 0].tolist())
        assert not set((data["volumes"][kept] // 2).tolist()) & set((data["volumes"][folds == k] // 2).tolist())

class OracleVelocity(nn.Module):
    """Exact velocity of the straight path from x_t to a fixed x1."""

    def __init__(self, x1: torch.Tensor):
        super().__init__()
        self.x1 = x1

    def forward(self, cond, x_t, t, control=None):
        return (self.x1 - x_t) / (1 - t.view(-1, 1, 1, 1))

def small_model(**kwargs) -> ResidualFlow:
    return ResidualFlow(channels=[16, 32, 64], cond_channels=[8, 16, 16], **kwargs)

def test_source_target_and_sampling():
    torch.manual_seed(0)
    model = small_model(sigma=0.3).eval()
    inputs = (torch.rand(2, 1, 128, 128), torch.randn(2, 4, 16, 16))
    eps, x1 = torch.randn(2, 2, 4, 16, 16)
    x0 = inputs[1] + 0.3 * eps

    # The output layer is zero at init: the loss is the mean square target,
    # and the samples stay at the source
    with torch.no_grad():
        loss = model.loss(inputs, x1, eps, torch.rand(2))
    torch.testing.assert_close(loss, ((x1 - x0) ** 2).mean())
    z = model.sample(inputs, 4, torch.Generator().manual_seed(1))
    noise = torch.randn(2, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(z, inputs[1] + 0.3 * noise)

    model.unet = OracleVelocity(x1)
    for steps in (1, 5, 20):
        torch.testing.assert_close(model.sample(inputs, steps), x1, atol=1e-5, rtol=1e-4)

def run_flags(root, name: str, **kwargs) -> argparse.Namespace:
    return argparse.Namespace(**{**dict(
        epochs=2, channels=[16, 32, 64], cond_channels=[8, 16, 16], lr=2e-4, batch_size=16, latents=str(root),
        augment=True, checkpoint_every=1, model_name=name, logs=str(root / "logs"), seed=0,
    ), **kwargs})

@pytest.mark.parametrize("context", [False, True])
def test_pipeline(tmp_path, context: bool, monkeypatch):
    torch.manual_seed(0)
    data = write_split(tmp_path)
    order = data["volumes"].argsort(stable=True)
    stacks = [s[:, 0] for s in data["scans"][order].split(SLICES)]
    monkeypatch.setattr(context_data, "load_volumes", lambda split: stacks)

    def last(dir: str, name: str) -> str:
        return os.path.join(tmp_path, "logs", dir, name, "checkpoints", "last.ckpt")

    for k in [*range(FOLDS), None]:
        train_regression(run_flags(tmp_path, f"reg-{k}", fold=k))
    reg = tmp_path / "reg"
    flags = argparse.Namespace(
        fold_paths=[last(REGRESSION_DIR, f"reg-{k}") for k in range(FOLDS)], full_path=last(REGRESSION_DIR, "reg-None"),
        latents=str(tmp_path), out_dir=str(reg), split="train",
    )
    predict(flags)

    stats = torch.load(tmp_path / "stats.pt", weights_only=True)
    z_reg = torch.load(reg / "train.pt", weights_only=True)
    sigma = torch.load(reg / "sigma.pt", weights_only=True)["sigma"]
    error = z_reg - normalise(data["latents"], stats)
    assert sigma == pytest.approx(error.square().mean().sqrt().item(), rel=1e-5)
    assert not (reg / "test.pt").exists()

    flags.fold_paths = flags.fold_paths[::-1]
    with pytest.raises(AssertionError):
        predict(flags)

    dm = ResidualDataModule(str(tmp_path), str(reg), 4, context)
    plain = LatentDataModule(str(tmp_path), 4)
    (scan, z), x1, x0, t = next(iter(dm.val_dataloader()))
    assert scan.shape[1] == (CONTEXT_CHANNELS if context else 1)
    for a, b in zip((x1, x0, t), plain.data_val.tensors[1:]):
        assert torch.equal(a, b[:4])
    z_flip = torch.load(reg / "train_hflip.pt", weights_only=True)
    for i in range(len(dm.data_train)):
        (scan, z), x1 = dm.data_train[i]
        flipped = torch.equal(x1, dm.data_train.latents_flip[i])
        assert torch.equal(z, (z_flip if flipped else z_reg)[i])
        assert torch.equal(scan[0], data["scans"][i, 0].flip(-1) if flipped else data["scans"][i, 0])

    train(run_flags(tmp_path, "flow", regression=str(reg), context=context))
    model = ResidualFlow.load_from_checkpoint(last(RESIDUAL_FLOW_DIR, "flow"), map_location="cpu").eval()
    assert model.hparams.sigma == sigma and model.hparams.context == context
    assert model.sample([scan[None], z[None]], steps=2).shape == (1, 4, 16, 16)
