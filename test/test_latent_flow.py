import argparse
import os
import pytest
import torch
import torch.nn as nn

from arch.latent_flow.data import LatentDataModule, denormalise, normalise
from arch.latent_flow.latent_flow import LatentFlow
from arch.latent_flow.train import main

def small_model(objective: str) -> LatentFlow:
    return LatentFlow(objective, channels=[16, 32, 64], cond_channels=[8, 16, 16])

@pytest.mark.parametrize("objective", ["flow", "diffusion", "regression"])
def test_shapes(objective: str):
    torch.manual_seed(0)
    model = small_model(objective).eval()
    scans = torch.rand(3, 1, 128, 128)
    x1 = torch.randn(3, 4, 16, 16)

    assert model.sample(scans, steps=2).shape == (3, 4, 16, 16)
    assert model.loss(scans, x1).shape == ()
    assert hasattr(model.unet, "time_mlp") == (objective != "regression")

class OracleVelocity(nn.Module):
    """Exact velocity of the straight path from x_t to a fixed x1."""

    def __init__(self, x1: torch.Tensor):
        super().__init__()
        self.x1 = x1

    def forward(self, cond, x_t, t):
        return (self.x1 - x_t) / (1 - t.view(-1, 1, 1, 1))

@pytest.mark.parametrize("steps", [1, 20])
def test_euler_with_exact_velocity_reaches_data(steps: int):
    torch.manual_seed(0)
    model = small_model("flow").eval()
    x1 = torch.randn(2, 4, 16, 16)
    model.unet = OracleVelocity(x1)

    torch.testing.assert_close(model.sample(torch.rand(2, 1, 128, 128), steps), x1)

def test_flow_loss_target():
    torch.manual_seed(0)
    model = small_model("flow").eval()
    scans = torch.rand(2, 1, 128, 128)
    x0, x1 = torch.randn(2, 2, 4, 16, 16)

    # The output layer is zero at init, so the loss is the mean square target
    with torch.no_grad():
        loss = model.loss(scans, x1, x0, torch.rand(2))
    torch.testing.assert_close(loss, ((x1 - x0) ** 2).mean())

@pytest.mark.parametrize("objective", ["flow", "regression"])
def test_loss_decreases_on_one_batch(objective: str):
    torch.manual_seed(0)
    model = small_model(objective).train()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    scans = torch.rand(4, 1, 128, 128)
    x1 = torch.randn(4, 4, 16, 16)
    x0, t = torch.randn(4, 4, 16, 16), torch.rand(4)

    losses = []
    for _ in range(60):
        loss = model.loss(scans, x1, x0, t)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    assert losses[-1] < 0.5 * losses[0]

def test_data_module(tmp_path):
    torch.manual_seed(0)
    latents = 3 + 2 * torch.randn(10, 4, 16, 16)
    stats = {"mean": latents.mean(dim=[0, 2, 3]), "std": latents.std(dim=[0, 2, 3])}
    torch.save(stats, tmp_path / "stats.pt")
    for split in ("train", "val"):
        torch.save({"scans": torch.rand(10, 1, 128, 128), "latents": latents}, tmp_path / f"{split}.pt")

    torch.testing.assert_close(denormalise(normalise(latents, stats), stats), latents)

    first, second = (LatentDataModule(str(tmp_path), batch_size=4) for _ in range(2))
    z = first.data_train.tensors[1]
    torch.testing.assert_close(z.mean(dim=[0, 2, 3]), torch.zeros(4), atol=1e-5, rtol=0)
    torch.testing.assert_close(z.std(dim=[0, 2, 3]), torch.ones(4))

    model = small_model("flow").eval()
    with torch.no_grad():
        losses = [model.loss(*next(iter(dm.val_dataloader()))) for dm in (first, second)]
    assert torch.equal(*losses)

def write_latents(root, n: int=10, z_channels: int=4):
    latents = 3 + 2 * torch.randn(n, z_channels, 16, 16)
    stats = {"mean": latents.mean(dim=[0, 2, 3]), "std": latents.std(dim=[0, 2, 3])}
    torch.save(stats, root / "stats.pt")
    for split in ("train", "val"):
        torch.save({"scans": torch.rand(n, 1, 128, 128), "latents": latents}, root / f"{split}.pt")
    torch.save({"latents": latents - 1}, root / "train_hflip.pt")
    return stats

def test_flip_augmentation(tmp_path):
    torch.manual_seed(0)
    stats = write_latents(tmp_path)
    train = torch.load(tmp_path / "train.pt")
    flip = torch.load(tmp_path / "train_hflip.pt")
    z, z_flip = normalise(train["latents"], stats), normalise(flip["latents"], stats)

    plain = LatentDataModule(str(tmp_path), batch_size=4)
    augmented = LatentDataModule(str(tmp_path), batch_size=4, augment=True)

    flipped = []
    for _ in range(20):
        for i in range(len(augmented.data_train)):
            scan, latent = augmented.data_train[i]
            if torch.equal(scan, train["scans"][i]):
                assert torch.equal(latent, z[i])
                flipped.append(False)
            else:
                assert torch.equal(scan, train["scans"][i].flip(-1))
                assert torch.equal(latent, z_flip[i])
                flipped.append(True)
    assert 0.3 < sum(flipped) / len(flipped) < 0.7

    assert torch.equal(plain.data_train.tensors[1], z)
    for a, b in zip(plain.data_val.tensors, augmented.data_val.tensors):
        assert torch.equal(a, b)

@pytest.mark.parametrize("z_channels", [4, 8])
def test_train_checkpoints(tmp_path, z_channels: int):
    torch.manual_seed(0)
    write_latents(tmp_path, z_channels=z_channels)
    flags = argparse.Namespace(
        objective="flow", epochs=4, channels=[16, 32, 64], cond_channels=[8, 16, 16],
        lr=2e-4, batch_size=4, latents=str(tmp_path), augment=True, checkpoint_every=2,
        model_name="m", logs=str(tmp_path / "logs"), seed=0, condition="pixels",
        source="noise", source_noise=0.5, prior_path=None, pix2rep_path=None,
    )
    main(flags)

    files = set(os.listdir(tmp_path / "logs" / "latent_flow_acdc" / "m" / "checkpoints"))
    assert {"last.ckpt", "every-epoch=1-step=6.ckpt", "every-epoch=3-step=12.ckpt"} <= files
    assert len([f for f in files if not f.startswith(("every-", "last"))]) == 1

    ckpt = torch.load(tmp_path / "logs" / "latent_flow_acdc" / "m" / "checkpoints" / "last.ckpt", weights_only=False)
    assert ckpt["datamodule_hyper_parameters"]["augment"] is True
    assert ckpt["hyper_parameters"]["z_channels"] == z_channels
