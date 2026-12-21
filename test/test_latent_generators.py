import argparse
import math
import os
import pytest
import torch
import torch.nn as nn

from arch.latent_cnvae.latent_cnvae import LatentCNVAE
from arch.latent_cnvae.train import main as train_cnvae
from arch.latent_flow.data import LatentDataModule, normalise
from arch.latent_flow.latent_flow import LatentFlow
from arch.latent_flow.train import main as train_flow
from third_party.pix2rep_v2.unet import UNet
from test_latent_flow import write_latents

def small_model(**kwargs) -> LatentFlow:
    return LatentFlow(channels=[16, 32, 64], cond_channels=[8, 16, 16], **kwargs)

class OracleV(nn.Module):
    """Exact v of the trigonometric path from x_t to a fixed x1."""

    def __init__(self, x1: torch.Tensor):
        super().__init__()
        self.x1 = x1

    def forward(self, cond, x_t, t):
        phi = 0.5 * math.pi * t.view(-1, 1, 1, 1)
        x0 = (x_t - torch.sin(phi) * self.x1) / torch.cos(phi)
        return torch.cos(phi) * self.x1 - torch.sin(phi) * x0

@pytest.mark.parametrize("steps", [1, 20])
def test_ddim_with_exact_v_reaches_data(steps: int):
    torch.manual_seed(0)
    model = small_model(objective="diffusion").eval()
    x1 = torch.randn(2, 4, 16, 16)
    model.unet = OracleV(x1)

    torch.testing.assert_close(model.sample(torch.rand(2, 1, 128, 128), steps), x1)

def test_diffusion_loss_target():
    torch.manual_seed(0)
    model = small_model(objective="diffusion").eval()
    x0, x1 = torch.randn(2, 2, 4, 16, 16)
    t = torch.rand(2)

    phi = 0.5 * math.pi * t.view(-1, 1, 1, 1)
    v = torch.cos(phi) * x1 - torch.sin(phi) * x0
    with torch.no_grad():
        loss = model.loss(torch.rand(2, 1, 128, 128), x1, x0, t)
    torch.testing.assert_close(loss, (v ** 2).mean())

def test_image_source():
    torch.manual_seed(0)
    model = small_model(condition="sd", source="image", source_noise=0.0).eval()
    scans, x1 = torch.randn(2, 2, 4, 16, 16)

    # The output layer is zero at init: no motion from the scan latent
    torch.testing.assert_close(model.sample(scans, steps=4), scans)
    with torch.no_grad():
        loss = model.loss(scans, x1, torch.randn_like(x1), torch.rand(2))
    torch.testing.assert_close(loss, ((x1 - scans) ** 2).mean())

    with pytest.raises(AssertionError):
        small_model(condition="pixels", source="image")

@pytest.mark.parametrize("objective", ["flow", "diffusion"])
def test_control_starts_from_prior(objective: str):
    torch.manual_seed(0)
    prior = small_model(objective=objective, condition="none")
    for p in prior.unet.parameters():
        nn.init.normal_(p, std=0.05)
    model = small_model(objective=objective, condition="sd", control=True)
    model.load_prior(prior)

    scans, x_t = torch.randn(2, 3, 4, 16, 16)
    t = torch.rand(3)
    with torch.no_grad():
        expected = prior.velocity(None, x_t, t)
        torch.testing.assert_close(model.velocity(model.condition(scans), x_t, t), expected)

    trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"encoder", "control"}

    optimiser = model.configure_optimizers()[0][0]
    x1 = torch.randn(3, 4, 16, 16)
    x0 = torch.randn(3, 4, 16, 16)
    losses = []
    for _ in range(40):
        loss = model.loss(scans, x1, x0, t)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]
    for a, b in zip(model.unet.parameters(), prior.unet.parameters()):
        assert torch.equal(a, b)

def test_pix2rep_condition(monkeypatch):
    torch.manual_seed(0)
    backbone = UNet(in_channels=1, out_channels_repr=32, init_filters=8).eval().requires_grad_(False)
    monkeypatch.setattr("arch.latent_flow.pix2rep.load_pix2rep", lambda path: backbone)
    model = small_model(condition="pix2rep").eval()

    scans = torch.rand(3, 1, 128, 128)
    assert model.condition(scans).shape == (3, 16, 16, 16)
    assert model.sample(scans, steps=2).shape == (3, 4, 16, 16)
    assert not any(k.startswith("encoder.backbone") for k in model.state_dict())

def write_scan_latents(root, n: int=10):
    sd = {split: torch.randn(n, 4, 16, 16) for split in ("train", "val", "test", "train_hflip")}
    sd["mean"], sd["std"] = sd["train"].mean(dim=[0, 2, 3]), sd["train"].std(dim=[0, 2, 3])
    torch.save(sd, root / "scan_latents.pt")
    return sd

def test_data_module_scan_latents(tmp_path):
    torch.manual_seed(0)
    write_latents(tmp_path)
    sd = write_scan_latents(tmp_path)

    dm = LatentDataModule(str(tmp_path), batch_size=4, augment=True, scans="sd")
    train = normalise(sd["train"], sd)
    train_flip = normalise(sd["train_hflip"], sd)

    for i in range(len(dm.data_train)):
        scan, _ = dm.data_train[i]
        assert torch.equal(scan, train[i]) or torch.equal(scan, train_flip[i])
    torch.testing.assert_close(dm.data_val.tensors[0], normalise(sd["val"], sd))

def test_latent_cnvae_shapes():
    torch.manual_seed(0)
    model = LatentCNVAE(initial_channels=8, z_channels=4, no_warmup=True)
    scans, feats = torch.randn(2, 2, 4, 16, 16)

    out = model(scans, feats)
    assert out[0].shape == feats.shape
    assert [q.mu.shape[-1] for q in out[1]] == [4, 8, 8, 16, 16, 16, 16]
    assert model.eval().inference(scans).shape == feats.shape

    x_hat = torch.zeros_like(feats)
    torch.testing.assert_close(
        model.reconstruction_loss(feats, x_hat),
        0.5 * (feats ** 2).sum() / (0.1 ** 2 * 2),
    )

def test_train_generators(tmp_path):
    torch.manual_seed(0)
    write_latents(tmp_path)
    write_scan_latents(tmp_path)
    logs = tmp_path / "logs"

    common = dict(
        epochs=2, channels=[16, 32, 64], cond_channels=[8, 16, 16], lr=2e-4,
        batch_size=4, latents=str(tmp_path), augment=True, checkpoint_every=1,
        logs=str(logs), seed=0, source="noise", source_noise=0.5, prior_path=None,
        pix2rep_path=None,
    )
    train_flow(argparse.Namespace(**common, objective="diffusion", condition="none", model_name="prior"))
    prior = str(logs / "latent_flow_acdc" / "prior" / "checkpoints" / "last.ckpt")
    train_flow(argparse.Namespace(**common | {"prior_path": prior}, objective="diffusion", condition="sd", model_name="control"))
    train_flow(argparse.Namespace(**common | {"source": "image"}, objective="flow", condition="sd", model_name="bridge"))

    control = LatentFlow.load_from_checkpoint(logs / "latent_flow_acdc" / "control" / "checkpoints" / "last.ckpt")
    assert control.hparams.control and control.hparams.condition == "sd"

    train_cnvae(argparse.Namespace(
        epochs=2, arch="default", projected_channels=8, z_channels=4, recon_sigma=0.1,
        warmup_steps=10, betas=[3.0, 3.0, 3.0], cbetas=[1.0, 1.0, 1.0], zero_top_prior=True,
        spectral_norm=True, batch_size=4, latents=str(tmp_path), augment=True,
        model_name="cnvae", logs=str(logs), seed=0,
    ))
    files = os.listdir(logs / "latent_cnvae_acdc" / "cnvae" / "checkpoints")
    assert "last.ckpt" in files
    cnvae = LatentCNVAE.load_from_checkpoint(logs / "latent_cnvae_acdc" / "cnvae" / "checkpoints" / "last.ckpt")
    assert cnvae.hparams.zero_top_prior and cnvae.hparams.spectral_norm
