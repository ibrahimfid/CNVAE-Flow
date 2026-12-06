import pytest
import torch
import torch.nn.functional as F

from arch.mask_ae.mask_ae import MaskAE
from utils.utils import one_hot

def random_masks(batch_size: int) -> torch.Tensor:
    # Piecewise-constant labels, closer to segmentation masks than i.i.d. pixels
    labels = torch.randint(0, 4, (batch_size, 1, 8, 8)).float()
    labels = F.interpolate(labels, size=(128, 128), mode="nearest")
    return one_hot(labels).float()

@pytest.mark.parametrize("kl_weight", [0.0, 1e-6])
def test_shapes(kl_weight: float):
    torch.manual_seed(0)
    model = MaskAE(kl_weight=kl_weight).eval()
    feats = random_masks(2)

    with torch.no_grad():
        z = model.encode(feats)
        logits = model.decode(z)
        loss, recon_loss, kl, _ = model.loss(feats, sample=True)

    assert z.shape == (2, 4, 16, 16)
    assert logits.shape == (2, 4, 128, 128)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert (kl == 0) == (kl_weight == 0)

@pytest.mark.parametrize("kl_weight", [0.0, 1e-6])
def test_loss_decreases_on_one_batch(kl_weight: float):
    torch.manual_seed(0)
    model = MaskAE(kl_weight=kl_weight).train()
    # Larger lr than in training, to fit one batch in 20 steps
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    feats = random_masks(4)

    losses = []

    for _ in range(20):
        loss, _, _, _ = model.loss(feats, sample=True)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    assert losses[-1] < 0.5 * losses[0]

def test_no_latent_noise_draws_nothing():
    torch.manual_seed(0)
    model = MaskAE(kl_weight=0.0).train()
    feats = random_masks(2)

    state = torch.get_rng_state()
    with torch.no_grad():
        model.loss(feats, sample=True)
    assert torch.equal(torch.get_rng_state(), state)

def test_latent_noise_scale():
    torch.manual_seed(0)
    model = MaskAE(kl_weight=0.0, latent_noise=0.3).eval()
    feats = random_masks(8)
    decoded = []
    decode = model.decode
    model.decode = lambda z: decoded.append(z) or decode(z)

    with torch.no_grad():
        mu = model.encode(feats)
        model.loss(feats, sample=True)
    z = decoded[0]

    expected = 0.3 * mu.std(dim=[0, 2, 3])
    torch.testing.assert_close((z - mu).std(dim=[0, 2, 3]), expected, rtol=0.1, atol=0)

def test_latent_noise_only_when_sampling():
    torch.manual_seed(0)
    model = MaskAE(kl_weight=1e-6, latent_noise=0.3).eval()
    feats = random_masks(2)

    with torch.no_grad():
        _, _, _, logits = model.loss(feats, sample=False)
        expected = model.decode(model.encode(feats))

    assert torch.equal(logits, expected)

def test_checkpoint_without_latent_noise(tmp_path):
    model = MaskAE()
    del model.hparams["latent_noise"]
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "2.2.1"}, path)

    loaded = MaskAE.load_from_checkpoint(path)
    assert loaded.hparams.latent_noise == 0.0
