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
    # Adam rather than the training optimiser: Adamax at lr 1e-2 spikes in the
    # first steps on a single batch, which is not what this test checks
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
