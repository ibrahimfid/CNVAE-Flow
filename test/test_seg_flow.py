import math
import pytest
import torch

from arch.seg_flow.augment import augment, random_grid
from arch.seg_flow.ensemble import FLIPS, mean_probs
from arch.seg_flow.model import MaskCodec, SegFlow, SegUNet, segmentation_loss
from arch.seg_flow.train import volume_dice

@pytest.fixture
def batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    labels = torch.zeros(6, 128, 128, dtype=torch.uint8)
    labels[:, 30:90, 30:90] = 2
    labels[:, 45:75, 45:75] = 3
    labels[:, 40:80, 10:30] = 1
    return labels[:, None].float() / 3, labels

def test_augment_moves_scan_and_mask_together(batch, monkeypatch):
    scans, labels = batch
    monkeypatch.setattr("arch.seg_flow.augment.random_intensity", lambda x: x)
    x, y = augment(scans, labels)
    assert x.shape == scans.shape and y.shape == labels.shape and set(y.unique().tolist()) <= {0, 1, 2, 3}
    # The scan is the label map itself, so they agree away from the contours
    assert ((3 * x[:, 0] - y).abs() < 0.02).float().mean() > 0.9
    assert not torch.equal(y, labels)

def test_augment_background_outside_the_image():
    labels = torch.full((64, 128, 128), 3)
    y = augment(torch.ones(64, 1, 128, 128), labels)[1]
    assert set(y.unique().tolist()) == {0, 3}

def test_random_grid_is_varied():
    grid = random_grid(256, 128, torch.device("cpu"))
    step = grid[:, 64, 65] - grid[:, 64, 64]
    assert (step[:, 0] > 0).float().mean().sub(0.5).abs() < 0.15
    assert 0.6 < (step.norm(dim=1) * 64).min() < (step.norm(dim=1) * 64).max() < 1.7

@pytest.mark.parametrize("objective", ["flow", "diffusion"])
def test_path_and_estimate_are_consistent(objective):
    model = SegFlow(MaskCodec(), objective)
    x0, x1 = torch.randn(5, 4, 16, 16), torch.randn(5, 4, 16, 16)
    t = torch.tensor([0.0, 0.2, 0.5, 0.9, 1.0])[:, None, None, None]
    a, b = model.path(t)
    v = x1 - x0 if objective == "flow" else a * x1 - b * x0
    noise, latent = model.estimate(a * x0 + b * x1, v, t)
    torch.testing.assert_close(noise, x0, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(latent, x1, atol=1e-5, rtol=1e-4)

@pytest.mark.parametrize("objective", ["flow", "diffusion"])
def test_sampling_with_the_true_velocity(objective, monkeypatch):
    model = SegFlow(MaskCodec(), objective).eval()
    x1 = torch.randn(1, 4, 16, 16)

    def exact(cond, x, t):
        # Velocity of the path that ends at x1 for any noise
        a, b = model.path(t[0])
        if a < 1e-6:
            return torch.zeros_like(x)
        x0 = (x - b * x1) / a
        return x1 - x0 if objective == "flow" else a * x1 - b * x0

    monkeypatch.setattr(model.head, "forward", exact)
    for steps in (1, 4):
        z = model.sample(torch.rand(2, 1, 128, 128), steps, samples=3)
        torch.testing.assert_close(z, x1.expand(6, -1, -1, -1), atol=1e-4, rtol=1e-3)

@pytest.mark.parametrize("encoder", ["unet", "small"])
def test_only_the_generator_is_trained(batch, encoder):
    scans, labels = batch
    model = SegFlow(MaskCodec(), encoder=encoder)
    model.loss(scans, labels).backward()
    assert all(p.grad is None for p in model.codec.parameters())
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing

def test_unet_and_probs(batch):
    scans, labels = batch
    unet, flow = SegUNet(), SegFlow(MaskCodec())
    unet.loss(scans, labels).backward()
    assert all(p.grad is not None for p in unet.parameters())
    with torch.no_grad():
        for p in (unet.probs(scans), flow.probs(scans, steps=2, samples=3)):
            assert p.shape == (6, 4, 128, 128)
            torch.testing.assert_close(p.sum(1), torch.ones(6, 128, 128), atol=1e-4, rtol=1e-4)

def test_codec_statistics(batch):
    codec = MaskCodec()
    labels = batch[1]
    before = codec.decode(codec.encode(labels))
    codec.fit_stats(labels)
    z = codec.encode(labels)
    torch.testing.assert_close(z.mean((0, 2, 3)), torch.zeros(4), atol=1e-3, rtol=0)
    torch.testing.assert_close(z.std((0, 2, 3)), torch.ones(4), atol=1e-3, rtol=0)
    torch.testing.assert_close(codec.decode(z), before, atol=1e-3, rtol=1e-3)

def test_losses_and_dice(batch):
    labels = batch[1]
    perfect = 50 * torch.nn.functional.one_hot(labels.long(), 4).permute(0, 3, 1, 2).float()
    assert segmentation_loss(perfect, labels) < 1e-3
    assert segmentation_loss(torch.zeros(6, 4, 128, 128), labels) > math.log(4)
    volume = torch.tensor([5, 5, 5, 9, 9, 9])
    other = labels.clone()
    other[volume == 9] = other[volume == 9] * (other[volume == 9] != 1)
    d = volume_dice(other, labels, volume)
    assert d.shape == (2, 3) and (d[0] == 100).all() and d[1].tolist() == [0, 100, 100]

def test_mean_of_models_and_flips(batch):
    scans, models = batch[0], [SegUNet().eval(), SegUNet().eval()]
    with torch.no_grad():
        expected = (models[0].probs(scans) + models[1].probs(scans)) / 2
    torch.testing.assert_close(mean_probs(models, scans), expected, atol=1e-5, rtol=1e-4)
    # The mean over the four views moves with the scan, a single view does not
    p = mean_probs(models, scans, FLIPS)
    for axes in FLIPS:
        torch.testing.assert_close(mean_probs(models, scans.flip(axes), FLIPS), p.flip(axes), atol=1e-5, rtol=1e-4)
    assert not torch.allclose(mean_probs(models, scans.flip(-1)), expected.flip(-1), atol=1e-3)
