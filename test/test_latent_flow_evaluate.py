import numpy as np
import torch
import torch.nn.functional as F

from arch.latent_flow.evaluate import evaluate, predict

def random_labels(n: int) -> torch.Tensor:
    labels = torch.randint(0, 4, (n, 1, 8, 8)).float()
    return F.interpolate(labels, size=(128, 128), mode="nearest")[:, 0].long()

def test_perfect_prediction():
    torch.manual_seed(0)
    gt = random_labels(6)
    volumes = torch.tensor([0, 0, 0, 1, 1, 1])

    r = evaluate(gt, gt, volumes)
    np.testing.assert_allclose(r["dice"], 100, atol=1e-4)
    assert 0 <= r["invalid"] <= 6

def test_dice_is_averaged_over_volumes():
    torch.manual_seed(0)
    gt = random_labels(4)
    pred = gt.clone()
    pred[2:] = 0
    volumes = torch.tensor([0, 0, 1, 1])

    # Volume 1 predicts background only: Dice 0 there, 100 in volume 0
    r = evaluate(pred, gt, volumes)
    np.testing.assert_allclose(r["dice"], 50, atol=1e-3)

def test_predict_covers_all_slices():
    probs = torch.rand(10, 4, 128, 128)
    labels, ms = predict(lambda b: probs[b], 10, batch_size=4)
    assert torch.equal(labels, probs.argmax(1))
    assert ms >= 0

def test_warmup_leaves_generator_untouched():
    generator = torch.Generator().manual_seed(0)
    probs = lambda b: torch.rand(b.stop - b.start, 4, 8, 8, generator=generator)
    labels, _ = predict(probs, 10, 4, generator)

    generator.manual_seed(0)
    expected = torch.cat([probs(slice(i, min(i + 4, 10))).argmax(1) for i in range(0, 10, 4)])
    assert torch.equal(labels, expected)
