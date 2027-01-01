import copy
import pytest
import torch
import torch.nn.functional as F

from arch.cnvae.cnvae import CNVAE
from arch.seg_cnvae.model import GROUPS, PIXELS, SegCNVAE, balanced, build
from arch.seg_cnvae.train import update_average

@pytest.fixture
def batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    labels = torch.zeros(3, 128, 128, dtype=torch.uint8)
    labels[:, 30:90, 30:90] = 2
    labels[:, 45:75, 45:75] = 3
    labels[:, 40:80, 10:30] = 1
    return torch.rand(3, 1, 128, 128), labels

def pair(**kwargs) -> tuple[SegCNVAE, CNVAE]:
    """The new model with the baseline encoder and the baseline, with the same weights."""
    torch.manual_seed(1)
    baseline = CNVAE(initial_channels=4, num_groups_per_layer=GROUPS, beta_per_layer=[3.0] * 3, spectral_norm=True, no_warmup=True)
    torch.manual_seed(1)
    return SegCNVAE(encoder="small", **kwargs).eval(), baseline.eval()

def test_inference_is_that_of_the_baseline(batch):
    model, baseline = pair()
    with torch.no_grad():
        torch.testing.assert_close(model.probs(batch[0]), baseline.inference(batch[0]).softmax(1))

def test_elbo_is_the_loss_of_the_baseline(batch):
    scans, labels = batch
    model, baseline = pair(prior=0.0)
    onehot = F.one_hot(labels.long(), 4).permute(0, 3, 1, 2).float()
    with torch.no_grad():
        torch.manual_seed(2)
        expected = baseline.loss(onehot, *baseline(scans, onehot), log_components=False)
        torch.manual_seed(2)
        torch.testing.assert_close(model.loss(scans, labels) * PIXELS, expected)

def test_training_pass_is_that_of_the_baseline(batch):
    """Losses and gradients of three passes in training mode, with their power iterations and batch statistics."""
    scans, labels = batch
    model, baseline = pair(prior=0.0)
    model.train(), baseline.train()
    onehot = F.one_hot(labels.long(), 4).permute(0, 3, 1, 2).float()
    for step in range(3):
        model.zero_grad(), baseline.zero_grad()
        torch.manual_seed(step)
        a = model.loss(scans, labels) * PIXELS
        a.backward()
        torch.manual_seed(step)
        b = baseline.loss(onehot, *baseline(scans, onehot), log_components=False)
        b.backward()
        torch.testing.assert_close(a, b, atol=0, rtol=1e-3)
    expected = {n: p.grad for n, p in baseline.decoder.named_parameters() if p.grad is not None}
    compared = [(p.grad, expected[n]) for n, p in model.decoder.named_parameters() if n in expected]
    assert len(compared) > 100
    # As a whole: a bias before a batch normalisation has a gradient of zero, up to rounding
    x, y = (torch.cat([g[i].flatten() for g in compared]) for i in range(2))
    assert (x - y).norm() < 1e-3 * y.norm()
    for x, y in zip(model.decoder.named_buffers(), (b for b in baseline.decoder.named_buffers() if "running" in b[0])):
        assert x[0] == y[0]
        torch.testing.assert_close(x[1], y[1], atol=1e-3, rtol=1e-3)

def test_warmup_is_that_of_the_baseline():
    kl = torch.rand(5, 7) * torch.arange(1, 8)
    for gamma in (0.3, 1.0):
        expected = CNVAE._balance_kl(None, kl, gamma).sum()
        torch.testing.assert_close(balanced(kl, gamma), expected)

def test_both_paths_in_one_batch(batch):
    """In evaluation mode, the test-time half of a joint batch is the prediction of the model."""
    scans, labels = batch
    model = SegCNVAE().eval()
    with torch.no_grad():
        model.norm.write()
        xs = model.encode_image(scans)
        logits, kl_q, kl_p = model.decode([torch.cat([x, x]) for x in xs], model.encode_mask(labels))
        torch.testing.assert_close(logits[3:].softmax(1), model.probs(scans), atol=1e-5, rtol=1e-4)
    assert kl_q.shape == (3, 7) and kl_p.shape == (6, 7) and (kl_q >= 0).all()

@pytest.mark.parametrize("posterior", [True, False])
@pytest.mark.parametrize("encoder", ["small", "light", "unet"])
def test_every_part_is_trained(batch, encoder, posterior):
    model = SegCNVAE(encoder=encoder, posterior=posterior).train()
    model.loss(*batch, gamma=0.5).backward()
    without = {n for n, p in model.named_parameters() if p.grad is None}
    # The baseline has the same unused convolution: the top posterior has its own sampler in the decoder
    assert all(n.startswith("mask.samplers.6.") for n in without)
    # Its weight is in the same parameter as others, where its gradient is zero
    written = [conv for places in model.norm.places for conv, *_ in places]
    assert len(written) == len(set(written)) and all(conv.weight.requires_grad for conv in written)

def test_test_time_path_does_not_see_the_mask(batch):
    scans, labels = batch
    model = SegCNVAE(posterior=False).eval()
    assert model.mask is None and not any("mask" in n for n, _ in model.named_parameters())
    with torch.no_grad():
        assert model.probs(scans).shape == (3, 4, 128, 128)

def test_average_follows_the_model(batch):
    model = SegCNVAE(encoder="small").train()
    average = copy.deepcopy(model).eval().requires_grad_(False)
    model.loss(*batch).backward()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    update_average(average, model, 0.0)
    for a, b in zip(average.state_dict().values(), model.state_dict().values()):
        torch.testing.assert_close(a, b)

def test_build_reads_the_saved_arguments():
    model = build({"encoder": "unet", "channels": 8, "prior": 1.0, "no_posterior": False, "beta": 3.0})
    clone = build({"encoder": "unet", "channels": 8, "prior": 1.0, "no_posterior": False, "beta": 3.0})
    clone.load_state_dict(model.state_dict())
    assert model.coder[1].in_channels == 8
