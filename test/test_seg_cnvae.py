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
        torch.testing.assert_close(model.losses(scans, labels)[0] * PIXELS, expected)

def test_training_pass_is_that_of_the_baseline(batch):
    """Losses and gradients of three passes in training mode, with their power iterations and batch statistics."""
    scans, labels = batch
    model, baseline = pair(prior=0.0)
    model.train(), baseline.train()
    onehot = F.one_hot(labels.long(), 4).permute(0, 3, 1, 2).float()
    for step in range(3):
        model.zero_grad(), baseline.zero_grad()
        torch.manual_seed(step)
        a = model.losses(scans, labels)[0] * PIXELS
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
        model.write_weights()
        xs = model.encode_image(scans)
        logits, kl_q, kl_p = model.decode([torch.cat([x, x]) for x in xs], model.encode_mask(labels))
        torch.testing.assert_close(logits[3:].softmax(1), model.probs(scans), atol=1e-5, rtol=1e-4)
    assert kl_q.shape == (3, 7) and kl_p.shape == (6, 7) and (kl_q >= 0).all()

@pytest.mark.parametrize("posterior", [True, False])
@pytest.mark.parametrize("encoder", ["small", "light", "unet"])
def test_every_part_is_trained(batch, encoder, posterior):
    model = SegCNVAE(encoder=encoder, posterior=posterior).train()
    model.backward(*model.losses(*batch, gamma=0.5))
    without = {n for n, p in model.named_parameters() if p.grad is None}
    # The baseline has the same unused convolution: the top posterior has its own sampler in the decoder
    assert all(n.startswith("mask.samplers.6.") for n in without)
    # Its weight is in the same parameter as others, where its gradient is zero
    written = [conv for places in model.norm.places for conv, *_ in places]
    assert len(written) == len(set(written)) and all(conv.weight.requires_grad for conv in written)

@pytest.mark.parametrize("encoder", ["small", "unet"])
def test_steer_trains_the_decoder_with_the_elbo_alone(batch, encoder):
    """Gradients of the decoder: those of the ELBO. Gradients of the image side: those of the sum of both losses."""
    model = SegCNVAE(encoder=encoder, steer=True).eval()
    names = dict(model.named_parameters())
    image = {id(p) for m in (*model.image_side(), model.image_norm) for p in m.parameters()}

    def gradients(backward):
        model.zero_grad()
        torch.manual_seed(3)
        backward(*model.losses(*batch))
        return {n: torch.zeros_like(p) if p.grad is None else p.grad.clone() for n, p in names.items()}

    steered = gradients(model.backward)
    elbo, both = gradients(lambda e, p: e.backward()), gradients(lambda e, p: (e + p).backward())
    assert any(n.startswith("decoder.") for n in names) and 0 < len(image) < len(names)
    for part in (True, False):
        flat = lambda g: torch.cat([g[n].flatten() for n, p in names.items() if (id(p) in image) == part])
        expected, other = (both, elbo) if part else (elbo, both)
        assert (flat(steered) - flat(expected)).norm() < 1e-4 * flat(expected).norm()
        assert (flat(steered) - flat(other)).norm() > 1e-3 * flat(other).norm()

def test_test_time_path_does_not_see_the_mask(batch):
    scans, labels = batch
    model = SegCNVAE(posterior=False).eval()
    assert model.mask is None and not any("mask" in n for n, _ in model.named_parameters())
    with torch.no_grad():
        assert model.probs(scans).shape == (3, 4, 128, 128)

def test_average_follows_the_model(batch):
    model = SegCNVAE(encoder="small").train()
    average = copy.deepcopy(model).eval().requires_grad_(False)
    model.backward(*model.losses(*batch))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    update_average(average, model, 0.0)
    for a, b in zip(average.state_dict().values(), model.state_dict().values()):
        torch.testing.assert_close(a, b)

@pytest.mark.parametrize("steer", [False, True])
def test_weight_zero_trains_with_the_elbo_alone(batch, steer):
    model = SegCNVAE(encoder="small", steer=steer).eval()
    flat = []
    for backward in (lambda e, p: model.backward(e, p, 0.0), lambda e, p: e.backward()):
        model.zero_grad()
        torch.manual_seed(5)
        losses = model.losses(*batch)
        values = backward(*losses)
        if values is not None:
            torch.testing.assert_close(values, torch.stack(losses).detach())
        flat.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
    assert (flat[0] - flat[1]).norm() < 1e-5 * flat[1].norm()

def test_mixed_groups(batch):
    """With every group from the posterior or none, the mixed path is one of the two pure paths."""
    scans, labels = batch
    model = SegCNVAE(mixed=True).eval()
    with torch.no_grad():
        model.write_weights()
        xs, ys = model.encode_image(scans), model.encode_mask(labels)
        for value, pure in ((True, ys), (False, None)):
            use = torch.full((3, 7), value)
            torch.manual_seed(4)
            a = model.decode(xs, ys, use=use)[0]
            torch.manual_seed(4)
            torch.testing.assert_close(a, model.decode(xs, pure)[0], atol=1e-4, rtol=1e-4)
        use[1, 2] = True
        torch.manual_seed(4)
        b = model.decode(xs, ys, use=use)[0]
        assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    model.train()
    values = model.backward(*model.losses(*batch))
    assert values.isfinite().all() and all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())

def test_training_from_the_baseline(batch):
    """The start is the baseline. Training changes the image side, and nothing in the rest."""
    _, baseline = pair()
    hparams = {"encoder": "small", "channels": 4, "prior": 1.0, "no_posterior": False, "beta": 3.0, "steer": True}
    with torch.no_grad():
        expected = baseline.inference(batch[0]).softmax(1)
        # The weights are taken from the baseline, which cannot be used afterwards
        model = build(hparams, baseline).eval()
        torch.testing.assert_close(model.probs(batch[0]), expected)
    model.train()
    model.freeze_mask_side()
    before = copy.deepcopy(model.state_dict())
    side = {id(p) for m in (*model.image_side(), model.image_norm) for p in m.parameters()}
    params = [p for p in model.parameters() if p.requires_grad]
    assert {id(p) for p in params} == side
    optimiser = torch.optim.SGD(params, lr=1e-3)
    model.backward(*model.losses(*batch))
    optimiser.step()
    after = model.state_dict()
    changed = {n.split(".")[0] for n in before if not torch.equal(before[n], after[n])}
    assert {"image", "image_norm"} <= changed <= {"stem", "image", "combiners", "samplers", "image_norm"}

def test_build_reads_the_saved_arguments():
    model = build({"encoder": "unet", "channels": 8, "prior": 1.0, "no_posterior": False, "beta": 3.0})
    clone = build({"encoder": "unet", "channels": 8, "prior": 1.0, "no_posterior": False, "beta": 3.0})
    clone.load_state_dict(model.state_dict())
    assert model.coder[1].in_channels == 8

@pytest.mark.parametrize("log", [False, True])
def test_gain(batch, log):
    """A gain of 1 changes nothing; with a small one the KL starts near 0, it explodes without, and every gain is trained."""
    scans, labels = batch
    plain, _ = pair(prior=0.0)
    one, _ = pair(prior=0.0, gain=1.0, log_gain=log)
    with torch.no_grad():
        torch.testing.assert_close(one.probs(scans), plain.probs(scans))

    small, _ = pair(prior=0.0, gain=0.01, log_gain=log)
    kl = []
    for model in (small, plain):
        model.train()
        torch.manual_seed(2)
        model.write_weights()
        kl.append([k.sum(1).mean().item() for k in model.decode(model.encode_image(scans), model.encode_mask(labels))[1:]])
    assert max(kl[0]) < 100 < 1000 < min(kl[1])

    small.losses(scans, labels)[0].backward()
    # As in the baseline, the sampler of the mask encoder at 4x4 is not used: the decoder has its own
    gains = {n: p for n, p in small.named_parameters() if n.endswith(".gain")}
    assert len(gains) == 7 + 6 + 7 + 1
    assert [n for n, p in gains.items() if p.grad is None or p.grad == 0] == ["mask.samplers.6.gain"]

def test_build_reads_the_gain():
    model = build({"encoder": "small", "channels": 4, "prior": 0.0, "no_posterior": False, "beta": 3.0, "gain": 0.01})
    assert model.decoder.top_sampler.gain.item() == pytest.approx(0.01) and not model.decoder.top_sampler.log
    model = build({"encoder": "small", "channels": 4, "prior": 0.0, "no_posterior": False, "beta": 3.0, "gain": 0.01, "log_gain": True})
    assert model.decoder.top_sampler.gain.exp().item() == pytest.approx(0.01)
    assert not any(n.endswith(".gain") for n, _ in build({"encoder": "small", "channels": 4, "prior": 0.0, "no_posterior": False, "beta": 3.0}).named_parameters())
