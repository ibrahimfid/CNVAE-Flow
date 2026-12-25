import pytest
import torch

from arch.context_flow.data import add_context, load_volumes
from arch.latent_flow.latent_flow import LatentFlow
from arch.patient_cv.data import get_folds, load_slices, select
from arch.patient_cv.extent import (ExtentDataModule, ExtentNet, PresenceFlow, add_neighbours, add_presence, draw_presence,
                                    extents, joint_log_probs, presence_of, sample_presence, slice_features)

@pytest.fixture(scope="module")
def slices() -> dict[str, torch.Tensor]:
    return load_slices()

@pytest.fixture(scope="module")
def flow() -> LatentFlow:
    torch.manual_seed(0)
    return LatentFlow(cond_channels=[8, 16, 16]).eval()

def test_extents_describe_the_presence(slices):
    present = presence_of(slices["labels"])
    for v in slices["volume"].unique():
        p = present[slices["volume"] == v]
        z = torch.arange(len(p))[:, None]
        e = extents(p)
        assert torch.equal((z >= e[:, 0]) & (z <= e[:, 1]), p)
    with pytest.raises(AssertionError):
        extents(torch.tensor([[1, 1, 1], [0, 1, 1], [1, 1, 1]]).bool())

def test_joint_distribution():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 7)
    mask = torch.arange(7) < torch.tensor([[7], [4]])
    p = joint_log_probs(logits, mask).exp()
    torch.testing.assert_close(p.sum((2, 3)), torch.ones(2, 3))
    assert (p.tril(-1) == 0).all() and (p[1, :, :, 4:] == 0).all() and (p[1, :, 4:] == 0).all()
    # Independent first and last, conditioned on first <= last
    a, b = logits[1, 2, :4].softmax(0), logits[1, 3, :4].softmax(0)
    joint = (a[:, None] * b).triu()
    torch.testing.assert_close(p[1, 1, :4, :4], joint / joint.sum())

    draws = sample_presence(p[1].log(), 20000, torch.Generator().manual_seed(0))
    assert draws.shape == (20000, 7, 3) and not draws[:, 4:].any()
    z = torch.arange(7)
    expected = torch.stack([(p[1, c] * ((z[:, None] <= i) & (z >= i))).sum() for i in range(7) for c in range(3)]).view(7, 3)
    torch.testing.assert_close(draws.float().mean(0), expected, atol=0.02, rtol=0)

def test_padding_does_not_change_the_distribution():
    torch.manual_seed(0)
    net = ExtentNet(5).eval()
    net.mean += 1
    x, ed = torch.randn(1, 6, 5), torch.ones(1)
    short = net(x, torch.ones(1, 6, dtype=torch.bool), ed)
    padded = net(torch.cat([x, torch.randn(1, 3, 5)], 1), torch.arange(9)[None] < 6, ed)
    torch.testing.assert_close(padded[:, :, :6, :6], short)

def test_neighbours_match_track_a(slices):
    s = select(slices, [1, 2])
    data = {"scans": s["scans"], "volumes": s["volume"], "eds": s["phase"] == 0}
    assert torch.equal(add_neighbours(s), add_context(data, load_volumes("train")[:4]))

def test_presence_channels():
    scans, presence = torch.rand(2, 1, 128, 128), torch.tensor([[1, 0, 1], [0, 0, 0]]).bool()
    x = add_presence(scans, presence)
    assert x.shape == (2, 4, 128, 128) and torch.equal(x[:, :1], scans)
    assert (x[:, 1:].amin((2, 3)) == presence.float()).all() and (x[:, 1:].amax((2, 3)) == presence.float()).all()
    assert PresenceFlow(1).condition(x).shape == (2, 64, 16, 16)

def test_extent_data_and_training(slices, flow):
    dm = ExtentDataModule(2, flow, torch.device("cpu"))
    folds = get_folds(slices)
    assert dm.patients == {p: folds[2][p] for p in ("train", "val")}
    assert (len(dm.data_train), len(dm.data_val)) == (140, 20)

    # Content of the stacks, slice by slice
    for part, data in (("train", dm.data_train), ("val", dm.data_val)):
        s = select(slices, folds[2][part])
        feats, mask, ed, target = data[:]
        z = torch.arange(mask.shape[1])
        present = (z[:, None] >= target[:, None, :, 0]) & (z[:, None] <= target[:, None, :, 1])
        assert torch.equal(present[mask], presence_of(s["labels"]))
        assert torch.equal(ed[:, None].expand_as(mask)[mask], (s["phase"] == 0).float())
        for i, x in enumerate((s["scans"], s["scans"].flip(-1))):
            torch.testing.assert_close(feats[:, i][mask], slice_features(flow, x, torch.device("cpu")), rtol=1e-3, atol=1e-4)
            assert (feats[:, i][~mask] == 0).all()
    feats, mask = dm.data_train[:][:2]
    torch.testing.assert_close(dm.mean, torch.cat([feats[:, i][mask] for i in (0, 1)]).mean(0), rtol=1e-3, atol=1e-4)

    net = ExtentNet(len(dm.mean))
    net.mean.copy_(dm.mean)
    net.std.copy_(dm.std)
    feats, *rest = dm.data_train[:]
    optimiser = net.configure_optimizers()[0][0]
    losses = []
    for _ in range(60):
        loss = net.loss([feats[:, 0], *rest])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0]

    held = select(slices, folds[2]["held"][:3])
    p, _ = draw_presence(net.eval(), flow, held, 4, 0, torch.device("cpu"))
    assert p.shape == (len(held["z"]), 4, 3)
    for v in held["volume"].unique():
        for k in range(4):
            extents(p[held["volume"] == v][:, k])

def test_presence_is_drawn_in_the_order_of_the_slices(slices, flow):
    held = select(slices, [3, 74, 90])
    truth = presence_of(held["labels"])
    volumes = held["volume"].unique()

    def certain(feats, mask, ed):
        lp = torch.full((len(volumes), 3, mask.shape[1], mask.shape[1]), -torch.inf)
        for i, v in enumerate(volumes):
            for c, (first, last) in enumerate(extents(truth[held["volume"] == v])):
                lp[i, c, first, last] = 0
        return lp

    p, marginal = draw_presence(certain, flow, held, 5, 0, torch.device("cpu"))
    assert torch.equal(p, truth[:, None].expand(-1, 5, -1)) and torch.equal(marginal, truth.float())

    # The probabilities of presence are the limits of the shares of the draws
    torch.manual_seed(0)
    p, marginal = draw_presence(ExtentNet(32).eval(), flow, held, 20000, 0, torch.device("cpu"))
    torch.testing.assert_close(p.float().mean(1), marginal, atol=0.02, rtol=0)
