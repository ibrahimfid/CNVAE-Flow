import os
import numpy as np
import pytest
import torch

from arch.latent_flow.data import LatentDataModule
from arch.latent_flow.latent_flow import LatentFlow
from arch.mask_ae.mask_ae import MaskAE
from arch.patient_cv import components, sample_many
from arch.patient_cv.data import NUM_FOLDS, TWINS, get_folds, load_slices, select
from arch.patient_cv.sample import Generator, draw_noise, summarise
from arch.patient_cv.subsets import NUM_BALANCED, NUM_PARTITIONS, NUM_QUARTERED, get_subsets, write_subset

@pytest.fixture(scope="module")
def slices() -> dict[str, torch.Tensor]:
    return load_slices()

@pytest.mark.parametrize("k", range(NUM_FOLDS))
def test_subsets(slices, k):
    condition = dict(zip(slices["patient"].tolist(), slices["condition"].tolist()))
    count = lambda patients: np.bincount([condition[p] for p in patients], minlength=5)
    fold = get_folds(slices)[k]
    subsets = get_subsets(slices, k)
    assert subsets == get_subsets(slices, k)
    assert len(subsets) == 2 * NUM_PARTITIONS + 4 * NUM_QUARTERED

    for p in range(1, NUM_PARTITIONS + 1):
        halves = [subsets[f"h{p}{x}"] for x in "ab"]
        assert sorted(halves[0] + halves[1]) == fold["train"]
        for h in halves:
            assert count(h).tolist() == [7] * 5
        if p <= NUM_QUARTERED:
            quarters = [subsets[f"q{p}{x}"] for x in "abcd"]
            assert sorted(quarters[0] + quarters[1]) == halves[0] and sorted(quarters[2] + quarters[3]) == halves[1]
            assert sorted(len(q) for q in quarters) == [17, 17, 18, 18]
            assert all(set(count(q)) <= {3, 4} for q in quarters)

    for s in subsets.values():
        assert not set(s) & set(fold["held"] + fold["val"]) and len(set(s) & set(TWINS)) != 1
    # The partitions are different
    assert len({tuple(s) for s in subsets.values()}) == len(subsets)

@pytest.mark.parametrize("k", range(NUM_FOLDS))
def test_shift_subsets(slices, k):
    condition = dict(zip(slices["patient"].tolist(), slices["condition"].tolist()))
    count = lambda patients: np.bincount([condition[p] for p in patients], minlength=5).tolist()
    fold = get_folds(slices)[k]
    subsets = get_subsets(slices, k, "shift")
    assert subsets == get_subsets(slices, k, "shift") and len(subsets) == 5 + NUM_BALANCED

    for name, s in subsets.items():
        assert len(set(s)) == 56 and set(s) <= set(fold["train"]) and len(set(s) & set(TWINS)) != 1
        if name[0] == "w":
            assert count(s) == [0 if c == int(name[1]) else 14 for c in range(5)]
        else:
            assert sorted(count(s)) == [11, 11, 11, 11, 12]
    assert subsets["b1"] != subsets["b2"]

@pytest.fixture
def latents(tmp_path, slices):
    """Latents of fold 0 with recognisable values: the patient and the position of each slice."""
    fold = get_folds(slices)[0]
    root = tmp_path / "fold"
    os.makedirs(root)
    for part in ("train", "val"):
        s = select(slices, fold[part])
        z = torch.stack([s["patient"], s["phase"], s["z"], s["size"]], 1).float()[:, :, None, None].expand(-1, 4, 16, 16)
        torch.save({"latents": z.clone(), "scans": s["scans"], "masks": torch.zeros(1), "patients": torch.tensor(fold[part])}, root / f"{part}.pt")
        if part == "train":
            torch.save({"latents": -z}, root / "train_hflip.pt")
    torch.save({"mean": torch.zeros(4), "std": torch.ones(4)}, root / "stats.pt")
    torch.save({"datamodule_hyper_parameters": {"patients": {p: fold[p] for p in ("train", "val")}}}, tmp_path / "ae")
    (root / "ae_path.txt").write_text(str(tmp_path / "ae"))
    return str(root)

def test_write_subset(slices, latents):
    fold = get_folds(slices)[0]
    patients = get_subsets(slices, 0)["h1a"]
    write_subset(latents, f"{latents}-h1a", select(slices, fold["train"])["patient"], patients)

    own = select(slices, patients)
    dm = LatentDataModule(f"{latents}-h1a", augment=True)
    assert torch.equal(dm.data_train.scans, own["scans"])
    assert torch.equal(dm.data_train.latents[:, 0, 0, 0], own["patient"].float())
    assert torch.equal(dm.data_train.latents[:, 2, 0, 0], own["z"].float())
    assert torch.equal(dm.data_train.latents_flip, -dm.data_train.latents)
    # Same validation set, noise and times as the models of the whole fold
    for a, b in zip(dm.data_val.tensors, LatentDataModule(latents).data_val.tensors):
        assert torch.equal(a, b)

    ae = os.path.join(os.path.dirname(latents), "ae")
    assert sample_many.check_model(fold, ae, f"{latents}-h1a") == patients
    assert sample_many.check_model(fold, ae, latents) == fold["train"]
    with pytest.raises(AssertionError):
        sample_many.check_model(get_folds(slices)[1], ae, f"{latents}-h1a")
    data = torch.load(f"{latents}-h1a/train.pt", weights_only=True)
    torch.save({**data, "patients": torch.tensor(patients[1:] + fold["held"][:1])}, f"{latents}-h1a/train.pt")
    with pytest.raises(AssertionError):
        sample_many.check_model(fold, ae, f"{latents}-h1a")

def test_sample_model_agrees_with_sample():
    torch.manual_seed(0)
    g = Generator.__new__(Generator)
    g.device, g.latent = torch.device("cpu"), True
    g.model, g.ae = LatentFlow(cond_channels=[8, 16, 16]).eval(), MaskAE().eval()
    torch.nn.init.normal_(g.model.unet.out.weight, std=0.1)
    g.stats = {"mean": torch.zeros(4), "std": torch.ones(4)}
    x, (noise,) = torch.rand(3, 1, 128, 128), draw_noise(torch.arange(3), 6, [(4, 16, 16)], (), 0)

    areas, mean = sample_many.sample_model(g, x, noise, batch_size=2)
    expected, _, parts = summarise(g.probs(x, [noise]))
    assert areas.shape == (3, 6, 3) and mean.shape == (3, 4, 128, 128)
    assert (areas - expected).abs().max() <= 1
    torch.testing.assert_close(mean.float(), parts.float().mean(1), rtol=2e-3, atol=1e-4)

def test_components_add_up():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(4, 3, 5, 2)), rng.normal(size=(5, 2))
    c = components.error_components(x, y)
    np.testing.assert_allclose(c["seed"] + c["patients"] + c["shared"], c["total"])
    # The shared error is the mean product of the errors of two groups
    e = x.mean(1) - y
    pairs = [e[i] * e[j] for i in range(4) for j in range(4) if i != j]
    np.testing.assert_allclose(c["shared"], np.mean(pairs, 0))

    f = components.full_components(x[:, 0], y, c["patients"])
    np.testing.assert_allclose(f["seed"] + f["patients"] + f["shared"], f["total"])

@pytest.mark.parametrize("groups, seeds", [(2, 2), (4, 2)])
def test_components_are_unbiased(groups, seeds):
    rng = np.random.default_rng(1)
    n = 200000
    # Variance 4 between the patients, 9 between the seeds, shared error 5
    x = 5 + 2 * rng.normal(size=(groups, 1, n)) + 3 * rng.normal(size=(groups, seeds, n))
    c = {k: v.mean() for k, v in components.error_components(x, np.zeros(n)).items()}
    for k, v in (("patients", 4), ("seed", 9), ("shared", 25), ("total", 38)):
        assert abs(c[k] - v) < 0.2

def test_half_samples_give_the_variance_of_the_full_estimate():
    # The mean of 16 values, estimated on complementary halves without replacement
    rng = np.random.default_rng(2)
    x = rng.permuted(rng.exponential(size=(100000, 16)), axis=1)
    halves = np.stack([x[:, :8].mean(1), x[:, 8:].mean(1)])
    # Two identical seeds: no variance between the seeds
    c = components.error_components(np.stack([halves, halves], 1), np.ones(len(x)))
    full = components.full_components(np.stack([x.mean(1)] * 2), np.ones(len(x)), c["patients"])
    assert abs(full["patients"].mean() * 16 - 1) < 0.02
    assert abs(full["shared"].mean()) < 0.001

def test_pool():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(5, 7, 32, 3)) + 10 * rng.normal(size=(5, 7, 1, 3))
    mean, sd = components.pool(v)
    np.testing.assert_allclose(mean, v.mean((0, 2)))
    np.testing.assert_allclose(sd ** 2, v.var(2, ddof=1).mean(0) + v.mean(2).var(0, ddof=1))
    one = components.pool(v[:1])
    np.testing.assert_allclose(one[1], v[0].std(1, ddof=1))
