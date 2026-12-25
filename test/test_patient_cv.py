import os
import numpy as np
import pytest
import torch
import torchio as tio
import yaml
from scipy.stats import norm

from arch.cnvae.cnvae import CNVAE
from arch.latent_flow.latent_flow import LatentFlow
from arch.mask_ae.mask_ae import MaskAE
from arch.nvae.distribution import Normal
from arch.patient_cv import metrics, train
from arch.patient_cv.data import NUM_FOLDS, TWINS, FoldDataModule, get_folds, load_slices, select
from arch.patient_cv.sample import PARTS, SHARED, Generator, check_fold, cnvae_shapes, draw_noise, fixed_noise, sample_latent, summarise
from data_modules.acdc import get_info
from utils.const import ACDC

@pytest.fixture(scope="module")
def slices() -> dict[str, torch.Tensor]:
    return load_slices()

def test_slices(slices):
    assert len(slices["z"]) == 1902
    assert slices["patient"].unique().tolist() == list(range(1, 101))
    for v in slices["volume"].unique():
        idx = slices["volume"] == v
        assert slices["z"][idx].tolist() == list(range(int(slices["size"][idx][0])))

def test_folds(slices):
    folds = get_folds(slices)
    condition = dict(zip(slices["patient"].tolist(), slices["condition"].tolist()))
    assert sorted(p for f in folds for p in f["held"]) == list(range(1, 101))

    for fold in folds:
        parts = [set(fold[k]) for k in ("train", "val", "held")]
        assert [len(p) for p in parts] == [70, 10, 20]
        assert len(set.union(*parts)) == 100
        assert sum(set(TWINS) <= p for p in parts) == 1
        for part, n in zip(parts, (14, 2, 4)):
            assert np.bincount([condition[p] for p in part]).tolist() == [n] * 5

@pytest.mark.parametrize("k", range(NUM_FOLDS))
def test_no_held_out_slice_in_the_fold(slices, k):
    held = select(slices, get_folds(slices)[k]["held"])
    # Constant images occur in several patients
    pixels = {s.numpy().tobytes() for s in held["scans"] if s.min() < s.max()}
    dm = FoldDataModule(k, augment=True)
    assert len(dm.data_train) + len(dm.data_val) + len(held["z"]) == 1902
    for data in (dm.data_train, dm.data_val):
        assert not pixels & {s.numpy().tobytes() for s in data.scans}

@pytest.mark.parametrize("start", range(1, 101, 20))
def test_reference_volumes(slices, start):
    # Nearest-neighbour resampling: 1% on the whole heart, 2% on a structure
    for p in range(start, start + 20):
        info = get_info(f"{p:03d}")
        for phase, name in enumerate(("ED", "ES")):
            path = os.path.join(ACDC.RAW.TRAIN_PATH, f"patient{p:03d}", f"patient{p:03d}_frame{info[name].zfill(2)}_gt.nii.gz")
            raw = tio.LabelMap(path)
            idx = slices["volume"] == 2 * (p - 1) + phase
            ml = slices["ml"][idx][0].item()

            y, x = np.nonzero(raw.data[0].numpy().any(2))
            side = max(np.ptp(x), np.ptp(y)) + 4
            assert ml == pytest.approx(np.prod(raw.spacing) / 1000 * (side / 128) ** 2, rel=1e-6)

            a = np.array([(raw.data == c).sum().item() for c in (1, 2, 3)]) * np.prod(raw.spacing) / 1000
            b = np.array([(slices["labels"][idx] == c).sum().item() for c in (1, 2, 3)]) * ml
            assert b.sum() == pytest.approx(a.sum(), rel=0.01)
            assert b == pytest.approx(a, rel=0.02)

def random_samples(rng, coupled=0.0, spread=1.0, n=400, size=8, k=32):
    """Slices of @n volumes whose errors and samples share a volume term of variance @coupled."""
    volume = np.repeat(np.arange(n), size)
    noise = lambda shape: np.sqrt(coupled) * rng.standard_normal((n, *shape))[volume] + np.sqrt(1 - coupled) * rng.standard_normal((n * size, *shape))
    ref = 10 + rng.standard_normal((n * size, 3))
    return ref[:, None] + noise((1, 3)) + spread * noise((k, 3)), ref, volume

def test_decomposition_identity():
    samples, ref, volume = random_samples(np.random.default_rng(0), coupled=0.5, spread=0.5)
    terms = metrics.decomposition_terms(samples, ref, volume)
    unit = metrics.units(np.arange(400) // 2 + 1)
    weights = metrics.bootstrap_weights(unit.max() + 1, samples=50)
    r = metrics.decomposition(terms, unit, weights)
    np.testing.assert_allclose(r["ratio"], r["D"] * r["Ce"] / r["Cs"])

    e = metrics.group_sum(samples.mean(1) - ref, volume, 400)
    sd = metrics.group_sum(samples, volume, 400).std(1, ddof=1)
    np.testing.assert_allclose(r["ratio"][0], np.sqrt((e ** 2).mean(0) / (sd ** 2).mean(0)))
    # Dispersion of 2, and sqrt(1 + 7 * 0.5) = 2.12 for both couplings
    np.testing.assert_allclose(r["D"][0], 2, rtol=0.1)
    np.testing.assert_allclose(r["Ce"][0], 2.12, rtol=0.1)
    np.testing.assert_allclose(r["Cs"][0], 2.12, rtol=0.1)

def test_decomposition_keep():
    samples, ref, volume = random_samples(np.random.default_rng(0), n=4)
    keep = np.random.default_rng(1).random(ref.shape) < 0.7
    terms = metrics.decomposition_terms(samples, ref, volume, keep)
    c, v = 1, 2
    rows = (volume == v) & keep[:, c]
    e = samples[rows, :, c].mean(1) - ref[rows, c]
    expected = [e.sum() ** 2, (e ** 2).sum(), samples[rows, :, c].var(1, ddof=1).sum(), samples[rows, :, c].sum(0).var(ddof=1)]
    np.testing.assert_allclose(terms[:, v, c], expected)

def test_units():
    unit = metrics.units(np.arange(1, 101))
    assert unit.max() == 98 and unit[TWINS[0] - 1] == unit[TWINS[1] - 1]
    weights = metrics.bootstrap_weights(99, samples=10)
    assert (weights.sum(1) == 99).all() and (weights[0] == 1).all()

def test_crps():
    draws = np.random.default_rng(0).normal(1, 2, 4000)
    sample_crps = np.abs(draws - 3).mean() - 0.5 * np.abs(draws[:, None] - draws).mean()
    assert metrics.crps_gaussian(1.0, 2.0, 3.0) == pytest.approx(sample_crps, rel=0.03)

def test_cross_fitting_ignores_its_own_fold():
    rng = np.random.default_rng(0)
    mean, fold = 50 + 50 * rng.random(200), np.repeat(np.arange(5), 40)
    sd = 1 + rng.random(200)
    y = mean + 3 * sd * rng.standard_normal(200)
    out = metrics.cross_fitted(mean, sd, y, fold)
    np.testing.assert_allclose(out["factor"], 3, rtol=0.15)

    y2 = y.copy()
    y2[fold == 0] += 100
    out2 = metrics.cross_fitted(mean, sd, y2, fold)
    for k in ("scaled", "fixed", "linear", "factor"):
        np.testing.assert_allclose(out2[k][fold == 0], out[k][fold == 0])
        assert (out2[k][fold != 0] > out[k][fold != 0]).all()

def test_linear_margin():
    rng = np.random.default_rng(0)
    mean = 20 + 200 * rng.random(5000)
    a, b = metrics.fit_linear_margin((2 + 0.05 * mean) * rng.standard_normal(5000), mean)
    assert a + b * 120 == pytest.approx(8, rel=0.05) and b == pytest.approx(0.05, rel=0.2)

def test_relative_crps():
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(50), 2)
    scores, margins = rng.random((100, 3)) + 1, rng.random((2, 100, 3)) + 1
    margins[1, :, 0] += 1
    margins[0, :, 1:] += 1
    weights = metrics.bootstrap_weights(50, samples=20)
    rel, best = metrics.relative_crps(scores, margins, unit, weights)
    assert best.tolist() == [0, 1, 1]
    for row in (0, 7):
        w = weights[row][unit]
        expected = [(w * scores[:, c]).sum() / (w * margins[b, :, c]).sum() - 1 for c, b in enumerate(best)]
        np.testing.assert_allclose(rel[row], expected)

def test_estimate():
    out = metrics.estimate(np.concatenate([[7.0], np.linspace(0, 100, 1001)]))
    assert out["value"] == 7 and out["ci95"] == pytest.approx([2.5, 97.5])

def test_rejection_and_rank_correlation():
    e = np.repeat(np.arange(10.0), 2)
    out = metrics.rejection_rmse(e, e)
    assert out == pytest.approx([np.sqrt(np.mean(np.arange(n) ** 2)) for n in (10, 9, 8, 7)])
    assert metrics.rank_correlation(-e, e) == pytest.approx(1)

def test_presence():
    labels = np.zeros((2, 8, 8), int)
    labels[0, 1, 1], labels[1, 2, 2], labels[1, 3, 3] = 1, 2, 3
    assert metrics.presence(labels).tolist() == [[True, False, False], [False, True, True]]

def test_coverage_and_ejection_fraction():
    rng = np.random.default_rng(0)
    for k in (32, 192):
        assert metrics.coverage(rng.standard_normal((20000, k)), rng.standard_normal(20000)).mean() == pytest.approx(0.9, abs=0.02)
    assert metrics.ejection_fraction(np.array([100.0, 40.0, 50.0, 25.0])).tolist() == [60, 50]

def test_couplings_keep_the_samples_of_each_slice():
    samples, ref, _ = random_samples(np.random.default_rng(0), n=20)
    volume = np.repeat(np.arange(20), 8)
    paired = metrics.rank_pairing(samples, volume)
    np.testing.assert_allclose(np.sort(paired, 1), np.sort(samples, 1))
    spread = lambda x: metrics.group_sum(x, volume, 20).std(1).mean()
    assert spread(paired) > 2 * spread(samples)

    # Errors common to all slices of a patient give the coupling of rank pairing
    errors = np.random.default_rng(1).standard_normal((20, 3))[volume]
    out = metrics.schaake_shuffle(samples, errors, volume, np.arange(1, 4), np.arange(4, 11))
    assert sorted(out) == list(range(6)) and out[0].shape == (192, 3)
    for v, x in out.items():
        np.testing.assert_allclose(x.mean(0), samples[volume == v].sum(0).mean(0))
    assert np.mean([x.std(0) for x in out.values()]) > 1.5 * spread(samples)
    with pytest.raises(AssertionError):
        metrics.schaake_shuffle(samples, errors, volume, np.arange(1, 4), np.arange(3, 11))

@pytest.fixture(scope="module")
def cnvae() -> CNVAE:
    torch.manual_seed(0)
    return train.get_model("cnvae", 1).eval()

def test_cnvae_shapes(cnvae):
    assert [s[1] for s in cnvae_shapes(cnvae)] == [4] + 2 * [8] + 4 * [16]

@torch.no_grad()
def test_cnvae_at_zero_noise_is_the_inference(cnvae):
    x = torch.rand(2, 1, 128, 128)
    shapes = cnvae_shapes(cnvae)
    expected = cnvae.inference(x)
    with fixed_noise([torch.zeros(2, *s) for s in shapes]):
        assert torch.equal(cnvae.inference(x), expected)
    with fixed_noise([torch.randn(2, *s) for s in shapes]):
        assert not torch.equal(cnvae.inference(x), expected)
    assert torch.equal(cnvae.inference(x), expected)
    with pytest.raises(AssertionError), fixed_noise([torch.zeros(2, *s) for s in shapes + shapes[:1]]):
        cnvae.inference(x)

def test_noise():
    volumes = torch.repeat_interleave(torch.arange(3), 5)
    shapes = [(20, 4, 4), (20, 8, 8), (20, 16, 16)]
    free = draw_noise(volumes, 16, shapes, (), seed=0)
    for shared in SHARED.values():
        noise = draw_noise(volumes, 16, shapes, shared, seed=0)
        for e, f, (_, w, _) in zip(noise, free, shapes):
            # The noise of each slice stays standard normal, independent between samples
            assert e.std().item() == pytest.approx(1, abs=0.05) and abs(e.mean().item()) < 0.05
            assert abs(torch.corrcoef(e[3].flatten(1))[0, 1].item()) < 0.2
            if w in shared:
                assert all(torch.equal(e[i], f[i - i % 5]) for i in range(15))
                assert not torch.equal(e[0], e[5])
            else:
                assert torch.equal(e, f)

def test_shared_noise_keeps_the_distribution_of_a_slice():
    # Same scan in all slices: the areas of a slice follow the same law in both modes
    torch.manual_seed(0)
    model = LatentFlow(channels=[16, 32, 64], cond_channels=[8, 16, 16]).eval()
    torch.nn.init.normal_(model.unet.out.weight, std=0.1)
    volumes = torch.arange(40).repeat_interleave(4)
    scan = torch.rand(1, 1, 128, 128)
    out = {}
    for mode in ("indep", "volume"):
        x0 = draw_noise(volumes, 4, [(4, 16, 16)], SHARED[mode], seed=1)[0]
        out[mode] = sample_latent(model, scan.expand(640, -1, -1, -1), x0.flatten(0, 1), steps=2).view(160, 4, -1)
    for stat in (torch.mean, torch.std):
        assert stat(out["volume"][::4]).item() == pytest.approx(stat(out["indep"]).item(), abs=0.05)
    assert torch.equal(out["volume"][0], out["volume"][3]) and not torch.equal(out["indep"][0], out["indep"][3])

def test_sample_from_given_noise():
    torch.manual_seed(0)
    x = torch.rand(2, 1, 128, 128)
    for objective in ("flow", "diffusion"):
        model = LatentFlow(objective, channels=[16, 32, 64], cond_channels=[8, 16, 16]).eval()
        torch.nn.init.normal_(model.unet.out.weight, std=0.1)
        x0 = torch.randn(2, 4, 16, 16, generator=torch.Generator().manual_seed(3))
        expected = model.sample(x, 3, torch.Generator().manual_seed(3))
        assert torch.equal(sample_latent(model, x, x0, 3), expected)
        assert torch.equal(model.sample(x, 3, torch.Generator().manual_seed(3)), expected)

def test_summarise():
    probs = torch.rand(2, 32, 4, 128, 128).softmax(2)
    areas, labels, parts = summarise(probs)
    assert areas.shape == (2, 32, 3) and areas[1, 5, 2] == (probs[1, 5].argmax(0) == 3).sum()
    assert torch.equal(labels, probs.mean(1).argmax(1).to(torch.uint8))
    torch.testing.assert_close(parts[:, 1].float(), probs[:, 1::PARTS].sum(1), rtol=1e-3, atol=1e-3)

@pytest.mark.parametrize("kind, path", [
    ("ae", "runs/mask_ae_acdc/noise0.3"),
    ("flow", "runs/latent_flow_acdc/noise0.3-flow"),
    ("cnvae", "/mnt/d/cnvae/runs/cnvae_acdc/pc-4-ws-6420-b-3-cb-1-e200-spectral_norm-s5"),
])
def test_models_match_the_official_runs(kind, path):
    path = os.path.join(path, "hparams.yaml")
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    with open(path) as f:
        official = yaml.safe_load(f)
    hparams = dict(train.get_model(kind, train.EPOCHS[kind]).hparams)
    # Options added after a run, at the values that reproduce it
    added = {"arch": "conv", "lr": 1e-4, "freeze_encoder": False, "condition": "pixels", "source": "noise",
             "source_noise": 0.5, "control": False, "pix2rep_path": None}
    for k, v in hparams.items():
        assert v == official.get(k, added.get(k)), k
    assert set(official) - set(hparams) <= {"root", "augment", "batch_size"}

@pytest.mark.parametrize("kind", ["ae", "flow", "diffusion", "cnvae"])
def test_training_uses_the_fold_with_flips(tmp_path, monkeypatch, kind):
    seen = {}
    class Trainer:
        fit = staticmethod(lambda model, data_module: seen.update(model=model, data=data_module))
    monkeypatch.setattr(train, "get_trainer", lambda flags, epochs: Trainer)
    monkeypatch.setattr(train, "LatentDataModule", lambda root, augment: (root, augment))
    monkeypatch.setattr("sys.argv", ["train", kind, "--fold", "3", "--latents", "z", "--model_name", "m", "--logs", str(tmp_path)])
    train.main(train.parse_args())
    assert seen["model"].hparams.max_epochs == train.EPOCHS[kind]
    if kind in ("flow", "diffusion"):
        assert seen["data"] == ("z", True) and seen["model"].hparams.objective == kind
    else:
        assert seen["data"].hparams.fold == 3 and seen["data"].data_train.augment and not seen["data"].data_val.augment

def test_check_fold(tmp_path, slices):
    folds = get_folds(slices)
    def write(name, k, **hparams):
        patients = {p: folds[k][p] for p in ("train", "val")}
        torch.save({"datamodule_hyper_parameters": {"patients": patients, **hparams}}, tmp_path / name)
        return str(tmp_path / name)
    def latents(name, k, ae):
        os.makedirs(tmp_path / name)
        for p in ("train", "val"):
            torch.save({"patients": torch.tensor(folds[k][p])}, tmp_path / name / f"{p}.pt")
        (tmp_path / name / "ae_path.txt").write_text(ae)
        return str(tmp_path / name)

    ae = [write(f"ae{k}", k) for k in (0, 1)]
    z = [latents(f"z{k}", k, ae[k]) for k in (0, 1)]
    flow = [write(f"flow{k}", k, root=z[k]) for k in (0, 1)]
    check_fold("cnvae", folds[0], ae[0])
    check_fold("latent", folds[0], flow[0], ae[0], z[0])
    mixed = latents("mixed", 0, ae[1])
    for args in (("cnvae", folds[0], ae[1]), ("latent", folds[0], flow[1], ae[0], z[0]), ("latent", folds[0], flow[0], ae[1], z[0]),
                 ("latent", folds[0], flow[1], ae[1], z[1]), ("latent", folds[0], write("other", 0, root=mixed), ae[0], mixed)):
        with pytest.raises(AssertionError):
            check_fold(*args)

@torch.no_grad()
def test_cnvae_samples_from_its_prior(cnvae, monkeypatch):
    # Reference: the unmodified Normal, whose sample() ignores deterministic=True
    x = torch.rand(2, 1, 128, 128)
    noise = [torch.randn(2, 6, *s) for s in cnvae_shapes(cnvae)]
    g = Generator.__new__(Generator)
    g.device, g.latent, g.model = torch.device("cpu"), False, cnvae
    p = g.probs(x, noise)

    original = Normal.sample
    for i, k in ((0, 0), (0, 4), (1, 5)):
        queue = iter([e[i, k][None] for e in noise])
        with monkeypatch.context() as m:
            m.setattr(torch, "randn_like", lambda mu: next(queue))
            m.setattr(Normal, "sample", lambda self, deterministic: original(self, False))
            expected = cnvae.inference(x[i][None]).softmax(1)[0]
        torch.testing.assert_close(p[i, k], expected, rtol=1e-3, atol=1e-5)

def test_encode_and_generate(tmp_path, monkeypatch):
    dm = FoldDataModule(0)
    for part, data in (("train", dm.data_train), ("val", dm.data_val)):
        data.scans, data.masks = data.scans[:4], data.masks[:4]
    device = torch.device("cpu")
    ae, flow = MaskAE().eval(), LatentFlow().eval()
    torch.nn.init.normal_(flow.unet.out.weight, std=0.1)
    class Trained:
        load_from_checkpoint = staticmethod(lambda path, map_location: ae if path == "ae" else flow)
    monkeypatch.setattr(train, "MaskAE", Trained)
    monkeypatch.setattr(train, "trained_patients", lambda path: dm.patients if path == "ae" else {})
    with pytest.raises(AssertionError):
        train.encode_fold("other", dm, str(tmp_path / "latents"), device)
    train.encode_fold("ae", dm, str(tmp_path / "latents"), device)
    saved = torch.load(tmp_path / "latents" / "train.pt", weights_only=True)
    assert saved["patients"].tolist() == dm.patients["train"]
    torch.testing.assert_close(saved["latents"], ae.encode(dm.data_train.masks).detach(), rtol=1e-4, atol=1e-4)

    monkeypatch.setattr("arch.patient_cv.sample.MaskAE", Trained)
    monkeypatch.setattr("arch.patient_cv.sample.LatentFlow", Trained)
    g = Generator("latent", "flow", device, "ae", str(tmp_path / "latents"))
    x, noise = torch.rand(2, 1, 128, 128), draw_noise(torch.arange(2), 6, g.shapes, (), 0)
    p = g.probs(x, noise)
    assert p.shape == (2, 6, 4, 128, 128)
    torch.testing.assert_close(p.sum(2), torch.ones(2, 6, 128, 128))
    torch.testing.assert_close(p[1, 4], g.probs(x[1:], [noise[0][1:, 4:5]])[0, 0], rtol=1e-3, atol=1e-5)
