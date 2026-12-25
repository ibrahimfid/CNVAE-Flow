"""
Uncertainty of the volumes of held-out patients.

Arrays are numpy. Per-slice arrays have one row per slice, ordered as in
load_slices, and per-volume arrays one row per volume, ED and ES of a patient
being rows 2i and 2i + 1. K is the number of samples and the last axis, if
any, is the structure (RV, MYO, LV). Volumes are in ml. A unit is a patient of
the bootstrap; both numbers of the acquisition TWINS are one unit.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

from arch.patient_cv.data import TWINS

STRUCTURES = ("RV", "MYO", "LV")
Z90 = norm.ppf(0.95)

def group_sum(x: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    """Sums of the rows of @x with the same @group in 0, ..., @n - 1."""
    out = np.zeros((n, *x.shape[1:]))
    np.add.at(out, group, x)
    return out

# Bootstrap over patients

def units(patients: np.ndarray) -> np.ndarray:
    """Unit index of each entry of @patients."""
    merged = np.where(patients == TWINS[1], TWINS[0], patients)
    return np.unique(merged, return_inverse=True)[1]

def bootstrap_weights(n: int, samples: int=10000, seed: int=0) -> np.ndarray:
    """(@samples + 1, @n) multiplicities of the units; row 0 is the original sample."""
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=samples)
    return np.concatenate([np.ones((1, n)), draws])

def estimate(x: np.ndarray) -> dict:
    """Value and 95% percentile interval of a statistic computed for each row of the weights."""
    lo, hi = np.percentile(x[1:], (2.5, 97.5), axis=0)
    return {"value": np.asarray(x[0]).tolist(), "ci95": [lo.tolist(), hi.tolist()]}

# Decomposition of the volume error

def decomposition_terms(samples: np.ndarray, ref: np.ndarray, volume: np.ndarray, keep: np.ndarray | None=None) -> np.ndarray:
    """
    Per volume, for @samples (N, K, C) and @ref (N, C) in ml: squared error of
    the volume, sum of the squared errors of the slices, sum of the variances
    of the slices and variance of the volume, as (4, V, C). The error is that
    of the mean of the samples. Slices where @keep (N, C) is False are left out.
    """
    if keep is not None:
        samples, ref = samples * keep[:, None], ref * keep
    n = volume.max() + 1
    e = samples.mean(1) - ref
    return np.stack([
        group_sum(e, volume, n) ** 2,
        group_sum(e ** 2, volume, n),
        group_sum(samples.var(1, ddof=1), volume, n),
        group_sum(samples, volume, n).var(1, ddof=1),
    ])

def decomposition(terms: np.ndarray, unit: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """
    Dispersion D, coupling of the errors Ce and of the samples Cs, and
    ratio = D Ce / Cs, the RMS error of the volumes over their RMS spread.
    @unit is the unit of each volume. Arrays of shape (len(@weights), C).
    """
    n = weights.shape[1]
    ev, es, vs, vv = (weights @ group_sum(t, unit, n) for t in terms)
    return {
        "D": np.sqrt(es / vs),
        "Ce": np.sqrt(ev / es),
        "Cs": np.sqrt(vv / vs),
        "ratio": np.sqrt(ev / vv),
    }

# Scores

def crps_gaussian(mean: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = (y - mean) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

def coverage(samples: np.ndarray, y: np.ndarray, method: str="weibull") -> np.ndarray:
    """
    Whether @y (V, ...) is in the central 90% interval of @samples (V, K, ...).
    With the default quantiles, calibrated samples cover 90% for any K; with
    those of NumPy ("linear", used by the pilot), 85% at K = 32.
    """
    lo, hi = np.quantile(samples, (0.05, 0.95), axis=1, method=method)
    return (y >= lo) & (y <= hi)

def ejection_fraction(volumes: np.ndarray) -> np.ndarray:
    """In %, from per-volume arrays; one row per patient."""
    return 100 * (1 - volumes[1::2] / volumes[::2])

# Calibration, by maximum Gaussian likelihood on the other folds

def fit_scale(e: np.ndarray, sd: np.ndarray) -> float:
    return np.sqrt(np.mean((e / sd) ** 2))

def fit_margin(e: np.ndarray) -> float:
    return np.sqrt(np.mean(e ** 2))

def fit_linear_margin(e: np.ndarray, mean: np.ndarray) -> tuple[float, float]:
    """a and b of the standard deviation a + b @mean, both positive."""
    def nll(q: np.ndarray) -> float:
        s = np.exp(q[0]) + np.exp(q[1]) * mean
        return (np.log(s) + e ** 2 / (2 * s ** 2)).mean()

    # Two starting points: constant and proportional margins
    rms, rel = fit_margin(e), fit_margin(e / mean)
    fits = [minimize(nll, np.log(q), method="Nelder-Mead", options={"maxiter": 2000}) for q in ((rms, 0.02), (0.1 * rms, rel))]
    a, b = np.exp(min(fits, key=lambda r: r.fun).x)
    return a, b

def cross_fitted(mean: np.ndarray, sd: np.ndarray, y: np.ndarray, fold: np.ndarray) -> dict[str, np.ndarray]:
    """
    Standard deviations for the rows of one structure, each fitted on the rows
    of the other folds: @sd times one factor, a fixed margin, and a margin
    a + b @mean. Also returns the factors. Not for schaake_shuffle, whose
    samples depend on the errors of the other folds: its factors need nested templates.
    """
    out = {k: np.zeros(len(y)) for k in ("scaled", "fixed", "linear", "factor")}
    e = mean - y
    for f in np.unique(fold):
        test, fit = fold == f, fold != f
        out["factor"][test] = fit_scale(e[fit], sd[fit])
        out["fixed"][test] = fit_margin(e[fit])
        a, b = fit_linear_margin(e[fit], mean[fit])
        out["linear"][test] = a + b * mean[test]
    out["scaled"] = out["factor"] * sd
    return out

def relative_crps(scores: np.ndarray, margins: np.ndarray, unit: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Relative difference in CRPS with the best fixed margin. @scores (V, C)
    and @margins (M, V, C); the best of the M margins of a structure has the
    lowest mean over all volumes. Returns the differences by structure
    (len(@weights), C) and the index of the best margins.
    """
    best = margins.mean(1).argmin(0)
    ref = np.stack([margins[b, :, c] for c, b in enumerate(best)], axis=1)
    n = weights.shape[1]
    return weights @ group_sum(scores, unit, n) / (weights @ group_sum(ref, unit, n)) - 1, best

def rejection_rmse(e: np.ndarray, sd: np.ndarray, shares: tuple[float, ...]=(0.0, 0.1, 0.2, 0.3)) -> list[float]:
    """
    RMSE of the volumes after removing the given shares of the patients, those
    with the largest mean of @sd over the two phases. One structure.
    """
    order = np.argsort(sd.reshape(-1, 2).mean(1), kind="stable")
    e = e.reshape(-1, 2)[order]
    return [float(np.sqrt(np.mean(e[:len(e) - round(s * len(e))] ** 2))) for s in shares]

def rank_correlation(e: np.ndarray, sd: np.ndarray) -> float:
    return float(spearmanr(np.abs(e), sd)[0])

# Presence of the structures

def presence(labels: np.ndarray) -> np.ndarray:
    """(N, H, W) labels to (N, C)."""
    return np.stack([(labels == c).any((1, 2)) for c in (1, 2, 3)], axis=1)

# Coupling of independent samples, as references

def rank_pairing(samples: np.ndarray, volume: np.ndarray, seed: int=0) -> np.ndarray:
    """
    Samples (N, K, C) of each slice sorted by area, then permuted together
    within a volume, so that ED and ES stay independent.
    """
    rng = np.random.default_rng(seed)
    out = np.sort(samples, axis=1)
    for v in np.unique(volume):
        rows = np.flatnonzero(volume == v)
        for c in range(samples.shape[2]):
            out[rows, :, c] = out[rows][:, rng.permutation(samples.shape[1]), c]
    return out

def schaake_shuffle(
    samples: np.ndarray,
    errors: np.ndarray,
    volume: np.ndarray,
    targets: np.ndarray,
    templates: np.ndarray,
    repeats: int=6,
    seed: int=0,
) -> dict[int, np.ndarray]:
    """
    Samples (N, K, C) of the patients @targets reordered in each slice to have
    the ranks of the errors (N, C) of random patients of @templates, at the
    same relative position in the stack (Clark et al., 2004). A template
    serves the ED and the ES of a sample. Volumes (@repeats K, C) by volume index.
    """
    assert not set(targets) & set(templates)
    rng = np.random.default_rng(seed)
    r = repeats * samples.shape[1]
    rows = {v: np.flatnonzero(volume == v) for v in np.unique(volume)}
    grid = lambda n: (np.arange(n) + 0.5) / n

    out = {}
    for p in targets:
        drawn = rng.choice(templates, r)
        for phase in (0, 1):
            v = 2 * (p - 1) + phase
            n = len(rows[v])
            total = np.zeros((r, samples.shape[2]))
            for c in range(samples.shape[2]):
                profile = {q: np.interp(grid(n), grid(len(rows[2 * (q - 1) + phase])), errors[rows[2 * (q - 1) + phase], c]) for q in set(drawn)}
                t = np.stack([profile[q] for q in drawn], axis=1)
                # Random order of equal errors, such as those of absent structures
                t = t + 1e-6 * rng.standard_normal(t.shape)
                ranks = t.argsort(1).argsort(1)
                ordered = np.repeat(np.sort(samples[rows[v], :, c], axis=1), repeats, axis=1)
                total[:, c] = np.take_along_axis(ordered, ranks, axis=1).sum(0)
            out[v] = total
    return out
