"""
Components of the squared error of the volumes over models trained on
different patients and with different seeds.

Arrays are numpy. The predictions of the models are the means of their sampled
volumes, in ml. G is the number of disjoint groups of training patients, S the
number of seeds of each group; the seeds of two groups are different. The
other axes, "...", are those of the reference, volumes and structures.
"""
import numpy as np

def seed_variance(x: np.ndarray) -> np.ndarray:
    """Unbiased variance between the seeds of (G, S, ...), mean over the groups."""
    return x.var(1, ddof=1).mean(0)

def error_components(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """
    Unbiased estimates, for predictions @x (G, S, ...) and the reference @y
    (...), of the variance due to the seed, of the variance due to the training
    patients, and of the shared error, the squared error of the mean over all
    trainings. The last one is the mean product of the errors of two groups,
    which have no training patient in common. Their sum is "total", the mean
    squared error of a single model. The second can be negative.
    """
    groups, seeds = x.shape[:2]
    assert groups > 1 and seeds > 1
    e = x.mean(1) - y
    seed = seed_variance(x)
    patients = e.var(0, ddof=1) - seed / seeds
    shared = (e.sum(0) ** 2 - (e ** 2).sum(0)) / (groups * (groups - 1))
    return {"seed": seed, "patients": patients, "shared": shared, "total": ((x - y) ** 2).mean((0, 1))}

def full_components(x: np.ndarray, y: np.ndarray, patients_half: np.ndarray) -> dict[str, np.ndarray]:
    """
    The same components for predictions @x (S, ...) of models trained on all
    the patients. The variance due to the patients is half that of the models
    trained on halves, @patients_half (delete-half jackknife: a variance in
    1 / n), and the shared error is the rest.
    """
    seed = x.var(0, ddof=1)
    total = ((x - y) ** 2).mean(0)
    patients = patients_half / 2
    return {"seed": seed, "patients": patients, "shared": total - seed - patients, "total": total}

def pool(volumes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean and standard deviation of the samples (M, V, K, C) of M models taken
    together, each (V, C). The variance is the sum of the mean variance within
    a model and of the variance between the models, both unbiased.
    """
    within = volumes.var(2, ddof=1).mean(0)
    means = volumes.mean(2)
    between = means.var(0, ddof=1) if len(volumes) > 1 else 0
    return means.mean(0), np.sqrt(within + between)
