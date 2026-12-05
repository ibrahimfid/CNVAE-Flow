import numpy as np
from scipy import ndimage
from skimage import measure

BG, RV, MYO, LV = range(4)
EIGHT = np.ones((3, 3), bool)

def holes(labels: np.ndarray) -> list[np.ndarray]:
    """Background regions not reaching the border, as counted by the checker."""
    comp = measure.label(np.pad(labels == BG, 1, constant_values=True), connectivity=2)
    return [(comp == i)[1:-1, 1:-1] for i in range(1, comp.max() + 1) if i != comp[0, 0]]

def postprocess(labels: np.ndarray) -> np.ndarray:
    """
    Keep the largest 8-connected component of each structure, then fill the
    holes of their union, each pixel taking the most frequent structure label
    among its 8 neighbours (from the rim inwards). @labels is (H, W).
    """
    out = labels.copy()
    for c in (RV, MYO, LV):
        comp = measure.label(out == c, connectivity=2)
        if comp.max() > 1:
            largest = np.bincount(comp.ravel())[1:].argmax() + 1
            out[(comp > 0) & (comp != largest)] = BG

    todo = np.zeros(out.shape, bool)
    for h in holes(out):
        todo |= h
    while todo.any():
        counts = np.stack([
            ndimage.convolve(((out == c) & ~todo).astype(int), EIGHT.astype(int), mode="constant")
            for c in (RV, MYO, LV)
        ])
        rim = todo & (counts.sum(0) > 0)
        assert rim.any()
        out[rim] = counts.argmax(0)[rim] + 1
        todo &= ~rim
    return out
