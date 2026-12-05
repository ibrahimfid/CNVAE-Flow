import numpy as np
import torch

from arch.mask_ae.postprocess import BG, LV, MYO, RV, postprocess
from utils.anatomical_validity_checker import AnatomicalValidityChecker

def is_valid(labels: np.ndarray) -> bool:
    onehot = torch.from_numpy(np.eye(4, dtype=np.int64)[labels]).permute(2, 0, 1)
    return AnatomicalValidityChecker(onehot).count_violations() == 0

def heart() -> np.ndarray:
    """LV disc inside a MYO ring, with an RV disc against the ring."""
    yy, xx = np.mgrid[:128, :128]
    r = np.hypot(yy - 64, xx - 64)
    labels = np.full((128, 128), BG)
    labels[np.hypot(yy - 64, xx - 40) < 15] = RV
    labels[r < 20] = MYO
    labels[r < 12] = LV
    return labels

def test_valid_mask_is_unchanged():
    labels = heart()
    assert is_valid(labels)
    assert np.array_equal(postprocess(labels), labels)

def test_island_and_hole_are_repaired():
    labels = heart()
    broken = labels.copy()
    broken[5:8, 5:8] = LV
    broken[64, 80] = BG
    assert not is_valid(broken)

    fixed = postprocess(broken)
    assert is_valid(fixed)
    assert np.array_equal(fixed, labels)
