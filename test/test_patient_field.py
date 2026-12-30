import os
import subprocess
import sys
import numpy as np
import pytest
import torch
import torchio as tio

from arch.patient_cv import field
from arch.patient_cv.data import get_folds, load_slices
from data_modules.acdc import get_info, get_scan_and_mask
from utils.const import ACDC

@pytest.fixture(scope="module")
def raw() -> tio.Subject:
    return get_scan_and_mask("006", get_info("006")["ED"].zfill(2), get_info("006")["ES"].zfill(2))[0]

def test_the_image_does_not_depend_on_the_mask(raw):
    other = tio.Subject(scan=raw.scan, mask=tio.LabelMap(tensor=torch.zeros_like(raw.mask.data), affine=raw.mask.affine))
    a, b = field.central_square(raw), field.central_square(other)
    assert a.scan.shape == (1, 128, 128, raw.scan.shape[-1])
    assert torch.equal(a.scan.data, b.scan.data) and a.mask.data.any() and not b.mask.data.any()
    # 224 mm for 128 pixels
    np.testing.assert_allclose(a.mask.spacing[:2], field.FIELD / 128, rtol=0.005)

def test_test_patients_are_refused():
    with pytest.raises(AssertionError):
        field.get_subjects(range(100, 102))

def test_launcher_only_changes_the_images(monkeypatch):
    cropped = load_slices()
    monkeypatch.setattr(ACDC, "TRAIN_PATH", ACDC.TRAIN_PATH)
    field.use_field()
    s = load_slices()
    for k in ("patient", "phase", "z", "size", "condition", "volume"):
        assert torch.equal(s[k], cropped[k])
    assert get_folds(s) == get_folds(cropped)
    assert not torch.equal(s["scans"], cropped["scans"])

    # Volumes of the whole heart in the two versions: only the parts outside the square are missing
    volume = lambda x: torch.zeros(200, dtype=torch.float64).index_add_(0, x["volume"], (x["labels"] > 0).sum((1, 2)) * x["ml"])
    ratio = volume(s) / volume(cropped)
    assert ratio.max() < 1.015 and (ratio > 0.985).sum() >= 196

def test_run_replaces_the_path():
    code = "import sys; from arch.patient_cv import field; from utils.const import ACDC; field.runpy.run_module = lambda m, **k: print(m, sys.argv, ACDC.TRAIN_PATH); field.main(['run', 'arch.patient_cv.train', 'ae', '--fold', '0'])"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split()[0] == "arch.patient_cv.train" and "'ae', '--fold', '0'" in out and out.strip().endswith(os.path.basename(field.FIELD_PATH))
