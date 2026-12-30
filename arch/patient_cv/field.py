"""
ACDC training images without the crop around the reference mask: the central
square of FIELD mm of each image. Launcher of the other modules on these images:

python -m arch.patient_cv.field write
python -m arch.patient_cv.field run arch.patient_cv.train ae --fold 0 ...
"""
import math
import os
import runpy
import sys
import numpy as np
import torch
import torchio as tio

from data_modules.acdc import get_info, get_scan_and_mask
from utils.const import ACDC, CARDIAC_WIDTH, DATA_PATH

# Smallest field of view of the training images, in mm
FIELD = 224
FIELD_PATH = os.path.join(DATA_PATH, "acdc_field_train.pt")

def central_square(subject: tio.Subject) -> tio.Subject:
    """As data_modules.utils.preprocess, with a crop that does not depend on the mask."""
    width, height, num_slices = subject.scan.spatial_shape
    spacing = subject.scan.spacing
    assert np.isclose(spacing[0], spacing[1])
    # Rounded up: 127 pixels enlarged to 128 would have one row and one column
    # of the mask twice, through the heart
    side = math.ceil(FIELD / spacing[0])
    assert side <= min(width, height) + 1

    return tio.Compose([
        tio.CropOrPad((side, side, num_slices)),
        tio.Resize((CARDIAC_WIDTH, CARDIAC_WIDTH, num_slices)),
        tio.RescaleIntensity((0, 1), percentiles=(1, 99)),
    ])(subject)

def get_subjects(patients: range=range(1, 101)) -> list[tio.Subject]:
    """Training patients only, in the format of data_modules.acdc.get_dataset."""
    assert min(patients) >= 1 and max(patients) <= 100
    subjects = []
    for p in patients:
        info = get_info(f"{p:03d}")
        ed, es = (central_square(s) for s in get_scan_and_mask(f"{p:03d}", info["ED"].zfill(2), info["ES"].zfill(2)))
        subjects.append(tio.Subject(
            ed_scan=ed.scan,
            ed_mask=ed.mask,
            es_scan=es.scan,
            es_mask=es.mask,
            height=info["Height"],
            weight=info["Weight"],
            condition=info["Group"],
        ))
    return subjects

def use_field():
    """load_slices reads the images of this module from now on, in this process."""
    if not os.path.exists(FIELD_PATH):
        raise FileNotFoundError(f"{FIELD_PATH}, to be written first.")
    ACDC.TRAIN_PATH = FIELD_PATH

def main(args: list[str]):
    if args == ["write"]:
        assert not os.path.exists(FIELD_PATH)
        torch.save(tio.SubjectsDataset(get_subjects()), FIELD_PATH)
        print(f"{FIELD_PATH} written")
        return

    assert args[0] == "run" and args[1].startswith("arch.patient_cv.")
    use_field()
    sys.argv = args[1:]
    runpy.run_module(args[1], run_name="__main__", alter_sys=True)

if __name__ == "__main__":
    main(sys.argv[1:])
