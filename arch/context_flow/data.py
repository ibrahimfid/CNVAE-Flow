import os
import torch
import torchio as tio

from arch.latent_flow.data import LATENTS_PATH, FlipDataset, LatentDataModule
from utils.const import ACDC

# Slice, slice below (z - 1), slice above (z + 1), whether each of the two
# exists, and whether the phase is ED
CONTEXT_CHANNELS = 6

def load_volumes(split: str) -> list[torch.Tensor]:
    """
    Preprocessed scans of each volume, of shape (S, H, W), indexed as in
    arch/mask_ae/encode.py: volume 2i is the ED and 2i + 1 the ES of subject i.
    """
    path = ACDC.TEST_PATH if split == "test" else ACDC.TRAIN_PATH
    subjects: tio.SubjectsDataset = torch.load(path, map_location="cpu", weights_only=False)
    return [
        scan.data[0].permute(2, 0, 1).float()
        for s in subjects
        for scan in (s.ed_scan, s.es_scan)
    ]

def slice_positions(scans: torch.Tensor, volumes: torch.Tensor, stacks: list[torch.Tensor]) -> torch.Tensor:
    """
    Index z of each slice of @scans (N, 1, H, W) in its volume, found by exact
    comparison of the pixels. The volume is needed: some slices are constant
    images, and two patients share the same ES scans.
    """
    positions = []
    for scan, v in zip(scans, volumes.tolist()):
        z = (stacks[v] == scan).flatten(1).all(1).nonzero()[:, 0]
        assert z.numel() == 1, f"{z.numel()} matches in volume {v}"
        positions.append(z)
    return torch.cat(positions)

def add_context(data: dict[str, torch.Tensor], stacks: list[torch.Tensor]) -> torch.Tensor:
    """
    Scans of a split written by arch/mask_ae/encode.py with their context, as
    (N, CONTEXT_CHANNELS, H, W) in [0, 1]. An absent neighbour is a zero image.
    """
    scans, volumes, eds = data["scans"], data["volumes"], data["eds"]
    assert torch.equal(volumes % 2 == 0, eds)

    out = torch.zeros(scans.shape[0], CONTEXT_CHANNELS, *scans.shape[2:])
    out[:, :1] = scans
    for i, (v, z) in enumerate(zip(volumes.tolist(), slice_positions(scans, volumes, stacks).tolist())):
        for c, neighbour in ((1, z - 1), (2, z + 1)):
            if 0 <= neighbour < len(stacks[v]):
                out[i, c] = stacks[v][neighbour]
                out[i, c + 2] = 1
    out[:, 5] = eds.float().view(-1, 1, 1)
    return out

def load_context(root: str, split: str) -> torch.Tensor:
    data = torch.load(os.path.join(root, f"{split}.pt"), weights_only=True)
    return add_context(data, load_volumes(split))

class ContextDataModule(LatentDataModule):
    """
    LatentDataModule with the scans replaced by the output of load_context.
    The flip of FlipDataset applies to all channels, so the three slices are
    flipped together.
    """

    def __init__(self, root: str=LATENTS_PATH, batch_size: int=64, augment: bool=False):
        super().__init__(root, batch_size, augment)

        train = load_context(root, "train")
        if augment:
            self.data_train = FlipDataset(train, self.data_train.latents, self.data_train.latents_flip)
        else:
            self.data_train.tensors = (train, *self.data_train.tensors[1:])
        self.data_val.tensors = (load_context(root, "val"), *self.data_val.tensors[1:])
