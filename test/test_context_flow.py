import os
import pytest
import torch

from arch.context_flow import data as context_data
from arch.context_flow.context_flow import ContextFlow
from arch.context_flow.data import CONTEXT_CHANNELS, ContextDataModule, add_context, slice_positions
from arch.context_flow.train import CONTEXT_FLOW_DIR, base_parser, main

def write_split(root, stacks: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Two volumes of a subject written as arch/mask_ae/encode.py, in shuffled order."""
    scans = torch.cat(stacks)[:, None]
    volumes = torch.repeat_interleave(torch.arange(2), torch.tensor([len(s) for s in stacks]))
    order = torch.randperm(len(scans))
    latents = 3 + 2 * torch.randn(len(scans), 4, 16, 16)
    data = {"scans": scans[order], "volumes": volumes[order], "eds": volumes[order] % 2 == 0, "latents": latents}
    for split in ("train", "val"):
        torch.save(data, root / f"{split}.pt")
    torch.save({"latents": latents - 1}, root / "train_hflip.pt")
    torch.save({"mean": latents.mean(dim=[0, 2, 3]), "std": latents.std(dim=[0, 2, 3])}, root / "stats.pt")
    return data

@pytest.fixture
def stacks() -> list[torch.Tensor]:
    torch.manual_seed(0)
    ed, es = torch.rand(4, 128, 128), torch.rand(3, 128, 128)
    # Constant basal slices, identical in both volumes
    ed[0], es[0] = 0, 0
    return [ed, es]

def test_context(tmp_path, stacks):
    data = write_split(tmp_path, stacks)
    x = add_context(data, stacks)
    z = slice_positions(data["scans"], data["volumes"], stacks)

    assert x.shape == (7, CONTEXT_CHANNELS, 128, 128)
    for i, (v, k) in enumerate(zip(data["volumes"].tolist(), z.tolist())):
        stack = stacks[v]
        assert torch.equal(x[i, 0], stack[k])
        for c, n in ((1, k - 1), (2, k + 1)):
            present = 0 <= n < len(stack)
            assert torch.equal(x[i, c], stack[n] if present else torch.zeros(128, 128))
            assert (x[i, c + 2] == float(present)).all()
        assert (x[i, 5] == float(v == 0)).all()

def test_ambiguous_or_missing_slice_is_rejected(tmp_path, stacks):
    data = write_split(tmp_path, stacks)
    twice = [torch.cat([s, s[:1]]) for s in stacks]
    other = [s + 1 for s in stacks]
    for wrong in (twice, other):
        with pytest.raises(AssertionError):
            slice_positions(data["scans"], data["volumes"], wrong)

def test_flip_applies_to_all_slices(tmp_path, stacks, monkeypatch):
    data = write_split(tmp_path, stacks)
    monkeypatch.setattr(context_data, "load_volumes", lambda split: stacks)
    x = add_context(data, stacks)
    dm = ContextDataModule(str(tmp_path), batch_size=4, augment=True)

    seen = set()
    for _ in range(20):
        for i in range(len(x)):
            scan, z = dm.data_train[i]
            flipped = torch.equal(z, dm.data_train.latents_flip[i])
            assert torch.equal(scan, x[i].flip(-1) if flipped else x[i])
            seen.add(flipped)
    assert seen == {True, False}
    assert torch.equal(dm.data_val.tensors[0], x)

def test_train_and_reload(tmp_path, stacks, monkeypatch):
    write_split(tmp_path, stacks)
    monkeypatch.setattr(context_data, "load_volumes", lambda split: stacks)
    main(base_parser().parse_args([
        "--epochs", "2", "--channels", "16,32,64", "--cond_channels", "8,16,16", "--batch_size", "4",
        "--latents", str(tmp_path), "--augment", "--checkpoint_every", "1",
        "--model_name", "m", "--logs", str(tmp_path / "logs"), "--seed", "0",
    ]))

    path = os.path.join(tmp_path, "logs", CONTEXT_FLOW_DIR, "m", "checkpoints", "last.ckpt")
    model = ContextFlow.load_from_checkpoint(path, map_location="cpu").eval()
    assert model.is_flow and model.hparams.max_epochs == 2
    x = torch.rand(2, CONTEXT_CHANNELS, 128, 128)
    z = model.sample(x, steps=2, generator=torch.Generator().manual_seed(0))
    assert z.shape == (2, 4, 16, 16)
    x[:, 1] = 1 - x[:, 1]
    assert not torch.equal(z, model.sample(x, steps=2, generator=torch.Generator().manual_seed(0)))
