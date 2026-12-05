import torch
import torch.nn.functional as F

from arch.mask_ae.encode import encode_split, latent_stats
from arch.mask_ae.mask_ae import MaskAE
from utils.utils import one_hot

def random_masks(batch_size: int) -> torch.Tensor:
    labels = torch.randint(0, 4, (batch_size, 1, 8, 8)).float()
    labels = F.interpolate(labels, size=(128, 128), mode="nearest")
    return one_hot(labels).float()

def test_saved_latents_reproduce_reconstructions(tmp_path):
    torch.manual_seed(0)
    model = MaskAE(channels=[8, 8, 8]).eval()
    masks = random_masks(5)
    # A view, as the train and val scans of ACDCDataModule
    scans = torch.randn(10, 1, 128, 128)[:5]

    # Batch size not dividing N, to cover the last partial batch
    out = encode_split(model, scans, masks, torch.device("cpu"), batch_size=2)
    torch.save(out, tmp_path / "split.pt")
    out = torch.load(tmp_path / "split.pt")

    assert out["latents"].shape == (5, 4, 16, 16)
    assert torch.equal(out["scans"], scans)
    assert out["scans"].untyped_storage().nbytes() == scans.numel() * 4
    assert torch.equal(out["masks"].float(), masks)

    stats = latent_stats(out["latents"])
    assert stats["mean"].shape == stats["std"].shape == (4,)

    with torch.no_grad():
        expected = model.decode(model.encode(masks))
        decoded = model.decode(out["latents"])

    torch.testing.assert_close(decoded, expected)
    assert torch.equal(decoded.argmax(1), expected.argmax(1))
