import pytest
import torch

from arch.mask_ae.encode import encode_split
from arch.mask_ae.encode_flip import encode_flip
from arch.mask_ae.mask_ae import MaskAE
from test_mask_ae_encode import random_masks

def train_split(model: MaskAE) -> dict[str, torch.Tensor]:
    masks = random_masks(5)
    scans = torch.randn(5, 1, 128, 128)
    return encode_split(model, scans, masks, torch.device("cpu"), batch_size=2)

def test_flipped_latents():
    torch.manual_seed(0)
    model = MaskAE(channels=[8, 8, 8]).eval()
    train = train_split(model)

    out = encode_flip(model, train, torch.device("cpu"), batch_size=2)

    with torch.no_grad():
        expected = model.encode(train["masks"].float().flip(-1))
    assert out["latents"].shape == (5, 4, 16, 16)
    torch.testing.assert_close(out["latents"], expected)
    assert not torch.allclose(out["latents"], train["latents"])

def test_other_checkpoint_is_rejected():
    torch.manual_seed(0)
    train = train_split(MaskAE(channels=[8, 8, 8]).eval())
    other = MaskAE(channels=[8, 8, 8]).eval()

    with pytest.raises(AssertionError):
        encode_flip(other, train, torch.device("cpu"), batch_size=2)
