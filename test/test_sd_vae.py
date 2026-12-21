import torch
from safetensors.torch import save_file

from arch.mask_ae.mask_ae import MaskAE
from arch.sd_vae.sd_vae import PALETTE, MaskDecoder, MaskEncoder, SDDecoder, SDEncoder, SD_VAE_CONFIG, load_pretrained
from test_mask_ae import random_masks

SMALL = SD_VAE_CONFIG | {"ch": 32, "ch_mult": [1, 1, 2, 2], "num_res_blocks": 1}

def test_shapes():
    torch.manual_seed(0)
    encoder, decoder = MaskEncoder(SMALL).eval(), MaskDecoder(SMALL).eval()
    feats = random_masks(2)

    with torch.no_grad():
        mu, logvar = encoder(2 * feats - 1.0)
        logits = decoder(mu)

    assert mu.shape == logvar.shape == (2, 4, 16, 16)
    assert logits.shape == (2, 4, 128, 128)

def test_palette_logits():
    torch.manual_seed(0)
    decoder = MaskDecoder(SMALL)
    labels = torch.randint(0, 4, (2, 128, 128))
    rgb = PALETTE[labels].permute(0, 3, 1, 2)
    decoder.decoder.forward = lambda h: rgb

    logits = decoder(torch.zeros(2, 4, 16, 16))
    assert torch.equal(logits.argmax(1), labels)
    torch.testing.assert_close(logits.max(1).values, torch.zeros(2, 128, 128))

def test_load_pretrained(tmp_path):
    # File in the key format of AutoencoderKL, with a key it has and we do not
    torch.manual_seed(0)
    encoder, decoder = SDEncoder(SMALL), SDDecoder(SMALL)
    state = encoder.state_dict() | decoder.state_dict() | {"loss.logvar": torch.zeros(())}
    save_file(state, tmp_path / "vae.safetensors")

    torch.manual_seed(1)
    mask_encoder, mask_decoder = MaskEncoder(SMALL), MaskDecoder(SMALL)
    load_pretrained(mask_encoder, tmp_path / "vae.safetensors")
    load_pretrained(mask_decoder, tmp_path / "vae.safetensors")

    for k, v in encoder.state_dict().items():
        assert torch.equal(mask_encoder.state_dict()[k], v)
    for k, v in decoder.state_dict().items():
        assert torch.equal(mask_decoder.state_dict()[k], v)

def test_mask_ae_freeze_encoder():
    torch.manual_seed(0)
    model = MaskAE(arch="sd", freeze_encoder=True).eval()
    feats = random_masks(1)

    with torch.no_grad():
        z = model.encode(feats)
        logits = model.decode(z)

    assert z.shape == (1, 4, 16, 16)
    assert logits.shape == (1, 4, 128, 128)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())
    assert model.configure_optimizers()[0][0].param_groups[0]["lr"] == 1e-4
