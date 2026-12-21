import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from third_party.controlnet.autoencoder_kl import Decoder, Encoder

# KL-f8 first stage of Stable Diffusion v1, with the decoder fine-tuned on
# MSE (sd-vae-ft-mse), in the original latent diffusion key format
SD_VAE_REPO = "stabilityai/sd-vae-ft-mse-original"
SD_VAE_FILE = "vae-ft-mse-840000-ema-pruned.safetensors"

# ddconfig of first_stage_config in ControlNet models/cldm_v15.yaml
SD_VAE_CONFIG = {
    "double_z": True,
    "z_channels": 4,
    "resolution": 256,
    "in_channels": 3,
    "out_ch": 3,
    "ch": 128,
    "ch_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_resolutions": [],
    "dropout": 0.0,
}

# Class colours in [-1, 1]: background black, RV red, MYO green, LV blue
PALETTE = torch.tensor([
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
])

class SDEncoder(nn.Module):
    """
    Encoder of the Stable Diffusion autoencoder: RGB images in [-1, 1] of
    shape 3x8hx8w to the mean and log variance of a diagonal Gaussian, each
    4xhxw. Module names follow AutoencoderKL so that its weights load as is.
    """

    def __init__(self, config: dict=SD_VAE_CONFIG):
        super().__init__()

        self.encoder = Encoder(**config)
        self.quant_conv = nn.Conv2d(2 * config["z_channels"], 2 * config["z_channels"], 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = torch.chunk(self.quant_conv(self.encoder(x)), 2, dim=1)
        return mu, logvar

class SDDecoder(nn.Module):
    def __init__(self, config: dict=SD_VAE_CONFIG):
        super().__init__()

        self.post_quant_conv = nn.Conv2d(config["z_channels"], config["z_channels"], 1)
        self.decoder = Decoder(**config)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))

class MaskEncoder(SDEncoder):
    """
    SDEncoder on one-hot masks in [-1, 1], rendered as RGB images with
    PALETTE, so that the pretrained weights apply unchanged.
    """

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = torch.einsum("bkhw,kc->bchw", (feats + 1) / 2, PALETTE.to(feats))
        return super().forward(rgb)

class MaskDecoder(SDDecoder):
    """
    SDDecoder followed by class logits -|rgb - PALETTE[k]|^2 / tau, with a
    learned temperature tau.
    """

    def __init__(self, config: dict=SD_VAE_CONFIG, tau: float=0.1):
        super().__init__(config)

        self.log_tau = nn.Parameter(torch.tensor(tau).log())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        rgb = super().forward(z)
        dist = ((rgb[:, None] - PALETTE.to(rgb)[None, :, :, None, None]) ** 2).sum(2)
        return -dist / self.log_tau.exp()

def load_pretrained(module: SDEncoder | SDDecoder, path: str | None=None):
    """
    Load the weights of the Stable Diffusion autoencoder into @module, from
    the safetensors file at @path, or from the Hugging Face Hub if None.
    """
    path = path or hf_hub_download(SD_VAE_REPO, SD_VAE_FILE)
    state = load_file(path)
    own = module.state_dict()
    missing = [k for k in own if k not in state and k != "log_tau"]
    assert not missing, missing
    module.load_state_dict({k: state[k] for k in own if k in state}, strict=False)

def scans_to_rgb(scans: torch.Tensor) -> torch.Tensor:
    # Greyscale MRI in [0, 1] to RGB in [-1, 1], the input range of the encoder
    return (2 * scans - 1.0).expand(-1, 3, -1, -1)
