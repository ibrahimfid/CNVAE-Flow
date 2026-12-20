import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from arch.latent_flow.unet import ResBlock
from third_party.pix2rep_v2.unet import UNet

# Pix2Rep-v2 U-Net pretrained on cardiac MRI (ACDC, M&Ms, M&Ms-2)
PIX2REP_REPO = "sifaoso/pix2rep-v2"
PIX2REP_FILE = "pix2rep-v2_cmr_unet_best.ckpt"

def load_pix2rep(path: str | None=None) -> UNet:
    """
    Backbone of the Pix2Rep-v2 pretraining checkpoint at @path, or from the
    Hugging Face Hub if None, with the backbone configuration stored in the
    checkpoint (group normalisation for the released weights).
    """
    path = path or hf_hub_download(PIX2REP_REPO, PIX2REP_FILE)
    # The hyperparameters of the checkpoint are omegaconf objects, which
    # weights_only=True rejects
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k[len("backbone."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("backbone.")}

    backbone = UNet(**ckpt["hyper_parameters"]["pretraining.backbone"]["params"])
    backbone.load_state_dict(state)
    return backbone.eval().requires_grad_(False)

class Pix2RepConditionEncoder(nn.Module):
    """
    Frozen Pix2Rep-v2 features of an MRI slice in [0, 1] of shape 1x128x128,
    average-pooled to 16x16 and projected to channelsx16x16.

    The backbone is not a submodule: it stays in eval mode, out of the
    optimiser and out of the checkpoints of the generator. It runs in chunks
    of @chunk slices, in float16 on CUDA: its last two convolutions have 1024
    channels at 128x128.
    """

    def __init__(self, channels: int=64, path: str | None=None, chunk: int=16):
        super().__init__()

        self.chunk = chunk
        self.__dict__["backbone"] = load_pix2rep(path)
        self.proj = nn.Sequential(
            nn.Conv2d(self.backbone.n_feature_maps, channels, kernel_size=1),
            ResBlock(channels, channels),
        )

    def forward(self, scans: torch.Tensor) -> torch.Tensor:
        self.backbone.to(scans.device)
        # torch.autocast rejects the MPS device type, even when disabled
        cuda = scans.device.type == "cuda"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            feats = torch.cat([
                F.avg_pool2d(self.backbone(x), kernel_size=8).float()
                for x in scans.split(self.chunk)
            ])
        return self.proj(feats)
