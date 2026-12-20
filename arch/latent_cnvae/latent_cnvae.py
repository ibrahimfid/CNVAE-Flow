import torch

from arch.cnvae.cnvae import CNVAE
from arch.latent_flow.latent_flow import LATENT_WIDTH

class LatentCNVAE(CNVAE):
    """
    CNVAE on the normalised 4x16x16 latents of the mask autoencoder,
    conditioned on the normalised 4x16x16 Stable Diffusion latent of the MRI
    slice.

    The architecture is that of CNVAE without the preprocessing and
    postprocessing stages (initial_downsample_factor = 1), so that with the
    default groups the latent variables sit at 16x16, 8x8 and 4x4 as in the
    pixel-space model. The reconstruction term is the Gaussian negative
    log-likelihood of the mask latent with fixed standard deviation
    @recon_sigma, up to a constant, in place of the cross-entropy.

    Other arguments are those of CNVAE; channels default to the widths of the
    pixel-space model with --projected_channels 4 at 16x16.
    """

    def __init__(self, recon_sigma: float=0.1, **kwargs):
        defaults = {
            "in_channels": 4,
            "out_channels": 4,
            "initial_channels": 32,
            "initial_downsample_factor": 1,
            "img_width": LATENT_WIDTH,
        }
        super().__init__(**(defaults | kwargs))

    def reconstruction_loss(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        # Same reduction as CNVAE.reconstruction_loss: sum, then mean over the batch
        return 0.5 * ((x - x_hat) ** 2).sum() / (self.hparams.recon_sigma ** 2 * x.size(0))

    # CNVAE maps its inputs from [0, 1] to [-1, 1]; (z + 1) / 2 leaves the
    # latents unchanged

    def forward(self, scans: torch.Tensor, feats: torch.Tensor):
        return super().forward((scans + 1) / 2, (feats + 1) / 2)

    def inference(self, scans: torch.Tensor) -> torch.Tensor:
        """
        Normalised mask latent predicted from the normalised latent @scans,
        from the means of the conditional priors.
        """
        return super().inference((scans + 1) / 2)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        scans, latents = batch
        return super().training_step((scans, latents, None, None))

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        scans, latents, _, _ = batch
        super().validation_step((scans, latents, None, None))
