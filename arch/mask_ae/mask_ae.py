import lightning as L
import torch
import torch.nn.functional as F

from arch.mask_ae.decoder import Decoder
from arch.mask_ae.encoder import Encoder
from arch.sd_vae.sd_vae import PALETTE, MaskDecoder, MaskEncoder
from utils.anatomical_validity_checker import AnatomicalValidityChecker
from utils.const import MASK_CLASSES
from utils.eval import compute_dice_score
from utils.utils import discretise

class MaskAE(L.LightningModule):
    """
    Mask autoencoder, used as the latent space of the latent generators.

    One-hot masks (4x128x128) are encoded to a z_channelsx16x16 latent. With
    kl_weight > 0 the encoder is a diagonal Gaussian regularised towards N(0, I)
    with a small weight, as in the KL-regularised autoencoders of latent
    diffusion (Rombach et al., 2022). With kl_weight = 0 it is a deterministic
    autoencoder and z is the encoder mean.

    With latent_noise > 0, training decodes z + latent_noise * s * eps, with
    eps ~ N(0, I) and s the per-channel standard deviation of the posterior
    means of the batch (over batch and space, not back-propagated), so that
    the decoder tolerates latents off the image of the encoder.

    With arch="sd", encoder and decoder are those of the Stable Diffusion
    autoencoder (arch/sd_vae), z_channels must be 4 and channels is unused;
    the pretrained weights are loaded by train.py. With freeze_encoder, only
    the decoder is trained, so that masks and MRI slices are encoded by the
    same pretrained encoder.
    """

    def __init__(
        self,
        num_classes: int=4,
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
        kl_weight: float=1e-6,
        latent_noise: float=0.0,
        max_epochs: int=100,
        arch: str="conv",
        lr: float=1e-4,
        freeze_encoder: bool=False,
    ):
        super().__init__()

        assert arch in ("conv", "sd")
        self.save_hyperparameters()

        if arch == "sd":
            assert num_classes == len(PALETTE) and z_channels == 4
            self.encoder = MaskEncoder()
            self.decoder = MaskDecoder()
        else:
            self.encoder = Encoder(num_classes, z_channels, channels)
            self.decoder = Decoder(num_classes, z_channels, channels)

        self.encoder.requires_grad_(not freeze_encoder)

        # Posterior means seen at test time, for latent statistics
        self.latents_buffer: list[torch.Tensor] = []

    def configure_optimizers(self):
        # Adamax at lr 1e-2 (CNVAE) diverges in the first steps for this model
        params = [p for p in self.parameters() if p.requires_grad]
        optimiser = torch.optim.Adam(params, lr=self.hparams.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser,
            T_max=self.hparams.max_epochs,
            eta_min=0.1 * self.hparams.lr,
        )

        return [optimiser], [lr_scheduler]

    def posterior(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Inputs mapped from [0, 1] to [-1, 1] as in CNVAE
        mu, logvar = self.encoder(2 * feats - 1.0)
        return mu, torch.clamp(logvar, -30.0, 20.0)

    def encode(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Posterior mean of one-hot masks. Call in eval mode: the encoder uses
        BatchNorm.
        """
        return self.posterior(feats)[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def reconstruction_loss(self, feats: torch.Tensor, feats_hat_logits: torch.Tensor) -> torch.Tensor:
        # Same reduction as CNVAE.reconstruction_loss
        return F.cross_entropy(feats_hat_logits, feats, reduction="sum") / feats.size(0)

    def loss(self, feats: torch.Tensor, sample: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return (loss, CE, KL, logits). KL(q || N(0, I)) is summed over latent
        dimensions and averaged over the batch, like CE. Decodes a posterior
        sample if @sample and kl_weight > 0, otherwise the mean. With @sample,
        latent noise is added to the decoded latent if latent_noise > 0.
        """
        mu, logvar = self.posterior(feats)

        if sample and self.hparams.kl_weight > 0:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            z = mu

        # No random draw at latent_noise = 0, so that training is unchanged
        if sample and self.hparams.latent_noise > 0:
            # (C,) -> (1, C, 1, 1)
            s = mu.detach().std(dim=[0, 2, 3]).view(1, -1, 1, 1)
            z = z + self.hparams.latent_noise * s * torch.randn_like(z)

        feats_hat_logits = self.decode(z)
        recon_loss = self.reconstruction_loss(feats, feats_hat_logits)

        if self.hparams.kl_weight > 0:
            kl = 0.5 * (mu ** 2 + torch.exp(logvar) - 1.0 - logvar)
            kl = kl.sum() / feats.size(0)
        else:
            kl = torch.zeros((), device=feats.device)

        return recon_loss + self.hparams.kl_weight * kl, recon_loss, kl, feats_hat_logits

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        _, feats, _, _ = batch

        loss, _, _, _ = self.loss(feats, sample=True)
        self.log("loss/train", loss)

        if torch.isnan(loss):
            raise ValueError("NaN loss")

        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        _, feats, _, _ = batch

        # Decode the posterior mean, as downstream; KL is still in loss/val
        loss, recon_loss, kl, feats_hat_logits = self.loss(feats, sample=False)
        self.log("loss/val", loss)
        self.log("loss/val_recon", recon_loss)
        self.log("loss/val_kl", kl)

        dice_score = compute_dice_score(feats, discretise(feats_hat_logits), self.device)
        self.log("loss/val_dsc", dice_score)

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        """
        Testing uses ACDC3DDataModule, as for CNVAE, to compute 3D Dice scores
        of the reconstructions.
        """
        _, feats, condition, ed = batch

        condition_label = f"condition_{int(condition)}"
        phase_label = "ed" if ed else "es"

        # (1, S, C, H, W) -> (S, C, H, W)
        feats = feats.squeeze(0)
        num_samples = feats.shape[0]

        mu = self.encode(feats)
        feats_hat_logits = self.decode(mu)
        self.latents_buffer.append(mu.cpu())

        recon_loss = self.reconstruction_loss(feats, feats_hat_logits)
        self.log("loss/test_recon", recon_loss)

        feats_hat_onehot = discretise(feats_hat_logits)

        dice_score, dice_score_per_class = compute_dice_score(
            feats,
            feats_hat_onehot,
            self.device,
            is_3d=True,
            dice_per_class=True,
        )

        self.log("loss/dsc", dice_score)
        self.log(f"loss/dsc_{phase_label}", dice_score)
        self.log(f"loss/dsc_{condition_label}", dice_score)

        for i, dice_score in enumerate(dice_score_per_class):
            # i + 1 as excluding background class
            class_label = MASK_CLASSES[i + 1]
            self.log(f"loss/dsc_{class_label}", dice_score)
            self.log(f"loss/dsc_{phase_label}_{class_label}", dice_score)

        num_valid = sum(
            AnatomicalValidityChecker(mask).count_violations() == 0
            for mask in feats_hat_onehot
        )

        self.log("gen/anatomically_valid_recon", num_valid / num_samples)
        self.log(f"gen/anatomically_valid_recon_{phase_label}", num_valid / num_samples)

    def on_test_end(self):
        latents = torch.cat(self.latents_buffer, dim=0)
        mean = latents.mean(dim=[0, 2, 3])
        std = latents.std(dim=[0, 2, 3])

        print(f"Posterior-mean latents: {tuple(latents.shape)}")

        for c in range(latents.shape[1]):
            print(f"channel {c}: mean {mean[c]:.4f}, std {std[c]:.4f}")
