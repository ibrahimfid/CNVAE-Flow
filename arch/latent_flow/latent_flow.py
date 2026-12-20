import math
import lightning as L
import torch
import torch.nn.functional as F

from arch.latent_flow.pix2rep import Pix2RepConditionEncoder
from arch.latent_flow.unet import ConditionEncoder, ControlBranch, LatentConditionEncoder, LatentUNet

# Side of the latents of both autoencoders
LATENT_WIDTH = 16

class LatentFlow(L.LightningModule):
    """
    Generator of normalised mask latents conditioned on the MRI slice.

    objective="flow": rectified flow (Liu et al., 2023). x_t = (1 - t) x0 + t x1
    with x0 ~ N(0, I), t ~ U(0, 1) and x1 the latent; the network regresses
    x1 - x0 and samples are drawn by Euler integration from t = 0 to t = 1.

    objective="diffusion": Gaussian diffusion with the cosine schedule and
    v-prediction (Salimans and Ho, 2022), with time reversed to match the
    flow: x_t = cos(phi) x0 + sin(phi) x1 with phi = pi t / 2, and the network
    regresses v = cos(phi) x1 - sin(phi) x0. Samples are drawn with
    deterministic DDIM steps, one network evaluation per step as the flow.

    objective="regression": the same network without x_t and t, trained to
    predict x1 directly, as a deterministic baseline for the flow.

    condition: "pixels" encodes the MRI slice with ConditionEncoder; "sd"
    takes its normalised Stable Diffusion latent; "pix2rep" encodes it with
    the frozen Pix2Rep-v2 backbone; "none" gives an unconditional model, used
    as the locked prior of a ControlNet.

    source="image" (flow, condition "sd" only) starts the flow from the latent
    of the MRI slice instead of noise: x0 = s + source_noise * eps.

    With control, the U-Net is locked and the condition enters through a
    ControlBranch; the weights of the U-Net are set by load_prior from an
    unconditional model with the same objective and channels.
    """

    def __init__(
        self,
        objective: str="flow",
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
        cond_channels: list[int]=[32, 64, 64],
        lr: float=2e-4,
        max_epochs: int=100,
        condition: str="pixels",
        source: str="noise",
        source_noise: float=0.5,
        control: bool=False,
        pix2rep_path: str | None=None,
    ):
        super().__init__()

        assert objective in ("flow", "diffusion", "regression")
        assert condition in ("pixels", "sd", "pix2rep", "none")
        assert source == "noise" or (objective == "flow" and condition == "sd")
        assert condition != "none" or (objective != "regression" and not control)
        assert not control or objective != "regression"
        self.save_hyperparameters()

        if condition == "pixels":
            self.encoder = ConditionEncoder(cond_channels)
        elif condition == "sd":
            self.encoder = LatentConditionEncoder(z_channels, cond_channels[-1])
        elif condition == "pix2rep":
            self.encoder = Pix2RepConditionEncoder(cond_channels[-1], pix2rep_path)

        cond_dim = 0 if condition == "none" or control else cond_channels[-1]
        self.unet = LatentUNet(z_channels, cond_dim, channels, flow=objective != "regression")

        if control:
            self.unet.requires_grad_(False)
            self.control = ControlBranch(self.unet, cond_channels[-1])

    @property
    def is_flow(self) -> bool:
        return self.hparams.objective == "flow"

    @property
    def is_regression(self) -> bool:
        return self.hparams.objective == "regression"

    def load_prior(self, prior: "LatentFlow"):
        assert self.hparams.control and prior.hparams.condition == "none"
        assert prior.hparams.objective == self.hparams.objective
        self.unet.load_state_dict(prior.unet.state_dict())
        self.control.copy_from(self.unet)

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimiser = torch.optim.Adam(params, lr=self.hparams.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser,
            T_max=self.hparams.max_epochs,
            eta_min=1e-5,
        )

        return [optimiser], [lr_scheduler]

    def condition(self, scans: torch.Tensor) -> torch.Tensor | None:
        if self.hparams.condition == "none":
            return None
        if self.hparams.condition == "pixels":
            # Scans mapped from [0, 1] to [-1, 1] as in CNVAE
            return self.encoder(2 * scans - 1.0)
        return self.encoder(scans)

    def velocity(self, cond: torch.Tensor | None, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x1 - x0 for the flow, v for the diffusion
        if self.hparams.control:
            return self.unet(None, x_t, t, self.control(cond, x_t, t))
        return self.unet(cond, x_t, t)

    def source(self, scans: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        if self.hparams.source == "image":
            return scans + self.hparams.source_noise * noise
        return noise

    def loss(
        self,
        scans: torch.Tensor,
        x1: torch.Tensor,
        x0: torch.Tensor | None=None,
        t: torch.Tensor | None=None,
    ) -> torch.Tensor:
        """
        MSE averaged over elements. @x0 and @t are drawn if not given; they
        are ignored by the regression objective. With source="image", @x0 is
        the noise added to the latent of the scan.
        """
        cond = self.condition(scans)

        if self.is_regression:
            return F.mse_loss(self.unet(cond), x1)

        if x0 is None:
            x0 = torch.randn_like(x1)
        if t is None:
            t = torch.rand(x1.shape[0], device=x1.device)

        x0 = self.source(scans, x0)
        t_ = t.view(-1, 1, 1, 1)

        if self.is_flow:
            x_t = (1 - t_) * x0 + t_ * x1
            target = x1 - x0
        else:
            phi = 0.5 * math.pi * t_
            x_t = torch.cos(phi) * x0 + torch.sin(phi) * x1
            target = torch.cos(phi) * x1 - torch.sin(phi) * x0

        return F.mse_loss(self.velocity(cond, x_t, t), target)

    @torch.no_grad()
    def sample(
        self,
        scans: torch.Tensor,
        steps: int=20,
        generator: torch.Generator | None=None,
    ) -> torch.Tensor:
        """
        Normalised latents for @scans: the prediction of the regression, or
        one sample per scan after @steps Euler (flow) or DDIM (diffusion)
        steps. @generator is a CPU generator for the initial noise.
        """
        cond = self.condition(scans)

        if self.is_regression:
            return self.unet(cond)

        b = scans.shape[0]
        shape = (b, self.hparams.z_channels, LATENT_WIDTH, LATENT_WIDTH)
        x = self.source(scans, torch.randn(shape, generator=generator).to(scans.device))
        dt = 1.0 / steps

        for i in range(steps):
            t = torch.full((b,), i * dt, device=scans.device)
            v = self.velocity(cond, x, t)

            if self.is_flow:
                x = x + dt * v
            else:
                phi, phi_next = 0.5 * math.pi * i * dt, 0.5 * math.pi * (i + 1) * dt
                x1 = math.sin(phi) * x + math.cos(phi) * v
                x0 = math.cos(phi) * x - math.sin(phi) * v
                x = math.cos(phi_next) * x0 + math.sin(phi_next) * x1

        return x

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        scans, x1 = batch

        loss = self.loss(scans, x1)
        self.log("loss/train", loss, on_epoch=True)

        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        scans, x1, x0, t = batch

        self.log("loss/val", self.loss(scans, x1, x0, t))
