import lightning as L
import torch
import torch.nn.functional as F

from arch.latent_flow.unet import ConditionEncoder, LatentUNet

class LatentFlow(L.LightningModule):
    """
    Generator of normalised mask latents conditioned on the MRI slice.

    objective="flow": rectified flow (Liu et al., 2023). x_t = (1 - t) x0 + t x1
    with x0 ~ N(0, I), t ~ U(0, 1) and x1 the latent; the network regresses
    x1 - x0 and samples are drawn by Euler integration from t = 0 to t = 1.

    objective="regression": the same network without x_t and t, trained to
    predict x1 directly, as a deterministic baseline for the flow.
    """

    def __init__(
        self,
        objective: str="flow",
        z_channels: int=4,
        channels: list[int]=[64, 128, 256],
        cond_channels: list[int]=[32, 64, 64],
        lr: float=2e-4,
        max_epochs: int=100,
    ):
        super().__init__()

        assert objective in ("flow", "regression")
        self.save_hyperparameters()

        self.encoder = ConditionEncoder(cond_channels)
        self.unet = LatentUNet(z_channels, cond_channels[-1], channels, flow=objective == "flow")

    @property
    def is_flow(self) -> bool:
        return self.hparams.objective == "flow"

    def configure_optimizers(self):
        optimiser = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser,
            T_max=self.hparams.max_epochs,
            eta_min=1e-5,
        )

        return [optimiser], [lr_scheduler]

    def condition(self, scans: torch.Tensor) -> torch.Tensor:
        # Scans mapped from [0, 1] to [-1, 1] as in CNVAE
        return self.encoder(2 * scans - 1.0)

    def loss(
        self,
        scans: torch.Tensor,
        x1: torch.Tensor,
        x0: torch.Tensor | None=None,
        t: torch.Tensor | None=None,
    ) -> torch.Tensor:
        """
        MSE averaged over elements. @x0 and @t are drawn if not given; they
        are ignored by the regression objective.
        """
        cond = self.condition(scans)

        if not self.is_flow:
            return F.mse_loss(self.unet(cond), x1)

        if x0 is None:
            x0 = torch.randn_like(x1)
        if t is None:
            t = torch.rand(x1.shape[0], device=x1.device)

        t_ = t.view(-1, 1, 1, 1)
        x_t = (1 - t_) * x0 + t_ * x1
        return F.mse_loss(self.unet(cond, x_t, t), x1 - x0)

    @torch.no_grad()
    def sample(
        self,
        scans: torch.Tensor,
        steps: int=20,
        generator: torch.Generator | None=None,
    ) -> torch.Tensor:
        """
        Normalised latents for @scans: the prediction of the regression, or
        one flow sample per scan after @steps Euler steps. @generator is a CPU
        generator for the initial noise.
        """
        cond = self.condition(scans)

        if not self.is_flow:
            return self.unet(cond)

        b, _, h, w = cond.shape
        shape = (b, self.hparams.z_channels, h, w)
        x = torch.randn(shape, generator=generator).to(scans.device)
        dt = 1.0 / steps

        for i in range(steps):
            t = torch.full((b,), i * dt, device=scans.device)
            x = x + dt * self.unet(cond, x, t)

        return x

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        scans, x1 = batch

        loss = self.loss(scans, x1)
        self.log("loss/train", loss, on_epoch=True)

        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        scans, x1, x0, t = batch

        self.log("loss/val", self.loss(scans, x1, x0, t))
