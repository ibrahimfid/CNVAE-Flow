import argparse
import os
import time
import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from arch.context_flow.context_flow import ContextFlow
from arch.context_flow.data import CONTEXT_CHANNELS
from arch.latent_flow.data import FlipDataset, LatentDataModule
from arch.latent_flow.latent_flow import LatentFlow
from arch.patient_cv.data import get_folds, load_slices, select
from arch.patient_cv.sample import SHARED, STEPS, Generator, check_fold, draw_noise, summarise
from arch.patient_cv.train import PATIENT_CV_DIR, get_trainer, trained_patients
from utils.const import LOGS_PATH, SEED
from utils.utils import setup_device

NUM_STRUCTURES = 3

def presence_of(labels: torch.Tensor) -> torch.Tensor:
    """(N, H, W) labels to (N, 3) booleans for RV, MYO and LV."""
    return torch.stack([(labels == c).flatten(1).any(1) for c in (1, 2, 3)], dim=1)

def extents(presence: torch.Tensor) -> torch.Tensor:
    """First and last slice of each structure of a stack, (S, 3) to (3, 2)."""
    out = []
    for p in presence.T:
        z = p.nonzero()[:, 0]
        # One interval describes the presence exactly
        assert len(z) > 0 and z[-1] - z[0] + 1 == len(z)
        out.append(torch.stack([z[0], z[-1]]))
    return torch.stack(out)

def joint_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Log-probabilities of (first, last) for each structure, (B, 3, S, S), from
    @logits (B, 6, S): log p(f, l) is the sum of the logits of f and l, up to
    a constant, for f <= l inside the stack given by @mask (B, S).
    """
    b, _, s = logits.shape
    first, last = logits.view(b, NUM_STRUCTURES, 2, s).unbind(2)
    joint = first[..., :, None] + last[..., None, :]
    allowed = mask[:, None, :, None] & mask[:, None, None, :] & torch.ones(s, s, dtype=torch.bool, device=logits.device).triu()
    joint = joint.masked_fill(~allowed, -torch.inf)
    return joint.flatten(2).log_softmax(-1).view_as(joint)

def sample_presence(log_probs: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    """@k presences (K, S, 3) of one stack from its (3, S, S) joint log-probabilities."""
    s = log_probs.shape[-1]
    z = torch.arange(s)
    out = []
    for lp in log_probs.cpu():
        i = torch.multinomial(lp.flatten().exp(), k, replacement=True, generator=generator)
        out.append((z >= (i // s)[:, None]) & (z <= (i % s)[:, None]))
    return torch.stack(out, dim=2)

class ExtentNet(L.LightningModule):
    """
    Distribution of the first and last slice of RV, MYO and LV in a stack,
    from features of its slices, their position and the phase. Convolutions
    along z only. The loss is the cross-entropy of the pair (first, last).
    """

    def __init__(self, in_features: int, channels: int=64, dropout: float=0.2, lr: float=1e-3, max_epochs: int=100):
        super().__init__()
        self.save_hyperparameters()

        # Statistics of the features over the training slices, set by fit
        self.register_buffer("mean", torch.zeros(in_features))
        self.register_buffer("std", torch.ones(in_features))
        self.net = nn.Sequential(
            nn.Conv1d(in_features + 3, channels, kernel_size=1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(channels, 2 * NUM_STRUCTURES, kernel_size=1),
        )

    def configure_optimizers(self):
        optimiser = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-2)
        return [optimiser], [torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=self.hparams.max_epochs, eta_min=1e-5)]

    def forward(self, feats: torch.Tensor, mask: torch.Tensor, ed: torch.Tensor) -> torch.Tensor:
        """Features (B, S, D), slices in the stack (B, S) and phase (B,) to (B, 3, S, S)."""
        size = mask.sum(1, keepdim=True)
        z = (torch.arange(mask.shape[1], device=mask.device) + 0.5) / size
        x = torch.cat([(feats - self.mean) / self.std, torch.stack([z, 1 - z, ed[:, None].expand_as(z)], dim=2)], dim=2)
        x = x.transpose(1, 2)
        for layer in self.net:
            # Zero beyond the stack at every layer, as the padding of the convolutions
            x = layer(x * mask[:, None])
        return joint_log_probs(x, mask)

    def loss(self, batch: list[torch.Tensor]) -> torch.Tensor:
        feats, mask, ed, target = batch
        lp = self(feats, mask, ed)
        s = lp.shape[-1]
        return F.nll_loss(lp.flatten(2).flatten(0, 1), (target[..., 0] * s + target[..., 1]).flatten())

    def training_step(self, batch: list[torch.Tensor]) -> torch.Tensor:
        # One of the two versions of the stack, original or flipped
        feats, mask, ed, target = batch
        feats = feats[torch.arange(len(feats)), torch.randint(2, (len(feats),))]
        loss = self.loss([feats, mask, ed, target])
        self.log("loss/train", loss, on_epoch=True)
        return loss

    def validation_step(self, batch: list[torch.Tensor]):
        feats, *rest = batch
        self.log("loss/val", self.loss([feats[:, 0], *rest]))

@torch.no_grad()
def slice_features(flow: LatentFlow, scans: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Spatial mean and maximum of the condition features of @flow, (N, 2 C)."""
    assert not flow.training
    out = []
    for x in scans.split(64):
        h = flow.condition(x.to(device))
        out.append(torch.cat([h.mean((2, 3)), h.amax((2, 3))], dim=1).cpu())
    return torch.cat(out)

def stacks(flow: LatentFlow, s: dict[str, torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    """
    One row per volume of @s, padded to the longest stack: features (V, 2, S,
    D) of the original and flipped slices, mask (V, S), ED flag (V,) and
    extents (V, 3, 2).
    """
    feats = torch.stack([slice_features(flow, x, device) for x in (s["scans"], s["scans"].flip(-1))], dim=1)
    present = presence_of(s["labels"])
    volumes = s["volume"].unique()
    size = int(s["size"].max())
    out = [torch.zeros(len(volumes), 2, size, feats.shape[-1]), torch.zeros(len(volumes), size, dtype=torch.bool),
           torch.zeros(len(volumes)), torch.zeros(len(volumes), NUM_STRUCTURES, 2, dtype=torch.long)]
    for i, v in enumerate(volumes):
        rows = s["volume"] == v
        n = int(rows.sum())
        out[0][i, :, :n] = feats[rows].transpose(0, 1)
        out[1][i, :n] = True
        out[2][i] = float(v % 2 == 0)
        out[3][i] = extents(present[rows])
    return out

class ExtentDataModule(L.LightningDataModule):
    """
    Stacks of the training and validation patients of a fold, with the
    features of the frozen image encoder of @flow, trained on the same fold.
    @flow_path is only recorded, for the check of the encoder at sampling.
    """

    def __init__(self, fold: int, flow: LatentFlow, device: torch.device, batch_size: int=16, flow_path: str=""):
        super().__init__()

        slices = load_slices()
        self.patients = {part: get_folds(slices)[fold][part] for part in ("train", "val")}
        self.save_hyperparameters({"fold": fold, "batch_size": batch_size, "patients": self.patients, "flow_path": flow_path})

        self.batch_size = batch_size
        train, val = (stacks(flow, select(slices, self.patients[part]), device) for part in ("train", "val"))
        x = train[0].transpose(1, 2)[train[1]].flatten(0, 1)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        self.data_train, self.data_val = TensorDataset(*train), TensorDataset(*val)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.data_train, batch_size=self.batch_size, shuffle=shuffle)

    def val_dataloader(self, shuffle=False):
        return DataLoader(self.data_val, batch_size=len(self.data_val), shuffle=shuffle)

class PresenceFlow(LatentFlow):
    """
    LatentFlow whose encoder also takes three constant channels, 1 where RV,
    MYO and LV are present in the slice. Only the first convolution differs.
    """

    def __init__(self, max_epochs: int=400):
        super().__init__("flow", max_epochs=max_epochs)
        width = self.encoder.net[0].out_channels
        self.encoder.net[0] = nn.Conv2d(1 + NUM_STRUCTURES, width, kernel_size=3, padding=1)

def add_presence(scans: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
    """(..., 1, H, W) scans and (..., 3) presence to (..., 4, H, W) in [0, 1]."""
    maps = presence.to(scans)[..., None, None].expand(*presence.shape, *scans.shape[-2:])
    return torch.cat([scans, maps], dim=-3)

def add_neighbours(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Input of ContextFlow for whole stacks: slice, slices z - 1 and z + 1 (zero
    if absent), whether each of them exists, and whether the phase is ED.
    """
    scans, volume = s["scans"], s["volume"]
    out = torch.zeros(len(scans), CONTEXT_CHANNELS, *scans.shape[2:])
    out[:, :1] = scans
    same = volume[1:] == volume[:-1]
    out[1:, 1][same], out[1:, 3][same] = scans[:-1, 0][same], 1.0
    out[:-1, 2][same], out[:-1, 4][same] = scans[1:, 0][same], 1.0
    out[:, 5] = (s["phase"] == 0).float()[:, None, None]
    return out

class ConditionDataModule(LatentDataModule):
    """
    LatentDataModule of a fold whose scans have more channels: the reference
    presence ("presence") or the neighbouring slices ("context").
    """

    def __init__(self, root: str, kind: str, fold: int):
        super().__init__(root, augment=True)

        slices = load_slices()
        patients = get_folds(slices)[fold]
        scans = {}
        for split in ("train", "val"):
            data = torch.load(os.path.join(root, f"{split}.pt"), weights_only=True)
            s = select(slices, patients[split])
            assert torch.equal(data["scans"], s["scans"])
            scans[split] = add_presence(s["scans"], presence_of(s["labels"])) if kind == "presence" else add_neighbours(s)
        self.data_train = FlipDataset(scans["train"], self.data_train.latents, self.data_train.latents_flip)
        self.data_val.tensors = (scans["val"], *self.data_val.tensors[1:])

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        type=str,
        choices=["extent", "presence", "context", "sample"],
        help="Train the extent network, the flow with presence channels or the flow with neighbouring slices, or draw samples of one of the flows.",
    )

    parser.add_argument(
        "--fold",
        type=int,
        help="Fold whose held-out patients are left out, or sampled.",
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        help="Max number of epochs.",
        default=400,
    )

    parser.add_argument(
        "--latents",
        type=str,
        help="Directory of the latents of the fold.",
    )

    parser.add_argument(
        "--flow_path",
        type=str,
        help="Checkpoint of the pixel-conditioned flow of the fold, whose image encoder gives the features (extent, and sample with --extent_path).",
    )

    parser.add_argument(
        "--ae_path",
        type=str,
        help="Checkpoint of the autoencoder of the fold (extent and sample).",
    )

    parser.add_argument(
        "--model_path",
        type=str,
        help="Checkpoint of the flow to sample.",
    )

    parser.add_argument(
        "--extent_path",
        type=str,
        help="Checkpoint of the extent network, to sample the flow with presence channels. Without it, the flow with neighbouring slices is sampled.",
    )

    parser.add_argument(
        "--slices",
        type=int,
        help="First held-out slices only (dry run).",
    )

    parser.add_argument(
        "--out",
        type=str,
        help="Output file of the samples.",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        help="Directory name of saved model checkpoints and metadata.",
    )

    parser.add_argument(
        "--logs",
        type=str,
        help="Root save directory for logs.",
        default=LOGS_PATH,
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for train reproducibility.",
        default=1,
    )

    return parser.parse_args()

def fit(flags: argparse.Namespace, device: torch.device):
    if os.path.exists(os.path.join(flags.logs, PATIENT_CV_DIR, flags.model_name)):
        raise FileExistsError(f"Model {flags.model_name} already exists.")

    if flags.command == "extent":
        check_fold("latent", get_folds(load_slices())[flags.fold], flags.flow_path, flags.ae_path, flags.latents)
        flow = LatentFlow.load_from_checkpoint(flags.flow_path, map_location=device).eval()
        data_module = ExtentDataModule(flags.fold, flow, device, flow_path=os.path.realpath(flags.flow_path))
    else:
        data_module = ConditionDataModule(flags.latents, flags.command, flags.fold)

    L.seed_everything(flags.seed)

    if flags.command == "extent":
        model = ExtentNet(len(data_module.mean), max_epochs=flags.epochs)
        model.mean.copy_(data_module.mean)
        model.std.copy_(data_module.std)
    else:
        model = PresenceFlow(flags.epochs) if flags.command == "presence" else ContextFlow(max_epochs=flags.epochs)

    get_trainer(flags, flags.epochs).fit(model, data_module)

@torch.no_grad()
def draw_presence(net: ExtentNet, flow: LatentFlow, held: dict[str, torch.Tensor], k: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Presence (N, @k, 3) of the held-out slices, one extent per volume and
    sample, and the probability of presence (N, 3).
    """
    feats, mask, ed, _ = stacks(flow, held, device)
    log_probs = net(feats[:, 0].to(device), mask.to(device), ed.to(device)).cpu()
    generator = torch.Generator().manual_seed(seed)
    out = [sample_presence(lp, k, generator)[:, m].transpose(0, 1) for lp, m in zip(log_probs, mask)]
    # P(first <= z <= last)
    marginal = log_probs.exp().flip(3).cumsum(3).flip(3).cumsum(2).diagonal(dim1=2, dim2=3)
    return torch.cat(out), torch.cat([p[:, m].T for p, m in zip(marginal, mask)])

def sample(flags: argparse.Namespace, device: torch.device, k: int=32):
    slices = load_slices()
    fold = get_folds(slices)[flags.fold]
    for path in (flags.flow_path, flags.model_path):
        check_fold("latent", fold, path, flags.ae_path, flags.latents)
    held = select(slices, fold["held"])

    generator = Generator("latent", flags.flow_path, device, flags.ae_path, flags.latents)
    if flags.extent_path:
        assert trained_patients(flags.extent_path) == {part: fold[part] for part in ("train", "val")}
        hparams = torch.load(flags.extent_path, map_location="cpu", weights_only=False)["datamodule_hyper_parameters"]
        assert os.path.samefile(hparams["flow_path"], flags.flow_path)
        net = ExtentNet.load_from_checkpoint(flags.extent_path, map_location=device).eval()
        presence, marginal = draw_presence(net, generator.model, held, k, SEED + 100 + flags.fold, device)
        inputs = lambda i: add_presence(held["scans"][i][:, None].expand(-1, k, -1, -1, -1), presence[i])
        generator.model = PresenceFlow.load_from_checkpoint(flags.model_path, map_location=device).eval()
    else:
        presence = None
        context = add_neighbours(held)
        inputs = lambda i: context[i][:, None].expand(-1, k, -1, -1, -1)
        generator.model = ContextFlow.load_from_checkpoint(flags.model_path, map_location=device).eval()

    # Noise of the independent samples of the pixel-conditioned flow
    noise = draw_noise(held["volume"], k, generator.shapes, SHARED["indep"], SEED + flags.fold)[0]
    print(f"{len(noise)} slices, {STEPS} steps, noise std {noise.std():.4f}")
    assert abs(noise.std() - 1) < 0.02

    start, out = time.time(), []
    for i in torch.arange(len(noise))[:flags.slices].split(4):
        p = generator.probs(inputs(i).flatten(0, 1), [noise[i].flatten(0, 1)[:, None]])
        out.append(summarise(p.view(len(i), k, *p.shape[2:])))
    print(f"{time.time() - start:.0f} s")

    areas, labels, _ = (torch.cat(x) for x in zip(*out))
    torch.save({
        "areas": areas,
        "labels": labels,
        **({} if presence is None else {"presence": presence[:flags.slices], "marginal": marginal[:flags.slices]}),
        **{key: held[key][:flags.slices] for key in ("patient", "phase", "z")},
        "flags": vars(flags),
    }, flags.out)

if __name__ == "__main__":
    flags = parse_args()
    device = setup_device()
    print(f"Device: {device}")
    if flags.command == "sample":
        sample(flags, device)
    else:
        fit(flags, device)
