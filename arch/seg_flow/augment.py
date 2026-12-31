import math
import torch
import torch.nn.functional as F

from utils.const import MASK_NUM_CLASSES

def uniform(n: int, low: float, high: float, device: torch.device) -> torch.Tensor:
    return low + (high - low) * torch.rand(n, device=device)

def applied(n: int, p: float, device: torch.device) -> torch.Tensor:
    return torch.rand(n, device=device) < p

def random_grid(n: int, width: int, device: torch.device) -> torch.Tensor:
    """
    Sampling grids (N, W, W, 2) of random flips along both axes, rotations up
    to 30 degrees, scalings by 0.75 to 1.33, shifts up to 10% of the width and
    smooth displacements of about 1% of the width.
    """
    angle = uniform(n, -math.pi / 6, math.pi / 6, device) * applied(n, 0.7, device)
    zoom = torch.exp(uniform(n, -math.log(4 / 3), math.log(4 / 3), device) * applied(n, 0.7, device))
    shift = torch.stack([uniform(n, -0.2, 0.2, device) for _ in range(2)], 1) * applied(n, 0.7, device)[:, None]
    flip = 1 - 2 * torch.stack([applied(n, 0.5, device) for _ in range(2)], 1).float()

    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    matrix = torch.stack([torch.stack([cos, -sin], 1), torch.stack([sin, cos], 1)], 1) * flip[:, None]
    grid = F.affine_grid(torch.cat([matrix, shift[:, :, None]], 2), (n, 1, width, width), align_corners=False)

    coarse = 0.025 * torch.randn(n, 2, 6, 6, device=device) * applied(n, 0.3, device)[:, None, None, None]
    return grid + F.interpolate(coarse, size=(width, width), mode="bicubic", align_corners=True).permute(0, 2, 3, 1)

def blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Gaussian blur of (N, 1, H, W) with one @sigma, in pixels, per image."""
    r = torch.arange(-3, 4, device=x.device)
    kernel = torch.exp(-0.5 * (r / sigma[:, None]) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)
    h = F.pad(x.transpose(0, 1), (3, 3, 3, 3), mode="replicate")
    h = F.conv2d(h, kernel[:, None, None, :], groups=len(x))
    return F.conv2d(h, kernel[:, None, :, None], groups=len(x)).transpose(0, 1)

def random_intensity(x: torch.Tensor) -> torch.Tensor:
    """
    Intensity changes of nnU-Net (Isensee et al., 2021) on scans in [0, 1]:
    noise, blur, brightness, contrast, low resolution and gamma, each applied
    to a random part of the batch.
    """
    n, device = len(x), x.device
    pick = lambda p, new, old: torch.where(applied(n, p, device)[:, None, None, None], new, old)
    draw = lambda low, high: uniform(n, low, high, device)[:, None, None, None]

    x = pick(0.15, x + draw(0, 0.1) * torch.randn_like(x), x)
    x = pick(0.2, blur(x, uniform(n, 0.5, 1.0, device)), x)
    x = pick(0.3, x * draw(0.75, 1.25), x)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = pick(0.3, (x - mean) * draw(0.65, 1.5) + mean, x)
    if torch.rand(()) < 0.25:
        size = int(x.shape[-1] * (0.5 + 0.5 * torch.rand(()).item()))
        low = F.interpolate(F.interpolate(x, size=(size, size), mode="nearest"), size=x.shape[-2:], mode="bicubic", align_corners=False)
        x = pick(0.5, low, x)
    x = x.clamp(0, 1)
    return pick(0.3, x ** draw(0.7, 1.5), x)

def augment(scans: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    @scans (N, 1, W, W) in [0, 1] and @labels (N, W, W) under the same random
    deformation, on their device. Labels are interpolated class by class.
    """
    grid = random_grid(len(scans), scans.shape[-1], scans.device)
    masks = F.one_hot(labels.long(), MASK_NUM_CLASSES).permute(0, 3, 1, 2).float()
    masks = F.grid_sample(masks, grid, mode="bilinear", align_corners=False)
    # Outside the image, no class has any weight: background
    masks[:, 0] += 1 - masks.sum(1)
    scans = F.grid_sample(scans, grid, mode="bilinear", align_corners=False)
    return random_intensity(scans), masks.argmax(1)
