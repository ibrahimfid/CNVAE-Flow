import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

class JointSpectralNorm(nn.Module):
    """
    Spectral normalisation of many convolutions at once.

    Takes convolutions normalised by torch.nn.utils.parametrizations and
    gives them the same weights, but the weights that have the same shape as
    matrices are one parameter, with one power iteration for all of them.
    With 230 to 320 small convolutions, this halves the time of a training
    step, which is spent on launching small operations.

    The weights of the convolutions are written by @write, to be called
    before each pass of the network.
    """

    def __init__(self, convs: list[nn.Module]):
        super().__init__()
        groups = {}
        for conv in convs:
            norm, raw = conv.parametrizations.weight[0], conv.parametrizations.weight.original.detach()
            matrix = raw.transpose(0, 1) if norm.dim == 1 else raw
            groups.setdefault(matrix.flatten(1).shape, []).append((conv, norm.dim, matrix.shape, matrix.flatten(1), norm._u, norm._v))
            # Without the original weight, this would run one more power iteration
            parametrize.remove_parametrizations(conv, "weight", leave_parametrized=False)
            del conv.weight

        # A plain list: the convolutions belong to the network, not to this module
        self.places = [[(conv, dim, shape) for conv, dim, shape, *_ in group] for group in groups.values()]
        self.raw = nn.ParameterList(nn.Parameter(torch.stack([g[3] for g in group])) for group in groups.values())
        for i, group in enumerate(groups.values()):
            self.register_buffer(f"u{i}", torch.stack([g[4] for g in group]))
            self.register_buffer(f"v{i}", torch.stack([g[5] for g in group]))

    def write(self):
        """Normalised weights, after one power iteration in training mode. Computed in single precision, whatever the autocast."""
        device = self.raw[0].device.type
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
        with torch.autocast(device, enabled=False):
            for i, (raw, places) in enumerate(zip(self.raw, self.places)):
                u, v = getattr(self, f"u{i}"), getattr(self, f"v{i}")
                if self.training:
                    with torch.no_grad():
                        u = F.normalize(torch.bmm(raw, v[:, :, None])[:, :, 0], dim=1, eps=1e-12)
                        v = F.normalize(torch.bmm(u[:, None], raw)[:, 0], dim=1, eps=1e-12)
                        getattr(self, f"u{i}").copy_(u)
                        getattr(self, f"v{i}").copy_(v)
                sigma = (u * torch.bmm(raw, v[:, :, None])[:, :, 0]).sum(1)
                weights = raw / sigma[:, None, None]
                for weight, (conv, dim, shape) in zip(weights.to(dtype or weights.dtype).unbind(0), places):
                    weight = weight.view(shape)
                    conv.weight = weight.transpose(0, 1) if dim == 1 else weight
