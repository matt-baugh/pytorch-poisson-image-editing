from typing import Optional, Tuple

import torch
from torch import Tensor


def make_blend_inputs(channels_dim: Optional[int]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Small, fast inputs: a smooth target with a ring-shaped source blended into its centre."""
    size, patch = 64, 24
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing='ij')
    target = 0.5 + 0.3 * torch.sin(3 * yy) * torch.cos(2 * xx)

    py, px = torch.meshgrid(torch.arange(patch) - patch / 2, torch.arange(patch) - patch / 2, indexing='ij')
    distance = torch.sqrt(py ** 2 + px ** 2)
    source = torch.sin(distance * torch.pi / 5) / 4
    mask = (distance <= patch / 3).float()

    if channels_dim is not None:
        target = torch.stack([target, 1 - target, target / 2], dim=channels_dim)
        source = torch.stack([source, -source, source / 2], dim=channels_dim)

    corner = torch.tensor([20, 20])
    return target, source, mask, corner
