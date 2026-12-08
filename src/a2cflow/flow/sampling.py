"""Seeded source states and inference solvers for A2CFlow."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch
from torchdiffeq import odeint

from ..checkpoints import ModelKind
from ..data import LiDAR
from . import rafs

if TYPE_CHECKING:
    from ..models import HDiT


def fixed_noise(
    seeds: Sequence[int], shape: Sequence[int], device: torch.device | str
) -> torch.Tensor:
    """Generate one Gaussian source per seed, independent of batch order."""
    return torch.stack(
        [
            torch.randn(
                shape,
                device=device,
                generator=torch.Generator(device=device).manual_seed(seed),
            )
            for seed in seeds
        ]
    )


def solve(
    kind: ModelKind,
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate the velocity field for the requested model."""
    if kind == "teacher":
        if alpha is None:
            raise ValueError("RAFS sampling requires a per-pixel exponent.")
        return rafs.euler(velocity, x0, alpha, steps=256)
    if kind == "reflow":
        grid = torch.linspace(0, 1, 33, device=x0.device)
        return odeint(velocity, x0, grid, method="dopri5", atol=1e-5, rtol=1e-5)[-1]
    if kind == "student":
        times = x0.new_tensor([0.0, 0.5])
        midpoint = x0 + 0.5 * velocity(times[0], x0)
        return midpoint + 0.5 * velocity(times[1], midpoint)
    raise ValueError(f"Unknown model: {kind}")


@torch.inference_mode()
def restore(
    kind: ModelKind,
    model: HDiT,
    depth: torch.Tensor,
    reflectance: torch.Tensor,
    seeds: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Restore a batch of scans and decode depth, reflectance, and XYZ."""
    lidar = LiDAR(model.coords)
    condition = lidar.encode(depth, reflectance)
    source = fixed_noise(seeds, condition.shape[1:], condition.device)
    alpha = rafs.alpha_map(condition, lidar) if kind == "teacher" else None

    def velocity(time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return model(t=time, x=torch.cat((state, condition), dim=1)).float()

    return lidar.decode(solve(kind, velocity, source, alpha))
