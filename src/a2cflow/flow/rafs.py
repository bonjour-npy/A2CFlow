"""Range-Aware Flow Scheduling for the A2CFlow teacher."""

import json
from collections.abc import Callable
from functools import lru_cache
from importlib.resources import files
from typing import TypedDict

import torch

from ..data.lidar import MAX_DEPTH, LiDAR

GAMMA = 0.2


class MissingReturnCalibration(TypedDict):
    min_depth: float
    max_depth: float
    max_horizontal: int
    row_missing_prior: list[float]
    scaler_mean: list[float]
    scaler_scale: list[float]
    coefficient: list[float]
    intercept: float


@lru_cache(maxsize=1)
def _calibration() -> MissingReturnCalibration:
    resource = files(__package__).joinpath("invalid_return_calibration.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def _left_gap(valid: torch.Tensor, max_gap: int) -> torch.Tensor:
    """Distance to the most recent valid return on the circular scan row."""
    width = valid.shape[-1]
    positions = torch.arange(2 * width, device=valid.device)
    prior = torch.where(valid.repeat(1, 1, 1, 2), positions, -2 * width)
    previous = prior.cummax(dim=-1).values[..., width:]
    distance = positions[width:] - previous
    return distance.clamp(max=max_gap + 1)


def missing_probability(depth: torch.Tensor) -> torch.Tensor:
    """Evaluate the frozen missing-return logistic model."""
    cfg = _calibration()
    valid = (
        torch.isfinite(depth)
        & (depth >= cfg["min_depth"])
        & (depth <= cfg["max_depth"])
    )
    max_gap = cfg["max_horizontal"]
    gap = _left_gap(valid, max_gap) + _left_gap(valid.flip(-1), max_gap).flip(-1)
    gap = (gap.float() / (2 * max_gap)).clamp(0, 1)
    row_prior = (
        depth.new_tensor(cfg["row_missing_prior"]).view(1, 1, -1, 1).expand_as(depth)
    )
    valid_ratio = valid.float().mean(dim=(-2, -1), keepdim=True).expand_as(depth)
    features = torch.cat((row_prior, gap, valid_ratio), dim=1)
    mean = depth.new_tensor(cfg["scaler_mean"]).view(1, -1, 1, 1)
    scale = depth.new_tensor(cfg["scaler_scale"]).view(1, -1, 1, 1)
    coefficient = depth.new_tensor(cfg["coefficient"]).view(1, -1, 1, 1)
    logit = (((features - mean) / scale) * coefficient).sum(dim=1, keepdim=True)
    return torch.sigmoid(logit + cfg["intercept"])


def alpha_map(condition: torch.Tensor, lidar: LiDAR) -> torch.Tensor:
    """Map adverse observations to the RAFS exponent at each pixel."""
    depth = lidar.decode_depth(condition[:, :1])
    rho = torch.where(
        lidar.valid(depth), (depth / MAX_DEPTH).clamp(0, 1), missing_probability(depth)
    )
    return 1.0 / (1.0 + GAMMA * rho)


def interpolant(
    s: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, alpha: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the local time, interpolated state, and target velocity."""
    t = s.view(-1, 1, 1, 1).clamp(min=1e-7).pow(alpha)
    return t, (1 - t) * x0 + t * x1, x1 - x0


def euler(
    velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    alpha: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Integrate a velocity field with pixel-wise local time increments."""
    grid = torch.linspace(0, 1, steps + 1, device=x0.device)
    x = x0
    for start, end in zip(grid[:-1], grid[1:]):
        t = start.clamp(min=1e-7).pow(alpha)
        dt = end.pow(alpha) - start.pow(alpha)
        x = x + dt * velocity(t, x)
    return x
