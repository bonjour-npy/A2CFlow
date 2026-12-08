"""Conversions for the spherical projection used by the restoration model."""

import math

import torch

RESOLUTION = (64, 1024)
MIN_DEPTH = 1.45
MAX_DEPTH = 80.0
LOG_RANGE = math.log2(MAX_DEPTH + 1)


def ray_angles(height: int, width: int) -> torch.Tensor:
    """Return elevation and azimuth grids in radians."""
    elevation = (1 - torch.arange(height) / height) * 28 - 25
    azimuth = (1 - torch.arange(width) / width) * 360 - 180
    angles = torch.meshgrid(elevation, azimuth, indexing="ij")
    return torch.stack(angles)[None].deg2rad()


class LiDAR:
    """Transform metric depth and reflectance to and from model coordinates."""

    def __init__(self, angles: torch.Tensor) -> None:
        self.angles = angles

    @staticmethod
    def valid(depth: torch.Tensor) -> torch.Tensor:
        return (depth > MIN_DEPTH) & (depth < MAX_DEPTH)

    def encode(self, depth: torch.Tensor, reflectance: torch.Tensor) -> torch.Tensor:
        normalized_depth = torch.log2(depth + 1) / LOG_RANGE
        image = torch.cat((normalized_depth * self.valid(depth), reflectance), dim=1)
        return (image * 2 - 1).clamp(-1, 1)

    def decode_depth(self, code: torch.Tensor) -> torch.Tensor:
        normalized_depth = ((code + 1) / 2).clamp(0, 1)
        depth = torch.exp2(normalized_depth * LOG_RANGE) - 1
        return depth * self.valid(depth)

    def decode(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return metric depth, reflectance, and Cartesian points in range-image order."""
        depth = self.decode_depth(image[:, :1])
        reflectance = ((image[:, 1:] + 1) / 2).clamp(0, 1)
        phi, theta = self.angles.split(1, dim=1)
        xyz = torch.cat(
            (
                depth * phi.cos() * theta.cos(),
                depth * phi.cos() * theta.sin(),
                depth * phi.sin(),
            ),
            dim=1,
        )
        return depth, reflectance, xyz
