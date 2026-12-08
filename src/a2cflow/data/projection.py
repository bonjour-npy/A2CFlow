"""Spherical projection of KITTI XYZI scans."""

from pathlib import Path

import numpy as np
import torch

from .lidar import MAX_DEPTH, MIN_DEPTH, RESOLUTION

HEIGHT, WIDTH = RESOLUTION


def project_scan(path: str | Path) -> dict[str, torch.Tensor]:
    """Read a KITTI XYZ-reflectance scan and project it at 64 × 1024."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % 16:
        raise ValueError(f"Expected four float32 values per point in {path}")
    points = raw.view("<f4").reshape(-1, 4)
    depth = np.linalg.norm(points[:, :3], axis=1, keepdims=True)
    projectable = np.isfinite(depth[:, 0]) & (depth[:, 0] > 0)
    if not projectable.all():
        points, depth = points[projectable], depth[projectable]

    h_up, h_down = np.deg2rad(3), np.deg2rad(-25)
    elevation = np.arcsin(points[:, [2]] / depth) + abs(h_down)
    row = np.floor((1 - elevation / (h_up - h_down)) * HEIGHT)
    row = row.clip(0, HEIGHT - 1).astype(np.intp)
    azimuth = -np.arctan2(points[:, [1]], points[:, [0]])
    column = np.floor(((azimuth / np.pi + 1) / 2 % 1) * WIDTH)
    column = column.clip(0, WIDTH - 1).astype(np.intp)
    pixel = (row * WIDTH + column)[:, 0]

    # Visit distant points first and retain the last hit in each pixel.
    order = np.argsort(-depth[:, 0])
    last_hit = np.full(HEIGHT * WIDTH, -1, dtype=np.intp)
    np.maximum.at(last_hit, pixel[order], np.arange(order.size))
    occupied = last_hit >= 0
    selected = order[last_hit[occupied]]
    mask = (depth >= MIN_DEPTH) & (depth <= MAX_DEPTH)
    grid = np.zeros((HEIGHT * WIDTH, 6), dtype=np.float32)
    grid[occupied] = np.concatenate(
        (points[selected], depth[selected], mask[selected]), axis=1
    )
    grid *= grid[:, [5]]
    image = torch.from_numpy(grid.reshape(HEIGHT, WIDTH, 6)).permute(2, 0, 1)
    return {
        "xyz": image[:3],
        "reflectance": image[3:4],
        "depth": image[4:5],
        "mask": image[5:6],
    }
