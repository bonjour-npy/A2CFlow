"""Adapt clean LiDAR scans and saved restorations to the evaluation inputs."""

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import torch
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from a2cflow.data import AdverseKITTI


class CleanScans(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, data: "AdverseKITTI", limit: int | None) -> None:
        self.data = data
        self.count = len(data) if limit is None else min(len(data), limit)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.data.target(index)


class RestoredScan(TypedDict):
    sample_id: int
    depth: torch.Tensor
    xyz: torch.Tensor
    reflectance: torch.Tensor
    mask: torch.Tensor


class RestoredScans(Dataset[RestoredScan]):
    def __init__(self, sample_dir: Path) -> None:
        if not sample_dir.is_dir():
            raise ValueError(f"Sample directory does not exist: {sample_dir}")
        self.files = sorted(sample_dir.glob("sample_*.pth"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> RestoredScan:
        path = self.files[index]
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if "split" in sample and sample["split"] != "test":
            raise ValueError(
                f"Expected a restoration from the Adverse-KITTI test split in {path}. "
                f"The file uses split {sample['split']!r}."
            )
        identifier = sample.get("sample_id", sample.get("x_0_seed"))
        if identifier is None:
            raise ValueError(f"Missing frame ID in {path}")
        sample_id = int(identifier)
        if path.name != f"sample_{sample_id:010d}.pth":
            raise ValueError(f"Frame ID does not match the filename of {path}")
        depth = sample["depth"]
        mask = sample.get("mask")
        if mask is None:
            mask = torch.ones_like(depth, dtype=torch.bool)
        return {
            "sample_id": sample_id,
            "depth": depth,
            "xyz": sample["xyz"],
            "reflectance": sample["reflectance"],
            "mask": mask.bool(),
        }
