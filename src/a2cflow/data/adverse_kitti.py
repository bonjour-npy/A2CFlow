"""Adverse-KITTI weather and clear-scan pairs with fixed sequence splits."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset

from .projection import project_scan

Split = Literal["train", "test"]
TEST_SEQUENCES = (0, 5, 10, 15)
TRAIN_SEQUENCES = tuple(
    sequence for sequence in range(22) if sequence not in TEST_SEQUENCES
)
WEATHERS = ("fog", "rain", "snow")


@dataclass(frozen=True, slots=True)
class Frame:
    weather: str
    adverse: Path
    clear: Path


def _scan_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.bin"))
    if not files:
        raise FileNotFoundError(f"No .bin scans found in {directory}")
    return files


class AdverseKITTI(Dataset):
    """Read scans in weather, sequence, and filename order within each split."""

    def __init__(self, root: str | Path, split: Split, *, paired: bool = False):
        if split not in ("train", "test"):
            raise ValueError(f"Expected train or test split, got {split!r}")

        root = Path(root)
        sequences = TRAIN_SEQUENCES if split == "train" else TEST_SEQUENCES
        clear_root = root / "Clear-KITTI"
        check_clear = paired or clear_root.is_dir()
        clear_names = {}
        if check_clear:
            clear_names = {
                sequence: [
                    path.name for path in _scan_files(clear_root / f"{sequence:02d}")
                ]
                for sequence in sequences
            }

        self.paired = paired
        self.records: list[Frame] = []
        for weather in WEATHERS:
            for sequence in sequences:
                sequence_name = f"{sequence:02d}"
                adverse_dir = root / f"{weather.title()}-KITTI" / sequence_name
                adverse = _scan_files(adverse_dir)
                clear_dir = clear_root / sequence_name
                if (
                    check_clear
                    and [path.name for path in adverse] != clear_names[sequence]
                ):
                    raise ValueError(
                        f"Frame names do not match between {adverse_dir} and {clear_dir}"
                    )
                self.records.extend(
                    Frame(weather, path, clear_dir / path.name) for path in adverse
                )

    def __len__(self) -> int:
        return len(self.records)

    def target(self, index: int) -> dict[str, torch.Tensor]:
        return project_scan(self.records[index].clear)

    def __getitem__(self, index: int) -> dict[str, int | torch.Tensor]:
        scan = project_scan(self.records[index].adverse)
        result = {
            "sample_id": index if index >= 0 else len(self) + index,
            "source_depth": scan["depth"],
            "source_reflectance": scan["reflectance"],
        }
        if self.paired:
            target = self.target(index)
            result["target_depth"] = target["depth"]
            result["target_reflectance"] = target["reflectance"]
        return result
