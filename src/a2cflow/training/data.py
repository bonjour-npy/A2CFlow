"""Load observed scans and the generated pairs used for fine-tuning."""

from collections import Counter
from pathlib import Path
from typing import Literal, TypedDict

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from a2cflow.data import AdverseKITTI

from .config import TrainConfig


class TrainingPair(TypedDict):
    source_depth: torch.Tensor
    source_reflectance: torch.Tensor
    depth: torch.Tensor
    reflectance: torch.Tensor
    x_0_seed: int


class TrainingPairs(Dataset[TrainingPair]):
    """Read a generated endpoint, its adverse scan and its Gaussian seed."""

    def __init__(self, directory: Path, source_kind: Literal["teacher", "reflow"]):
        self.files = sorted(directory.glob("sample_*.pth"))
        if not self.files:
            raise ValueError(
                f"No training pairs in {directory}. Run the sampler with --split train."
            )
        self.source_kind = source_kind

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> TrainingPair:
        path = self.files[index]
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(sample, dict)
            or sample.get("model") != self.source_kind
            or sample.get("split") != "train"
        ):
            raise ValueError(f"Expected a {self.source_kind} training pair in {path}.")
        try:
            return {
                "source_depth": sample["source_depth"],
                "source_reflectance": sample["source_reflectance"],
                "depth": sample["depth"],
                "reflectance": sample["reflectance"],
                "x_0_seed": int(sample["x_0_seed"]),
            }
        except KeyError as exc:
            raise ValueError(f"Missing training pair field {exc} in {path}.") from exc


def make_train_loader(config: TrainConfig) -> DataLoader:
    """Batch teacher data with balanced weather sampling and shuffle generated pairs."""
    generator = torch.Generator().manual_seed(0)
    sampler = None
    if config.data_root is not None:
        dataset = AdverseKITTI(config.data_root, "train", paired=True)
        counts = Counter(record.weather for record in dataset.records)
        weights = [1 / counts[record.weather] for record in dataset.records]
        sampler = WeightedRandomSampler(weights, len(weights), generator=generator)
    else:
        assert config.sample_dir is not None and config.initial_kind is not None
        dataset = TrainingPairs(config.sample_dir, config.initial_kind)

    if len(dataset) < config.batch_size:
        raise ValueError(
            f"Training needs {config.batch_size} frames, found {len(dataset)}."
        )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        generator=generator,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
        pin_memory=True,
        drop_last=True,
    )
