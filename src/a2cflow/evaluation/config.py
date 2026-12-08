"""Configuration and results for Adverse-KITTI restoration evaluation."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluate samples against the Adverse-KITTI test split."""

    data_root: Path
    sample_dir: Path
    batch_size: int = 4
    num_workers: int = 4
    num_references: int | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.num_workers < 0:
            raise ValueError(
                "Batch size must be positive and the number of workers must be nonnegative."
            )
        if self.num_references is not None and self.num_references < 2:
            raise ValueError("--num-references must be at least two.")


@dataclass(frozen=True)
class EvaluationResult:
    """Restoration metrics in raw units and the sample counts behind them."""

    scores: dict[str, float | None]
    num_references: int
    num_restored: int
    num_chamfer_pairs: int
