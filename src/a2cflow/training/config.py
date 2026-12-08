"""Configuration for the three A2CFlow training commands."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from a2cflow.checkpoints import ModelKind


TrainingMode = Literal["teacher", "reflow", "distill"]


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainConfig:
    """Training options, with batch size measured across all workers."""

    mode: TrainingMode
    output: Path
    data_root: Path | None = None
    init_ckpt: Path | None = None
    sample_dir: Path | None = None
    batch_size: int = 8
    lr: float = 1e-4
    steps: int = 320_000
    warmup_steps: int = 10_000
    num_workers: int = 4
    save_every: int = 80_000

    def __post_init__(self) -> None:
        if self.mode not in ("teacher", "reflow", "distill"):
            raise ValueError(f"Unknown training mode {self.mode!r}.")
        if min(self.batch_size, self.steps, self.save_every) < 1:
            raise ValueError("--batch-size, --steps and --save-every must be positive.")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("--lr must be positive and finite.")
        if min(self.warmup_steps, self.num_workers) < 0:
            raise ValueError("--warmup-steps and --num-workers cannot be negative.")
        if self.mode == "teacher":
            if self.data_root is None or any(
                path is not None for path in (self.init_ckpt, self.sample_dir)
            ):
                raise ValueError(
                    "Teacher training accepts --data-root and starts from scratch."
                )
        elif (
            self.data_root is not None
            or self.init_ckpt is None
            or self.sample_dir is None
        ):
            raise ValueError(
                "ReFlow and distillation require --init-ckpt and --sample-dir."
            )

    @property
    def initial_kind(self) -> Literal["teacher", "reflow"] | None:
        """Model that initializes training and supplies generated pairs."""
        if self.mode == "reflow":
            return "teacher"
        if self.mode == "distill":
            return "reflow"
        return None

    @property
    def output_kind(self) -> ModelKind:
        """Model name stored in the resulting checkpoint."""
        return "student" if self.mode == "distill" else self.mode
