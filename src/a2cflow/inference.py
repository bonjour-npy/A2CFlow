"""Batch inference and generation of training pairs from released checkpoints."""

from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import PartialState
from accelerate.utils import broadcast_object_list
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .checkpoints import load_model
from .data import AdverseKITTI, Split, project_scan
from .flow.sampling import restore
from .io import save_torch


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    checkpoint: Path
    output_dir: Path
    data_root: Path | None = None
    input_scan: Path | None = None
    split: Split = "test"
    num_samples: int | None = None
    batch_size: int = 1
    num_workers: int = 2

    def __post_init__(self) -> None:
        if (self.data_root is None) == (self.input_scan is None):
            raise ValueError("Supply one of a dataset root or an input scan.")
        if self.input_scan is not None and self.split != "test":
            raise ValueError("Training pair generation requires a dataset root.")
        if self.batch_size < 1 or self.num_workers < 0:
            raise ValueError(
                "Batch size must be positive and worker count nonnegative."
            )
        if self.num_samples is not None and self.num_samples < 1:
            raise ValueError("The sampling limit must be positive.")


def create_output_dir(directory: Path, state: PartialState) -> None:
    """Reserve an output directory for a single sampling job."""
    errors: list[OSError | None] = [None]
    if state.is_main_process:
        try:
            directory.mkdir(parents=True)
        except OSError as exc:
            errors[0] = exc
    broadcast_object_list(errors)
    if errors[0] is not None:
        raise errors[0]


def _make_loader(config: SamplingConfig, state: PartialState) -> tuple[DataLoader, int]:
    if config.data_root is not None:
        dataset = AdverseKITTI(config.data_root, config.split)
    else:
        assert config.input_scan is not None
        scan = project_scan(config.input_scan)
        dataset = [
            {
                "sample_id": 0,
                "source_depth": scan["depth"],
                "source_reflectance": scan["reflectance"],
            }
        ]

    indices: range | list[int] = range(len(dataset))
    if config.num_samples is not None and config.num_samples < len(dataset):
        generator = torch.Generator().manual_seed(0)
        indices = torch.randperm(len(dataset), generator=generator)[
            : config.num_samples
        ].tolist()
    shard = indices[state.process_index :: state.num_processes]
    return DataLoader(
        Subset(dataset, shard),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=True,
    ), len(indices)


def sample(config: SamplingConfig) -> None:
    """Restore scans or write source–target pairs for ReFlow or distillation."""
    state = PartialState()
    if state.device.type != "cuda":
        raise RuntimeError("Sampling requires an NVIDIA GPU supported by NATTEN.")
    loader, scan_count = _make_loader(config, state)
    kind, model = load_model(config.checkpoint, state.device)
    training_pairs = config.split == "train"
    if training_pairs and kind == "student":
        raise ValueError("Generate training pairs with a teacher or ReFlow checkpoint.")

    model.eval()
    create_output_dir(config.output_dir, state)
    output_split = "single" if config.input_scan is not None else config.split
    for batch in tqdm(
        loader, desc=f"Sampling {kind}", disable=not state.is_main_process
    ):
        frame_ids = batch["sample_id"].tolist()
        depth, reflectance, xyz = restore(
            kind,
            model,
            batch["source_depth"].to(state.device, non_blocking=True),
            batch["source_reflectance"].to(state.device, non_blocking=True),
            frame_ids,
        )
        depth, reflectance = depth.cpu(), reflectance.cpu()
        if not training_pairs:
            xyz = xyz.cpu()
        for index, frame_id in enumerate(frame_ids):
            payload = {
                "sample_id": frame_id,
                "model": kind,
                "split": output_split,
                "depth": depth[index].clone(),
                "reflectance": reflectance[index].clone(),
            }
            if training_pairs:
                payload["x_0_seed"] = frame_id
                payload["source_depth"] = batch["source_depth"][index].clone()
                payload["source_reflectance"] = batch["source_reflectance"][
                    index
                ].clone()
            else:
                payload["xyz"] = xyz[index].clone()
            save_torch(payload, config.output_dir / f"sample_{frame_id:010d}.pth")

    state.wait_for_everyone()
    state.print(f"Saved {scan_count:,} restored scans to {config.output_dir}")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
