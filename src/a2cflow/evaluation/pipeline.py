"""Compute the Table I restoration metrics on the Adverse-KITTI test split."""

import random
from collections import defaultdict
from collections.abc import Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import EvaluationConfig, EvaluationResult
from .metrics import bev
from .metrics.distribution import compute_frechet_distance
from .samples import CleanScans, RestoredScans


class _FeatureBatches:
    def __init__(self) -> None:
        self.embeddings: dict[str, list[torch.Tensor]] = defaultdict(list)
        self.histograms: list[torch.Tensor] = []

    def add(self, extractor: nn.Module, batch: Mapping[str, torch.Tensor]) -> None:
        depth = batch["depth"]
        mask = (depth > 0.5) & (depth < 63.0) & batch["mask"].bool()
        if not mask.flatten(1).any(dim=1).all():
            raise ValueError(
                "All scans must have points inside the metric depth range."
            )
        image = torch.cat((depth, batch["xyz"], batch["reflectance"]), dim=1) * mask
        point_cloud = image[:, 1:4].flatten(2).transpose(1, 2)
        for metric, embedding in extractor(image, point_cloud).items():
            self.embeddings[metric].append(embedding.cpu())
        self.histograms.append(
            torch.stack(
                [bev.point_cloud_to_histogram(points) for points in point_cloud]
            )
        )

    def frechet_distances(self, restored: "_FeatureBatches") -> dict[str, float]:
        return {
            metric: compute_frechet_distance(
                torch.cat(reference).numpy(),
                torch.cat(restored.embeddings[metric]).numpy(),
            )
            for metric, reference in self.embeddings.items()
        }


def _chamfer_points(scan: Mapping[str, torch.Tensor]) -> torch.Tensor:
    depth = scan["depth"]
    valid = (depth >= 1.45) & (depth <= 80.0) & scan["mask"].bool()
    return scan["xyz"].permute(1, 2, 0)[valid[0]].contiguous()


def _bev_scores(
    references: _FeatureBatches,
    restorations: _FeatureBatches,
    device: torch.device,
) -> dict[str, float]:
    # Use the reference subsampling protocol from the paper.
    histograms = torch.cat(references.histograms)
    indices = list(range(len(histograms)))
    random.Random(0).shuffle(indices)
    hist_ref = histograms[indices[:10_000]].to(device)
    hist_gen = torch.cat(restorations.histograms).to(device)
    return {
        "BEV-JSD": float(bev.compute_jsd_2d(hist_ref, hist_gen)),
        "BEV-MMD": bev.compute_mmd_2d(hist_ref, hist_gen),
    }


@torch.no_grad()
def evaluate(config: EvaluationConfig) -> EvaluationResult:
    """Extract frozen features and compare restored scans with clean targets."""
    restorations = RestoredScans(config.sample_dir)
    if len(restorations):
        # Surface split errors before loading the dataset and the metric weights.
        restorations[0]

    from a2cflow.data import AdverseKITTI

    test_data = AdverseKITTI(config.data_root, "test", paired=True)
    references = CleanScans(test_data, config.num_references)
    if min(len(references), len(restorations)) < 2:
        raise ValueError(
            "Evaluation requires at least two reference and two restored scans."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to evaluate the voxel metrics.")

    from pytorch3d.loss import chamfer_distance

    from .metrics.extractor import FeatureExtractor

    device = torch.device("cuda")
    torch.backends.fp32_precision = "ieee"
    extractor = FeatureExtractor().to(device)
    features_gen = _FeatureBatches()
    features_ref = _FeatureBatches()
    chamfer_sum = 0.0
    chamfer_count = 0
    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
    }
    for restored_batch in tqdm(
        DataLoader(restorations, **loader_options), desc="Restored scans"
    ):
        sample_ids = restored_batch.pop("sample_id").tolist()
        batch = {
            key: tensor.to(device, non_blocking=True)
            for key, tensor in restored_batch.items()
        }
        features_gen.add(extractor, batch)
        for index, sample_id in enumerate(sample_ids):
            if not 0 <= sample_id < len(test_data):
                raise ValueError(
                    f"Frame ID {sample_id} is outside the Adverse-KITTI test split."
                )
            clean = _chamfer_points(test_data.target(sample_id)).to(device)
            restored = _chamfer_points(
                {key: value[index] for key, value in batch.items()}
            )
            if min(len(clean), len(restored)) == 0:
                continue
            distance, _ = chamfer_distance(restored[None], clean[None], norm=2)
            chamfer_sum += distance.item()
            chamfer_count += 1

    for reference_batch in tqdm(
        DataLoader(references, **loader_options), desc="Reference scans"
    ):
        batch = {
            key: tensor.to(device, non_blocking=True)
            for key, tensor in reference_batch.items()
        }
        features_ref.add(extractor, batch)

    scores: dict[str, float | None] = dict(features_ref.frechet_distances(features_gen))
    scores["CD"] = chamfer_sum / chamfer_count if chamfer_count else None
    scores.update(_bev_scores(features_ref, features_gen, device))
    return EvaluationResult(scores, len(references), len(restorations), chamfer_count)
