import io
import os
import tarfile
from itertools import repeat
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F
import torchsparse
import yaml
from torch import nn
from torchsparse.utils.collate import sparse_collate


def ravel_hash(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2, x.shape
    x = (x - x.amin(dim=0)).long()
    xmax = x.amax(dim=0).long() + 1
    h = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    for k in range(x.shape[1] - 1):
        h += x[:, k]
        h *= xmax[k + 1]
    h += x[:, -1]
    return h


def unique(x, dim=0):
    # https://github.com/pytorch/pytorch/issues/36748#issuecomment-1454524266
    unique, inverse, counts = torch.unique(
        x, dim=dim, sorted=True, return_inverse=True, return_counts=True
    )
    decimals = torch.arange(inverse.numel(), device=inverse.device) / inverse.numel()
    inv_sorted = (inverse + decimals).argsort()
    tot_counts = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)))[:-1]
    index = inv_sorted[tot_counts]
    index = index.sort().values
    return unique, inverse, counts, index


def sparse_quantize(coords, voxel_size=1):
    if isinstance(voxel_size, (float, int)):
        voxel_size = tuple(repeat(voxel_size, coords.shape[1]))
    assert isinstance(voxel_size, tuple) and len(voxel_size) in [2, 3]
    voxel_size = torch.tensor(voxel_size).to(coords)
    coords = torch.floor(coords / voxel_size).int()
    _, inv_inds, _, inds = unique(ravel_hash(coords))
    return coords[inds], inds, inv_inds


class PreProcess(nn.Module):
    def __init__(self, voxel_size=0.05):
        super().__init__()
        self.voxel_size = voxel_size

    def voxelize(self, pcd):
        pcd = pcd[pcd.norm(p=2, dim=1) > 0]
        coords = (pcd / self.voxel_size).round()
        coords = coords - coords.amin(dim=0)
        feat = F.pad(pcd, pad=(0, 1), value=-1)
        # remove duplicates
        _, inds, inv_inds = sparse_quantize(coords, voxel_size=1)
        feat = feat[inds].float()
        coords = coords[inds].long()
        voxel = torchsparse.SparseTensor(feat, coords)
        return voxel

    def forward(self, pcds):
        voxel = sparse_collate([self.voxelize(pcd) for pcd in pcds])
        return {"lidar": voxel}


class PostProcess(nn.Module):
    def __init__(
        self,
        num_sectors: int = 16,
        voxel_size: float = 0.05,
        min_depth: float = 1.0,
        max_depth: float = 56.0,
    ):
        super().__init__()
        self.voxel_size = voxel_size
        bins = torch.linspace(min_depth + 3, max_depth, num_sectors + 1)
        bins[0] = 0.0
        self.register_buffer("bins", bins)

    def forward(self, input_dict):
        outputs = []
        batch_indices = input_dict["batch_indices"]
        for index in range(int(batch_indices.max()) + 1):
            features = input_dict["features"][batch_indices == index]
            coords = input_dict["coords"][batch_indices == index].float()
            coords = coords - coords.mean(dim=0)
            depth = torch.norm(coords, dim=-1) * self.voxel_size
            sectors = []
            for low, high in zip(self.bins[:-1], self.bins[1:]):
                selected = (depth >= low) & (depth < high)
                sectors.append(torch.nan_to_num(features[selected].mean(dim=0), 0.0))
            outputs.append(torch.cat(sectors))
        return torch.stack(outputs)


def dict_to_namespace(values):
    return SimpleNamespace(
        **{
            key: dict_to_namespace(value) if isinstance(value, dict) else value
            for key, value in values.items()
        }
    )


class CheckpointCallback:
    """Placeholder for unused Lightning callback state in the LiDM checkpoints."""


class CheckpointConfig(dict):
    """Placeholder for unused EasyDict configuration in the LiDM checkpoints."""


def setup_voxel_model(url, model_class):
    filename = os.path.basename(urlparse(url).path)
    model_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(model_dir, exist_ok=True)
    cache_path = os.path.join(model_dir, filename)
    if not os.path.isfile(cache_path):
        torch.hub.download_url_to_file(url, cache_path, progress=True)

    arch = filename.removesuffix(".tar.gz")
    metadata_types = [
        (CheckpointConfig, "easydict.EasyDict"),
        (
            CheckpointCallback,
            "pytorch_lightning.callbacks.early_stopping.EarlyStopping",
        ),
        (
            CheckpointCallback,
            "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
        ),
        np.dtype,
        np.core.multiarray.scalar,
        type(np.dtype(np.float64)),
        type(np.dtype(np.float32)),
        type(np.dtype(np.int64)),
    ]
    with tarfile.open(cache_path, "r:gz") as archive:
        with archive.extractfile(f"{arch}/model.ckpt") as payload:
            with torch.serialization.safe_globals(metadata_types):
                checkpoint = torch.load(
                    io.BytesIO(payload.read()), map_location="cpu", weights_only=True
                )
        with archive.extractfile(f"{arch}/config.yaml") as config_file:
            config = dict_to_namespace(yaml.safe_load(config_file))

    model = model_class(config)
    weights = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if not key.startswith(("classifier.", "criterion."))
    }
    model.load_state_dict(weights, strict=True)
    return model, PreProcess(), PostProcess()
