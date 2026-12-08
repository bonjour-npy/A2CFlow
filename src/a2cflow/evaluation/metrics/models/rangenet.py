import io
import os
import random
import sys
import tarfile
from collections import OrderedDict
from typing import Literal
from urllib.parse import urlparse

import einops
import torch
import torch.nn as nn
import torchvision
import yaml

# =================================================================================
# RangeNet main classes
# =================================================================================


def _count_in_ch(modalities: tuple[str]):
    channels = {"xyz": 3, "range": 1, "remission": 1, "mask": 1}
    in_ch = 0
    for modality, enabled in modalities.items():
        if enabled:
            in_ch += channels[modality]
    return in_ch


class ConvNormLReLU(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int,
        padding: int,
        momentum: float,
        transposed: bool = False,
        bias: bool = False,
    ):
        conv_cls = nn.ConvTranspose2d if transposed else nn.Conv2d
        super().__init__(
            conv_cls(in_ch, out_ch, kernel_size, stride, padding, bias=bias),
            nn.BatchNorm2d(out_ch, momentum=momentum),
            nn.LeakyReLU(0.1),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int, momentum: float = 0.1):
        super().__init__()
        self.residual = nn.Sequential(
            ConvNormLReLU(in_ch, mid_ch, 1, 1, 0, momentum),
            ConvNormLReLU(mid_ch, out_ch, 3, 1, 1, momentum),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.residual(h)


class Block(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_blocks: int,
        momentum: float,
        mode: Literal["same", "up", "down"] = "same",
    ):
        super().__init__()

        if mode == "same":
            kernel_size = (3, 3)
            stride = (1, 1)
            padding = (1, 1)
        elif mode == "up":
            kernel_size = (1, 4)
            stride = (1, 2)
            padding = (0, 1)
        elif mode == "down":
            kernel_size = (3, 3)
            stride = (1, 2)
            padding = (1, 1)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.conv = ConvNormLReLU(
            in_ch=in_ch,
            out_ch=out_ch,
            momentum=momentum,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            transposed=mode == "up",
            bias=mode == "up",  # following the official
        )
        self.residual_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.residual_blocks.append(ResidualBlock(out_ch, in_ch, out_ch, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        for block in self.residual_blocks:
            h = block(h)
        return h


class RangeNet(nn.Module):
    def __init__(
        self,
        inputs: tuple[str],
        momentum: tuple[float, float] | float = 0.01,
        dropout: tuple[float] | float = 0.05,
        backbone: Literal[21, 53] = 53,
    ):
        super().__init__()
        self.inputs = inputs
        self.in_ch = _count_in_ch(inputs)
        self.backbone = backbone
        assert backbone in (21, 53)
        num_resblocks = {21: [1, 1, 2, 2, 1], 53: [1, 2, 8, 8, 4]}[backbone]
        ch = lambda i: 32 << i
        momentum = nn.modules.utils._pair(momentum)
        dropout = nn.modules.utils._triple(dropout)

        self.stem = ConvNormLReLU(self.in_ch, 32, 3, 1, 1, momentum[0])
        self.enc1 = Block(ch(0), ch(1), num_resblocks[0], momentum[0], "down")
        self.enc2 = Block(ch(1), ch(2), num_resblocks[1], momentum[0], "down")
        self.enc3 = Block(ch(2), ch(3), num_resblocks[2], momentum[0], "down")
        self.enc4 = Block(ch(3), ch(4), num_resblocks[3], momentum[0], "down")
        self.enc5 = Block(ch(4), ch(5), num_resblocks[4], momentum[0], "down")
        self.dropout1 = nn.Dropout2d(p=dropout[0])

        self.dec5 = Block(ch(5), ch(4), 1, momentum[1], "up")
        self.dec4 = Block(ch(4), ch(3), 1, momentum[1], "up")
        self.dec3 = Block(ch(3), ch(2), 1, momentum[1], "up")
        self.dec2 = Block(ch(2), ch(1), 1, momentum[1], "up")
        self.dec1 = Block(ch(1), ch(0), 1, momentum[1], "up")

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        h0 = self.stem(img)
        h1 = self.enc1(h0)
        h2 = self.enc2(self.dropout1(h1))
        h3 = self.enc3(self.dropout1(h2))
        h4 = self.enc4(self.dropout1(h3))
        h5 = self.enc5(self.dropout1(h4))
        h = self.dec5(self.dropout1(h5)) + h4.detach()
        h = self.dec4(h) + h3.detach()
        h = self.dec3(h) + h2.detach()
        h = self.dec2(h) + h1.detach()
        h = self.dec1(h) + h0.detach()
        return h


def _download_pretrained_weights(
    url_or_file: str,
    progress: bool = True,
) -> OrderedDict[str, torch.Tensor]:
    def _translate_param_name(src_name) -> str:
        src_name: tuple[str] = src_name.split(".")
        tgt_name: tuple[str] = src_name
        if src_name[0] == "conv1":
            tgt_name[0] = "stem.0"
        elif src_name[0] == "bn1":
            tgt_name[0] = "stem.1"
        elif src_name[1] in ("conv", "upconv"):
            tgt_name[1] = "conv.0"
        elif src_name[1] in ("bn"):
            tgt_name[1] = "conv.1"
        elif src_name[1] == "residual":
            tgt_name[1] = "residual_blocks.0.residual"
            if src_name[2].startswith("conv"):
                n = int(src_name[2][-1])
                tgt_name[2] = f"{n-1}.0"
            elif src_name[2].startswith("bn"):
                n = int(src_name[2][-1])
                tgt_name[2] = f"{n-1}.1"
        elif src_name[1].startswith("residual_"):
            n = int(src_name[1].split("_")[-1])
            tgt_name[1] = f"residual_blocks.{n}.residual"
            if src_name[2].startswith("conv"):
                n = int(src_name[2][-1])
                tgt_name[2] = f"{n-1}.0"
            elif src_name[2].startswith("bn"):
                n = int(src_name[2][-1])
                tgt_name[2] = f"{n-1}.1"
        return ".".join(tgt_name)

    # set the cache directory
    hub_dir = torch.hub.get_dir()
    model_dir = os.path.join(hub_dir, "checkpoints")
    os.makedirs(model_dir, exist_ok=True)

    # download the tar file
    parts = urlparse(url_or_file)
    filename = os.path.basename(parts.path)
    arch = filename.replace(".tar.gz", "")
    if all([parts.scheme, parts.netloc]):
        cached_file = os.path.join(model_dir, filename)
        if not os.path.exists(cached_file):
            sys.stderr.write(
                'Downloading: "{}" to {}\n'.format(url_or_file, cached_file)
            )
            hash_prefix = None
            torch.hub.download_url_to_file(
                url_or_file, cached_file, hash_prefix, progress=progress
            )
    else:
        cached_file = url_or_file

    # parse the downloaded tar file
    arch_cfg = None
    state_dict = OrderedDict()
    with tarfile.open(cached_file, "r:gz") as tar:
        members = list(map(lambda m: m.name, tar.getmembers()))
        for member in (
            f"{arch}/backbone",
            f"{arch}/segmentation_decoder",
            f"{arch}/arch_cfg.yaml",
        ):
            assert member in members, member
            stream = io.BytesIO(tar.extractfile(member).read())
            if ".yaml" in member:
                arch_cfg = yaml.safe_load(stream)
            else:
                _state_dict = torch.load(stream, map_location="cpu")
                for name, params in _state_dict.items():
                    new_name = _translate_param_name(name)
                    assert new_name not in state_dict, new_name
                    state_dict[new_name] = params.cpu()

    inputs = arch_cfg["backbone"]["input_depth"]
    in_channels = _count_in_ch(inputs)
    backbone = arch_cfg["backbone"]["extra"]["layers"]
    mean = arch_cfg["dataset"]["sensor"]["img_means"][:in_channels]
    std = arch_cfg["dataset"]["sensor"]["img_stds"][:in_channels]

    return (
        state_dict,
        PreProcess(mean=mean, std=std),
        dict(
            inputs=inputs,
            backbone=backbone,
        ),
    )


class PreProcess(nn.Module):
    def __init__(self, mean=None, std=None):
        super().__init__()
        # (range, x, y, z, remission) order
        if mean is None:
            mean = [12.12, 10.88, 0.23, -1.04, 0.21]
        if std is None:
            std = [12.32, 11.47, 6.91, 0.86, 0.16]
        assert len(mean) == len(std)
        self.num_channels = len(mean)
        self.transforms = torchvision.transforms.Normalize(mean=mean, std=std)

    def forward(self, img: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        assert img.ndim == 4
        assert img.shape[1] == self.num_channels
        if mask is None:
            mask = (img[:, [0]] > 0).float()
        assert mask.ndim == 4
        return self.transforms(img) * mask


class PostProcess(nn.Module):
    def __init__(self, dim=4096, num_sectors=16):
        super().__init__()
        self.dim = dim
        self.num_sectors = num_sectors

    def forward(self, feats, agg_type: str):
        if agg_type == "subsample":
            feats = einops.rearrange(feats, "B C H W -> B (C H W)")
            indices = random.Random(0).sample(range(feats.shape[1]), self.dim)
            return feats[:, indices]
        feats = einops.rearrange(
            feats, "B C (N H) W -> B (C N) (H W)", N=self.num_sectors
        )
        return feats.mean(dim=-1)


def pretrained_model(url):
    weights, preprocess, config = _download_pretrained_weights(url)
    model = RangeNet(**config)
    model.load_state_dict(weights, strict=True)
    return model, preprocess
