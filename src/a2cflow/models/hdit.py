"""HDiT velocity backbone for conditional LiDAR restoration."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules.utils import _pair

from ..data.lidar import ray_angles
from .blocks import (
    Block,
    Detokenizer,
    GEGLU,
    PatchExpanding,
    PatchMerging,
    RMSNorm,
    Tokenizer,
    zero_out,
)


class RandomFourierFeatures(nn.Module):
    def __init__(self, dim, std=1.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(dim // 2) * std)
        self.linear = nn.Linear(dim, dim, bias=False)

    def forward(self, timestep):
        h = timestep.ger(2 * torch.pi * self.freqs)
        h = torch.cat([h.cos(), h.sin()], dim=1)
        h = self.linear(h)
        return h


class MappingFeedForwardNetwork(nn.Module):
    def __init__(self, dim, mid_dim, dropout=0.0):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.gegelu = GEGLU(dim, mid_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(mid_dim, dim, bias=False).apply(zero_out)

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.gegelu(x)
        x = self.dropout(x)
        x = self.linear(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual(x)


class MappingNetwork(nn.Sequential):
    def __init__(self, dim, mid_dim, depth=1, dropout=0.0):
        super().__init__(
            RMSNorm(dim),
            *[MappingFeedForwardNetwork(dim, mid_dim, dropout) for _ in range(depth)],
            RMSNorm(dim),
        )


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, out_dim: int, resolution: Sequence[int]):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, *resolution, out_dim))
        nn.init.trunc_normal_(self.embedding, std=0.02)

    def forward(self, coords: torch.Tensor):
        h = self.embedding
        return h

    def extra_repr(self):
        return f"resolution={tuple(self.embedding.shape[1:3])}, out_dim={self.embedding.shape[3]}"


class HDiT(nn.Module):
    """Hierarchical velocity network with scalar or spatial flow time."""

    def __init__(
        self,
        resolution: Sequence[int],
        in_channels: int,
        out_channels: int | None = None,
        base_channels: int = 128,
        time_embed_channels: int = 256,
        patch_size: Sequence[int] = (1, 4),
        window_size: Sequence[int] = (3, 9),  # must be odd
        depths: Sequence[int] = (3, 3, 3, 3),
        num_heads: Sequence[int] = (2, 4, 8, 16),
        dilation: Sequence[int] = (1, 1, 1, 1),  # dinat config
        mlp_ratio: float = 3.0,
        dropout: float = 0.0,
        mapping_depth: int = 2,
    ):
        super().__init__()
        self.resolution = _pair(resolution)
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels else in_channels
        self.patch_size = _pair(patch_size)
        self.depths = depths

        coords = ray_angles(*self.resolution)
        self.register_buffer("coords", coords)

        token_size = torch.tensor(self.resolution) // torch.tensor(self.patch_size)

        self.spatial_pe = LearnablePositionalEmbedding(
            out_dim=base_channels,
            resolution=token_size.tolist(),
        )

        self.timestep_pe = nn.Sequential(
            RandomFourierFeatures(time_embed_channels),
            MappingNetwork(
                time_embed_channels,
                int(time_embed_channels * mlp_ratio),
                depth=mapping_depth,
            ),
        )

        self.tokenizer = Tokenizer(
            in_channels=in_channels,
            out_channels=base_channels,
            patch_size=patch_size,
        )

        max_harmonics = (token_size / 2).int()

        self.down_levels = nn.ModuleDict()
        self.up_levels = nn.ModuleDict()
        for i, num_blocks in enumerate(depths[:-1]):
            down_blocks = nn.ModuleList()
            up_blocks = nn.ModuleList()
            for j in range(num_blocks):
                down_blocks.append(
                    Block(
                        in_dim=base_channels << i,
                        time_embed_dim=time_embed_channels,
                        num_heads=num_heads[i],
                        attn_type="local",
                        kernel_size=window_size,
                        dilation=1 if j % 2 == 0 else dilation[i],
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                        rope_max_harmonics=(max_harmonics >> i).clamp(min=1),
                    )
                )
                up_blocks.append(
                    Block(
                        in_dim=base_channels << i,
                        time_embed_dim=time_embed_channels,
                        num_heads=num_heads[i],
                        attn_type="local",
                        kernel_size=window_size,
                        dilation=1 if j % 2 == 0 else dilation[i],
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                        rope_max_harmonics=(max_harmonics >> i).clamp(min=1),
                    )
                )
            self.down_levels[f"level_{i}"] = down_blocks
            self.down_levels[f"merge_{i}"] = PatchMerging(base_channels << i)
            self.up_levels[f"level_{i}"] = up_blocks
            self.up_levels[f"expand_{i}"] = PatchExpanding(base_channels << (i + 1))

        self.mid_levels = nn.ModuleList()
        i = len(depths) - 1
        for j in range(depths[-1]):
            self.mid_levels.append(
                Block(
                    in_dim=base_channels << i,
                    time_embed_dim=time_embed_channels,
                    num_heads=num_heads[-1],
                    attn_type="global",
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    rope_max_harmonics=(max_harmonics >> i).clamp(min=1),
                )
            )

        self.detokenizer = Detokenizer(
            in_channels=base_channels,
            out_channels=self.out_channels,
            patch_size=patch_size,
        )

        self.register_buffer("nfe", torch.zeros((), dtype=torch.long), persistent=False)

    @staticmethod
    def downsample_coords(
        coords: torch.Tensor, kernel_size: int | Sequence[int]
    ) -> torch.Tensor:
        return F.avg_pool2d(coords, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if len(t.shape) == 0:
            t = t[None].repeat_interleave(x.shape[0], dim=0)

        # RAFS: t can be [B] (scalar) or [B, 1, H, W] (per-pixel t_map).
        # When spatial, downsample to token resolution and compute per-token emb.
        if t.ndim == 4:
            # t: [B, 1, H, W] -> downsample to token grid [B, 1, H', W']
            t_tokens = F.avg_pool2d(t, kernel_size=self.patch_size)  # [B, 1, H', W']
            t_flat = t_tokens.squeeze(1)  # [B, H', W']
            # Per-position Fourier features: flatten, embed, reshape
            B, Ht, Wt = t_flat.shape
            t_vec = t_flat.reshape(B * Ht * Wt)  # [B*H'*W']
            emb_flat = self.timestep_pe(t_vec.to(x))  # [B*H'*W', emb_dim]
            emb = emb_flat.reshape(B, Ht, Wt, -1)  # [B, H', W', emb_dim]
        else:
            # Standard scalar time: [B] -> [B, emb_dim]
            emb = self.timestep_pe(t.to(x))

        c = self.downsample_coords(self.coords, self.patch_size).to(x)
        h = self.tokenizer(x) + self.spatial_pe(c)

        stack = []
        for i in range(len(self.depths) - 1):
            for block in self.down_levels[f"level_{i}"]:
                h = block(h, c, emb)
            stack.append((h, c, emb))
            c = self.downsample_coords(c, 2)
            h = self.down_levels[f"merge_{i}"](h)
            # Downsample spatial emb to match resolution
            if emb.ndim == 4:
                emb = F.avg_pool2d(emb.permute(0, 3, 1, 2), kernel_size=2).permute(
                    0, 2, 3, 1
                )

        for block in self.mid_levels:
            h = block(h, c, emb)

        for i in reversed(range(len(self.depths) - 1)):
            h_skip, c, emb = stack.pop()  # lifo — restore emb at this resolution
            h = self.up_levels[f"expand_{i}"](h, h_skip.to(h))
            for block in self.up_levels[f"level_{i}"]:
                h = block(h, c, emb)

        h = self.detokenizer(h)
        self.nfe.add_(1)

        return h
