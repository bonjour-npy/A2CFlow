"""Attention, normalization, and patch operators for HDiT."""

# Adapted from R2Flow and the k-diffusion image transformer.
# https://github.com/crowsonkb/k-diffusion/blob/master/k_diffusion/models/image_transformer_v2.py

import math
from collections.abc import Sequence
from typing import Literal

import einops
import natten
import torch
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch import nn
from torch.nn.modules.utils import _pair


def zero_out(module: nn.Module):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()


class RMSNorm(torch.nn.Module):
    # from torchtune
    def __init__(self, in_dim: int, scale: bool = True, eps: float = 1e-6):
        super().__init__()
        self.in_dim = in_dim
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(in_dim)) if scale else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        x_normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_normed * self.scale).to(x)

    def extra_repr(self) -> str:
        return f"in_dim={self.in_dim}"


class AdaRMSNorm(RMSNorm):
    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
    ):
        super().__init__(in_dim, scale=False)
        # NOTE: keep nn.Sequential wrapping the Linear so the state_dict key
        # remains `proj.0.weight` (compatible with released checkpoints).
        # The original code had `Rearrange("B C -> B 1 1 C")` as the second
        # element; we move that reshape into forward() to support both
        # scalar-time emb [B, C] and spatial-time emb [B, H, W, C] (RAFS).
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, in_dim, bias=False).apply(zero_out),
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        # emb: [B, C] (scalar time) or [B, H, W, C] (spatial time / RAFS)
        scale = self.proj(emb)
        if scale.ndim == 2:
            scale = scale[:, None, None, :]  # [B, 1, 1, C] broadcast
        return super().forward(x) * (1 + scale)


class AxialRoPE(nn.Module):
    def __init__(self, dim: int, num_heads: int, max_harmonics: Sequence[int]):
        super().__init__()
        freqs_h = self.setup_freqs(num_heads * dim // 4, max_harmonics[0])
        freqs_w = self.setup_freqs(num_heads * dim // 4, max_harmonics[1])
        self.register_buffer("freqs_h", freqs_h.view(dim // 4, num_heads).T)
        self.register_buffer("freqs_w", freqs_w.view(dim // 4, num_heads).T)

    def setup_freqs(self, dim: int, max_harmonics: int):
        # limit the spatial frequency to harmonics
        return torch.linspace(math.log(1), math.log(max_harmonics), dim).exp().round()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        coords = einops.rearrange(coords, "b c h w -> b h w c")
        radian_h = coords[..., None, [0]] * self.freqs_h
        radian_w = coords[..., None, [1]] * self.freqs_w
        return torch.cat((radian_h, radian_w), dim=-1)

    @staticmethod
    def rotate(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        y1 = x1 * theta.cos() - x2 * theta.sin()
        y2 = x1 * theta.sin() + x2 * theta.cos()
        return torch.cat((y1, y2), dim=-1)

    def extra_repr(self) -> str:
        return (
            f"freqs_h={tuple(self.freqs_h.shape)}, freqs_w={tuple(self.freqs_w.shape)}"
        )


class GlobalSelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_max_harmonics: Sequence[int] | torch.Tensor = (1, 1),
        bias=False,
        eps=1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.eps = eps

        self.norm = AdaRMSNorm(dim, embed_dim)
        self.scale = nn.Parameter(torch.full([self.num_heads, 1], math.log(10.0)))
        self.qkv_proj = nn.Linear(dim, dim * 3, bias=bias)
        self.rope = AxialRoPE(self.head_dim, num_heads, rope_max_harmonics)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(dim, dim, bias=bias).apply(zero_out)

    def scale_qk(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        scale = self.scale.clamp(max=math.log(100)).exp().sqrt()
        q = (F.normalize(q, p=2, dim=-1, eps=self.eps) * scale).to(q.dtype)
        k = (F.normalize(k, p=2, dim=-1, eps=self.eps) * scale).to(k.dtype)
        return q, k

    def apply_rope_qk(self, q: torch.Tensor, k: torch.Tensor, coords: torch.Tensor):
        theta = self.rope(coords)
        d = theta.shape[-1] * 2
        assert (q.shape[-1] >= d) and (k.shape[-1] >= d)
        q[..., :d] = self.rope.rotate(q[..., :d], theta).to(q.dtype)
        k[..., :d] = self.rope.rotate(k[..., :d], theta).to(k.dtype)
        return q, k

    def residual(
        self, x: torch.Tensor, coords: torch.Tensor, emb: torch.Tensor
    ) -> torch.Tensor:
        B, H, W, C = x.shape
        h = self.norm(x, emb)
        qkv = self.qkv_proj(h)
        q, k, v = einops.rearrange(
            qkv, "B H W (T N D) -> T B H W N D", T=3, D=self.head_dim
        )
        q, k = self.scale_qk(q, k)
        q, k = self.apply_rope_qk(q, k, coords)
        q = einops.rearrange(q, "B H W N D -> B N (H W) D")
        k = einops.rearrange(k, "B H W N D -> B N (H W) D")
        v = einops.rearrange(v, "B H W N D -> B N (H W) D")
        h = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        h = einops.rearrange(h, "B N (H W) D -> B H W (N D)", H=H, W=W)
        h = self.dropout(h)
        h = self.out_proj(h)
        return h

    def forward(
        self, x: torch.Tensor, coords: torch.Tensor, emb: torch.Tensor
    ) -> torch.Tensor:
        return x + self.residual(x, coords, emb)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, num_heads={self.num_heads}"


class CircularNeighborhoodSelfAttentionBlock(GlobalSelfAttentionBlock):
    def __init__(
        self,
        dim: int,
        embed_dim: int,
        num_heads: int,
        kernel_size: Sequence[int],
        dilation: int | Sequence[int] = 1,
        dropout: float = 0.0,
        rope_max_harmonics: Sequence[int] | torch.Tensor = (1, 1),
    ):
        super().__init__(
            dim=dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            rope_max_harmonics=rope_max_harmonics,
        )
        self.kernel_size = _pair(kernel_size)
        self.dilation = _pair(dilation)

    def before_attn(self, q, k, v):
        # horizontal circular padding
        padding = self.kernel_size[1] // 2
        q = F.pad(q, (0, 0, 0, 0, padding, padding), mode="circular")
        k = F.pad(k, (0, 0, 0, 0, padding, padding), mode="circular")
        v = F.pad(v, (0, 0, 0, 0, padding, padding), mode="circular")
        return q, k, v

    def after_attn(self, x):
        # crop the padded area
        padding = self.kernel_size[1] // 2
        x = x[:, :, padding:-padding]
        return x

    def residual(
        self, x: torch.Tensor, coords: torch.Tensor, emb: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm(x, emb)
        qkv = self.qkv_proj(h)
        q, k, v = einops.rearrange(
            qkv, "B H W (T N D) -> T B H W N D", T=3, D=self.head_dim
        )
        q, k = self.scale_qk(q, k)
        q, k = self.apply_rope_qk(q, k, coords)
        q, k, v = self.before_attn(q, k, v)
        h = natten.functional.na2d(
            query=q,
            key=k,
            value=v,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            scale=1.0,
        )
        h = einops.rearrange(h, "B H W N D -> B H W (N D)")
        h = self.after_attn(h)
        h = self.dropout(h)
        h = self.out_proj(h)
        return h

    def forward(
        self, x: torch.Tensor, coords: torch.Tensor, emb: torch.Tensor
    ) -> torch.Tensor:
        return x + self.residual(x, coords, emb)

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, num_heads={self.num_heads}, "
            + f"kernel_size={self.kernel_size}, "
            + f"dilation={self.dilation}, "
        )


class PatchMerging(nn.Sequential):
    def __init__(self, dim: int):
        super().__init__(
            Rearrange("B (H P1) (W P2) C -> B H W (P1 P2 C)", P1=2, P2=2),
            nn.Linear(4 * dim, 2 * dim, bias=False),
        )


class PatchExpanding(nn.Module):
    # The interpolation coefficient `alpha` is constrained in [0,1] via sigmoid
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2, bias=False)
        self.alpha = nn.Parameter(torch.zeros(dim // 2))

    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        x = self.linear(x)
        x = einops.rearrange(x, "B H W (P1 P2 C) -> B (H P1) (W P2) C", P1=2, P2=2)
        x = torch.lerp(skip, x, self.alpha.sigmoid().to(x))
        return x


class Tokenizer(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: Sequence[int],
    ):
        patch_size = _pair(patch_size)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=patch_size,
                stride=patch_size,
                padding=0,
                bias=False,
            ),
            Rearrange("B C H W -> B H W C"),
        )


class Detokenizer(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: Sequence[int],
    ):
        patch_size = _pair(patch_size)
        super().__init__(
            RMSNorm(in_channels),
            nn.Linear(
                in_channels,
                out_channels * patch_size[0] * patch_size[1],
                bias=False,
            ).apply(zero_out),
            Rearrange(
                "B H W (P1 P2 C) -> B C (H P1) (W P2)",
                P1=patch_size[0],
                P2=patch_size[1],
            ),
        )


class GEGLU(nn.Linear):
    def __init__(self, in_features, out_features, bias):
        super().__init__(in_features, out_features * 2, bias=bias)

    def forward(self, x):
        h = super().forward(x)
        h, gate = h.chunk(2, dim=-1)
        return h * F.gelu(gate)


class FeedForwardNetwork(nn.Module):
    def __init__(self, dim, mid_dim, embed_dim, dropout=0.0):
        super().__init__()
        self.adarms = AdaRMSNorm(dim, embed_dim)
        self.gegelu = GEGLU(dim, mid_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(mid_dim, dim, bias=False).apply(zero_out)

    def residual(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        x = self.adarms(x, emb)
        x = self.gegelu(x)
        x = self.dropout(x)
        x = self.linear(x)
        return x

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return x + self.residual(x, emb)


class Block(nn.Module):
    def __init__(
        self,
        in_dim: int,
        time_embed_dim: int,
        num_heads: int,
        attn_type: Literal["local", "global"] = "global",
        kernel_size: Sequence[int] | None = None,
        dilation: int | Sequence[int] = 1,
        rope_max_harmonics: Sequence[int] | torch.Tensor = (1, 1),
        mlp_ratio: float = 3.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        if attn_type == "global":
            self.residual_attn = GlobalSelfAttentionBlock(
                dim=in_dim,
                embed_dim=time_embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                rope_max_harmonics=rope_max_harmonics,
            )
        elif attn_type == "local":
            self.residual_attn = CircularNeighborhoodSelfAttentionBlock(
                dim=in_dim,
                embed_dim=time_embed_dim,
                num_heads=num_heads,
                kernel_size=kernel_size,
                dilation=dilation,
                dropout=dropout,
                rope_max_harmonics=rope_max_harmonics,
            )

        self.residual_ffn = FeedForwardNetwork(
            dim=in_dim,
            mid_dim=int(in_dim * mlp_ratio),
            embed_dim=time_embed_dim,
            dropout=dropout,
        )

    def forward(
        self, x: torch.Tensor, coords: torch.Tensor, emb: torch.Tensor
    ) -> torch.Tensor:
        x = self.residual_attn(x, coords, emb)
        x = self.residual_ffn(x, emb)
        return x
