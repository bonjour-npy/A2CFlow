"""Construction and loading of the shared A2CFlow HDiT backbone."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from .data.lidar import RESOLUTION

if TYPE_CHECKING:
    from .models import HDiT

ModelKind = Literal["teacher", "reflow", "student"]
MODEL_KINDS = ("teacher", "reflow", "student")


def build_model() -> HDiT:
    """Build the 128-channel velocity backbone used by all three models."""
    from .models import HDiT

    return HDiT(resolution=RESOLUTION, in_channels=4, out_channels=2)


def load_model(path: Path, device: torch.device | str) -> tuple[ModelKind, HDiT]:
    """Load a released or locally trained checkpoint with strict parameter matching."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kind = checkpoint.get("model")
    if kind not in MODEL_KINDS:
        raise ValueError(f"Unknown A2CFlow checkpoint model in {path}: {kind}")
    model = build_model()
    model.load_state_dict(checkpoint["weights"])
    return cast(ModelKind, kind), model.to(device)
