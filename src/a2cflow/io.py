"""Atomic writes for tensor artifacts created by training and sampling."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def save_torch(payload: Mapping[str, object], path: Path) -> None:
    """Write a payload beside its destination and replace it once complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            torch.save(payload, stream)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
