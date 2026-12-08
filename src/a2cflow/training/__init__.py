"""The A2CFlow training API."""

from .config import TrainConfig
from .trainer import train

__all__ = ["TrainConfig", "train"]
