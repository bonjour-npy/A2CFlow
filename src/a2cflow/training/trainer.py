"""Train one model using the fitting workflow selected by TrainConfig."""

import math
from collections.abc import Iterator
from itertools import islice

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from ema_pytorch import EMA
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from a2cflow.checkpoints import build_model, load_model
from a2cflow.data import LiDAR
from a2cflow.io import save_torch

from .config import TrainConfig
from .couplings import make_flow_batch, velocity_loss
from .data import make_train_loader


def _initialize_model(config: TrainConfig) -> nn.Module:
    expected = config.initial_kind
    if expected is None:
        return build_model()
    assert config.init_ckpt is not None
    kind, model = load_model(config.init_ckpt, "cpu")
    if kind != expected:
        raise ValueError(f"{config.mode} requires a {expected} checkpoint, got {kind}.")
    return model


def _repeat_batches(loader: DataLoader) -> Iterator[dict[str, Tensor]]:
    """Start a new data epoch when the optimizer steps outlast the loader."""
    while True:
        yield from loader


def train(config: TrainConfig) -> None:
    """Train a teacher, ReFlow model or distilled student and save its EMA weights."""
    accelerator = Accelerator(
        mixed_precision="no",
        dataloader_config=DataLoaderConfiguration(split_batches=True),
    )
    if accelerator.device.type != "cuda":
        raise RuntimeError("Training requires an NVIDIA GPU supported by NATTEN.")
    if config.batch_size % accelerator.num_processes:
        raise ValueError(
            "The global batch size must be divisible by the number of GPUs."
        )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(0, device_specific=True)
    loader = make_train_loader(config)
    model = _initialize_model(config)
    optimizer = AdamW(
        model.parameters(), lr=config.lr, betas=(0.9, 0.99), weight_decay=0
    )
    warmup_steps = min(config.warmup_steps, config.steps)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, config.steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_scale)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    unwrapped = accelerator.unwrap_model(model)
    lidar = LiDAR(unwrapped.coords)
    ema = None
    if accelerator.is_main_process:
        ema = EMA(
            unwrapped, beta=0.995, update_every=10, update_after_step=warmup_steps
        )

    model.train()
    batches = islice(_repeat_batches(loader), config.steps)
    with tqdm(
        total=config.steps, desc=config.mode, disable=not accelerator.is_main_process
    ) as progress:
        for step, batch in enumerate(batches, start=1):
            flow = make_flow_batch(config.mode, batch, lidar, accelerator)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                t=flow.time, x=torch.cat((flow.state, flow.condition), dim=1)
            )
            loss = velocity_loss(config.mode, prediction, flow.velocity)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if ema is not None:
                ema.update()
                progress.update()
                if step == 1 or step % 100 == 0:
                    progress.set_postfix(loss=f"{loss.item():.4f}")
                if step % config.save_every == 0 or step == config.steps:
                    save_torch(
                        {
                            "model": config.output_kind,
                            "weights": ema.ema_model.state_dict(),
                            "step": step,
                        },
                        config.output,
                    )
    accelerator.wait_for_everyone()
