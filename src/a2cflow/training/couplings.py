"""Training interpolation, optimal transport and velocity regression."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import broadcast
from torch import Tensor
from torch.nn.functional import mse_loss

from a2cflow.data import LiDAR
from a2cflow.flow import rafs
from a2cflow.flow.sampling import fixed_noise

from .config import TrainingMode


@dataclass(frozen=True, slots=True)
class FlowBatch:
    """Conditioned state and supervision at one point on the training flow."""

    time: Tensor
    state: Tensor
    velocity: Tensor
    condition: Tensor


def sample_transport_indices(noise: Tensor, targets: Tensor) -> Tensor:
    """Draw source and target indices from their exact uniform transport plan."""
    from ot import emd, unif

    count = noise.shape[0]
    masses = unif(count)
    cost = torch.cdist(noise.flatten(1), targets.flatten(1)).square().cpu().numpy()
    plan = emd(masses, masses, cost).ravel()
    draws = np.random.choice(plan.size, size=count, replace=True, p=plan / plan.sum())
    return torch.as_tensor(np.stack(np.divmod(draws, count)), device=noise.device)


def transport_coupling(
    noise: Tensor, targets: Tensor, conditions: Tensor, accelerator: Accelerator
) -> tuple[Tensor, Tensor, Tensor]:
    """Couple the global batch and return this rank's share with target labels."""
    global_noise, global_targets, global_conditions = accelerator.gather(
        (noise, targets, conditions)
    )
    if accelerator.is_main_process:
        indices = sample_transport_indices(global_noise, global_targets)
    else:
        indices = torch.empty(
            (2, global_noise.shape[0]), dtype=torch.long, device=noise.device
        )
    indices = broadcast(indices)
    begin = accelerator.process_index * len(noise)
    source_indices, target_indices = indices[:, begin : begin + len(noise)]
    return (
        global_noise[source_indices],
        global_targets[target_indices],
        global_conditions[target_indices],
    )


def make_flow_batch(
    mode: TrainingMode,
    batch: Mapping[str, Tensor],
    lidar: LiDAR,
    accelerator: Accelerator,
) -> FlowBatch:
    """Construct the mode's interpolated state and local or scalar velocity."""
    condition = lidar.encode(batch["source_depth"], batch["source_reflectance"])
    time = torch.rand(len(condition), device=condition.device)
    if mode == "teacher":
        target = lidar.encode(batch["target_depth"], batch["target_reflectance"])
        noise = torch.randn_like(target)
        local_time, state, velocity = rafs.interpolant(
            time, noise, target, rafs.alpha_map(condition, lidar)
        )
        return FlowBatch(local_time, state, velocity, condition)

    target = lidar.encode(batch["depth"], batch["reflectance"])
    noise = fixed_noise(batch["x_0_seed"].tolist(), target.shape[1:], target.device)
    if mode == "reflow":
        # U-shaped time distribution from Improving the Training of Rectified Flows.
        one_sided_time = torch.log1p(time * math.expm1(4)) / 4
        symmetric_time = torch.cat((one_sided_time, 1 - one_sided_time))
        time = symmetric_time[torch.randperm(len(symmetric_time))[: len(time)]]
        noise, target, condition = transport_coupling(
            noise, target, condition, accelerator
        )
    else:
        time = torch.floor(2 * time) / 2

    t = time.view(-1, 1, 1, 1)
    state = (1 - t) * noise + t * target
    return FlowBatch(time, state, target - noise, condition)


def velocity_loss(mode: TrainingMode, prediction: Tensor, target: Tensor) -> Tensor:
    """Regress teacher velocities with L2 and subsequent velocities with pseudo-Huber."""
    if mode == "teacher":
        return mse_loss(prediction, target)
    smoothing = 0.00054 * math.sqrt(target[0].numel())
    return (
        torch.sqrt((prediction - target).square() + smoothing**2) - smoothing
    ).mean()
