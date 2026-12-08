"""CPU tests for projection, seeded sources, and the published flow solvers."""

import numpy as np
import torch

from a2cflow.data import project_scan
from a2cflow.flow.rafs import euler, interpolant
from a2cflow.flow.sampling import fixed_noise, solve


def test_projection_retains_the_nearer_return(tmp_path):
    scan = tmp_path / "scan.bin"
    np.array([[3, 0, 0, 0.25], [8, 0, 0, 0.75]], dtype="<f4").tofile(scan)

    projected = project_scan(scan)
    valid = projected["mask"].bool()

    assert projected["depth"].shape == (1, 64, 1024)
    torch.testing.assert_close(projected["depth"][valid], torch.tensor([3.0]))
    torch.testing.assert_close(projected["reflectance"][valid], torch.tensor([0.25]))


def test_two_step_student_evaluates_at_zero_and_half():
    times = []

    def velocity(time, state):
        times.append(time.item())
        return 2 * state + 1

    source = torch.zeros(1, 2, 2, 2)
    result = solve("student", velocity, source)

    assert times == [0.0, 0.5]
    torch.testing.assert_close(result, torch.full_like(source, 1.5))


def test_rafs_integrates_local_time_increments():
    source = torch.zeros(1, 2, 2, 2)
    clean = torch.ones_like(source)
    alpha = torch.tensor([[[[0.85, 0.90], [0.95, 1.0]]]])
    local_time, state, target = interpolant(torch.tensor([0.5]), source, clean, alpha)

    torch.testing.assert_close(local_time, 0.5**alpha)
    torch.testing.assert_close(state, local_time.expand_as(clean))
    torch.testing.assert_close(target, clean - source)
    torch.testing.assert_close(
        euler(lambda time, state: target, source, alpha, steps=8), clean
    )


def test_gaussian_source_depends_on_frame_seed():
    sources = fixed_noise([4, 11], (2, 2, 2), "cpu")
    source = fixed_noise([11], (2, 2, 2), "cpu")

    torch.testing.assert_close(sources[1], source[0], rtol=0, atol=0)
