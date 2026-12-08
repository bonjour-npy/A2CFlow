"""Train the RAFS teacher, ReFlow model, or two-step student."""

import argparse
from pathlib import Path

from torch import distributed

from a2cflow.training import TrainConfig, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument(
        "--output", type=Path, required=True, help="Output checkpoint path"
    )
    common.add_argument("--batch-size", type=int, help="Global training batch size")
    common.add_argument("--lr", type=float, help="Peak learning rate")
    common.add_argument("--steps", type=int, help="Optimizer updates")
    common.add_argument("--warmup-steps", type=int)
    common.add_argument("--num-workers", type=int)
    common.add_argument("--save-every", type=int, help="Save every N updates")
    commands = parser.add_subparsers(dest="mode", required=True)
    teacher = commands.add_parser(
        "teacher", parents=[common], help="Train the RAFS teacher"
    )
    teacher.add_argument("--data-root", type=Path, required=True)
    for mode, description in (
        ("reflow", "Straighten the teacher flow with OT-CFM"),
        ("distill", "Train a two-step student from ReFlow"),
    ):
        command = commands.add_parser(mode, parents=[common], help=description)
        command.add_argument("--init-ckpt", type=Path, required=True)
        command.add_argument("--sample-dir", type=Path, required=True)
    return parser


def main() -> None:
    parser = build_parser()
    try:
        config = TrainConfig(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    try:
        train(config)
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
