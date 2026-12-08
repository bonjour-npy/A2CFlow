"""Restore LiDAR scans or generate training pairs with A2CFlow."""

import argparse
from pathlib import Path

from a2cflow.inference import SamplingConfig, sample


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", dest="checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data-root", type=Path, help="Adverse-KITTI root")
    inputs.add_argument(
        "--input", dest="input_scan", type=Path, help="A single float32 XYZI scan"
    )
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument(
        "--num-samples", type=int, help="Limit the number of dataset scans"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Sampling batch size per GPU"
    )
    parser.add_argument("--num-workers", type=int, default=2)
    return parser


def main() -> None:
    parser = build_parser()
    try:
        config = SamplingConfig(**vars(parser.parse_args()))
    except ValueError as error:
        parser.error(str(error))
    sample(config)


if __name__ == "__main__":
    main()
