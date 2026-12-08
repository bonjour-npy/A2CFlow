"""Evaluate A2CFlow restoration on the Adverse-KITTI test split."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--num-references",
        type=int,
        help="Limit clean reference scans for a quick check. Defaults to the full test split.",
    )
    args = parser.parse_args()

    from a2cflow.evaluation import EvaluationConfig, evaluate

    try:
        config = EvaluationConfig(
            data_root=args.data_root,
            sample_dir=args.sample_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_references=args.num_references,
        )
        result = evaluate(config)
    except ValueError as error:
        parser.error(str(error))

    sample_dir = args.sample_dir.resolve()
    output = args.output or sample_dir.with_name(f"{sample_dir.name}-metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(asdict(result), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved restoration metrics to {output}")


if __name__ == "__main__":
    main()
