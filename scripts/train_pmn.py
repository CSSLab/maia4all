#!/usr/bin/env python3
"""Train the Prototype Matching Network (PMN) on before/after move histories."""

import argparse
from pathlib import Path

from maia4all.matching import train_pmn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--maia2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--steps", type=int, default=22_000)
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Player histories per step."
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-7)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-cache", type=Path)
    parser.add_argument("--validate-every", type=int, default=1_000)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    train_pmn(
        dataset_root=args.data,
        cache_root=args.cache,
        base_checkpoint=args.maia2,
        output=args.output,
        gpus=args.gpus,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
        validation_cache_root=args.validation_cache,
        validate_every=args.validate_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
