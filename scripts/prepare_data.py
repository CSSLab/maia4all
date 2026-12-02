#!/usr/bin/env python3
"""Build the optional fast training cache from the released Parquet data."""

import argparse
from pathlib import Path

from maia4all.dataset import build_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-after", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        default=["train"],
    )
    args = parser.parse_args()
    build_cache(
        args.dataset,
        args.output,
        include_after=args.include_after,
        workers=args.workers,
        splits=args.splits,
    )


if __name__ == "__main__":
    main()
