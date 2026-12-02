#!/usr/bin/env python3
"""Refine Maia4All's prototype-enriched model."""

import argparse
from pathlib import Path

from maia4all.enrichment import train_enrichment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--maia2", type=Path, required=True)
    parser.add_argument(
        "--initial", type=Path, required=True, help="Parent enrichment checkpoint."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--save-every", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()
    train_enrichment(
        dataset_root=args.data,
        cache_root=args.cache,
        base_checkpoint=args.maia2,
        initial_checkpoint=args.initial,
        output=args.output,
        device=args.device,
        steps=args.steps,
        save_every=args.save_every,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )


if __name__ == "__main__":
    main()
