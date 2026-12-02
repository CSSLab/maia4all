#!/usr/bin/env python3
"""Generate Maia4All-Prototype initial embeddings from unseen histories."""

import argparse
from pathlib import Path

from maia4all.matching import make_prototype_initializations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--enrichment", type=Path, required=True)
    parser.add_argument("--pmn", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--holdout-positions", type=int, default=0)
    args = parser.parse_args()
    make_prototype_initializations(
        dataset_root=args.data,
        history_cache_root=args.cache,
        enrichment_checkpoint=args.enrichment,
        pmn_checkpoint=args.pmn,
        output_dir=args.output,
        device=args.device,
        holdout_positions=args.holdout_positions,
    )


if __name__ == "__main__":
    main()
