#!/usr/bin/env python3
"""Train, evaluate, and print the Maia4All main tables."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
from typing import Mapping, Sequence

from maia4all.adapt import BATCH_PER_PLAYER, METHODS, PREFIXES, train_one
from maia4all.checkpoints import load_embeddings
from maia4all.dataset import Dataset
from maia4all.evaluate import checkpoint_name, evaluate_all
from maia4all.tables import render_markdown, write_tables


def _load_config(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _path(value: object) -> Path:
    return Path(str(value)).expanduser().resolve()


def _jobs(config: Mapping[str, object]) -> list[tuple[str, int]]:
    training = config["training"]
    methods = training.get("methods", METHODS)  # type: ignore[union-attr]
    prefixes = training.get("prefixes", PREFIXES)  # type: ignore[union-attr]
    return [(str(method), int(prefix)) for method in methods for prefix in prefixes]


def _training_params(
    training: Mapping[str, object], method: str, prefix: int
) -> dict[str, float | int]:
    """Resolve default training hyperparameters with optional per-(method, M) overrides."""
    overrides = (
        training.get("overrides", {}).get(method, {}).get(str(prefix), {})  # type: ignore[union-attr]
    )
    return {
        "updates": int(overrides.get("updates", training.get("updates", 100))),
        "learning_rate": float(
            overrides.get("learning_rate", training.get("learning_rate", 0.01))
        ),
        "weight_decay": float(
            overrides.get("weight_decay", training.get("weight_decay", 0.0))
        ),
        "anchor_weight": float(
            overrides.get("anchor_weight", training.get("anchor_weight", 0.0))
        ),
    }


def _check_run_config(config: Mapping[str, object], *, overwrite: bool = False) -> Path:
    """Prevent silently reusing embedding banks trained with a different config."""
    output = _path(config["output_dir"])
    record = output / "config.json"
    if not overwrite:
        if record.exists():
            previous = _load_config(record)
            expected = dict(config)
            previous.pop("output_dir", None)
            expected.pop("output_dir", None)
            if previous != expected:
                raise ValueError(
                    "Output contains a different run configuration. Use a new "
                    "output_dir to preserve it, or --overwrite to retrain."
                )
        elif any((output / "embeddings").glob("*.pt")):
            raise ValueError(
                "Existing embedding banks have no saved run config. Use a new "
                "output_dir, or --overwrite to retrain."
            )
    return record


def _train_worker(
    gpu: str,
    jobs: Sequence[tuple[str, int]],
    config: Mapping[str, object],
    overwrite: bool,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    data = config["data"]
    checkpoints = config["checkpoints"]
    training = config["training"]
    output = _path(config["output_dir"]) / "embeddings"
    prototype_files = checkpoints["prototype_initializations"]  # type: ignore[index]
    players = Dataset(_path(data["unseen"])).players  # type: ignore[index]
    for method, prefix in jobs:
        destination = output / checkpoint_name(method, prefix)
        if destination.exists() and not overwrite:
            load_embeddings(
                destination,
                players=players,
                expected_method=method,
                expected_prefix=prefix,
            )
            print(f"skip existing {destination}", flush=True)
            continue
        prototype = (
            _path(prototype_files[str(prefix)])
            if method == "Maia4All-Prototype"
            else None
        )
        params = _training_params(training, method, prefix)  # type: ignore[arg-type]
        print(f"GPU {gpu}: {method}, M={prefix:,}", flush=True)
        train_one(
            method=method,
            prefix=prefix,
            dataset_root=_path(data["unseen"]),  # type: ignore[index]
            cache_root=_path(data["unseen_train_cache"]),  # type: ignore[index]
            base_checkpoint=_path(checkpoints["maia2"]),  # type: ignore[index]
            enrichment_checkpoint=_path(checkpoints["enrichment"]),  # type: ignore[index]
            prototype_initialization=prototype,
            output=destination,
            device="cuda:0",
            updates=int(params["updates"]),
            learning_rate=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            anchor_weight=float(params["anchor_weight"]),
            max_batch_positions=int(
                training.get("max_batch_positions", 8192)  # type: ignore[union-attr]
            ),
            rows_per_player=int(
                training.get("batch_per_player", {}).get(  # type: ignore[union-attr]
                    str(prefix), BATCH_PER_PLAYER[prefix]
                )
            ),
            seed=int(training.get("seed", 42)),  # type: ignore[union-attr]
        )


def train(
    config: Mapping[str, object],
    gpus: Sequence[str],
    jobs_per_gpu: int = 2,
    overwrite: bool = False,
) -> None:
    if not gpus or jobs_per_gpu < 1:
        raise ValueError("Provide at least one GPU and one job per GPU")
    jobs = _jobs(config)
    record = _check_run_config(config, overwrite=overwrite)
    if not overwrite:
        output = _path(config["output_dir"]) / "embeddings"
        players = Dataset(_path(config["data"]["unseen"])).players  # type: ignore[index]
        pending = []
        for method, prefix in jobs:
            path = output / checkpoint_name(method, prefix)
            if path.exists():
                load_embeddings(
                    path,
                    players=players,
                    expected_method=method,
                    expected_prefix=prefix,
                )
            else:
                pending.append((method, prefix))
        jobs = pending
    if not jobs:
        print(
            "All requested embedding banks already exist; use --overwrite to retrain."
        )
        return
    slots = [gpu for gpu in gpus for _ in range(jobs_per_gpu)][: len(jobs)]
    assignments = [jobs[index :: len(slots)] for index in range(len(slots))]
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_train_worker,
            args=(gpu, assigned, config, overwrite),
        )
        for gpu, assigned in zip(slots, assignments, strict=True)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failed = [process.exitcode for process in processes if process.exitcode]
    if failed:
        raise RuntimeError(f"Training workers failed with exit codes {failed}")
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def evaluate(config: Mapping[str, object], device: str) -> Path:
    _check_run_config(config)
    data = config["data"]
    checkpoints = config["checkpoints"]
    evaluation = config.get("evaluation", {})
    output = _path(config["output_dir"])
    destination = output / "evaluation.json"
    evaluate_all(
        dataset_root=_path(data["unseen"]),  # type: ignore[index]
        base_checkpoint=_path(checkpoints["maia2"]),  # type: ignore[index]
        enrichment_checkpoint=_path(checkpoints["enrichment"]),  # type: ignore[index]
        embeddings_root=output / "embeddings",
        output=destination,
        device=device,
        batch_size=int(evaluation.get("batch_size", 256)),  # type: ignore[union-attr]
        prototype_population_mix={
            int(prefix): float(weight)
            for prefix, weight in evaluation.get(  # type: ignore[union-attr]
                "prototype_population_mix", {}
            ).items()
        },
    )
    return destination


def tables(config: Mapping[str, object]) -> None:
    output = _path(config["output_dir"])
    value = write_tables(output / "evaluation.json", output)
    print(render_markdown(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "tables", "all"))
    parser.add_argument("--config", type=Path, default=Path("configs/paper.json"))
    parser.add_argument("--gpus", nargs="+", default=["0", "1"])
    parser.add_argument("--jobs-per-gpu", type=int, default=2)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Retrain and replace existing embedding files.",
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _load_config(args.config)
    if args.command in {"train", "all"}:
        train(config, args.gpus, args.jobs_per_gpu, args.overwrite)
    if args.command in {"evaluate", "all"}:
        evaluate(config, args.device)
    if args.command in {"tables", "all"}:
        tables(config)


if __name__ == "__main__":
    main()
