"""Evaluate all Table 1/2 models in one pass over the unseen test split."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import chess
import torch
import torch.nn.functional as F

from .adapt import METHODS, PREFIXES, seed_everything
from .checkpoints import load_embeddings, load_enrichment, load_maia2
from .chess_utils import (
    board_to_tensor,
    create_elo_dict,
    get_all_possible_moves,
    legal_move_mask,
    map_to_category,
)
from .dataset import Dataset, Position
from .personalization import policy_logits


@dataclass
class Counts:
    correct: int = 0
    positions: int = 0
    nll: float = 0.0

    def add(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        self.correct += int((logits.argmax(dim=-1) == labels).sum())
        self.positions += labels.numel()
        losses = F.cross_entropy(logits, labels, reduction="none")
        self.nll += float(losses.double().sum())

    def as_dict(self, elo: int) -> dict[str, float | int]:
        return {
            "elo": elo,
            "correct": self.correct,
            "positions": self.positions,
            "nll": self.nll,
            "accuracy": self.correct / self.positions,
            "perplexity": math.exp(self.nll / self.positions),
        }


def checkpoint_name(method: str, prefix: int) -> str:
    return f"{method.lower().replace('-', '_')}_m{prefix}.pt"


def _batch(
    positions: Sequence[Position],
    move_to_index: Mapping[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    boards: list[torch.Tensor] = []
    labels: list[int] = []
    legal: list[torch.Tensor] = []
    for position in positions:
        board = chess.Board(position.fen)
        boards.append(board_to_tensor(board))
        labels.append(move_to_index[position.move])
        legal.append(legal_move_mask(board, move_to_index))
    return (
        torch.stack(boards).to(device),
        torch.tensor(labels, device=device),
        torch.stack(legal).to(device),
    )


def _masked(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~legal.bool(), float("-inf"))


def mix_population_logits(
    personal: torch.Tensor, population: torch.Tensor, weight: float
) -> torch.Tensor:
    """Optional extension: mix raw move probabilities, before legal masking."""
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("population mixture weight must be finite and in [0, 1]")
    if weight == 0:
        return personal
    if weight == 1:
        return population
    return torch.logaddexp(
        F.log_softmax(personal, dim=-1) + math.log1p(-weight),
        F.log_softmax(population, dim=-1) + math.log(weight),
    )


def evaluate_all(
    *,
    dataset_root: str | Path,
    base_checkpoint: str | Path,
    enrichment_checkpoint: str | Path,
    embeddings_root: str | Path,
    output: str | Path,
    device: str | torch.device = "cuda",
    batch_size: int = 256,
    prototype_population_mix: Mapping[int, float] | None = None,
) -> dict[str, object]:
    """Open each test position once and evaluate the complete fixed matrix."""

    mixture = dict(prototype_population_mix or {})
    if any(prefix not in PREFIXES for prefix in mixture):
        raise ValueError("population mixture contains an unsupported prefix")
    if any(not math.isfinite(w) or not 0 <= w <= 1 for w in mixture.values()):
        raise ValueError("population mixture weights must be finite and in [0, 1]")
    seed_everything(42)
    device = torch.device(device)
    dataset = Dataset(dataset_root)
    base = load_maia2(base_checkpoint, device)
    enriched = load_enrichment(enrichment_checkpoint, device).backbone
    embeddings_root = Path(embeddings_root)
    banks = {
        (method, prefix): load_embeddings(
            embeddings_root / checkpoint_name(method, prefix),
            players=dataset.players,
            expected_method=method,
            expected_prefix=prefix,
            device=device,
        )
        for method in METHODS
        for prefix in PREFIXES
    }
    labels = ["Maia2"] + [
        f"{method}@{prefix}" for method in METHODS for prefix in PREFIXES
    ]
    counts = {
        label: {player: Counts() for player in dataset.players} for label in labels
    }
    move_to_index = {move: index for index, move in enumerate(get_all_possible_moves())}
    elo_dict = create_elo_dict()

    with torch.inference_mode():
        for player_index, player in enumerate(dataset.players):
            positions = list(dataset.iter_player("test", player))
            elo_index = map_to_category(dataset.player_elos[player], elo_dict)
            for start in range(0, len(positions), batch_size):
                boards, targets, legal = _batch(
                    positions[start : start + batch_size], move_to_index, device
                )
                ratings = torch.full(
                    (len(targets),), elo_index, dtype=torch.long, device=device
                )
                baseline_logits = base(boards, ratings, ratings)[0]
                counts["Maia2"][player].add(_masked(baseline_logits, legal), targets)
                for method in METHODS:
                    backbone = base if method == "Maia2-Strength" else enriched
                    for prefix in PREFIXES:
                        personal = banks[(method, prefix)][player_index].expand(
                            len(targets), -1
                        )
                        logits = policy_logits(backbone, boards, personal, personal)
                        if method == "Maia4All-Prototype":
                            logits = mix_population_logits(
                                logits, baseline_logits, mixture.get(prefix, 0.0)
                            )
                        counts[f"{method}@{prefix}"][player].add(
                            _masked(logits, legal), targets
                        )
            print(f"evaluated test player {player_index + 1:3d}/{len(dataset.players)}")

    results: dict[str, object] = {}
    for label, by_player in counts.items():
        results[label] = {
            "per_player": {
                player: metric.as_dict(dataset.player_elos[player])
                for player, metric in by_player.items()
            }
        }
    value = {"players": list(dataset.players), "results": results}
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as target:
        json.dump(value, target, indent=2)
        target.write("\n")
    return value


__all__ = ["Counts", "checkpoint_name", "evaluate_all"]
