"""Personalization: adapt one 128-dim embedding per unseen player."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoints import (
    load_enrichment,
    load_maia2,
    load_prototype_initialization,
    save_embeddings,
)
from .chess_utils import create_elo_dict, map_to_category
from .dataset import Dataset, PackedDataset, to_torch
from .personalization import (
    PersonalizedPolicy,
    initialize_personal_embeddings_from_strength,
)


METHODS = ("Maia2-Strength", "Maia4All-Strength", "Maia4All-Prototype")
PREFIXES = (800, 2_000, 8_000, 20_000, 100_000)
BATCH_PER_PLAYER = {800: 800, 2_000: 2_000, 8_000: 4_000, 20_000: 4_000, 100_000: 4_096}


def seed_everything(seed: int = 42) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Use TF32 tensor cores on Ampere+; parameters, optimizer state, and losses stay fp32.
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _strength_indices(dataset: Dataset, device: torch.device) -> torch.Tensor:
    elo_dict = create_elo_dict()
    return torch.tensor(
        [
            map_to_category(dataset.player_elos[player], elo_dict)
            for player in dataset.players
        ],
        device=device,
    )


def make_policy(
    method: str,
    prefix: int,
    *,
    dataset: Dataset,
    base_checkpoint: str | Path,
    enrichment_checkpoint: str | Path,
    prototype_initialization: str | Path | None,
    device: str | torch.device,
) -> PersonalizedPolicy:
    device = torch.device(device)
    ratings = _strength_indices(dataset, device)
    if method == "Maia2-Strength":
        backbone = load_maia2(base_checkpoint, device)
        initial = initialize_personal_embeddings_from_strength(
            backbone.elo_embedding, ratings
        )
    elif method == "Maia4All-Strength":
        backbone = load_enrichment(enrichment_checkpoint, device).backbone
        # Paper Eq. (9): initialize from the original Maia2 population Elo table.
        initial = initialize_personal_embeddings_from_strength(
            load_maia2(base_checkpoint, device).elo_embedding, ratings
        )
    elif method == "Maia4All-Prototype":
        if prototype_initialization is None:
            raise ValueError("Maia4All-Prototype requires a PMN initialization file")
        backbone = load_enrichment(enrichment_checkpoint, device).backbone
        initial = load_prototype_initialization(
            prototype_initialization,
            players=dataset.players,
            expected_prefix=prefix,
            device=device,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    return PersonalizedPolicy(backbone, initial)


def adapt_embeddings(
    policy: PersonalizedPolicy,
    cache: PackedDataset,
    players: Sequence[str],
    *,
    prefix: int,
    updates: int = 100,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0,
    anchor_weight: float = 0.0,
    max_batch_positions: int = 8192,
    rows_per_player: int | None = None,
    seed: int = 42,
    progress_every: int = 10,
    progress_label: str = "",
) -> list[float]:
    """Optimize only the per-player embedding rows while keeping the backbone frozen."""
    if prefix not in BATCH_PER_PLAYER:
        raise ValueError(f"Unsupported history prefix: {prefix}")
    if not math.isfinite(anchor_weight) or anchor_weight < 0:
        raise ValueError("anchor_weight must be finite and nonnegative")
    seed_everything(seed)
    device = policy.player_embedding.weight.device
    policy.train()
    initial = policy.player_embedding.weight.detach().clone() if anchor_weight else None
    optimizer = torch.optim.Adam(
        [policy.player_embedding.weight],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    if rows_per_player is None:
        rows_per_player = BATCH_PER_PLAYER[prefix]
    if rows_per_player < 1 or max_batch_positions < rows_per_player:
        raise ValueError("max_batch_positions must be >= rows_per_player >= 1")
    players_per_group = max(1, max_batch_positions // rows_per_player)
    losses: list[float] = []

    for update in range(updates):
        optimizer.zero_grad(set_to_none=True)
        rng = np.random.default_rng(np.random.SeedSequence([seed, update, 991]))
        order = rng.permutation(len(players))
        total = 0.0
        for start in range(0, len(players), players_per_group):
            group = [players[idx] for idx in order[start : start + players_per_group]]
            rows = cache.sample(
                group,
                prefix=prefix,
                rows_per_player=rows_per_player,
                seed=seed,
                update=update,
            )
            batch = to_torch(rows, device)
            logits = policy(batch["boards"], batch["player_indices"])
            row_losses = F.cross_entropy(logits, batch["labels"], reduction="none")
            group_loss = torch.zeros((), device=device)
            for player_index in batch["player_indices"].unique():
                group_loss = (
                    group_loss
                    + row_losses[batch["player_indices"] == player_index].mean()
                )
            group_loss.backward()
            total += float(group_loss.detach())
        if initial is not None:
            # Per-player objective: CE + lambda * ||e - e_init||^2, independent of batching.
            anchor_loss = (
                anchor_weight
                * (policy.player_embedding.weight - initial).square().sum()
            )
            anchor_loss.backward()
        optimizer.step()
        mean_loss = total / len(players)
        losses.append(mean_loss)
        if progress_every and (
            update == 0 or (update + 1) % progress_every == 0 or update + 1 == updates
        ):
            label = f"{progress_label}: " if progress_label else ""
            print(
                f"{label}update {update + 1:3d}/{updates}: "
                f"mean player loss={mean_loss:.6f}",
                flush=True,
            )
    return losses


def train_one(
    *,
    method: str,
    prefix: int,
    dataset_root: str | Path,
    cache_root: str | Path,
    base_checkpoint: str | Path,
    enrichment_checkpoint: str | Path,
    prototype_initialization: str | Path | None,
    output: str | Path,
    device: str | torch.device,
    updates: int = 100,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0,
    anchor_weight: float = 0.0,
    max_batch_positions: int = 8192,
    rows_per_player: int | None = None,
    seed: int = 42,
) -> None:
    seed_everything(seed)
    dataset = Dataset(dataset_root)
    cache = PackedDataset(cache_root)
    if cache.players != dataset.players:
        raise ValueError("Dataset and training cache use different player order")
    policy = make_policy(
        method,
        prefix,
        dataset=dataset,
        base_checkpoint=base_checkpoint,
        enrichment_checkpoint=enrichment_checkpoint,
        prototype_initialization=prototype_initialization,
        device=device,
    )
    adapt_embeddings(
        policy,
        cache,
        dataset.players,
        prefix=prefix,
        updates=updates,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        anchor_weight=anchor_weight,
        max_batch_positions=max_batch_positions,
        rows_per_player=rows_per_player,
        seed=seed,
        progress_label=f"{method} M={prefix}",
    )
    save_embeddings(
        output,
        method=method,
        prefix=prefix,
        players=dataset.players,
        embeddings=policy.player_embedding.weight,
    )


__all__ = [
    "BATCH_PER_PLAYER",
    "METHODS",
    "PREFIXES",
    "adapt_embeddings",
    "make_policy",
    "seed_everything",
    "train_one",
]
