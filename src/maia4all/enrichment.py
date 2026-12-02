"""Refine the shared Maia2 policy and 1,100 prototype embeddings."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .adapt import seed_everything
from .checkpoints import load_enrichment, load_maia2
from .dataset import Dataset, PackedDataset, to_torch
from .personalization import PrototypeEnrichedPolicy


def train_enrichment(
    *,
    dataset_root: str | Path,
    cache_root: str | Path,
    base_checkpoint: str | Path,
    initial_checkpoint: str | Path,
    output: str | Path,
    device: str | torch.device = "cuda:0",
    steps: int = 10_000,
    batch_size: int = 8_192,
    learning_rate: float = 1e-5,
    weight_decay: float = 0.0,
    seed: int = 42,
    save_every: int = 10_000,
) -> None:
    """Run prototype enrichment refinement on a single GPU."""
    if steps < 1 or save_every < 1:
        raise ValueError("steps and save_every must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_everything(seed)

    dataset = Dataset(dataset_root)
    cache = PackedDataset(cache_root)
    if cache.players != dataset.players:
        raise ValueError("Dataset and cache use different prototype player order")
    base = load_maia2(base_checkpoint, device)
    initial = load_enrichment(initial_checkpoint, device)
    if (
        initial.prototype_players is not None
        and initial.prototype_players != dataset.players
    ):
        raise ValueError("Initial enrichment uses a different prototype player order")
    with torch.no_grad():
        initial.backbone.elo_embedding.weight.copy_(base.elo_embedding.weight)
    policy = PrototypeEnrichedPolicy(
        initial.backbone,
        num_players=len(dataset.players),
        initial_embeddings=initial.prototype_embeddings,
    ).to(device)
    del initial, base

    policy.train()
    optimizer = torch.optim.Adam(
        policy.enrichment_parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    started = time.monotonic()
    for step in range(steps):
        rows = cache.global_sample("train", batch_size, seed=seed, step=step)
        batch = to_torch(rows, device)
        optimizer.zero_grad(set_to_none=True)
        logits = policy(batch["boards"], batch["player_indices"])
        loss = F.cross_entropy(logits, batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite enrichment loss at step {step + 1}")
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            elapsed = time.monotonic() - started
            print(
                f"enrichment step {step + 1:6d}/{steps}: "
                f"loss={loss.item():.6f}, elapsed={elapsed:.0f}s",
                flush=True,
            )
        if (step + 1) % save_every == 0 or step + 1 == steps:
            destination = Path(output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            torch.save(
                {
                    "backbone": policy.backbone.state_dict(),
                    "prototype_players": list(dataset.players),
                    "prototype_embeddings": policy.player_embedding.weight.detach().cpu(),
                    "training": {
                        "step": step + 1,
                        "steps": steps,
                        "batch_size": batch_size,
                        "learning_rate": learning_rate,
                        "weight_decay": weight_decay,
                        "seed": seed,
                        "initial_checkpoint": str(initial_checkpoint),
                    },
                },
                temporary,
            )
            temporary.replace(destination)
            print(f"saved enrichment step {step + 1}: {destination}", flush=True)


__all__ = ["train_enrichment"]
