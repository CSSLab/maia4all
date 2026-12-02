"""Checkpoint I/O for Maia2, enrichment, prototype initializations, and adapted embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.torch_version import TorchVersion

from .chess_utils import create_elo_dict, get_all_possible_moves
from .model import MAIA2Model, normalize_state_dict


@dataclass(frozen=True)
class EnrichmentCheckpoint:
    backbone: MAIA2Model
    prototype_embeddings: torch.Tensor
    prototype_players: tuple[str, ...] | None = None


def _load(path: str | Path) -> object:
    with torch.serialization.safe_globals([TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _state_dict(
    path: str | Path, payload: object | None = None
) -> Mapping[str, torch.Tensor]:
    payload = _load(path) if payload is None else payload
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a state dictionary in {path}")
    if "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    if not isinstance(payload, Mapping) or not all(
        isinstance(key, str) and torch.is_tensor(value)
        for key, value in payload.items()
    ):
        raise ValueError(f"Expected tensor state dictionary in {path}")
    return payload


def _new_maia2() -> MAIA2Model:
    return MAIA2Model(len(get_all_possible_moves()), create_elo_dict())


def load_maia2(path: str | Path, device: str | torch.device = "cpu") -> MAIA2Model:
    state = normalize_state_dict(dict(_state_dict(path)))
    model = _new_maia2()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_enrichment(
    path: str | Path, device: str | torch.device = "cpu"
) -> EnrichmentCheckpoint:
    """Load an enriched backbone and its 1,100 prototype embeddings."""
    payload = _load(path)
    if (
        isinstance(payload, Mapping)
        and isinstance(payload.get("backbone"), Mapping)
        and torch.is_tensor(payload.get("prototype_embeddings"))
    ):
        backbone = _new_maia2()
        backbone.load_state_dict(payload["backbone"], strict=True)
        backbone.to(device).eval()
        prototypes = payload["prototype_embeddings"].detach().to(device)
        stored_players = payload.get("prototype_players")
        players = (
            tuple(str(player) for player in stored_players)
            if isinstance(stored_players, (list, tuple))
            else None
        )
        if players is not None and len(players) != len(prototypes):
            raise ValueError("Prototype player order and embedding table differ")
        return EnrichmentCheckpoint(backbone, prototypes, players)

    # Support the parent enrichment format with `maia2_model.*` keys.
    state = _state_dict(path, payload)
    if "player_embedding.weight" not in state:
        raise ValueError("Enrichment checkpoint has no prototype embeddings")
    prefix = "maia2_model."
    backbone_state = {
        key.removeprefix(prefix): value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not backbone_state:
        raise ValueError("Enrichment checkpoint has no Maia2 backbone")
    backbone = _new_maia2()
    backbone.load_state_dict(backbone_state, strict=True)
    backbone.to(device).eval()
    prototypes = state["player_embedding.weight"].detach().to(device)
    return EnrichmentCheckpoint(backbone, prototypes)


def save_embeddings(
    path: str | Path,
    *,
    method: str,
    prefix: int,
    players: Sequence[str],
    embeddings: torch.Tensor,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "method": method,
            "prefix": prefix,
            "players": list(players),
            "embeddings": embeddings.detach().cpu(),
        },
        destination,
    )


def _load_embedding_table(
    path: str | Path,
    *,
    players: Sequence[str] | None,
    expected_method: str | None,
    expected_prefix: int | None,
    device: str | torch.device,
    kind: str,
) -> torch.Tensor:
    payload = _load(path)
    if not isinstance(payload, Mapping) or not torch.is_tensor(
        payload.get("embeddings")
    ):
        raise ValueError(f"Invalid {kind}: {path}")
    embeddings = payload["embeddings"]
    if embeddings.ndim != 2 or embeddings.shape[1] != 128:
        raise ValueError(f"{kind} must have shape [players, 128]")
    if players is not None:
        if list(payload.get("players") or []) != list(players):
            raise ValueError(f"{kind} player order differs from dataset")
        if embeddings.shape[0] != len(players):
            raise ValueError(f"{kind} player count differs from dataset")
    if expected_method is not None and payload.get("method") != expected_method:
        raise ValueError(f"{kind} method does not match {expected_method}")
    if (
        expected_prefix is not None
        and int(payload.get("prefix", -1)) != expected_prefix
    ):
        raise ValueError(f"{kind} prefix does not match M={expected_prefix}")
    return embeddings.to(device)


def load_embeddings(
    path: str | Path,
    *,
    players: Sequence[str] | None = None,
    expected_method: str | None = None,
    expected_prefix: int | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    return _load_embedding_table(
        path,
        players=players,
        expected_method=expected_method,
        expected_prefix=expected_prefix,
        device=device,
        kind="personal embeddings",
    )


def load_prototype_initialization(
    path: str | Path,
    *,
    players: Sequence[str] | None = None,
    expected_prefix: int | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Load precomputed top-10 PMN mixture embeddings used to start adaptation."""
    return _load_embedding_table(
        path,
        players=players,
        expected_method=None,
        expected_prefix=expected_prefix,
        device=device,
        kind="prototype initialization",
    )


__all__ = [
    "EnrichmentCheckpoint",
    "load_embeddings",
    "load_enrichment",
    "load_maia2",
    "load_prototype_initialization",
    "save_embeddings",
]
