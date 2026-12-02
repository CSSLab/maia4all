"""Personal embeddings, strength initialization, and top-k prototype matching."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .model import MAIA2Model


PROTOTYPE_PLAYERS = 1_100
PROTOTYPE_TOP_K = 10


def policy_logits(
    backbone: MAIA2Model,
    boards: torch.Tensor,
    active_embeddings: torch.Tensor,
    opponent_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Compute Maia2 move logits conditioned on explicit player/opponent embeddings."""
    batch_size = boards.size(0)
    expected = (batch_size, backbone.cfg.elo_dim)
    if (
        tuple(active_embeddings.shape) != expected
        or tuple(opponent_embeddings.shape) != expected
    ):
        raise ValueError(f"Conditioning embeddings must have shape {expected}.")
    boards = boards.view(batch_size, backbone.cfg.input_channels, 8, 8)
    features = backbone.chess_cnn(boards).view(batch_size, -1, 8 * 8)
    tokens = backbone.to_patch_embedding(features) + backbone.pos_embedding
    tokens = backbone.dropout(tokens)
    conditioning = torch.cat((active_embeddings, opponent_embeddings), dim=1)
    hidden = backbone.last_ln(backbone.transformer(tokens, conditioning).mean(dim=1))
    return backbone.fc_1(hidden)


def initialize_personal_embeddings_from_strength(
    strength_embeddings: nn.Embedding | torch.Tensor,
    player_rating_indices: torch.Tensor,
) -> torch.Tensor:
    """Clone one Maia2 strength embedding for each player."""
    weights = (
        strength_embeddings.weight
        if isinstance(strength_embeddings, nn.Embedding)
        else strength_embeddings
    )
    indices = player_rating_indices.to(device=weights.device, dtype=torch.long)
    return weights.detach().index_select(0, indices).clone()


@dataclass(frozen=True)
class PrototypeInitialization:
    """Top-k prototype mixture embeddings and weights."""

    embeddings: torch.Tensor
    prototype_indices: torch.Tensor
    weights: torch.Tensor
    top_k: int


def initialize_personal_embeddings_from_prototypes(
    matching_logits: torch.Tensor,
    prototype_embeddings: nn.Embedding | torch.Tensor,
    *,
    top_k: int = PROTOTYPE_TOP_K,
) -> PrototypeInitialization:
    """Softmax the top-k PMN logits and interpolate their prototype embeddings."""
    if matching_logits.ndim == 1:
        matching_logits = matching_logits.unsqueeze(0)
    weights_table = (
        prototype_embeddings.weight
        if isinstance(prototype_embeddings, nn.Embedding)
        else prototype_embeddings
    )
    if matching_logits.size(1) != weights_table.size(0):
        raise ValueError("matching_logits columns must match prototype count.")
    if not 1 <= top_k <= weights_table.size(0):
        raise ValueError(f"top_k must be in [1, {weights_table.size(0)}].")

    top_logits, prototype_indices = matching_logits.topk(top_k, dim=-1)
    mixture_weights = torch.softmax(top_logits, dim=-1)
    embeddings = torch.sum(
        weights_table[prototype_indices] * mixture_weights.unsqueeze(-1), dim=1
    )
    return PrototypeInitialization(
        embeddings=embeddings.detach().clone(),
        prototype_indices=prototype_indices.detach().clone(),
        weights=mixture_weights.detach().clone(),
        top_k=top_k,
    )


def _new_embedding_table(
    backbone: MAIA2Model,
    num_players: int,
    initial_embeddings: torch.Tensor | None,
) -> nn.Embedding:
    reference = next(backbone.parameters())
    # Construct then copy to preserve the seeded training RNG sequence.
    table = nn.Embedding(
        num_players,
        backbone.cfg.elo_dim,
        device=reference.device,
        dtype=reference.dtype,
    )
    if initial_embeddings is not None:
        with torch.no_grad():
            table.weight.copy_(
                initial_embeddings.to(device=reference.device, dtype=reference.dtype)
            )
    return table


class PrototypeEnrichedPolicy(nn.Module):
    """Shared policy and prototype embedding table; conditions both slots on one vector."""

    def __init__(
        self,
        backbone: MAIA2Model,
        *,
        num_players: int = PROTOTYPE_PLAYERS,
        initial_embeddings: torch.Tensor | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.player_embedding = _new_embedding_table(
            backbone, num_players, initial_embeddings
        )
        self._freeze_unused_heads()

    def _freeze_unused_heads(self) -> None:
        """Freeze the population Elo table and auxiliary heads unused by move CE."""
        self.backbone.elo_embedding.requires_grad_(False)
        self.backbone.fc_2.requires_grad_(False)
        self.backbone.fc_3.requires_grad_(False)
        self.backbone.fc_3_1.requires_grad_(False)

    def forward(
        self, boards: torch.Tensor, player_indices: torch.Tensor
    ) -> torch.Tensor:
        personal = self.player_embedding(player_indices)
        return policy_logits(self.backbone, boards, personal, personal)

    def enrichment_parameters(self) -> tuple[nn.Parameter, ...]:
        self._freeze_unused_heads()
        return tuple(p for p in self.parameters() if p.requires_grad)


class PersonalizedPolicy(PrototypeEnrichedPolicy):
    """Adapt personal embeddings with a frozen backbone kept in eval mode."""

    def __init__(self, backbone: MAIA2Model, initial_embeddings: torch.Tensor):
        super().__init__(
            backbone,
            num_players=initial_embeddings.size(0),
            initial_embeddings=initial_embeddings,
        )
        self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.player_embedding.requires_grad_(True)

    def forward(
        self, boards: torch.Tensor, player_indices: torch.Tensor
    ) -> torch.Tensor:
        self._freeze_backbone()
        return super().forward(boards, player_indices)

    def train(self, mode: bool = True) -> PersonalizedPolicy:
        super().train(mode)
        self._freeze_backbone()
        return self


__all__ = [
    "PROTOTYPE_PLAYERS",
    "PROTOTYPE_TOP_K",
    "PersonalizedPolicy",
    "PrototypeEnrichedPolicy",
    "PrototypeInitialization",
    "initialize_personal_embeddings_from_prototypes",
    "initialize_personal_embeddings_from_strength",
    "policy_logits",
]
