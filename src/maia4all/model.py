"""Self-contained Maia2 CNN and strength-conditioned transformer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


@dataclass(frozen=True)
class ModelConfig:
    input_channels: int = 18
    dim_cnn: int = 256
    # Five residual blocks match the 23.3M-parameter Maia2 checkpoint
    # (Appendix Table 6 lists 12, which would give ~31.6M parameters).
    num_blocks_cnn: int = 5
    vit_length: int = 8
    dim_vit: int = 1024
    num_blocks_vit: int = 2
    elo_dim: int = 128


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = F.relu(self.bn1(self.conv1(inputs)))
        output = self.dropout(output)
        output = self.bn2(self.conv2(output))
        return F.relu(output + inputs)


class ChessResNet(nn.Module):
    def __init__(self, block: type[BasicBlock], cfg: ModelConfig):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cfg.input_channels, cfg.dim_cnn, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(cfg.dim_cnn)
        self.layers = nn.Sequential(
            *(block(cfg.dim_cnn, cfg.dim_cnn) for _ in range(cfg.num_blocks_cnn))
        )
        self.conv_last = nn.Conv2d(
            cfg.dim_cnn, cfg.vit_length, kernel_size=3, padding=1, bias=False
        )
        self.bn_last = nn.BatchNorm2d(cfg.vit_length)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = F.relu(self.bn1(self.conv1(inputs)))
        output = self.layers(output)
        return self.bn_last(self.conv_last(output))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class EloAwareAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        elo_dim: int = 64,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.elo_query = nn.Linear(elo_dim, inner_dim, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if not (heads == 1 and dim_head == dim)
            else nn.Identity()
        )

    def forward(
        self, inputs: torch.Tensor, elo_embedding: torch.Tensor
    ) -> torch.Tensor:
        inputs = self.norm(inputs)
        qkv = self.to_qkv(inputs).chunk(3, dim=-1)
        query, key, value = map(
            lambda tensor: rearrange(tensor, "b n (h d) -> b h n d", h=self.heads),
            qkv,
        )
        query = query + self.elo_query(elo_embedding).view(
            inputs.size(0), self.heads, 1, -1
        )
        attention = self.attend(torch.matmul(query, key.transpose(-1, -2)) * self.scale)
        output = torch.matmul(self.dropout(attention), value)
        output = rearrange(output, "b h n d -> b n (h d)")
        return self.to_out(output)


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        elo_dim: int = 64,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.elo_layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        EloAwareAttention(
                            dim,
                            heads=heads,
                            dim_head=dim_head,
                            dropout=dropout,
                            elo_dim=elo_dim,
                        ),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(
        self, inputs: torch.Tensor, elo_embedding: torch.Tensor
    ) -> torch.Tensor:
        for attention, feed_forward in self.elo_layers:
            inputs = attention(inputs, elo_embedding) + inputs
            inputs = feed_forward(inputs) + inputs
        return self.norm(inputs)


class MAIA2Model(nn.Module):
    """Shared Maia2 backbone with move, side-information and value heads."""

    def __init__(
        self,
        output_dim: int,
        elo_dict: dict[str, int],
        cfg: ModelConfig | None = None,
    ):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.chess_cnn = ChessResNet(BasicBlock, self.cfg)
        self.to_patch_embedding = nn.Sequential(
            nn.Linear(8 * 8, self.cfg.dim_vit),
            nn.LayerNorm(self.cfg.dim_vit),
        )
        self.transformer = Transformer(
            self.cfg.dim_vit,
            self.cfg.num_blocks_vit,
            16,
            64,
            mlp_dim=self.cfg.dim_vit,
            dropout=0.1,
            elo_dim=self.cfg.elo_dim * 2,
        )
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.cfg.vit_length, self.cfg.dim_vit)
        )
        self.fc_1 = nn.Linear(self.cfg.dim_vit, output_dim)
        self.fc_2 = nn.Linear(self.cfg.dim_vit, output_dim + 6 + 6 + 1 + 64 + 64)
        self.fc_3 = nn.Linear(128, 1)
        self.fc_3_1 = nn.Linear(self.cfg.dim_vit, 128)
        self.elo_embedding = nn.Embedding(len(elo_dict), self.cfg.elo_dim)
        self.dropout = nn.Dropout(p=0.1)
        self.last_ln = nn.LayerNorm(self.cfg.dim_vit)

    def forward(
        self,
        boards: torch.Tensor,
        elos_self: torch.Tensor,
        elos_opponent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = boards.size(0)
        boards = boards.view(batch_size, self.cfg.input_channels, 8, 8)
        embeddings = self.chess_cnn(boards)
        embeddings = embeddings.view(batch_size, embeddings.size(1), 8 * 8)
        inputs = self.to_patch_embedding(embeddings)
        inputs = inputs + self.pos_embedding
        inputs = self.dropout(inputs)
        elo_embedding = torch.cat(
            (self.elo_embedding(elos_self), self.elo_embedding(elos_opponent)), dim=1
        )
        inputs = self.transformer(inputs, elo_embedding).mean(dim=1)
        inputs = self.last_ln(inputs)
        move_logits = self.fc_1(inputs)
        side_info_logits = self.fc_2(inputs)
        value_logits = self.fc_3(self.dropout(torch.relu(self.fc_3_1(inputs)))).squeeze(
            dim=-1
        )
        return move_logits, side_info_logits, value_logits


def normalize_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remove an all-DataParallel prefix and reject ambiguous mixed keys."""

    prefixed = [key.startswith("module.") for key in state_dict]
    if any(prefixed) and not all(prefixed):
        raise ValueError("Checkpoint mixes prefixed and unprefixed state-dict keys.")
    if prefixed and all(prefixed):
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict
