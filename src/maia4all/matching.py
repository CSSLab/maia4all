"""Prototype Matching Network (PMN): training, validation, and top-10 initialization."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .adapt import PREFIXES, seed_everything
from .checkpoints import load_enrichment, load_maia2
from .chess_utils import create_elo_dict, get_all_possible_moves
from .dataset import Dataset, PackedDataset, to_torch
from .model import FeedForward, MAIA2Model
from .personalization import initialize_personal_embeddings_from_prototypes


@dataclass(frozen=True)
class PMNConfig:
    history_length: int = 400
    width: int = 512
    layers: int = 2
    heads: int = 8
    head_dim: int = 64
    prototypes: int = 1_100


class HistoryNorm(nn.Module):
    """Normalize each CNN channel within a single player history."""

    def __init__(self, batchnorm: nn.BatchNorm2d, history_length: int):
        super().__init__()
        self.history_length = history_length
        self.eps = batchnorm.eps
        self.weight = nn.Parameter(batchnorm.weight.detach().clone())
        self.bias = nn.Parameter(batchnorm.bias.detach().clone())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, channels, height, width = inputs.shape
        histories = inputs.reshape(-1, self.history_length, channels, height, width)
        normalized = F.instance_norm(
            histories.transpose(1, 2),
            weight=self.weight,
            bias=self.bias,
            use_input_stats=True,
            eps=self.eps,
        )
        return normalized.transpose(1, 2).reshape_as(inputs)


def _normalize_per_history(module: nn.Module, length: int) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, HistoryNorm(child, length))
        else:
            _normalize_per_history(child, length)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, head_dim: int):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.scale = head_dim**-0.5
        self.norm = nn.LayerNorm(width)
        self.to_qkv = nn.Linear(width, inner * 3, bias=False)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(0.1)
        self.to_out = nn.Sequential(nn.Linear(inner, width), nn.Dropout(0.1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        query, key, value = self.to_qkv(self.norm(inputs)).chunk(3, dim=-1)
        query, key, value = map(
            lambda tensor: rearrange(
                tensor, "batch time (head dim) -> batch head time dim", head=self.heads
            ),
            (query, key, value),
        )
        weights = self.attend(query @ key.transpose(-1, -2) * self.scale)
        output = self.dropout(weights) @ value
        return self.to_out(
            rearrange(output, "batch head time dim -> batch time (head dim)")
        )


class Transformer(nn.Module):
    def __init__(self, config: PMNConfig):
        super().__init__()
        self.norm = nn.LayerNorm(config.width)
        # Keep attribute name `elo_layers` to match the released PMN checkpoint keys.
        self.elo_layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(config.width, config.heads, config.head_dim),
                        FeedForward(config.width, config.width, dropout=0.1),
                    ]
                )
                for _ in range(config.layers)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        for attention, feed_forward in self.elo_layers:
            inputs = attention(inputs) + inputs
            inputs = feed_forward(inputs) + inputs
        return self.norm(inputs)


class PrototypeMatchingNetwork(nn.Module):
    def __init__(self, backbone: MAIA2Model, config: PMNConfig | None = None):
        super().__init__()
        self.config = config or PMNConfig()
        self.prototype_players: tuple[str, ...] | None = None
        self.cnn = backbone.chess_cnn
        _normalize_per_history(self.cnn, self.config.history_length)
        self.emb_matching_transformer = Transformer(self.config)
        board_width = backbone.cfg.vit_length * 8 * 8
        self.fc_concat = nn.Linear(board_width * 2, self.config.width)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.config.history_length, self.config.width)
        )
        self.mlp = nn.Linear(self.config.width, self.config.prototypes)

    def forward(
        self, boards_before: torch.Tensor, boards_after: torch.Tensor
    ) -> torch.Tensor:
        batch, length = boards_before.shape[:2]
        if (
            length != self.config.history_length
            or boards_after.shape != boards_before.shape
        ):
            raise ValueError(
                "PMN expects matching before/after histories of its configured length"
            )
        before = self.cnn(boards_before.flatten(0, 1)).reshape(batch, length, -1)
        after = self.cnn(boards_after.flatten(0, 1)).reshape(batch, length, -1)
        inputs = torch.relu(self.fc_concat(torch.cat((before, after), dim=-1)))
        inputs = inputs + self.pos_embedding[:, :length]
        return self.mlp(self.emb_matching_transformer(inputs).mean(dim=1))


def load_pmn(
    path: str | Path, device: str | torch.device = "cpu"
) -> PrototypeMatchingNetwork:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Invalid PMN checkpoint: {path}")
    backbone = MAIA2Model(len(get_all_possible_moves()), create_elo_dict())
    model = PrototypeMatchingNetwork(backbone)
    state = {key: payload[key] for key in model.state_dict()}
    model.load_state_dict(state, strict=True)
    stored_players = payload.get("prototype_players")
    if isinstance(stored_players, (list, tuple)):
        model.prototype_players = tuple(str(player) for player in stored_players)
        if len(model.prototype_players) != model.config.prototypes:
            raise ValueError("PMN prototype player order has the wrong length")
    return model.to(device).eval()


@torch.inference_mode()
def evaluate_pmn(
    network: PrototypeMatchingNetwork,
    rows: np.ndarray,
    device: str | torch.device,
) -> dict[str, float | int]:
    """Compute identity cross-entropy on fixed prototype validation histories."""
    was_training = network.training
    network.eval()
    length = network.config.history_length
    total, correct = 0.0, 0
    if len(rows) == 0 or len(rows) % length:
        raise ValueError("Validation requires complete PMN histories")
    for start in range(0, len(rows), 4 * length):
        batch = to_torch(rows[start : start + 4 * length], device, include_after=True)
        count = len(batch["boards"]) // length
        shape = (count, length, 18, 8, 8)
        logits = network(
            batch["boards"].reshape(shape), batch["after_boards"].reshape(shape)
        )
        identities = batch["player_indices"].reshape(count, length)
        if not torch.all(identities == identities[:, :1]):
            raise ValueError("A validation history mixes prototype identities")
        labels = identities[:, 0]
        total += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
    network.train(was_training)
    histories = len(rows) // length
    return {"nll": total / histories, "correct": correct, "histories": histories}


def train_pmn(
    *,
    dataset_root: str | Path,
    cache_root: str | Path,
    base_checkpoint: str | Path,
    output: str | Path,
    gpus: Sequence[int] = (0, 1),
    steps: int = 22_000,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-7,
    label_smoothing: float = 0.1,
    seed: int = 42,
    validation_cache_root: str | Path | None = None,
    validate_every: int = 1_000,
    resume: str | Path | None = None,
) -> None:
    """Train PMN to classify prototype identities from 400-move before/after histories."""
    gpus = list(gpus)
    if steps < 1 or batch_size < len(gpus) or validate_every < 1:
        raise ValueError(
            "steps and validate_every must be positive and batch_size >= len(gpus)"
        )

    seed_everything(seed)
    rng = np.random.default_rng(seed)
    data = Dataset(dataset_root)
    cache = PackedDataset(cache_root)
    if cache.players != data.players or not cache.include_after:
        raise ValueError("PMN needs the prototype cohort's before/after training cache")
    config = PMNConfig()
    if len(data.players) != config.prototypes:
        raise ValueError("PMN training requires 1,100 prototype players")

    validation = None
    if validation_cache_root is not None:
        validation_cache = PackedDataset(validation_cache_root)
        if (
            validation_cache.players != data.players
            or not validation_cache.include_after
        ):
            raise ValueError("Validation cache must use the same prototype order")
        validation_players = sorted(data.split_files("validation"))
        histories = [
            np.array(validation_cache.player("validation", p)[: config.history_length])
            for p in validation_players
        ]
        if not histories or any(len(h) != config.history_length for h in histories):
            raise ValueError("Each validation player needs a complete history")
        validation = np.concatenate(histories)

    device = torch.device("cuda", gpus[0])
    network = PrototypeMatchingNetwork(load_maia2(base_checkpoint), config).to(device)
    model: nn.Module = (
        nn.DataParallel(network, device_ids=gpus) if len(gpus) > 1 else network
    )
    model.train()
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    order = np.empty(0, dtype=np.int64)
    first_step = 0
    history: list[dict[str, float | int]] = []
    best_nll = float("inf")
    output_path = Path(output)
    settings = {
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "seed": seed,
        "gpus": gpus,
        "cache": str(cache_root),
        "validation_cache": (
            str(validation_cache_root) if validation_cache_root is not None else None
        ),
    }

    if resume is not None:
        resume_path = Path(resume)
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if saved["settings"] != settings or saved["prototype_players"] != list(
            data.players
        ):
            raise ValueError("Resume settings or prototype order changed")
        network.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["numpy_rng"]
        order = np.asarray(saved["order"], dtype=np.int64)
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        first_step = saved["step"]
        history = saved["history"]
        best_nll = saved["best_nll"]
        if first_step >= steps:
            raise ValueError("Resume step must be below requested total steps")
        if validation is not None:
            previous_best = resume_path.with_name(
                resume_path.name.removesuffix(".resume.pt") + "_best.pt"
            )
            target_best = output_path.with_name(output_path.stem + "_best.pt")
            if not previous_best.exists():
                raise ValueError("Resume needs the previous validation-selected PMN")
            if previous_best.resolve() != target_best.resolve():
                target_best.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(previous_best, target_best)
        del saved

    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save_model(path: Path, step: int) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                **{key: value.cpu() for key, value in network.state_dict().items()},
                "prototype_players": list(data.players),
                "training": {**settings, "step": step, "steps": steps},
            },
            temporary,
        )
        temporary.replace(path)

    if validation is not None and first_step == 0:
        metrics = evaluate_pmn(network, validation, device)
        history.append({"step": 0, **metrics})
        best_nll = float(metrics["nll"])
        save_model(output_path.with_name(output_path.stem + "_best.pt"), 0)
        print(f"PMN validation: {history[-1]}", flush=True)

    for step in range(first_step, steps):
        if not len(order):
            order = rng.permutation(len(data.players))
        players, order = order[:batch_size], order[batch_size:]
        histories = []
        for index in players:
            rows = cache.player("train", data.players[index])
            available = min(100_000, len(rows))
            if available < config.history_length:
                raise ValueError("Each prototype needs at least 400 training positions")
            start = rng.integers(0, available - config.history_length + 1)
            histories.append(np.array(rows[start : start + config.history_length]))
            del rows
        batch = to_torch(np.concatenate(histories), device, include_after=True)
        shape = (len(players), config.history_length, 18, 8, 8)
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            batch["boards"].reshape(shape), batch["after_boards"].reshape(shape)
        )
        loss = F.cross_entropy(
            logits,
            torch.as_tensor(players, device=device),
            label_smoothing=label_smoothing,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite PMN loss at step {step + 1}")
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            print(
                f"PMN step {step + 1:6d}/{steps}: loss={loss.item():.6f}",
                flush=True,
            )
        if (step + 1) % validate_every == 0 or step + 1 == steps:
            if validation is not None:
                metrics = evaluate_pmn(network, validation, device)
                history.append({"step": step + 1, **metrics})
                print(f"PMN validation: {history[-1]}", flush=True)
                if float(metrics["nll"]) < best_nll:
                    best_nll = float(metrics["nll"])
                    save_model(
                        output_path.with_name(output_path.stem + "_best.pt"), step + 1
                    )
                output_path.with_suffix(".validation.json").write_text(
                    json.dumps(history, indent=2) + "\n", encoding="utf-8"
                )
            save_model(output_path, step + 1)
            temporary = output_path.with_suffix(".resume.tmp")
            torch.save(
                {
                    "model": network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "settings": settings,
                    "prototype_players": list(data.players),
                    "history": history,
                    "best_nll": best_nll,
                    "order": order.tolist(),
                    "numpy_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                },
                temporary,
            )
            temporary.replace(output_path.with_suffix(".resume.pt"))


@torch.inference_mode()
def make_prototype_initializations(
    *,
    dataset_root: str | Path,
    history_cache_root: str | Path,
    enrichment_checkpoint: str | Path,
    pmn_checkpoint: str | Path,
    output_dir: str | Path,
    prefixes: Sequence[int] = PREFIXES,
    device: str | torch.device = "cuda",
    window_batch_size: int = 32,
    holdout_positions: int = 0,
) -> None:
    seed_everything(42)
    device = torch.device(device)
    dataset = Dataset(dataset_root)
    cache = PackedDataset(history_cache_root)
    if not cache.include_after:
        raise ValueError("Prototype matching requires a before/after board cache")
    if cache.players != dataset.players:
        raise ValueError("Dataset and history cache use different player order")
    model = load_pmn(pmn_checkpoint, device)
    enrichment = load_enrichment(enrichment_checkpoint, device)
    if (
        model.prototype_players is not None
        and enrichment.prototype_players is not None
        and model.prototype_players != enrichment.prototype_players
    ):
        raise ValueError("PMN and enrichment checkpoint use different prototype order")
    prototypes = enrichment.prototype_embeddings
    all_logits: dict[int, list[torch.Tensor]] = {prefix: [] for prefix in prefixes}
    length = model.config.history_length

    for player_number, player in enumerate(dataset.players, start=1):
        for prefix in prefixes:
            histories = cache.history(
                player, prefix, length, holdout_positions=holdout_positions
            )
            window_logits: list[torch.Tensor] = []
            for start in range(0, len(histories), window_batch_size):
                rows = histories[start : start + window_batch_size]
                batch = to_torch(rows.reshape(-1), device, include_after=True)
                count = len(rows)
                before = batch["boards"].reshape(count, length, 18, 8, 8)
                after = batch["after_boards"].reshape(count, length, 18, 8, 8)
                window_logits.append(model(before, after).cpu())
            all_logits[prefix].append(torch.cat(window_logits).mean(dim=0))
        print(f"prototype initialization {player_number:3d}/{len(dataset.players)}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for prefix in prefixes:
        logits = torch.stack(all_logits[prefix]).to(device)
        initialization = initialize_personal_embeddings_from_prototypes(
            logits, prototypes, top_k=10
        )
        torch.save(
            {
                "method": "Maia4All-Prototype",
                "players": list(dataset.players),
                "prefix": prefix - holdout_positions,
                "holdout_positions": holdout_positions,
                "embeddings": initialization.embeddings.cpu(),
                "prototype_indices": initialization.prototype_indices.cpu(),
                "weights": initialization.weights.cpu(),
            },
            output / f"prototype_init_m{prefix - holdout_positions}.pt",
        )


__all__ = [
    "PMNConfig",
    "PrototypeMatchingNetwork",
    "evaluate_pmn",
    "load_pmn",
    "make_prototype_initializations",
    "train_pmn",
]
