"""Small data API used by the paper experiments.

The released data contains one Parquet file per player and a single
``manifest.json`` describing player order, Elo and split files.  Training can
optionally use the binary cache produced by :func:`build_cache`; the cache is
only a speed optimisation and contains the same positions as the Parquet
files.
"""

from __future__ import annotations

import concurrent.futures
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import chess
import numpy as np
import pyarrow.parquet as pq
import torch

from .chess_utils import get_all_possible_moves


NO_EP_SQUARE = 64


@dataclass(frozen=True)
class Position:
    player: str
    elo: int
    index: int
    fen: str
    move: str


class Dataset:
    """Reader for the public, per-player Parquet dataset."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        with (self.root / "manifest.json").open(encoding="utf-8") as source:
            self.manifest = json.load(source)
        raw_players = self.manifest["players"]
        self.players = tuple(str(player) for player in raw_players)
        if "player_elos" in self.manifest:
            self.player_elos = {
                player: int(self.manifest["player_elos"][player])
                for player in self.players
            }
        elif "player_metadata" in self.manifest:
            metadata = self.manifest["player_metadata"]
            self.player_elos = {
                player: int(metadata[player]["elo"]) for player in self.players
            }
        elif isinstance(raw_players, dict):
            self.player_elos = {
                player: int(raw_players[player]) for player in self.players
            }
        else:
            raise ValueError("Dataset manifest does not contain player Elo values")

    def split_files(self, split: str) -> dict[str, Path]:
        files = self.manifest["splits"][split]["files"]
        result: dict[str, Path] = {}
        for item in files:
            player = item.get("player_id")
            if player is None:
                # Released manifests identify their one-player shards through
                # ``positions_per_player`` rather than a duplicate field.
                players = list(item.get("positions_per_player", {}))
                if len(players) != 1:
                    raise ValueError(f"Cannot identify player for {item['file']}")
                player = players[0]
            result[str(player)] = self.root / str(item["file"])
        return result

    def iter_player(self, split: str, player: str) -> Iterator[Position]:
        path = self.split_files(split)[player]
        columns = ["player_id", "player_elo", "position_index", "fen", "move"]
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=8192, columns=columns):
            values = batch.to_pydict()
            for row in range(batch.num_rows):
                yield Position(
                    player=str(values["player_id"][row]),
                    elo=int(values["player_elo"][row]),
                    index=int(values["position_index"][row]),
                    fen=str(values["fen"][row]),
                    move=str(values["move"][row]),
                )

    def iter_split(
        self, split: str, players: Sequence[str] | None = None
    ) -> Iterator[Position]:
        for player in self.players if players is None else players:
            yield from self.iter_player(split, player)


def packed_dtype(include_after: bool = False) -> np.dtype:
    fields: list[tuple[object, ...]] = [
        ("squares", "u1", (64,)),
        ("turn", "u1"),
        ("castling", "u1"),
        ("ep_square", "u1"),
    ]
    if include_after:
        fields += [
            ("after_squares", "u1", (64,)),
            ("after_turn", "u1"),
            ("after_castling", "u1"),
            ("after_ep_square", "u1"),
        ]
    fields += [
        ("move_index", "<u2"),
        ("player_index", "<u2"),
        ("position_index", "<u4"),
    ]
    return np.dtype(fields, align=False)


def _encode_board(board: chess.Board) -> tuple[np.ndarray, int, int, int]:
    squares = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        squares[square] = piece.piece_type + (0 if piece.color else 6)
    castling = (
        int(board.has_kingside_castling_rights(chess.WHITE))
        | int(board.has_queenside_castling_rights(chess.WHITE)) << 1
        | int(board.has_kingside_castling_rights(chess.BLACK)) << 2
        | int(board.has_queenside_castling_rights(chess.BLACK)) << 3
    )
    ep_square = NO_EP_SQUARE if board.ep_square is None else board.ep_square
    return squares, int(board.turn == chess.WHITE), castling, ep_square


def decode_boards(
    squares: torch.Tensor,
    turn: torch.Tensor,
    castling: torch.Tensor,
    ep_square: torch.Tensor,
) -> torch.Tensor:
    """Decode packed piece codes to the Maia2 18-plane board representation."""

    batch = squares.shape[0]
    device = squares.device
    codes = torch.arange(1, 13, device=device, dtype=squares.dtype)
    boards = torch.zeros((batch, 18, 64), device=device)
    boards[:, :12] = squares.unsqueeze(1).eq(codes.view(1, 12, 1))
    boards[:, 12] = turn.float().view(batch, 1)
    for bit in range(4):
        boards[:, 13 + bit] = ((castling >> bit) & 1).float().view(batch, 1)
    valid_ep = ep_square.ne(NO_EP_SQUARE)
    if valid_ep.any():
        rows = torch.arange(batch, device=device)[valid_ep]
        boards[rows, 17, ep_square[valid_ep].long()] = 1
    return boards.view(batch, 18, 8, 8)


def to_torch(
    rows: np.ndarray, device: str | torch.device, *, include_after: bool = False
) -> dict[str, torch.Tensor]:
    device = torch.device(device)

    def tensor(name: str) -> torch.Tensor:
        return torch.from_numpy(np.array(rows[name], copy=True)).to(device)

    result = {
        "boards": decode_boards(
            tensor("squares"),
            tensor("turn"),
            tensor("castling"),
            tensor("ep_square"),
        ),
        "labels": tensor("move_index").long(),
        "player_indices": tensor("player_index").long(),
        "position_indices": tensor("position_index").long(),
    }
    if include_after:
        result["after_boards"] = decode_boards(
            tensor("after_squares"),
            tensor("after_turn"),
            tensor("after_castling"),
            tensor("after_ep_square"),
        )
    return result


@dataclass(frozen=True)
class PackedShard:
    path: Path
    rows: int
    player_index: int


class PackedDataset:
    """Memory-mapped training cache with deterministic per-player sampling."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        with (self.root / "manifest.json").open(encoding="utf-8") as source:
            manifest = json.load(source)
        self.players = tuple(str(player) for player in manifest["players"])
        self.include_after = bool(manifest.get("include_after", False))
        self.dtype = packed_dtype(self.include_after)
        self._shards: dict[str, dict[str, PackedShard]] = {}
        self._ordered_shards: dict[str, tuple[PackedShard, ...]] = {}
        for split, split_info in manifest["splits"].items():
            ordered = tuple(
                PackedShard(
                    path=self.root / str(item["file"]),
                    rows=int(item["positions"]),
                    player_index=int(item["player_index"]),
                )
                for item in split_info["files"]
            )
            self._ordered_shards[split] = ordered
            self._shards[split] = {
                self.players[shard.player_index]: shard for shard in ordered
            }

    def player(self, split: str, player: str) -> np.memmap:
        shard = self._shards[split][player]
        return np.memmap(shard.path, mode="r", dtype=self.dtype, shape=(shard.rows,))

    def sample(
        self,
        players: Sequence[str],
        *,
        prefix: int,
        rows_per_player: int,
        seed: int,
        update: int,
        holdout_positions: int = 0,
    ) -> np.ndarray:
        if holdout_positions < 0:
            raise ValueError("holdout_positions must be nonnegative")
        batches: list[np.ndarray] = []
        for player in players:
            shard = self._shards["train"][player]
            # M is a cap: players with shorter histories use every available
            # position, as in the paper's 100k setting.
            available = min(prefix, shard.rows) - holdout_positions
            if available < 1:
                raise ValueError(f"No training positions before holdout for {player}")
            sample_size = min(rows_per_player, available)
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, shard.player_index, update])
            )
            if sample_size == available:
                indices = rng.permutation(available)
            else:
                indices = rng.choice(
                    available,
                    size=sample_size,
                    replace=False,
                    shuffle=True,
                )
            mmap = self.player("train", player)
            batches.append(np.array(mmap[indices], copy=True))
            del mmap
        return np.concatenate(batches)

    def global_sample(
        self,
        split: str,
        batch_size: int,
        *,
        seed: int,
        step: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> np.ndarray:
        """Sample a global batch uniformly, then return this DDP rank's slice."""

        if batch_size % world_size:
            raise ValueError("global batch must be divisible by world size")
        shards = self._ordered_shards[split]
        cumulative = np.cumsum([shard.rows for shard in shards], dtype=np.int64)
        rng = np.random.default_rng(np.random.SeedSequence([seed, step, 1777]))
        indices = rng.integers(0, int(cumulative[-1]), size=batch_size)
        local = batch_size // world_size
        indices = indices[rank * local : (rank + 1) * local]
        shard_indices = np.searchsorted(cumulative, indices, side="right")
        starts = np.concatenate((np.array([0]), cumulative[:-1]))
        result = np.empty(len(indices), dtype=self.dtype)
        for shard_index in np.unique(shard_indices):
            mask = shard_indices == shard_index
            shard = shards[int(shard_index)]
            mmap = np.memmap(
                shard.path, mode="r", dtype=self.dtype, shape=(shard.rows,)
            )
            result[mask] = mmap[indices[mask] - starts[shard_index]]
            del mmap
        return result

    def history(
        self,
        player: str,
        prefix: int,
        length: int = 400,
        *,
        holdout_positions: int = 0,
    ) -> np.ndarray:
        """Return complete non-overlapping PMN histories from a training prefix."""

        if not self.include_after:
            raise ValueError(
                "PMN histories require a cache built with include_after=True"
            )
        if holdout_positions < 0:
            raise ValueError("holdout_positions must be nonnegative")
        mmap = self.player("train", player)
        available = min(prefix, len(mmap)) - holdout_positions
        windows = available // length
        if windows < 1:
            del mmap
            raise ValueError(f"history must contain at least {length} positions")
        rows = np.array(mmap[: windows * length], copy=True)
        del mmap
        return rows.reshape(windows, length)


def build_cache(
    dataset_root: str | Path,
    output_root: str | Path,
    *,
    splits: Sequence[str] = ("train",),
    include_after: bool = False,
    workers: int = 1,
) -> None:
    """Convert released Parquet shards into the fast training format."""

    if workers < 1:
        raise ValueError("workers must be at least 1")
    dataset = Dataset(dataset_root)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    dtype = packed_dtype(include_after)
    manifest: dict[str, object] = {
        "players": list(dataset.players),
        "player_elos": dataset.player_elos,
        "include_after": include_after,
        "record_bytes": dtype.itemsize,
        "splits": {},
    }
    for split in splits:
        sources = dataset.split_files(split)
        tasks = [
            (
                str(sources[player]),
                str(output / split / f"{player}.bin"),
                player,
                player_index,
                include_after,
                str(output),
            )
            for player_index, player in enumerate(dataset.players)
            if player in sources
        ]
        if workers == 1:
            split_files = [_pack_shard(task) for task in tasks]
        else:
            with concurrent.futures.ProcessPoolExecutor(workers) as executor:
                split_files = list(executor.map(_pack_shard, tasks))
        manifest["splits"][split] = {"files": split_files}  # type: ignore[index]
    with (output / "manifest.json").open("w", encoding="utf-8") as destination:
        json.dump(manifest, destination, indent=2)
        destination.write("\n")


def _pack_shard(
    task: tuple[str, str, str, int, bool, str],
) -> dict[str, object]:
    source_name, destination_name, player, player_index, include_after, root = task
    source = pq.ParquetFile(source_name)
    destination = Path(destination_name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = np.memmap(
        destination,
        mode="w+",
        dtype=packed_dtype(include_after),
        shape=(source.metadata.num_rows,),
    )
    move_to_index = {move: index for index, move in enumerate(get_all_possible_moves())}
    offset = 0
    for batch in source.iter_batches(columns=["position_index", "fen", "move"]):
        values = batch.to_pydict()
        for local in range(batch.num_rows):
            row = rows[offset + local]
            board = chess.Board(values["fen"][local])
            row["squares"], row["turn"], row["castling"], row["ep_square"] = (
                _encode_board(board)
            )
            move = values["move"][local]
            row["move_index"] = move_to_index[move]
            row["player_index"] = player_index
            row["position_index"] = values["position_index"][local]
            if include_after:
                board.push_uci(move)
                (
                    row["after_squares"],
                    row["after_turn"],
                    row["after_castling"],
                    row["after_ep_square"],
                ) = _encode_board(board)
        offset += batch.num_rows
    rows.flush()
    del rows
    return {
        "player_id": player,
        "player_index": player_index,
        "positions": source.metadata.num_rows,
        "file": str(destination.relative_to(root)),
    }


__all__ = [
    "Dataset",
    "PackedDataset",
    "Position",
    "build_cache",
    "decode_boards",
    "packed_dtype",
    "to_torch",
]
