import json

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from maia4all.chess_utils import board_to_tensor, get_all_possible_moves
from maia4all.dataset import Dataset, PackedDataset, build_cache, to_torch


def test_parquet_to_packed_cache(tmp_path):
    player = "unseen_0000"
    source = tmp_path / "data"
    shard = source / "train" / f"{player}.parquet"
    shard.parent.mkdir(parents=True)
    board = chess.Board()
    rows = [
        {
            "player_id": player,
            "player_elo": 1500,
            "position_index": 0,
            "fen": board.fen(),
            "move": "e2e4",
        }
    ]
    pq.write_table(pa.Table.from_pylist(rows), shard)
    manifest = {
        "players": {player: 1500},
        "player_metadata": {player: {"elo": 1500}},
        "splits": {
            "train": {
                "files": [
                    {
                        "file": f"train/{player}.parquet",
                        "positions_per_player": {player: 1},
                    }
                ]
            }
        },
    }
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    dataset = Dataset(source)
    assert list(dataset.iter_player("train", player))[0].move == "e2e4"
    cache_root = tmp_path / "cache"
    build_cache(source, cache_root, include_after=True, workers=2)
    cache = PackedDataset(cache_root)
    packed = cache.player("train", player)
    batch = to_torch(packed, "cpu", include_after=True)

    assert cache.players == (player,)
    assert cache.include_after
    assert torch.equal(batch["boards"][0], board_to_tensor(board))
    board.push_uci("e2e4")
    assert torch.equal(batch["after_boards"][0], board_to_tensor(board))
    assert batch["labels"].item() == get_all_possible_moves().index("e2e4")


def test_sampling_is_deterministic_and_uses_shorter_history(tmp_path):
    cache_root = tmp_path / "cache"
    (cache_root / "train").mkdir(parents=True)
    manifest = {
        "players": ["p0"],
        "include_after": False,
        "splits": {
            "train": {
                "files": [
                    {
                        "player_id": "p0",
                        "player_index": 0,
                        "positions": 3,
                        "file": "train/p0.bin",
                    }
                ]
            }
        },
    }
    from maia4all.dataset import packed_dtype

    rows = np.zeros(3, dtype=packed_dtype())
    rows["position_index"] = [0, 1, 2]
    rows.tofile(cache_root / "train" / "p0.bin")
    (cache_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cache = PackedDataset(cache_root)
    first = cache.sample(
        ["p0"], prefix=100_000, rows_per_player=4_096, seed=42, update=0
    )
    second = cache.sample(
        ["p0"], prefix=100_000, rows_per_player=4_096, seed=42, update=0
    )
    assert len(first) == 3
    assert np.array_equal(first, second)


def test_release_manifest_player_mapping(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    manifest = {
        "players": {"p0": 1450},
        "splits": {
            "test": {
                "files": [
                    {
                        "file": "test/p0.parquet",
                        "positions_per_player": {"p0": 2048},
                    }
                ]
            }
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dataset = Dataset(root)
    assert dataset.players == ("p0",)
    assert dataset.player_elos == {"p0": 1450}
    assert dataset.split_files("test") == {"p0": root / "test/p0.parquet"}


def test_holdout_uses_each_players_actual_capped_history(tmp_path):
    from maia4all.dataset import packed_dtype

    (tmp_path / "train").mkdir()
    files = []
    for index, count in enumerate((900, 1200)):
        player = f"p{index}"
        rows = np.zeros(count, dtype=packed_dtype(True))
        rows["position_index"] = np.arange(count)
        rows["player_index"] = index
        rows.tofile(tmp_path / "train" / f"{player}.bin")
        files.append(
            {
                "player_id": player,
                "player_index": index,
                "positions": count,
                "file": f"train/{player}.bin",
            }
        )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "players": ["p0", "p1"],
                "include_after": True,
                "splits": {"train": {"files": files}},
            }
        )
    )
    cache = PackedDataset(tmp_path)
    for player, end in (("p0", 500), ("p1", 600)):
        sampled = cache.sample(
            [player],
            prefix=1000,
            holdout_positions=400,
            rows_per_player=4096,
            seed=42,
            update=0,
        )
        assert np.array_equal(np.sort(sampled["position_index"]), np.arange(end))
        histories = cache.history(player, prefix=1000, holdout_positions=400)
        assert histories.shape == (1, 400)
        assert histories["position_index"].max() < end
    # For a history longer than the cap, the previous prefix-minus-holdout
    # sampling remains exactly identical, including the RNG order.
    expected = cache.sample(["p1"], prefix=600, rows_per_player=64, seed=42, update=2)
    actual = cache.sample(
        ["p1"],
        prefix=1000,
        holdout_positions=400,
        rows_per_player=64,
        seed=42,
        update=2,
    )
    assert np.array_equal(actual, expected)
