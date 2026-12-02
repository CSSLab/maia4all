"""Tests for run configuration matching and per-(method, M) training overrides."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


_REPRODUCE = runpy.run_path(str(Path(__file__).parents[1] / "scripts/reproduce.py"))
_check_run_config = _REPRODUCE["_check_run_config"]
_train_worker = _REPRODUCE["_train_worker"]


def test_optimizer_overrides_keep_other_methods_unchanged(tmp_path):
    calls = []
    config = {
        "output_dir": str(tmp_path),
        "data": {"unseen": "unused", "unseen_train_cache": "unused"},
        "checkpoints": {
            "maia2": "base.pt",
            "enrichment": "enrichment.pt",
            "prototype_initializations": {"800": "init.pt"},
        },
        "training": {
            "learning_rate": 0.01,
            "overrides": {
                "Maia4All-Strength": {
                    "800": {"learning_rate": 0.03, "weight_decay": 0.011}
                },
                "Maia4All-Prototype": {
                    "800": {
                        "learning_rate": 0.003,
                        "weight_decay": 0.011,
                        "anchor_weight": 0.01,
                    }
                },
            },
        },
    }
    methods = ["Maia2-Strength", "Maia4All-Strength", "Maia4All-Prototype"]
    with (
        patch.dict(
            _train_worker.__globals__,
            {
                "Dataset": lambda _: SimpleNamespace(players=("unseen_0000",)),
                "train_one": lambda **kwargs: calls.append(kwargs),
            },
        ),
        patch.dict("os.environ"),
    ):
        _train_worker("0", [(method, 800) for method in methods], config, False)
    assert [call["method"] for call in calls] == methods
    assert [call["learning_rate"] for call in calls] == [0.01, 0.03, 0.003]
    assert [call["weight_decay"] for call in calls] == [0.0, 0.011, 0.011]
    assert [call["anchor_weight"] for call in calls] == [0.0, 0.0, 0.01]


def test_reuse_rejects_changed_configuration(tmp_path):
    config = {"output_dir": str(tmp_path), "training": {"updates": 10}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert _check_run_config(config) == tmp_path / "config.json"
    changed = {**config, "training": {"updates": 100}}
    try:
        _check_run_config(changed)
    except ValueError as error:
        assert "different run configuration" in str(error)
    else:
        raise AssertionError("Changed update budget silently reused old banks")
    assert _check_run_config(changed, overwrite=True) == tmp_path / "config.json"
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == config


def test_reuse_rejects_unrecorded_banks(tmp_path):
    config = {"output_dir": str(tmp_path)}
    assert _check_run_config(config) == tmp_path / "config.json"
    folder = tmp_path / "embeddings"
    folder.mkdir()
    (folder / "maia4all_strength_m800.pt").touch()
    try:
        _check_run_config(config)
    except ValueError as error:
        assert "no saved run config" in str(error)
    else:
        raise AssertionError("Banks without run settings were silently reused")
    assert _check_run_config(config, overwrite=True) == tmp_path / "config.json"
