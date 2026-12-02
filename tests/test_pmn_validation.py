from types import SimpleNamespace

import numpy as np
import torch

from maia4all.dataset import packed_dtype
from maia4all.matching import evaluate_pmn


class IdentityNetwork(torch.nn.Module):
    config = SimpleNamespace(history_length=400)

    def forward(self, before, after):
        identities = torch.where(before[:, 0, 12, 0, 0] > 0.5, 5, 9)
        logits = torch.full((len(before), 1100), -20.0)
        logits[torch.arange(len(before)), identities] = 20.0
        return logits


def test_pmn_validation_preserves_global_identity_and_training_mode():
    rows = np.zeros(800, dtype=packed_dtype(include_after=True))
    rows[:400]["turn"] = 1
    rows[:400]["player_index"] = 5
    rows[400:]["player_index"] = 9
    network = IdentityNetwork().train()
    result = evaluate_pmn(network, rows, torch.device("cpu"))
    assert result == {"nll": 0.0, "correct": 2, "histories": 2}
    assert network.training
    network.eval()
    reordered = np.concatenate([rows[400:], rows[:400]])
    assert evaluate_pmn(network, reordered, torch.device("cpu")) == result
    assert not network.training


def test_pmn_validation_rejects_mixed_player_history():
    rows = np.zeros(400, dtype=packed_dtype(include_after=True))
    rows[1]["player_index"] = 9
    try:
        evaluate_pmn(IdentityNetwork(), rows, torch.device("cpu"))
    except ValueError as error:
        assert "mixes prototype identities" in str(error)
    else:
        raise AssertionError("Mixed-player history was accepted")
