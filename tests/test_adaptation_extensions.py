"""Population probability mixing and per-player initialization anchoring."""

from unittest.mock import patch

import torch
import torch.nn.functional as F

from maia4all.adapt import adapt_embeddings
from maia4all.evaluate import _masked, mix_population_logits


def test_population_mix_preserves_endpoints_and_masks_after_mixing():
    personal = torch.tensor([[2.0, 0.0, 5.0]])
    population = torch.tensor([[0.0, 3.0, -2.0]])
    assert mix_population_logits(personal, population, 0) is personal
    assert mix_population_logits(personal, population, 1) is population
    expected = 0.75 * personal.softmax(-1) + 0.25 * population.softmax(-1)
    actual = mix_population_logits(personal, population, 0.25)
    assert torch.allclose(actual.exp(), expected)
    legal = torch.tensor([[True, True, False]])
    expected[:, 2] = 0
    expected /= expected.sum(-1, keepdim=True)
    assert torch.allclose(_masked(actual, legal).softmax(-1), expected)
    for weight in (-0.1, 1.1, float("nan"), float("inf")):
        try:
            mix_population_logits(personal, population, weight)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid probability weight accepted")


def test_anchor_matches_per_player_objective_independent_of_batch_groups():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.player_embedding = torch.nn.Embedding.from_pretrained(
                torch.tensor([[0.2, -0.3], [-0.1, 0.4]]), freeze=False
            )

        def forward(self, boards, ids):
            return self.player_embedding(ids)

    class Cache:
        def sample(self, players, **kwargs):
            ids = torch.tensor(players)
            return {"boards": ids, "player_indices": ids, "labels": 1 - ids}

    reference = Policy()
    initial = reference.player_embedding.weight.detach().clone()
    optimizer = torch.optim.Adam(reference.parameters(), lr=0.1)
    ids = torch.tensor([0, 1])
    for _ in range(5):
        optimizer.zero_grad()
        loss = F.cross_entropy(reference(ids, ids), 1 - ids, reduction="sum")
        loss += 0.5 * (reference.player_embedding.weight - initial).square().sum()
        loss.backward()
        optimizer.step()
    for group_size in (1, 2):
        policy = Policy()
        with patch("maia4all.adapt.to_torch", side_effect=lambda rows, device: rows):
            adapt_embeddings(
                policy,
                Cache(),
                [0, 1],
                prefix=800,
                updates=5,
                learning_rate=0.1,
                anchor_weight=0.5,
                rows_per_player=1,
                max_batch_positions=group_size,
                progress_every=0,
            )
        assert torch.allclose(
            policy.player_embedding.weight, reference.player_embedding.weight, atol=1e-7
        )
