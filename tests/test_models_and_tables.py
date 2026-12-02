from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch

from maia4all.chess_utils import create_elo_dict
from maia4all.model import ModelConfig, MAIA2Model
from maia4all.matching import (
    PMNConfig,
    PrototypeMatchingNetwork,
)

from maia4all.personalization import (
    initialize_personal_embeddings_from_prototypes,
    initialize_personal_embeddings_from_strength,
)
from maia4all.tables import build_tables, render_markdown


def test_enriched_strength_initializes_from_original_population_embeddings():
    from maia4all.adapt import make_policy

    config = ModelConfig(
        dim_cnn=4,
        num_blocks_cnn=1,
        vit_length=2,
        dim_vit=16,
        num_blocks_vit=1,
        elo_dim=4,
    )
    base = MAIA2Model(8, create_elo_dict(), config)
    enriched = deepcopy(base)
    with torch.no_grad():
        enriched.elo_embedding.weight.add_(10)
    data = SimpleNamespace(players=("p0",), player_elos={"p0": 1050})
    with (
        patch("maia4all.adapt.load_maia2", return_value=base),
        patch(
            "maia4all.adapt.load_enrichment",
            return_value=SimpleNamespace(backbone=enriched),
        ),
    ):
        policy = make_policy(
            "Maia4All-Strength",
            800,
            dataset=data,
            base_checkpoint="base.pt",
            enrichment_checkpoint="enriched.pt",
            prototype_initialization=None,
            device="cpu",
        )
    assert policy.backbone is enriched
    assert torch.equal(policy.player_embedding.weight, base.elo_embedding.weight[:1])
    assert not torch.equal(
        policy.player_embedding.weight, enriched.elo_embedding.weight[:1]
    )


def test_pmn_normalizes_each_history_independently_with_no_running_statistics():
    backbone = MAIA2Model(
        8,
        create_elo_dict(),
        ModelConfig(
            dim_cnn=4,
            num_blocks_cnn=1,
            vit_length=2,
            dim_vit=16,
            num_blocks_vit=1,
            elo_dim=4,
        ),
    )
    reference_cnn = deepcopy(backbone.chess_cnn).eval()
    for module in reference_cnn.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.train()
    model = PrototypeMatchingNetwork(
        backbone,
        PMNConfig(
            history_length=2,
            width=16,
            layers=1,
            heads=2,
            head_dim=8,
            prototypes=3,
        ),
    )
    model.eval()
    before, after = torch.randn(2, 2, 18, 8, 8), torch.randn(2, 2, 18, 8, 8)
    with torch.inference_mode():
        expected = []
        for index in range(2):
            a = reference_cnn(before[index]).reshape(1, 2, -1)
            b = reference_cnn(after[index]).reshape(1, 2, -1)
            inputs = torch.relu(model.fc_concat(torch.cat((a, b), dim=-1)))
            inputs = inputs + model.pos_embedding
            expected.append(model.mlp(model.emb_matching_transformer(inputs).mean(1)))
        actual = model(before, after)
        assert torch.allclose(actual, torch.cat(expected), atol=1e-5)
        assert torch.equal(actual, model(before, after))
        # Adding other histories must not change this history's prediction.
        assert torch.allclose(actual[:1], model(before[:1], after[:1]), atol=1e-5)
    assert all(not module.training for module in model.modules())
    assert not any("running_" in name for name in model.cnn.state_dict())


def test_strength_initialization_selects_elo_rows():
    strengths = torch.arange(33, dtype=torch.float32).reshape(11, 3)
    result = initialize_personal_embeddings_from_strength(
        strengths, torch.tensor([2, 0, 10])
    )
    assert torch.equal(result, strengths[[2, 0, 10]])
    assert result.data_ptr() != strengths.data_ptr()


def test_prototype_initialization_is_top_k_softmax_mixture():
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    prototypes = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
    result = initialize_personal_embeddings_from_prototypes(logits, prototypes, top_k=2)
    expected_weights = torch.softmax(torch.tensor([3.0, 2.0]), dim=0)
    expected = expected_weights[0] * prototypes[1] + expected_weights[1] * prototypes[2]
    assert torch.allclose(result.embeddings[0], expected)
    assert result.prototype_indices.tolist() == [[1, 2]]


def test_table_builder_uses_110_unseen_players_and_fixed_matrix():
    players = [f"p{i:03d}" for i in range(110)]
    results = {}
    methods = (
        "Maia2-Strength",
        "Maia4All-Strength",
        "Maia4All-Prototype",
    )

    def per_player(offset):
        return {
            player: {
                "elo": 1500 if index < 60 else 1800 if index < 100 else 2100,
                "accuracy": 0.4 + offset + index / 10_000,
                "perplexity": 5.0 - offset - index / 1_000,
            }
            for index, player in enumerate(players)
        }

    results["Maia2"] = {"per_player": per_player(0.0)}
    for method_index, method in enumerate(methods, start=1):
        for prefix in (800, 2_000, 8_000, 20_000, 100_000):
            results[f"{method}@{prefix}"] = {
                "per_player": per_player(method_index / 100 + prefix / 10_000_000)
            }
    tables = build_tables({"players": players, "results": results})
    assert tables["table1"]["prefixes"] == [20_000, 8_000, 2_000, 800]
    assert list(tables["table2"]["rows"]["Maia2"]) == [
        "skilled",
        "advanced",
        "master",
        "overall",
    ]
    assert tables["table2"]["group_sizes"] == {
        "skilled": 60,
        "advanced": 40,
        "master": 10,
        "overall": 110,
    }
    markdown = render_markdown(tables)
    assert "# Table 1" in markdown
    assert "Maia4All-Prototype" in markdown
