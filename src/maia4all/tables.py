"""Build the paper's Table 1 and Table 2 from per-player test metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence


METHODS = ("Maia2", "Maia2-Strength", "Maia4All-Strength", "Maia4All-Prototype")
TABLE1_PREFIXES = (20_000, 8_000, 2_000, 800)
TABLE2_PREFIX = 100_000
GROUPS = ("skilled", "advanced", "master", "overall")


def _metrics(
    per_player: Mapping[str, Mapping[str, object]], players: Sequence[str]
) -> dict[str, float]:
    """Macro-average player metrics, rounding only the reported result."""

    accuracy = sum(float(per_player[p]["accuracy"]) for p in players)
    perplexity = sum(float(per_player[p]["perplexity"]) for p in players)
    return {
        "accuracy": round(accuracy / len(players), 4),
        "perplexity": round(perplexity / len(players), 4),
    }


def _result(
    evaluation: Mapping[str, object], method: str, prefix: int | None
) -> Mapping[str, Mapping[str, object]]:
    label = "Maia2" if method == "Maia2" else f"{method}@{prefix}"
    result = evaluation["results"][label]  # type: ignore[index]
    return result["per_player"]  # type: ignore[index,return-value]


def _table2(
    evaluation: Mapping[str, object], group_players: Mapping[str, Sequence[str]]
) -> dict[str, object]:
    rows: dict[str, dict[str, dict[str, float]]] = {}
    for method in METHODS:
        per_player = _result(
            evaluation, method, None if method == "Maia2" else TABLE2_PREFIX
        )
        rows[method] = {
            group: _metrics(per_player, group_players[group]) for group in GROUPS
        }
    return {
        "groups": list(GROUPS),
        "group_sizes": {group: len(group_players[group]) for group in GROUPS},
        "rows": rows,
    }


def build_tables(evaluation: Mapping[str, object]) -> dict[str, object]:
    players = [str(player) for player in evaluation["players"]]  # type: ignore[index]
    if len(players) != 110:
        raise ValueError(
            f"The paper tables require 110 unseen players, found {len(players)}"
        )

    table1: dict[str, list[dict[str, float]]] = {}
    for method in METHODS:
        table1[method] = [
            _metrics(
                _result(evaluation, method, None if method == "Maia2" else prefix),
                players,
            )
            for prefix in TABLE1_PREFIXES
        ]

    baseline = _result(evaluation, "Maia2", None)
    elo_groups: dict[str, list[str]] = {
        "skilled": [],
        "advanced": [],
        "master": [],
        "overall": players,
    }
    for player in players:
        elo = int(baseline[player]["elo"])
        if elo < 1600:
            elo_groups["skilled"].append(player)
        elif elo < 2000:
            elo_groups["advanced"].append(player)
        else:
            elo_groups["master"].append(player)
    if any(not elo_groups[group] for group in GROUPS):
        raise ValueError("Every Table 2 Elo group must contain at least one player")
    return {
        "table1": {"prefixes": list(TABLE1_PREFIXES), "rows": table1},
        "table2": _table2(evaluation, elo_groups),
    }


def _cell(metric: Mapping[str, float]) -> str:
    return f"{metric['accuracy']:.4f} / {metric['perplexity']:.4f}"


def _render_table2(
    title: str, description: str, table: Mapping[str, object]
) -> list[str]:
    groups = table["groups"]  # type: ignore[index]
    rows = table["rows"]  # type: ignore[index]
    lines = [
        title,
        "",
        description,
        "",
        "| Method | " + " | ".join(group.title() for group in groups) + " |",
        "| --- | " + " | ".join("---:" for _ in groups) + " |",
    ]
    for method in METHODS:
        lines.append(
            f"| {method} | "
            + " | ".join(_cell(rows[method][group]) for group in groups)
            + " |"
        )
    return lines


def render_markdown(tables: Mapping[str, object]) -> str:
    table1 = tables["table1"]  # type: ignore[index]
    prefixes = table1["prefixes"]  # type: ignore[index]
    rows1 = table1["rows"]  # type: ignore[index]
    lines = [
        "# Table 1",
        "",
        "Accuracy / Perplexity on 110 unseen players.",
        "",
        "| Method | " + " | ".join(f"M={prefix:,}" for prefix in prefixes) + " |",
        "| --- | " + " | ".join("---:" for _ in prefixes) + " |",
    ]
    for method in METHODS:
        lines.append(
            f"| {method} | "
            + " | ".join(_cell(metric) for metric in rows1[method])
            + " |"
        )

    lines += [""] + _render_table2(
        "# Table 2",
        "Accuracy / Perplexity at M=100,000. "
        "Skilled <1600, Advanced 1600–1999, Master >=2000.",
        tables["table2"],  # type: ignore[arg-type]
    )
    return "\n".join(lines) + "\n"


def write_tables(
    evaluation_path: str | Path, output_dir: str | Path
) -> dict[str, object]:
    with Path(evaluation_path).open(encoding="utf-8") as source:
        evaluation = json.load(source)
    tables = build_tables(evaluation)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "tables.json").open("w", encoding="utf-8") as destination:
        json.dump(tables, destination, indent=2)
        destination.write("\n")
    (output / "tables.md").write_text(render_markdown(tables), encoding="utf-8")
    return tables


__all__ = ["build_tables", "render_markdown", "write_tables"]
