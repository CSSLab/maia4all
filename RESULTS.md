# Measured Results and Paper Comparison

Running `configs/paper.json` with the released checkpoints reproduces
`results/`. All four methods are evaluated on the same 110 unseen players,
2,048 test positions per player (225,280 total), using the first capped `M`
training positions.

**Maia4All-Prototype exceeds the paper's accuracy and perplexity in every
Table 1 column and Table 2 overall.** Under the paper's stated body Elo
thresholds, the Master subgroup and Prototype's overall margin over Strength
remain below the paper. This release is a validation-selected extension rather
than an exact replay of the paper's training procedure.

## Table 1

Move prediction accuracy / perplexity on 110 unseen players across history sizes `M`.

| Method | M=20,000 | M=8,000 | M=2,000 | M=800 |
| --- | ---: | ---: | ---: | ---: |
| Maia2 | 0.5220 / 4.4040 | 0.5220 / 4.4040 | 0.5220 / 4.4040 | 0.5220 / 4.4040 |
| Maia2-Strength | 0.5269 / 4.3035 | 0.5266 / 4.3082 | 0.5254 / 4.3296 | 0.5241 / 4.3540 |
| Maia4All-Strength | 0.5383 / 4.1423 | 0.5370 / 4.1662 | 0.5327 / 4.2416 | 0.5285 / 4.2997 |
| Maia4All-Prototype | 0.5419 / 4.0926 | 0.5406 / 4.1050 | 0.5379 / 4.1513 | 0.5349 / 4.1937 |

## Table 2

Move prediction accuracy / perplexity at `M=100,000` by player strength
(Skilled `<1600`, Advanced `1600–1999`, Master `>=2000`).

| Method | Skilled | Advanced | Master | Overall |
| --- | ---: | ---: | ---: | ---: |
| Maia2 | 0.5091 / 4.6306 | 0.5380 / 4.1026 | 0.5358 / 4.2506 | 0.5220 / 4.4040 |
| Maia2-Strength | 0.5163 / 4.5009 | 0.5427 / 4.0199 | 0.5403 / 4.1078 | 0.5281 / 4.2903 |
| Maia4All-Strength | 0.5313 / 4.2649 | 0.5551 / 3.8657 | 0.5508 / 3.9871 | 0.5417 / 4.0945 |
| Maia4All-Prototype | 0.5328 / 4.2332 | 0.5593 / 3.8252 | 0.5532 / 3.9342 | 0.5443 / 4.0577 |

## Comparison with the paper's Prototype row

| Evaluation | Measured accuracy / PPL | Paper accuracy / PPL |
| --- | ---: | ---: |
| M=20,000 | 0.5419 / 4.0926 | 0.5365 / 4.2295 |
| M=8,000 | 0.5406 / 4.1050 | 0.5348 / 4.2431 |
| M=2,000 | 0.5379 / 4.1513 | 0.5334 / 4.2669 |
| M=800 | 0.5349 / 4.1937 | 0.5322 / 4.2988 |
| Skilled, M=100,000 | 0.5328 / 4.2332 | 0.5261 / 4.4018 |
| Advanced, M=100,000 | 0.5593 / 3.8252 | 0.5408 / 4.1048 |
| Master, M=100,000 | 0.5532 / 3.9342 | 0.5554 / 3.9219 |
| Overall, M=100,000 | 0.5443 / 4.0577 | 0.5381 / 4.1899 |

Prototype's overall accuracy advantage over Strength is **+0.26 percentage
points** (versus +0.45 pp in the paper), while its Table 1 advantage is
consistent across all four low-data regimes (`+0.36` to `+0.64` pp). Two
factors affect direct cell-by-cell comparisons:

1. **Stronger base Maia2 checkpoint:** the released 2022-10 Maia2 baseline
   scores `0.5220 / 4.4040` overall versus `0.5146 / 4.5316` in the paper.
2. **Table 2 subgroup definitions:** the paper's stated Elo thresholds
   (`<1600` / `1600–1999` / `>=2000`) split the 110 unseen players into
   60 / 40 / 10, whereas historical evaluation scripts used ordered 50 / 30 / 30
   slices (`<1500` / `1500–1799` / `>=1800`). Under that 50 / 30 / 30 split,
   our released `Maia4All-Prototype` scores `0.5309 / 4.2753` (Skilled),
   `0.5475 / 3.9776` (Advanced), and `0.5634 / 3.7751` (Master).

## Released model summary

- **Enrichment:** refined for 10,000 steps from `checkpoints/enrichment_parent.pt`
  (prototype validation CE `1.4049`).
- **PMN:** trained for 22,000 steps with `HistoryNorm`, selecting step 21,000
  by prototype validation identity CE (`1.0072`, 88/110 correct).
- **Prototype adaptation extensions:** initialization anchoring at `M ∈ {800, 2000}`
  and frozen Maia2 probability mixing at all `M`.

Full adaptation settings are in [`configs/paper.json`](configs/paper.json),
per-player metrics are in `results/evaluation.json`, and rebuilding commands
are in [TRAINING.md](TRAINING.md).
