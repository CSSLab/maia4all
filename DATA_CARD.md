# Maia4All Data Card

The chess dataset is built from 2023 rated blitz games in the
[Lichess open database](https://database.lichess.org/). It supports all four
methods in Tables 1 and 2 (`Maia2`, `Maia2-Strength`, `Maia4All-Strength`, and
`Maia4All-Prototype`); it does not include the paper's LLM case study.

The packaged cohorts are hosted at
[`lilvjosephtang/maia4all`](https://huggingface.co/datasets/lilvjosephtang/maia4all)
as `data/unseen.tar.zst` (190 MB) and `data/prototype.tar.zst` (1.84 GB).

## Cohorts

- **Prototype (`data/prototype/`):** 1,100 players, 100 from each of 11 rating
  bins (`<1100`, 100-point bins from `1100–1199` through `1900–1999`, `>=2000`).
  The first 10 players in each bin form a 110-player evaluation subset used for
  direct enrichment evaluation and PMN validation (no per-player adaptation).
- **Unseen (`data/unseen/`):** a disjoint cohort of 110 players, 10 per rating
  bin. Tables 1 and 2 are evaluated exclusively on this cohort.

| Cohort | Split | Players | Positions | Per player |
| --- | --- | ---: | ---: | --- |
| unseen | train | 110 | 10,800,591 | at most 100,000 |
| unseen | test | 110 | 225,280 | exactly 2,048 |
| prototype | train | 1,100 | 109,910,422 | at most 100,000 |
| prototype | validation | 110 | 225,280 | exactly 2,048 |
| prototype | test | 110 | 225,280 | exactly 2,048 |

## Preprocessing and format

Games are ordered chronologically. We discard the first 10 plies, positions
after ply 300, games missing clock information through ply 300, and positions
where either player has fewer than 30 seconds remaining. Black-to-move boards
and moves are mirrored so every stored FEN has White to move.

- **Unseen cohort:** the final 2,048 eligible positions form the `test` split;
  earlier positions form `train` (capped at 100,000).
- **Prototype cohort:** the final 4,096 eligible positions are held out from
  `train`; for the 110 evaluation prototypes, the first 2,048 form `validation`
  and the last 2,048 form `test`.

Each player/split is stored as one Zstandard-compressed Parquet file indexed by
`manifest.json`. The training and evaluation code reads five core columns:

- `player_id`: stable pseudonym (e.g., `unseen_0000`, `prototype_0000`)
- `player_elo`: player's rating used for strength initialization
- `position_index`: chronological index within the player's history
- `fen`: mirrored board position (White to move)
- `move`: target move in UCI notation

The Parquet files also retain game-context columns (`active_elo`,
`opponent_elo`, `ply`, `clock_seconds`, `opponent_clock_seconds`) and empty
(`null`) placeholder columns `game_id` and `played_at`. The optional binary
`.bin` cache built by `scripts/prepare_data.py` stores the same boards as
compact piece codes to avoid repeated FEN parsing during training.

## Privacy

Player IDs are pseudonyms, not anonymization. Although usernames, game IDs, and
timestamps are stripped, long sequences of chess positions can still be matched
back to public Lichess games. Treat the dataset as pseudonymized behavioral
data.
