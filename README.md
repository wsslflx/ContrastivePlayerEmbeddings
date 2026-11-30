# ContrastivePlayerEmbeddings

Learn one embedding vector per player from StatsBomb event data using contrastive learning,
so that players with similar playing styles end up close together ("find players who play
like X").

Data: StatsBomb Open Data, 2023/24 women's leagues (WSL, Serie A Women, Frauen-Bundesliga,
Liga F) and NWSL 2023. That is 771 matches, event data only (none of these seasons has 360
freeze frames).

## Quickstart

```bash
make setup          # uv sync + git hooks
make data           # download raw JSON (cached), build Parquet tables + features
make baseline       # fit + evaluate the aggregated-stats baseline
make viz            # interactive map of the embedding spaces -> outputs/viz/player_space.html
make test           # fast test suite (what CI runs)
make train          # training (synthetic data until milestone 2)
```

Optional: `wandb login`, or set `WANDB_MODE=offline|disabled` (see `.env.example`).

## Processed tables (`data/processed/`)

| table            | grain                          | notes                                        |
|------------------|--------------------------------|----------------------------------------------|
| `matches`        | match                          | competition, season, teams, score, date      |
| `events`         | event                          | nested fields flattened (`pass_end_location_x`, `shot_statsbomb_xg`, ...) |
| `appearances`    | match × player × position spell| elapsed start/end seconds, minutes           |
| `player_matches` | match × player                 | minutes, main position, started              |
| `players`        | player (`player_id`)           | name, minutes, main position/team/league     |

Feature stage (`data/processed/features/`): chronological per-league split (70/15/15 % of
matches), cleaned player events, event tokens (`tokens.safetensors` + `token_index.parquet`,
7 categorical fields + 22 continuous features per event) and `player_metadata.parquet`
(position group, preferred foot from pass body parts, set-piece taking, `birth_date` hook).

StatsBomb locations are already given from the acting team's perspective (attacking left to
right on a 120×80 pitch).

## Evaluation protocol

- **Gallery**: one profile per player from *train* matches (players with ≥ 450 train minutes).
- **Queries**: held-out (val/test) player-matches with ≥ 30 min and ≥ 20 events (`match`),
  and each player's held-out matches pooled (`window`).
- **Re-ID**: rank of the true player among all gallery players and among **teammates only**.
  Team identity can't help in the teammates-only setting, so it is the more honest style metric.
- **Probes / neighbours**: logistic-regression probes for position group, team and league;
  share of 10 nearest neighbours from the same team/league vs. random.

## Baseline results (test split, outfield players)

Aggregated style stats (104 features: passing/carrying/shooting shares, defensive mix,
possession-adjusted volumes, 6×4 touch and defensive heatmaps) → standardise → PCA(32).
Gallery: 972 players.

| variant | match top-1 | match MRR | window top-1 | teammates match top-1 | position probe | team probe | same-team NN |
|---|---|---|---|---|---|---|---|
| shares, side-aware (default) | 0.077 | 0.157 | 0.176 | 0.557 | 0.797 | 0.091 | 0.030 |
| shares, side-agnostic | 0.072 | 0.143 | 0.168 | 0.511 | 0.796 | 0.115 | 0.045 |
| per-90, side-aware | 0.085 | 0.167 | 0.192 | 0.568 | 0.796 | 0.105 | 0.033 |
| chance / majority | 0.001 | | 0.001 | 0.063 | 0.215 | 0.020 | 0.015 |

## Data source and licence

Data provided by [StatsBomb](https://github.com/statsbomb/open-data) under the
[StatsBomb Public Data User Agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
Data and analysis are for non-commercial research use. The data itself must not be
redistributed (it is not in this repository), and any published analysis must credit
StatsBomb with their logo.
