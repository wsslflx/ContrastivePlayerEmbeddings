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
make train          # train the event Transformer (best checkpoint selected on val)
make evaluate       # score the best checkpoint on val + test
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

## Model results (test split, outfield players)

Event Transformer (4 layers, d=128, attention pooling) trained with SupCon on player-match
event sequences, with team-aware batches (8 teams × 8 players × 2 matches). Variants were
compared on val (`scripts/m2_sweep.sh`). The winner uses no augmentation and retrieves with the
64-d projection-head output. Mean ± std over 3 seeds (`scripts/m2_final.sh`). The baseline row
is the strongest baseline variant (per-90).

| method | match top-1 | match MRR | window top-1 | teammates match top-1 | teammates match MRR | position probe | team probe | league probe | same-team NN |
|---|---|---|---|---|---|---|---|---|---|
| baseline (per-90) | 0.085 | 0.167 | 0.192 | 0.568 | 0.718 | 0.796 | 0.105 | 0.403 | 0.033 |
| model (m2-final) | **0.149 ± 0.003** | **0.256 ± 0.004** | **0.289 ± 0.006** | **0.716 ± 0.008** | **0.834 ± 0.005** | **0.844 ± 0.003** | **0.079 ± 0.006** | 0.418 ± 0.017 | **0.024 ± 0.001** |

Team and league probes and same-team NN should be *low*: a lower value means the embedding
carries less club/league identity. The pre-head 128-d vector has a higher league probe
(≈ 0.52), which is why retrieval uses the post-head vector. Goalkeepers are scored separately
(match top-1 0.161 ± 0.021 vs. 0.089 for the baseline).

## Data source and licence

Data provided by [StatsBomb](https://github.com/statsbomb/open-data) under the
[StatsBomb Public Data User Agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
Data and analysis are for non-commercial research use. The data itself must not be
redistributed (it is not in this repository), and any published analysis must credit
StatsBomb with their logo.
