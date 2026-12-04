# ContrastivePlayerEmbeddings

Learn one embedding vector per player from StatsBomb event data using contrastive learning,
so that players with similar playing styles end up close together ("find players who play
like X").

Data: StatsBomb Open Data, 2023/24 women's leagues (WSL, Serie A Women, Frauen-Bundesliga,
Liga F) and NWSL 2023. That is 771 matches, event data only (none of these seasons has 360
freeze frames).

[![Open the interactive player map](https://img.shields.io/badge/%E2%96%B6%20Open-the%20interactive%20player%20map-2a78d6?style=for-the-badge)](https://wsslflx.github.io/ContrastivePlayerEmbeddings/)

[![Player map: Alexia Putellas and her ten most similar players](imgs/player-map.png)](https://wsslflx.github.io/ContrastivePlayerEmbeddings/#player=10143&tab=nn)

The map runs in the browser with nothing to install: search a player, see her ten most similar
players in each embedding, her season stats with percentiles and touch map, and compare her
with any neighbour.

<img src="imgs/statsbomb-logo.png" alt="StatsBomb" height="28"> Data: StatsBomb Open Data (see
[licence](#data-source-and-licence)).

## Quickstart

```bash
make setup          # uv sync + git hooks
make data           # download raw JSON (cached), build Parquet tables + features
make baseline       # fit + evaluate the aggregated-stats baseline
make viz            # interactive map (neighbours + season stats per player) -> outputs/viz/player_space.html
make test           # fast test suite (what CI runs)
make train          # train the event Transformer (best checkpoint selected on val)
make evaluate       # score the best checkpoint on val + test
make export         # player index + Parquet export -> outputs/export/
uv run wpe similar "Aitana Bonmatí" -k 10 --league WSL --exclude-same-team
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

## M3: league invariance (cross-competition test)

**Cross-competition re-ID.** Club profiles form the gallery. The queries are the same players'
matches for their national team at the Women's World Cup 2023 (205 gallery players) and Euro
2025 (141), with different teammates, tactics, opponents and competition. These tournaments
are test data only: they use the club vocabulary and are never trained on (`make
xcomp-prepare`, `make xcomp`). The *squad* scope ranks only among compatriots, so league
identity can't help. Variants were selected on val + WWC 2023; Euro 2025 is the held-out test.

| outfield, MRR | baseline (per-90) | model (m2-final, 3 seeds) |
|---|---|---|
| national-team match, all players | 0.095 | **0.168 ± 0.004** |
| national-team match, compatriots only | 0.643 | **0.782 ± 0.002** |
| same players, club test match | 0.192 | **0.285 ± 0.013** |

The model transfers across competitions about 1.8× better than the baseline, but context
still matters. The same players are found much less reliably from national-team matches
(0.17 vs. 0.29). Both tournaments drop equally, so the cause is the change of team and role,
not the time gap.

**Removing league information doesn't help.** Three interventions were tried (single seed
each, compared with m2-final's 3-seed mean ± std):

| variant | val teammates MRR | val league probe | val same-league NN | WWC23 match MRR | WWC23 squad MRR |
|---|---|---|---|---|---|
| m2-final | 0.849 ± 0.002 | 0.418 ± 0.018 | 0.247 | 0.170 ± 0.005 | 0.809 ± 0.002 |
| post-hoc LEACE league erasure (on m2-final)¹ | 0.814 ± 0.003 | 0.177 ± 0.006 | 0.231 | 0.158 ± 0.005 | 0.791 ± 0.010 |
| adversarial league head, λ = 0.1 / 0.3 | 0.852 / 0.851 | 0.410 / 0.406 | 0.249 / 0.248 | 0.171 / 0.170 | 0.806 / 0.805 |
| league-pure batches | 0.845 | 0.382 | 0.232 | 0.170 | 0.803 |
| league-pure batches + adversary 0.1 | 0.844 | 0.382 | 0.232 | 0.169 | 0.802 |

¹ Erasure is scored by `wpe xcomp`, whose club columns use the test split (raw m2-final on
test: 0.834 / 0.419 / 0.247), so compare that row with the raw test values.

- **Erasure** removes the linearly decodable league signal (probe 0.42 → 0.18) but lowers every
  re-ID score. That signal is mostly real player information.
- **The adversary** stayed at chance throughout training (cross-entropy ≈ ln 5): the league
  can hardly be read from a single match, so there was nothing to remove. The probe still finds
  it in season profiles because averaging many matches cancels the per-match noise.
- **League-pure batches** make neighbour lists slightly more cross-league (same-league NN
  0.247 → 0.232, random 0.207) at a small cost to identity and position. They are kept as an
  option (`WPE_TRAIN__BATCH_GROUPING=league`), not as the default.

The gap between club and national-team re-ID is therefore driven by role and team context, not
by league identity. m2-final stays the production model.

## M4: player index and similarity search

`make export` (`wpe export`) embeds every player with ≥ 450 club minutes (1,120 players) using
the `export.model_run` checkpoint (`m2-final-s0`, the best of the three final seeds on val). A
player's vector is the minutes-weighted mean of her normalised player-match embeddings over
all club matches. Outputs in `outputs/export/`:

| file | content |
|---|---|
| `players.parquet` | `player_id` (StatsBomb id, stable join key), name, team, league, position group / main position, side, preferred foot, minutes, matches, set-piece rates, `embedding` (64 × float32, L2-normalised, foot/side-agnostic) and `embedding_full` (keeps foot and side) |
| `player_style_stats.parquet` | 104 interpretable style features per player (pass/carry/shot mix, possession-adjusted volumes, touch and defensive heatmap shares), for explaining *why* players are similar |
| `player_season_stats.parquet` | readable season stats (goals, npxG, passes, progressive passes/carries, distance carried, pressures, tackles, aerials, ... per 90 or success rate) plus `<stat>_pct` percentiles within the position group |
| `manifest.json` | model run, git commit, dimension, sizes, attribution |

Search (cosine, exact over all players):

```bash
uv run wpe similar "Aitana Bonmatí"                       # names: accents/case ignored, parts ok
uv run wpe similar bonmati -k 5 --league WSL --league NWSL  # aliases: WSL, FBL/Bundesliga, Serie A, Liga F, NWSL
uv run wpe similar 15284 --position CM --position AM --foot right --min-minutes 900 --exclude-same-team
```

```python
from women_player_embedding.index import similar_players

similar_players("Aitana Bonmatí", k=10, filters={"leagues": ["WSL"], "positions": ["CM", "AM"]})
```

Filters apply to the candidates: `leagues`, `teams` (word-start matches), `positions` (GK CB FB
DM CM AM W CF), `foot`, `side`, `min_minutes`, `exclude_same_team`. `with_foot=True` /
`--with-foot` searches the full vector instead of the foot/side-agnostic default.

### Two vectors: foot/side-agnostic (default) and full

The raw model vector is dominated by preferred foot and pitch side. For left-footed players,
94 % of the 10 nearest neighbours were also left-footed (random: 14 %), because every pass
carries a body-part token and left-footers mostly play on the left. A mirrored match of the
same player (pitch flipped across its long axis, left/right foot swapped) was almost never
recognised (MRR 0.015).

The default vector is therefore **mirror-symmetrised** without retraining (`mirror.py`,
`wpe mirror-eval`): each player-match is embedded as is and mirrored, and the two unit vectors
are averaged. That is exactly invariant to mirroring, so absolute foot and side no longer
count. The *relation* between them survives (a left-footer on the right still differs from one
on the left), because both flip together. Foot and side become filters.

| m2-final-s0, test / export population | full (`--with-foot`) | **foot-agnostic (default)** | random |
|---|---|---|---|
| left-footers: neighbours also left-footed | 0.944 | **0.288** | 0.139 |
| wide players: wide neighbours on the same side | 0.787 | **0.589** | ~0.5 |
| neighbours in the same position group | 0.789 | **0.805** | 0.143 |
| teammates match MRR (baseline 0.718) | 0.837 | 0.794 | |
| match MRR (baseline 0.167) | 0.260 | 0.218 | |
| position probe | 0.846 | 0.838 | |
| team / league probe | 0.079 / 0.410 | 0.112 / 0.458 | |

Re-ID drops because foot is a genuine identity cue, but it stays well above the baseline. The
neighbours become more role-based. For Alexia Putellas the foot-agnostic list is Bonmatí, Kirby,
Caldentey, López and Lauren James; the full vector returns mostly left-footed players, often
wingers. Use the full vector when the exact foot and side matter, e.g. a like-for-like
replacement on one flank.

```bash
uv run wpe similar "Alexia Putellas"                         # foot/side-agnostic (default)
uv run wpe similar "Alexia Putellas" --with-foot             # keeps preferred foot and side
uv run wpe similar "Lauren Hemp" --side left --foot left     # filters on top of the default
```

The export holds both vectors (`embedding` = default, `embedding_full`) plus a `side` column
(left / right / centre from the main position). The visualisation shows both model spaces next
to the stats baseline.

## Data source and licence

<img src="imgs/statsbomb-logo.png" alt="StatsBomb" height="40">


Data provided by [StatsBomb](https://github.com/statsbomb/open-data) under the
[StatsBomb Public Data User Agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
Data and analysis are for non-commercial research use. The data itself must not be
redistributed (it is not in this repository), and any published analysis must credit
StatsBomb with their logo.

The [published player map](https://wsslflx.github.io/ContrastivePlayerEmbeddings/) is such an analysis: it holds aggregated
season stats, percentiles, 2D/3D projections and neighbour lists, with the StatsBomb logo and
attribution, but no event data and no embedding vectors. `scripts/publish_viz.sh` runs
`viz.check_publishable` before anything is uploaded. Everything else under `outputs/`
(the Parquet export with embeddings, checkpoints, metrics) and `data/` stays local.
