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
make data           # download raw JSON to data/raw (cached), build data/processed/*.parquet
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

StatsBomb locations are already given from the acting team's perspective (attacking left to
right on a 120×80 pitch).

## Data source and licence

Data provided by [StatsBomb](https://github.com/statsbomb/open-data) under the
[StatsBomb Public Data User Agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
Data and analysis are for non-commercial research use. The data itself must not be
redistributed (it is not in this repository), and any published analysis must credit
StatsBomb with their logo.
