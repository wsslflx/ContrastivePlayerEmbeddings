"""Readable season stats per player (club matches, all splits), for the viz and the export.

Computed from the pooled count table (`baseline.count_table` / `season_baseline`), so the
readable stats, the style features and the baseline vectors share one pass over the events.

Event data only: StatsBomb's open data has no tracking, so there is no running distance.
The closest measure is distance carried with the ball (carry start -> end). Coordinates are
yards on a 120 x 80 pitch; distances are converted to metres.

Rates are per 90 minutes played. Success rates need a minimum number of attempts
(`MIN_ATTEMPTS`), otherwise they are missing. Percentiles compare a player with the same
position group in the given population (0 = lowest, 100 = highest).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from women_player_embedding.config import Config

YARD_M = 0.9144
MIN_ATTEMPTS = 10

Group = Literal["Shooting", "Passing", "Carrying", "Defending"]


@dataclass(frozen=True)
class Stat:
    key: str
    label: str
    group: Group
    num: str  # pooled count column
    den: str | None = None  # None -> per 90 minutes; else success rate num / den
    scale: float = 1.0  # e.g. yards -> metres
    fmt: Literal["p90", "pct", "m"] = "p90"


STATS: tuple[Stat, ...] = (
    Stat("goals", "Goals", "Shooting", "goals"),
    Stat("npxg", "Non-penalty xG", "Shooting", "npxg"),
    Stat("shots", "Shots", "Shooting", "shots_all"),
    Stat("box_touches", "Touches in box", "Shooting", "receipt_in_box"),
    Stat("assists", "Assists", "Passing", "assists"),
    Stat("key_passes", "Key passes", "Passing", "key_passes"),
    Stat("passes", "Passes (open play)", "Passing", "pass"),
    Stat("pass_pct", "Pass completion", "Passing", "pass_complete", "pass", fmt="pct"),
    Stat("prog_passes", "Progressive passes", "Passing", "pass_progressive"),
    Stat("final_third_passes", "Passes into final third", "Passing", "pass_final_third"),
    Stat("box_passes", "Passes into box", "Passing", "pass_into_box"),
    Stat("crosses", "Crosses", "Passing", "pass_cross"),
    Stat("long_passes", "Long passes (32+ yd)", "Passing", "pass_long"),
    Stat("carries", "Carries", "Carrying", "carry"),
    Stat("carry_m", "Distance carried", "Carrying", "carry_len_sum", scale=YARD_M, fmt="m"),
    Stat("prog_carries", "Progressive carries", "Carrying", "carry_progressive"),
    Stat("box_carries", "Carries into box", "Carrying", "carry_into_box"),
    Stat("dribbles", "Dribbles completed", "Carrying", "dribble_complete"),
    Stat("dribble_pct", "Dribble success", "Carrying", "dribble_complete", "dribble", fmt="pct"),
    Stat("pressures", "Pressures", "Defending", "def_pressure"),
    Stat("counterpress", "Counterpresses", "Defending", "def_counterpress"),
    Stat("tackles", "Tackles", "Defending", "def_tackle"),
    Stat("tackle_pct", "Tackle success", "Defending", "tackle_won", "def_tackle", fmt="pct"),
    Stat("interceptions", "Interceptions", "Defending", "def_interception"),
    Stat("recoveries", "Ball recoveries", "Defending", "def_recovery"),
    Stat("blocks", "Blocks", "Defending", "def_block"),
    Stat("clearances", "Clearances", "Defending", "def_clearance"),
    Stat("aerials_won", "Aerial duels won", "Defending", "aerial_won"),
    Stat("aerial_pct", "Aerial win rate", "Defending", "aerial_won", "def_aerial", fmt="pct"),
)


def stat_values(counts: pd.DataFrame) -> pd.DataFrame:
    """Readable stats from pooled counts (rows = players, columns = STATS keys)."""
    minutes = counts["minutes"].clip(lower=1.0)
    out = {}
    for s in STATS:
        if s.den is None:
            out[s.key] = counts[s.num] * s.scale / minutes * 90
        else:
            att = counts[s.den]
            out[s.key] = (counts[s.num] / att.clip(lower=1.0) * 100).where(att >= MIN_ATTEMPTS)
    return pd.DataFrame(out, index=counts.index)


def percentiles(values: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Percentile rank (0-100) within each group; missing values stay missing."""

    def rank(col: pd.Series) -> pd.Series:
        n = col.notna().sum()
        if n <= 1:
            return col.where(col.isna(), 50.0)  # a lone value sits in the middle
        return (col.rank(method="average") - 1) / (n - 1) * 100

    return values.groupby(groups.to_numpy(), group_keys=False).transform(rank)


def touch_heatmap(counts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Share of open-play touches per grid cell (cell = ix * grid_y + iy, x along the pitch
    towards the opponent's goal, y from the left touchline, attacking left to right)."""
    n = cfg.baseline.grid_x * cfg.baseline.grid_y
    cells = counts[[f"heat_touch_raw_{k:02d}" for k in range(n)]].to_numpy()
    shares = cells / np.clip(cells.sum(axis=1, keepdims=True), 1.0, None)
    return pd.DataFrame(shares, index=counts.index)


def player_stats(
    cfg: Config, players: pd.DataFrame, season: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(values, percentiles within position group, touch heatmap) from pooled season counts
    (`baseline.season_baseline`, indexed by player_id in `players` order)."""
    values = stat_values(season)
    pct = percentiles(values, players.set_index("player_id")["position_group"].astype(str))
    return values, pct.reindex(values.index), touch_heatmap(season, cfg)
