from __future__ import annotations

import numpy as np
import pandas as pd

from women_player_embedding.stats import (
    MIN_ATTEMPTS,
    STATS,
    YARD_M,
    percentiles,
    stat_values,
)


def _counts(**overrides: list[float]) -> pd.DataFrame:
    cols = {s.num for s in STATS} | {s.den for s in STATS if s.den}
    base = {c: [0.0, 0.0] for c in cols} | {"minutes": [180.0, 45.0]}
    return pd.DataFrame(base | overrides, index=pd.Index([1, 2], name="player_id"))


def test_stat_values_per90_rates_and_metres() -> None:
    v = stat_values(
        _counts(
            goals=[2.0, 1.0],
            carry_len_sum=[100.0, 0.0],
            pass_complete=[40.0, 4.0],
            **{"pass": [50.0, 5.0]},
        )
    )
    assert v.loc[1, "goals"] == 1.0 and v.loc[2, "goals"] == 2.0  # per 90
    assert np.isclose(v.loc[1, "carry_m"], 100 * YARD_M / 2)
    assert v.loc[1, "pass_pct"] == 80.0
    assert np.isnan(v.loc[2, "pass_pct"])  # 5 < MIN_ATTEMPTS passes
    assert MIN_ATTEMPTS > 5


def test_percentiles_within_group() -> None:
    values = pd.DataFrame({"a": [1.0, 2.0, 3.0, 10.0, np.nan]})
    groups = pd.Series(["CB", "CB", "CB", "CF", "CB"])
    pct = percentiles(values, groups)
    assert pct["a"].tolist()[:3] == [0.0, 50.0, 100.0]
    assert pct["a"].iloc[3] == 50.0  # alone in its group
    assert np.isnan(pct["a"].iloc[4])
