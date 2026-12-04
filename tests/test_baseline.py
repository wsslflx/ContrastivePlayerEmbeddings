from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from tests.test_features import make_events
from women_player_embedding.baseline import BaselineEmbedder, count_table, pool
from women_player_embedding.config import BaselineConfig
from women_player_embedding.features import add_derived_columns


def _events_two_players() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for match in (1, 2):
        for pid, x_centre in ((100, 30.0), (200, 90.0)):
            for _ in range(40):
                x = float(np.clip(x_centre + rng.normal(0, 5), 0, 119))
                y = float(rng.uniform(5, 75))
                rows.append(
                    {
                        "match_id": match,
                        "player_id": pid,
                        "team_id": 10 if pid == 100 else 20,
                        "type": "Pass",
                        "location_x": x,
                        "location_y": y,
                        "pass_end_location_x": min(x + 10, 119.0),
                        "pass_end_location_y": y,
                        "pass_length": 10.0,
                        "pass_body_part": "Left Foot" if pid == 100 else "Right Foot",
                    }
                )
                rows.append({**rows[-1], "type": "Pressure", "pass_end_location_x": pd.NA})
    e = make_events(rows)
    e["index"] = np.arange(len(e))
    return add_derived_columns(e)


def _player_matches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 1, 2, 2],
            "player_id": [100, 200, 100, 200],
            "team_id": [10, 20, 10, 20],
            "minutes": [90.0, 90.0, 45.0, 90.0],
        }
    )


def test_count_table_basic_counts() -> None:
    cfg = BaselineConfig()
    c = count_table(_events_two_players(), _player_matches(), cfg).set_index(
        ["match_id", "player_id"]
    )
    assert c.loc[(1, 100), "pass"] == 40
    assert c.loc[(1, 100), "def_pressure"] == 40
    assert c.loc[(1, 100), "pass_left"] == 40 and c.loc[(1, 200), "pass_left"] == 0
    # each team makes half the passes -> possession share 0.5
    assert c.loc[(2, 100), "own_poss_min"] == pytest.approx(22.5)
    heat = [col for col in c.columns if col.startswith("heat_touch_raw_")]
    assert len(heat) == cfg.grid_x * cfg.grid_y
    assert c.loc[(1, 100), heat].sum() == c.loc[(1, 100), "touches"]


def test_pool_sums_counts() -> None:
    c = count_table(_events_two_players(), _player_matches(), BaselineConfig())
    p = pool(c, ["player_id"]).set_index("player_id")
    assert p.loc[100, "pass"] == 80
    assert p.loc[100, "minutes"] == 135.0


@pytest.mark.parametrize("mode", ["shares", "per90"])
@pytest.mark.parametrize("side_agnostic", [False, True])
def test_embedder_fit_transform(mode: Literal["shares", "per90"], side_agnostic: bool) -> None:
    cfg = BaselineConfig(volume_mode=mode, side_agnostic=side_agnostic, pca_dim=3)
    c = count_table(_events_two_players(), _player_matches(), cfg)
    emb = BaselineEmbedder(cfg).fit(pool(c, ["player_id"]))
    z = emb.transform(c)
    assert z.shape == (4, 2)  # PCA capped at n_samples = 2 players
    assert np.isfinite(z).all()
    # left-foot share feature separates the two players
    f = emb.features(pool(c, ["player_id"]))
    assert f["pass_left_foot_share"].iloc[0] > 0.8 > 0.2 > f["pass_left_foot_share"].iloc[1]


def test_count_table_output_stats_include_set_pieces_but_not_penalty_xg() -> None:
    e = make_events(
        [
            {
                "type": "Shot",
                "shot_type": "Open Play",
                "shot_outcome": "Goal",
                "shot_statsbomb_xg": 0.3,
            },
            {
                "type": "Shot",
                "shot_type": "Penalty",
                "shot_outcome": "Goal",
                "shot_statsbomb_xg": 0.78,
            },
            {
                "type": "Pass",
                "pass_goal_assist": True,
                "pass_shot_assist": True,
                "pass_end_location_x": 100.0,
                "pass_end_location_y": 40.0,
            },
            {
                "type": "Pass",
                "player_id": 200,
                "pass_shot_assist": True,
                "pass_end_location_x": 100.0,
                "pass_end_location_y": 40.0,
            },
        ]
    )
    pm = pd.DataFrame(
        {"match_id": [1, 1], "player_id": [100, 200], "team_id": [10, 10], "minutes": [90.0] * 2}
    )
    c = count_table(add_derived_columns(e), pm, BaselineConfig()).set_index("player_id")
    assert c.loc[100, "goals"] == 2 and c.loc[100, "shots_all"] == 2  # penalty counts
    assert np.isclose(c.loc[100, "npxg"], 0.3)  # ... but not in non-penalty xG
    assert c.loc[100, "shot"] == 1  # the open-play shot count stays open play only
    assert c.loc[100, "assists"] == 1 and c.loc[200, "key_passes"] == 1
