"""Feature-stage tests on small synthetic frames (no data files needed)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from women_player_embedding.config import FeatureConfig
from women_player_embedding.features import (
    CAT_FIELDS,
    CONT_FIELDS,
    EVENT_COLUMNS,
    NONE_ID,
    add_derived_columns,
    build_tokens,
    build_vocab,
    make_splits,
    preferred_foot,
)


def make_events(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Events frame with every EVENT_COLUMN present (missing = NA), like load_player_events."""
    base = {
        "match_id": 1,
        "period": 1,
        "minute": 0,
        "second": 0,
        "team_id": 10,
        "player_id": 100,
        "play_pattern": "Regular Play",
        "location_x": 60.0,
        "location_y": 40.0,
        "duration": 1.0,
    }
    full = []
    for i, r in enumerate(rows):
        row = {c: pd.NA for c in EVENT_COLUMNS} | base | {"index": i + 1, "timestamp_s": float(i)}
        row |= r
        full.append(row)
    return pd.DataFrame(full)


def test_make_splits_chronological_per_competition() -> None:
    dates = pd.date_range("2024-01-01", periods=20).strftime("%Y-%m-%d")
    matches = pd.DataFrame(
        {
            "match_id": np.arange(40),
            "competition_id": [1] * 20 + [2] * 20,
            "match_date": list(dates) * 2,
            "kick_off": "15:00",
        }
    )
    s = make_splits(matches, 0.7, 0.15)
    for _, g in s.groupby("competition_id"):
        counts = g["split"].value_counts()
        assert (counts["train"], counts["val"], counts["test"]) == (14, 3, 3)
        # every train match is earlier than every test match
        assert (
            g.loc[g.split == "train", "match_date"].max()
            < g.loc[g.split == "test", "match_date"].min()
        )
    assert s.equals(make_splits(matches.sample(frac=1, random_state=0), 0.7, 0.15))


def test_derived_columns() -> None:
    e = make_events(
        [
            {"type": "Pass", "pass_end_location_x": 80.0, "pass_end_location_y": 30.0},
            {"type": "Pass", "pass_type": "Corner", "pass_outcome": "Incomplete"},
            {"type": "Ball Receipt*"},
            {"type": "Carry", "carry_end_location_x": 70.0, "carry_end_location_y": 41.0},
            {"type": "Duel", "duel_type": "Aerial Lost"},
            {"type": "Clearance", "clearance_aerial_won": True},
            {"type": "Pressure", "period": 2, "timestamp_s": 1.0},
        ]
    )
    d = add_derived_columns(e)
    assert d.loc[0, "outcome"] == "Pass:Complete"  # missing pass outcome = complete
    assert d.loc[0, "subtype"] == "Pass:Open Play"
    assert d.loc[1, "outcome"] == "Pass:Incomplete"
    assert bool(d.loc[1, "set_piece"]) and not bool(d.loc[0, "set_piece"])
    assert d.loc[2, "outcome"] == "Ball Receipt*:Complete"
    assert (d.loc[0, "end_x"], d.loc[3, "end_x"]) == (80.0, 70.0)
    assert bool(d.loc[0, "has_end"]) and not bool(d.loc[2, "has_end"])
    assert d.loc[2, "end_x"] == d.loc[2, "x"]  # no end location -> start location
    assert bool(d.loc[5, "aerial_won"])
    assert pd.isna(d.loc[4, "outcome"])  # aerial lost has no outcome
    assert d.loc[1, "dt_prev_s"] == 1.0
    assert d.loc[6, "dt_prev_s"] == 300.0  # new period -> capped gap


def test_tokens_offsets_and_vocab() -> None:
    e = make_events(
        [
            {"type": "Pass", "player_id": 100},
            {"type": "Carry", "player_id": 200},
            {"type": "Pass", "player_id": 100},
            {"type": "Shot", "player_id": 200, "shot_type": "Open Play"},
            {"type": "Pressure", "player_id": 100},
        ]
    )
    d = add_derived_columns(e)
    vocab = build_vocab(d)
    cat, cont, index = build_tokens(d, vocab)
    assert cat.shape == (5, len(CAT_FIELDS)) and cont.shape == (5, len(CONT_FIELDS))
    assert cat.min() >= NONE_ID
    assert index["length"].tolist() == [3, 2]
    assert index["offset"].tolist() == [0, 3]
    type_col = CAT_FIELDS.index("type")
    names = vocab["type"]
    decoded = [names[i - 2] for i in cat[:3, type_col]]
    assert decoded == ["Pass", "Pass", "Pressure"]  # player 100's events in order
    assert np.isfinite(cont).all()
    assert cont[:, CONT_FIELDS.index("x")].max() <= 1.0


@pytest.mark.parametrize(
    ("left", "right", "label"),
    [(80, 20, "left"), (10, 90, "right"), (45, 55, "two-footed"), (5, 5, "unknown")],
)
def test_preferred_foot(left: int, right: int, label: str) -> None:
    rows = [{"type": "Pass", "pass_body_part": "Left Foot"}] * left + [
        {"type": "Pass", "pass_body_part": "Right Foot"}
    ] * right
    d = add_derived_columns(make_events(rows))
    out = preferred_foot(d, FeatureConfig(foot_min_passes=50))
    assert out.loc[0, "preferred_foot"] == label
    assert out.loc[0, "left_foot_share"] == pytest.approx(left / (left + right))
