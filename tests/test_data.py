"""Parsing tests on small hand-written StatsBomb-shaped fixtures (no network)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from women_player_embedding.config import Competition, DataConfig
from women_player_embedding.data import (
    build_parquet,
    flatten_event,
    parse_clock,
    parse_lineups,
    parse_timestamp,
    period_durations,
)


def _ev(idx: int, period: int, ts: str, type_name: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"e{idx}",
        "index": idx,
        "period": period,
        "timestamp": ts,
        "minute": 0,
        "second": 0,
        "type": {"id": idx, "name": type_name},
        "team": {"id": 1, "name": "Home FC"},
        **extra,
    }


PASS_EVENT = _ev(
    21,
    1,
    "00:00:11.835",
    "Pass",
    player={"id": 4958, "name": "A Player"},
    position={"id": 5, "name": "Left Center Back"},
    location=[34.0, 22.9],
    under_pressure=True,
    related_events=["x", "y"],
    **{
        "pass": {
            "recipient": {"id": 7, "name": "B Player"},
            "length": 17.2,
            "end_location": [50.8, 19.0],
            "height": {"id": 1, "name": "Ground Pass"},
            "body_part": {"id": 40, "name": "Right Foot"},
            "cross": True,
        }
    },
)

SHOT_EVENT = _ev(
    30,
    2,
    "00:10:00.000",
    "Shot",
    player={"id": 7, "name": "B Player"},
    location=[110.0, 40.0],
    shot={
        "statsbomb_xg": 0.31,
        "end_location": [120.0, 38.0, 1.2],
        "outcome": {"id": 97, "name": "Goal"},
        "freeze_frame": [{"location": [1, 2], "teammate": True}],
    },
)


def test_parse_times() -> None:
    assert parse_timestamp("00:48:13.980") == pytest.approx(48 * 60 + 13.98)
    assert parse_timestamp("01:00:00.000") == 3600
    assert parse_clock("67:19") == 67 * 60 + 19
    assert parse_clock("105:00") == 105 * 60


def test_flatten_pass() -> None:
    f = flatten_event(PASS_EVENT)
    assert f["type"] == "Pass" and f["type_id"] == 21
    assert f["player_id"] == 4958 and f["player"] == "A Player"
    assert (f["location_x"], f["location_y"]) == (34.0, 22.9)
    assert (f["pass_end_location_x"], f["pass_end_location_y"]) == (50.8, 19.0)
    assert f["pass_height"] == "Ground Pass"
    assert f["pass_body_part"] == "Right Foot"
    assert f["pass_recipient_id"] == 7
    assert f["pass_cross"] is True
    assert f["under_pressure"] is True
    assert f["related_events"] == ["x", "y"]
    assert f["timestamp_s"] == pytest.approx(11.835)


def test_flatten_shot_3d_end_and_drops_freeze_frame() -> None:
    f = flatten_event(SHOT_EVENT)
    assert f["shot_end_location_z"] == 1.2
    assert f["shot_statsbomb_xg"] == 0.31
    assert f["shot_outcome"] == "Goal"
    assert not any(k.startswith("shot_freeze_frame") for k in f)


# Match: period 1 lasts 48:00, period 2 lasts 50:00 (incl. stoppage time).
EVENTS = [
    _ev(1, 1, "00:00:00.000", "Half Start"),
    PASS_EVENT,
    _ev(2, 1, "00:48:00.000", "Half End"),
    _ev(3, 2, "00:00:00.000", "Half Start"),
    SHOT_EVENT,
    _ev(4, 2, "00:50:00.000", "Half End"),
]

LINEUPS = [
    {
        "team_id": 1,
        "team_name": "Home FC",
        "lineup": [
            {  # full match, one position switch at 60:00 game clock (15 min into P2)
                "player_id": 4958,
                "player_name": "A Player",
                "jersey_number": 5,
                "country": {"id": 1, "name": "X"},
                "positions": [
                    {
                        "position_id": 5,
                        "position": "Left Center Back",
                        "from": "00:00",
                        "to": "60:00",
                        "from_period": 1,
                        "to_period": 2,
                        "start_reason": "Starting XI",
                        "end_reason": "Tactical Shift",
                    },
                    {
                        "position_id": 6,
                        "position": "Left Back",
                        "from": "60:00",
                        "to": None,
                        "from_period": 2,
                        "to_period": None,
                        "start_reason": "Tactical Shift",
                        "end_reason": "Final Whistle",
                    },
                ],
            },
            {  # sub on at 70:00 game clock (25 min into P2) -> 25 minutes played
                "player_id": 7,
                "player_name": "B Player",
                "positions": [
                    {
                        "position_id": 23,
                        "position": "Center Forward",
                        "from": "70:00",
                        "to": None,
                        "from_period": 2,
                        "to_period": None,
                        "start_reason": "Substitution - On (Tactical)",
                        "end_reason": "Final Whistle",
                    }
                ],
            },
            {"player_id": 99, "player_name": "Unused Sub", "positions": []},
        ],
    }
]


def test_period_durations() -> None:
    assert period_durations(EVENTS) == {1: 48 * 60, 2: 50 * 60}


def test_minutes_from_lineups() -> None:
    rows = parse_lineups(123, LINEUPS, period_durations(EVENTS))
    by_player = pd.DataFrame(rows).groupby("player_id")["minutes"].sum()
    assert by_player[4958] == pytest.approx(98.0)  # 48 + 50, stoppage time included
    assert by_player[7] == pytest.approx(25.0)
    assert 99 not in by_player.index
    first = rows[0]
    assert first["minutes"] == pytest.approx(48 + 15)


def test_union_minutes_handles_overlap_and_inverted_spells() -> None:
    from women_player_embedding.data import union_minutes

    # [0, 60] and [30, 90] overlap -> 90s; inverted [100, 50] ignored; [120, 180] separate.
    assert union_minutes([0, 30, 100, 120], [60, 90, 50, 180]) * 60 == pytest.approx(150)
    assert union_minutes([], []) == 0.0


def _write_gz(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f)


def test_build_parquet_end_to_end(tmp_path) -> None:
    cfg = DataConfig(
        data_dir=tmp_path,
        competitions=(Competition(competition_id=1, season_id=2, name="Test League"),),
    )
    match = {
        "match_id": 123,
        "match_date": "2024-01-01",
        "competition": {"competition_id": 1, "competition_name": "TL", "country_name": "X"},
        "season": {"season_id": 2, "season_name": "2023/24"},
        "home_team": {"home_team_id": 1, "home_team_name": "Home FC", "managers": []},
        "away_team": {"away_team_id": 2, "away_team_name": "Away FC"},
        "home_score": 1,
        "away_score": 0,
        "competition_stage": {"id": 1, "name": "Regular Season"},
    }
    _write_gz(cfg.raw_dir / "matches" / "1" / "2.json.gz", [match])
    _write_gz(cfg.raw_dir / "events" / "123.json.gz", EVENTS)
    _write_gz(cfg.raw_dir / "lineups" / "123.json.gz", LINEUPS)

    paths = build_parquet(cfg)

    events = pd.read_parquet(paths["events"])
    assert len(events) == len(EVENTS)
    assert (events["match_id"] == 123).all()
    # boolean flags absent from an event are filled with False, not null
    assert events["pass_cross"].tolist().count(True) == 1
    assert events["pass_cross"].notna().all()

    players = pd.read_parquet(paths["players"]).set_index("player_id")
    assert players.loc[4958, "main_position"] == "Left Center Back"  # 63 vs 35 minutes
    assert players.loc[7, "minutes"] == pytest.approx(25.0)
    assert players.loc[7, "competition_name"] == "TL"

    pm = pd.read_parquet(paths["player_matches"]).set_index("player_id")
    assert bool(pm.loc[4958, "started"]) and not bool(pm.loc[7, "started"])


@pytest.mark.slow
def test_configured_competitions_exist_upstream(tmp_path) -> None:
    """Network: the configured competition/season ids exist in StatsBomb open data."""
    from women_player_embedding.data import fetch_json

    cfg = DataConfig(data_dir=tmp_path)
    comps = fetch_json(f"{cfg.base_url}/competitions.json", tmp_path / "c.json.gz")
    available = {(c["competition_id"], c["season_id"]) for c in comps}
    for comp in cfg.competitions:
        assert (comp.competition_id, comp.season_id) in available, comp.name
