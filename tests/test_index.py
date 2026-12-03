from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from women_player_embedding.cli import similar_parser
from women_player_embedding.index import (
    PLAYER_COLUMNS,
    PlayerIndex,
    PlayerNotFound,
    SimilarFilters,
    format_result,
    normalize_name,
    similar_players,
)


def _index() -> PlayerIndex:
    players = pd.DataFrame(
        {
            "player_id": [10, 11, 12, 13, 14],
            "player_name": [
                "Aitana Bonmatí Conca",
                "Alexia Putellas Segura",
                "Keira Walsh",
                "Kim Little",
                "Lena Oberdorf",
            ],
            "team_id": [1, 1, 1, 2, 3],
            "team_name": ["Barcelona", "Barcelona", "Barcelona", "Arsenal", "Wolfsburg"],
            "league": [
                "Liga F",
                "Liga F",
                "Liga F",
                "FA Women's Super League",
                "Frauen Bundesliga",
            ],
            "position_group": ["CM", "CM", "DM", "AM", "DM"],
            "side": ["right", "left", "centre", "centre", "right"],
            "preferred_foot": ["right", "left", "right", "right", "right"],
            "minutes": [1700.0, 1200.0, 1500.0, 1400.0, 600.0],
        }
    )
    vecs = np.array(
        [[1.0, 0.0, 0.0], [0.9, 0.3, 0.0], [0.8, 0.0, 0.6], [0.95, 0.0, 0.1], [0.0, 1.0, 0.0]]
    )
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return PlayerIndex(players, vecs.astype(np.float32))


def test_normalize_name() -> None:
    assert normalize_name("  Aitana  BONMATÍ ") == "aitana bonmati"
    assert normalize_name("Jean-Baptiste") == "jean baptiste"


def test_find_by_name_parts_accents_and_id() -> None:
    ix = _index()
    assert ix.find("Aitana Bonmati") == 0
    assert ix.find("bonmatí") == 0
    assert ix.find(13) == 3 and ix.find("13") == 3
    with pytest.raises(PlayerNotFound) as err:
        ix.find("a")  # in several names
    assert err.value.ambiguous and len(err.value.candidates) > 1
    with pytest.raises(PlayerNotFound) as err:
        ix.find("Kim Littel")
    assert not err.value.ambiguous and err.value.candidates == ["Kim Little (Arsenal)"]


def test_similar_ranks_excludes_self_and_filters() -> None:
    ix = _index()
    player, res = ix.similar("Bonmati", k=3)
    assert player["player_id"] == 10
    assert res["player_id"].tolist() == [13, 11, 12]  # by cosine, self excluded
    assert res["rank"].tolist() == [1, 2, 3]
    assert res["similarity"].is_monotonic_decreasing

    _, res = ix.similar("Bonmati", k=5, filters=SimilarFilters(exclude_same_team=True))
    assert set(res["team_id"]) == {2, 3}
    _, res = ix.similar("Bonmati", filters=SimilarFilters(leagues=("liga",), positions=("DM",)))
    assert res["player_id"].tolist() == [12]
    _, res = ix.similar("Bonmati", filters=SimilarFilters(foot="left", min_minutes=1000))
    assert res["player_id"].tolist() == [11]
    _, res = ix.similar("Bonmati", filters=SimilarFilters(side="right"))
    assert res["player_id"].tolist() == [14]
    _, res = ix.similar("Bonmati", filters=SimilarFilters(teams=("Chelsea",)))
    assert res.empty and "no players match" in format_result(player, res)


def test_league_aliases_and_word_matching() -> None:
    ix = _index()
    _, res = ix.similar("Bonmati", filters=SimilarFilters(leagues=("WSL",)))
    assert res["player_id"].tolist() == [13]
    _, res = ix.similar("Bonmati", filters=SimilarFilters(leagues=("bundesliga",)))
    assert res["player_id"].tolist() == [14]
    _, res = ix.similar("Bonmati", filters=SimilarFilters(teams=("celona",)))
    assert res.empty  # word starts only


def test_filters_validate() -> None:
    with pytest.raises(ValidationError):
        SimilarFilters.model_validate({"positions": ["Striker"]})
    with pytest.raises(ValidationError):
        SimilarFilters.model_validate({"league": ["WSL"]})  # typo -> extra field


def test_similar_players_roundtrip(tmp_path: Path) -> None:
    ix = _index()
    df = ix.players.copy()
    for col in PLAYER_COLUMNS:
        if col not in df:
            df[col] = None
    df["embedding"] = list(ix.vecs)
    df["embedding_full"] = list(ix.vecs[::-1].copy())  # a different space for the full vector
    df.to_parquet(tmp_path / "players.parquet", index=False)
    res = similar_players("Kim Little", k=2, filters={"positions": ["CM"]}, export_dir=tmp_path)
    assert res["player_name"].tolist() == ["Aitana Bonmatí Conca", "Alexia Putellas Segura"]
    full = similar_players("Kim Little", k=1, export_dir=tmp_path, with_foot=True)
    assert full["player_id"].tolist() == [14]  # reversed: Little [.9,.3,0] is nearest [1,0,0]
    loaded = PlayerIndex.load(tmp_path, "full")
    assert "embedding" not in loaded.players and "embedding_full" not in loaded.players


def test_similar_cli_parser() -> None:
    q = similar_parser().parse_args(["Bonmati", "-k", "5", "--league", "WSL", "--league", "NWSL"])
    assert (q.player, q.k, q.league, q.exclude_same_team) == ("Bonmati", 5, ["WSL", "NWSL"], False)
    assert not q.with_foot and q.side is None
    q = similar_parser().parse_args(["Hemp", "--with-foot", "--side", "left"])
    assert q.with_foot and q.side == "left"
