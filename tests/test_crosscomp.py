from __future__ import annotations

import numpy as np
import pandas as pd

from women_player_embedding.config import Config
from women_player_embedding.crosscomp import oov_rate, xcomp_metrics
from women_player_embedding.evaluate import EmbeddingTable
from women_player_embedding.features import CAT_FIELDS


def test_xcomp_metrics_perfect_queries_and_squad_scope() -> None:
    rng = np.random.default_rng(0)
    n = 12
    vecs = rng.normal(size=(n, 8)).astype(np.float32)
    gallery = EmbeddingTable(
        pd.DataFrame(
            {
                "player_id": np.arange(n),
                "team_id": np.repeat([1, 2, 3], 4),  # clubs
                "position_group": ["CM"] * (n - 1) + ["GK"],
                "league": np.repeat(["A", "B", "C"], 4),
            }
        ),
        vecs,
    )
    club = EmbeddingTable(
        pd.DataFrame({"match_id": 1, "player_id": np.arange(n), "team_id": 1, "minutes": 90.0}),
        vecs,
    )
    ids = np.arange(8)  # players 0-7 play for two national teams, 2 tournaments each
    xq_meta = pd.DataFrame(
        {
            "match_id": np.repeat([10, 20], 8),
            "player_id": np.tile(ids, 2),
            "team_id": np.tile(np.where(ids % 2 == 0, 100, 200), 2),
            "minutes": 90.0,
            "tournament": np.repeat(["Cup 2023", "Euro 2025"], 8),
        }
    )
    xq = EmbeddingTable(xq_meta, vecs[xq_meta["player_id"]] + 0.01)
    m = xcomp_metrics(gallery, club, xq, Config())
    assert m["n_players"] == 8
    assert m["xcomp/all/match/all/top1"] == 1.0
    assert m["xcomp/euro_2025/window/squad/top1"] == 1.0
    assert m["xcomp/all/match/all/chance_top1"] == 1 / n
    assert m["xcomp/all/match/squad/chance_top1"] == 1 / 4  # 4 compatriots each
    assert m["club_ref/match/all/n"] == 8


def test_oov_rate() -> None:
    e = pd.DataFrame({f: ["a", None, "b", "z"] for f in CAT_FIELDS})
    vocab = {f: ["a", "b"] for f in CAT_FIELDS}
    assert oov_rate(e, vocab) == {f: 1 / 3 for f in CAT_FIELDS}
