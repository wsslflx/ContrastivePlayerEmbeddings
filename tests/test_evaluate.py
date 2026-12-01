from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from women_player_embedding.config import EvalConfig
from women_player_embedding.evaluate import (
    EmbeddingTable,
    LinearEraser,
    aggregate,
    evaluate_embeddings,
    neighbour_shares,
    reid_metrics,
)


def _gallery(n_teams: int = 4, per_team: int = 6, dim: int = 16, seed: int = 0) -> EmbeddingTable:
    rng = np.random.default_rng(seed)
    n = n_teams * per_team
    meta = pd.DataFrame(
        {
            "player_id": np.arange(n),
            "team_id": np.repeat(np.arange(n_teams), per_team),
            "position_group": np.tile(["CB", "FB", "CM", "W", "CF", "GK"], n_teams),
            "league": np.repeat(["A", "B"], n // 2),
        }
    )
    return EmbeddingTable(meta, rng.normal(size=(n, dim)).astype(np.float32))


def test_reid_perfect_and_random() -> None:
    g = _gallery()
    q = EmbeddingTable(g.meta[["player_id", "team_id"]], g.vecs + 1e-3)
    res = reid_metrics(g, q, ks=(1, 5), teammates_only=False)
    assert res["top1"] == 1.0 and res["mrr"] == 1.0 and res["n"] == len(g.meta)

    rng = np.random.default_rng(1)
    q_rand = EmbeddingTable(q.meta, rng.normal(size=g.vecs.shape).astype(np.float32))
    res = reid_metrics(g, q_rand, ks=(1,), teammates_only=False)
    assert res["top1"] < 0.3
    assert res["chance_top1"] == pytest.approx(1 / len(g.meta))


def test_reid_teammates_restricts_candidates() -> None:
    g = _gallery()
    # Query = a *teammate's* vector: wrong globally, but the true player still ranks within team
    # only if candidates are restricted. Make each query identical to the next team's player.
    vecs = g.vecs.copy()
    other_team = (g.meta["player_id"] + 6) % len(g.meta)  # same slot, next team
    q = EmbeddingTable(g.meta[["player_id", "team_id"]], vecs[other_team] + 0.5 * vecs)
    all_res = reid_metrics(g, q, ks=(1,), teammates_only=False)
    mate_res = reid_metrics(g, q, ks=(1,), teammates_only=True)
    assert mate_res["top1"] > all_res["top1"]
    assert mate_res["chance_top1"] == pytest.approx(1 / 6)


def test_reid_skips_unknown_and_team_changers() -> None:
    g = _gallery()
    q_meta = pd.DataFrame({"player_id": [0, 999, 1], "team_id": [0, 0, 3]})
    q = EmbeddingTable(q_meta, g.vecs[[0, 0, 1]])
    assert reid_metrics(g, q, ks=(1,), teammates_only=False)["n"] == 2  # 999 not in gallery
    assert reid_metrics(g, q, ks=(1,), teammates_only=True)["n"] == 1  # player 1 changed team


def test_aggregate_minutes_weighted() -> None:
    meta = pd.DataFrame({"player_id": [1, 1, 2], "minutes": [90.0, 30.0, 45.0]})
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]], dtype=np.float32)
    out = aggregate(EmbeddingTable(meta, vecs), by=["player_id"])
    assert out.meta["player_id"].tolist() == [1, 2]
    assert out.meta["minutes"].tolist() == [120.0, 45.0]
    np.testing.assert_allclose(out.vecs[0], [0.75, 0.25])
    np.testing.assert_allclose(out.vecs[1], [0.0, 1.0])  # vectors are L2-normalised first


def test_neighbour_shares_detects_team_clusters() -> None:
    rng = np.random.default_rng(0)
    team = pd.Series(np.repeat(np.arange(5), 10))
    centres = rng.normal(size=(5, 8)) * 5
    x = centres[team.to_numpy()] + rng.normal(size=(50, 8))
    res = neighbour_shares(x, {"team": team}, k=5)
    assert res["same_team"] > 0.9
    assert res["same_team_random"] == pytest.approx(9 / 49)


def test_evaluate_embeddings_keys() -> None:
    g = _gallery(n_teams=6, per_team=6)
    q = EmbeddingTable(g.meta[["player_id", "team_id"]], g.vecs)
    m = evaluate_embeddings(g, {"match": q}, EvalConfig(probe_folds=2), prefix="test/")
    assert m["test/reid/match/outfield/all/top1"] == 1.0
    assert m["test/reid/match/gk/all/n"] == 6
    assert "test/probe/position/acc" in m and "test/neighbours/same_team" in m


def test_linear_eraser_removes_league_means_and_keeps_rest() -> None:
    rng = np.random.default_rng(0)
    labels = pd.Series(np.repeat(["A", "B", "C"], 100))
    offsets = {"A": 0.0, "B": 2.0, "C": -1.5}
    x = rng.normal(size=(300, 8))
    x[:, 0] += labels.map(offsets).to_numpy()  # league lives in dim 0 only
    eraser = LinearEraser.fit(x, labels)
    y = eraser(x)
    means = pd.DataFrame(y).groupby(labels.to_numpy()).mean().to_numpy()
    assert np.allclose(means, means[0], atol=1e-5)  # no linear league signal left
    assert np.linalg.matrix_rank(x - y, tol=1e-6) <= 2  # edits at most k-1 directions
    assert np.argmax(((x - y) ** 2).mean(axis=0)) == 0  # the edit is mostly the league dim
