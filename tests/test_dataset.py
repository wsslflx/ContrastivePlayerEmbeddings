from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from women_player_embedding.config import TrainConfig
from women_player_embedding.dataset import (
    TeamBatchSampler,
    TokenStore,
    augment,
    collate,
    subsample_to,
)


def test_augment_bounds(store: TokenStore) -> None:
    cfg = TrainConfig(crop_min_frac=0.6, event_dropout=0.2, jitter=3.0)
    cat, cont = store.slice(0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        c2, x2 = augment(cat, cont, rng, cfg, max_len=15, coord_idx=store.coord_idx)
        assert 1 <= len(c2) <= 15
        assert len(c2) == len(x2)
        assert x2[:, store.coord_idx].min() >= 0 and x2[:, store.coord_idx].max() <= 1
    np.testing.assert_array_equal(cont, store.slice(0)[1])  # jitter didn't modify the store


def test_augment_keeps_order() -> None:
    cfg = TrainConfig(crop_min_frac=0.5, event_dropout=0.3, jitter=0.0)
    cat = np.arange(100, dtype=np.int32)[:, None]
    cont = np.zeros((100, 4), dtype=np.float32)
    c2, _ = augment(cat, cont, np.random.default_rng(1), cfg, max_len=100, coord_idx=[0, 1, 2, 3])
    assert np.all(np.diff(c2[:, 0]) > 0)
    assert len(c2) >= 1


def test_subsample_to_is_deterministic_and_spans_match() -> None:
    cat = np.arange(1000, dtype=np.int32)[:, None]
    cont = np.zeros((1000, 3), dtype=np.float32)
    c1, _ = subsample_to(cat, cont, 100)
    c2, _ = subsample_to(cat, cont, 100)
    assert len(c1) == 100 and np.array_equal(c1, c2)
    assert c1[0, 0] == 0 and c1[-1, 0] == 999
    short, _ = subsample_to(cat[:10], cont[:10], 100)
    assert len(short) == 10


def test_collate_pads_and_masks() -> None:
    items = [
        (np.ones((3, 2), np.int32), np.ones((3, 5), np.float32), 7),
        (np.ones((5, 2), np.int32), np.ones((5, 5), np.float32), 9),
    ]
    b = collate(items)
    assert b.cat.shape == (2, 5, 2) and b.cont.shape == (2, 5, 5)
    assert b.mask.sum(dim=1).tolist() == [3, 5]
    assert b.cat[0, 3:].eq(0).all()
    assert b.labels.tolist() == [7, 9]
    padded = collate(items, pad_multiple=4)
    assert padded.cat.shape[1] == 8 and padded.mask.sum().item() == 8


def test_team_batch_sampler_structure() -> None:
    cfg = TrainConfig(teams_per_batch=2, players_per_team=3, views_per_player=2)
    # 3 teams x 4 players x 3 samples; player 99 (team 0) has a single sample -> ineligible
    teams, players = [], []
    for t in range(3):
        for p in range(4):
            teams += [t] * 3
            players += [t * 10 + p] * 3
    teams.append(0)
    players.append(99)
    sampler = TeamBatchSampler(np.array(teams), np.array(players), cfg, seed=0)
    players_arr, teams_arr = np.array(players), np.array(teams)
    batches = list(sampler)
    assert len(batches) == len(sampler) == (36 // 12)
    for batch in batches:
        assert len(batch) == len(set(batch)) == 12  # distinct samples
        per_player = Counter(players_arr[batch].tolist())
        assert set(per_player.values()) == {2} and len(per_player) == 6
        assert len(set(teams_arr[batch].tolist())) == 2
        assert 99 not in per_player
    sampler.set_epoch(0)
    assert list(sampler) == batches  # deterministic per epoch
    sampler.set_epoch(1)
    assert list(sampler) != batches


def test_team_batch_sampler_league_grouping() -> None:
    cfg = TrainConfig(teams_per_batch=2, players_per_team=2, views_per_player=2)
    teams, players = [], []
    for t in range(4):
        for p in range(3):
            teams += [t] * 2
            players += [t * 10 + p] * 2
    league = {0: "A", 1: "A", 2: "B", 3: "B"}
    teams_arr = np.array(teams)
    grouped = TeamBatchSampler(
        teams_arr,
        np.array(players),
        cfg.model_copy(update={"batch_grouping": "league"}),
        0,
        team_league=league,
    )
    for batch in grouped:
        assert len({league[t] for t in teams_arr[batch].tolist()}) == 1
    with pytest.raises(ValueError, match="team_league"):
        TeamBatchSampler(
            teams_arr, np.array(players), cfg.model_copy(update={"batch_grouping": "league"}), 0
        )
    # "mixed" ignores leagues and keeps the M2 batch order
    mixed = TeamBatchSampler(teams_arr, np.array(players), cfg, 0, team_league=league)
    assert list(mixed) == list(TeamBatchSampler(teams_arr, np.array(players), cfg, 0))
