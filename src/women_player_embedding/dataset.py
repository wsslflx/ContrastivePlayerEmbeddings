"""Token store, augmented player-match sequences, team-aware batch sampling, collation.

A *sample* is one player-match: a contiguous slice of the token arrays built in
`features.py`. Training batches are drawn team-first (P teams x K players x V matches), so
every batch contains teammates as negatives and the model can't separate players by team
identity alone.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from jaxtyping import Bool, Float, Int
from safetensors.numpy import load_file
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from women_player_embedding.config import TrainConfig
from women_player_embedding.features import CONT_FIELDS, PITCH_X, PITCH_Y

COORD_FIELDS: tuple[str, ...] = ("x", "y", "end_x", "end_y")
PITCH_SCALE: dict[str, float] = {"x": PITCH_X, "y": PITCH_Y, "end_x": PITCH_X, "end_y": PITCH_Y}


@dataclass(frozen=True)
class TokenStore:
    """All tokens in memory plus the per-sample index (`token_index.parquet` rows)."""

    cat: np.ndarray  # int32 [n_tokens, n_cat]
    cont: np.ndarray  # float32 [n_tokens, n_cont]
    index: pd.DataFrame  # match_id, player_id, team_id, offset, length, split, minutes, ...
    cat_sizes: tuple[int, ...]
    cont_fields: tuple[str, ...]
    # Categorical field -> values (id = position + 2); None for synthetic stores.
    vocab: dict[str, list[str]] | None = None

    @classmethod
    def load(cls, features_dir: Path) -> TokenStore:
        arrays = load_file(str(features_dir / "tokens.safetensors"))
        vocab = json.loads((features_dir / "vocab.json").read_text())
        index = pd.read_parquet(features_dir / "token_index.parquet")
        return cls(
            cat=arrays["cat"],
            cont=arrays["cont"],
            index=index,
            cat_sizes=tuple(vocab["cat_sizes"][f] for f in vocab["cat_fields"]),
            cont_fields=tuple(vocab["cont_fields"]),
            vocab=vocab["vocab"],
        )

    @property
    def coord_idx(self) -> list[int]:
        return [self.cont_fields.index(f) for f in COORD_FIELDS]

    def slice(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        row = self.index.iloc[i]
        o, n = int(row["offset"]), int(row["length"])
        return self.cat[o : o + n], self.cont[o : o + n]


def synthetic_store(
    n_players: int = 24,
    n_teams: int = 3,
    matches_per_player: int = 4,
    seq_len: int = 40,
    cat_sizes: tuple[int, ...] = (6, 5, 4),
    seed: int = 0,
) -> TokenStore:
    """Small fake store for tests/profiling: each player has a stable event-type mix and zone."""
    rng = np.random.default_rng(seed)
    cats, conts, rows, offset = [], [], [], 0
    n_cont = len(CONT_FIELDS)
    for p in range(n_players):
        probs = rng.dirichlet(np.ones(cat_sizes[0] - 2) * 0.5)
        centre = rng.uniform(0.1, 0.9, size=2)
        for m in range(matches_per_player):
            n = int(rng.integers(seq_len // 2, seq_len + 1))
            cat = np.stack(
                [rng.choice(len(probs), size=n, p=probs) + 2]
                + [rng.integers(1, s, size=n) for s in cat_sizes[1:]],
                axis=1,
            ).astype(np.int32)
            cont = rng.uniform(0, 1, size=(n, n_cont)).astype(np.float32)
            cont[:, :2] = np.clip(centre + rng.normal(0, 0.05, size=(n, 2)), 0, 1)
            cats.append(cat)
            conts.append(cont)
            split = (
                "test"
                if m == matches_per_player - 1
                else "val"
                if m == matches_per_player - 2
                else "train"
            )
            rows.append(
                {
                    "match_id": m * 1000 + p // (n_players // n_teams),
                    "player_id": p,
                    "team_id": p % n_teams,
                    "offset": offset,
                    "length": n,
                    "split": split,
                    "minutes": 90.0,
                    "is_sample": True,
                    "position_group": ["CB", "CM", "CF", "GK"][p % 4],
                }
            )
            offset += n
    return TokenStore(
        cat=np.concatenate(cats),
        cont=np.concatenate(conts),
        index=pd.DataFrame(rows),
        cat_sizes=cat_sizes,
        cont_fields=CONT_FIELDS,
    )


def augment(
    cat: np.ndarray,
    cont: np.ndarray,
    rng: np.random.Generator,
    cfg: TrainConfig,
    max_len: int,
    coord_idx: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Random contiguous crop, event dropout, coordinate jitter, then cap at `max_len`."""
    n = len(cat)
    keep_n = max(1, int(round(n * rng.uniform(cfg.crop_min_frac, 1.0))))
    start = int(rng.integers(0, n - keep_n + 1))
    idx = np.arange(start, start + keep_n)
    if cfg.event_dropout > 0 and keep_n > 1:
        mask = rng.random(keep_n) >= cfg.event_dropout
        if mask.any():
            idx = idx[mask]
    if len(idx) > max_len:
        s = int(rng.integers(0, len(idx) - max_len + 1))
        idx = idx[s : s + max_len]
    cat, cont = cat[idx], cont[idx].copy()
    if cfg.jitter > 0:
        scale = np.array([cfg.jitter / v for v in PITCH_SCALE.values()], dtype=np.float32)
        noise = rng.normal(0, 1, size=(len(idx), len(coord_idx))).astype(np.float32) * scale
        cont[:, coord_idx] = np.clip(cont[:, coord_idx] + noise, 0.0, 1.0)
    return cat, cont


def subsample_to(cat: np.ndarray, cont: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic eval-time cap: evenly spaced events, keeping the whole match's coverage."""
    if len(cat) <= max_len:
        return cat, cont
    idx = np.linspace(0, len(cat) - 1, max_len).round().astype(int)
    return cat[idx], cont[idx]


class SequenceDataset(Dataset[tuple[np.ndarray, np.ndarray, int]]):
    """Item i -> (cat, cont, label) for store row `rows[i]`; augmented when `train`."""

    def __init__(
        self,
        store: TokenStore,
        rows: np.ndarray,
        labels: np.ndarray,
        max_len: int,
        train_cfg: TrainConfig | None,
        seed: int = 0,
    ) -> None:
        self.store, self.rows, self.labels = store, rows, labels
        self.max_len, self.train_cfg = max_len, train_cfg
        self.rng = np.random.default_rng(seed)
        self.coord_idx = store.coord_idx

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, int]:
        cat, cont = self.store.slice(int(self.rows[index]))
        if self.train_cfg is not None:
            cat, cont = augment(cat, cont, self.rng, self.train_cfg, self.max_len, self.coord_idx)
        else:
            cat, cont = subsample_to(cat, cont, self.max_len)
        return cat, cont, int(self.labels[index])


@dataclass
class Batch:
    cat: Int[Tensor, "batch seq field"]
    cont: Float[Tensor, "batch seq feat"]
    mask: Bool[Tensor, "batch seq"]
    labels: Int[Tensor, " batch"]

    def to(self, device: torch.device) -> Batch:
        return Batch(*(t.to(device, non_blocking=True) for t in self.astuple()))

    def astuple(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.cat, self.cont, self.mask, self.labels


def collate(items: list[tuple[np.ndarray, np.ndarray, int]], pad_multiple: int = 1) -> Batch:
    """Right-pad to the longest sequence, rounded up to `pad_multiple` (pad id 0, mask False).

    Rounding keeps the number of distinct batch shapes small; on MPS every new shape grows
    the allocator's cache, which with free-length batches filled 16 GB within minutes.
    """
    longest = max(len(c) for c, _, _ in items)
    length = -(-longest // pad_multiple) * pad_multiple
    b = len(items)
    n_cat, n_cont = items[0][0].shape[1], items[0][1].shape[1]
    cat = np.zeros((b, length, n_cat), dtype=np.int64)
    cont = np.zeros((b, length, n_cont), dtype=np.float32)
    mask = np.zeros((b, length), dtype=bool)
    for i, (c, x, _) in enumerate(items):
        cat[i, : len(c)], cont[i, : len(c)], mask[i, : len(c)] = c, x, True
    labels = np.array([lab for _, _, lab in items], dtype=np.int64)
    return Batch(
        torch.from_numpy(cat),
        torch.from_numpy(cont),
        torch.from_numpy(mask),
        torch.from_numpy(labels),
    )


class TeamBatchSampler(Sampler[list[int]]):
    """Yields batches of dataset positions: P teams x K players x V distinct matches.

    Eligible (team, player) pairs have at least V samples with that team. Teams with fewer
    than 2 eligible players are skipped; teams with fewer than K contribute what they have.
    The epoch length is chosen so that roughly every sample is seen once per epoch.

    With `cfg.batch_grouping == "league"` each batch first draws a league (weighted by its
    number of eligible teams) and then takes all its teams from that league (`team_league`).
    """

    def __init__(
        self,
        teams: np.ndarray,
        players: np.ndarray,
        cfg: TrainConfig,
        seed: int,
        team_league: dict[int, str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.seed = seed
        self.epoch = 0
        groups: dict[int, dict[int, list[int]]] = {}
        for pos, (t, p) in enumerate(zip(teams.tolist(), players.tolist(), strict=True)):
            groups.setdefault(t, {}).setdefault(p, []).append(pos)
        self.groups = {
            t: {p: np.array(ix) for p, ix in ps.items() if len(ix) >= cfg.views_per_player}
            for t, ps in groups.items()
        }
        self.groups = {t: ps for t, ps in self.groups.items() if len(ps) >= 2}
        if not self.groups:
            raise ValueError("No team has two players with enough samples for contrastive pairs")
        self.teams = np.array(sorted(self.groups))
        n_samples = sum(len(ix) for ps in self.groups.values() for ix in ps.values())
        self.n_batches = max(1, n_samples // cfg.batch_size)
        # Team pools a batch is drawn from: one per league, or a single pool of all teams.
        if cfg.batch_grouping == "league":
            if team_league is None:
                raise ValueError("batch_grouping='league' needs team_league")
            missing = [int(t) for t in self.teams if int(t) not in team_league]
            if missing:
                raise ValueError(f"No league for teams {missing[:5]}")
            by_league: dict[str, list[int]] = {}
            for t in self.teams.tolist():
                by_league.setdefault(team_league[t], []).append(t)
            self.pools = [np.array(ts) for _, ts in sorted(by_league.items())]
        else:
            self.pools = [self.teams]
        sizes = np.array([len(p) for p in self.pools], dtype=float)
        self.pool_probs = sizes / sizes.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed * 10_007 + self.epoch)
        cfg = self.cfg
        for _ in range(self.n_batches):
            # Draw a pool only when there are several: keeps "mixed" batches identical to M2.
            k = rng.choice(len(self.pools), p=self.pool_probs) if len(self.pools) > 1 else 0
            pool = self.pools[k]
            n_t = min(cfg.teams_per_batch, len(pool))
            batch: list[int] = []
            for t in rng.choice(pool, size=n_t, replace=False):
                players = self.groups[int(t)]
                ids = np.array(sorted(players))
                chosen = rng.choice(ids, size=min(cfg.players_per_team, len(ids)), replace=False)
                for p in chosen:
                    batch.extend(
                        rng.choice(
                            players[int(p)], size=cfg.views_per_player, replace=False
                        ).tolist()
                    )
            yield batch
