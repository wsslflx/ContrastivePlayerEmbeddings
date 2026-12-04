"""Method-agnostic evaluation of player embeddings.

Inputs are plain tables + aligned vectors, so the baseline (M1) and the contrastive model (M2)
go through identical code:

    gallery   one row per player (profile from train matches): player_id, team_id, vec
    queries   one row per held-out query: player_id, team_id (team in the query), vec
              kind "match"  = a single held-out player-match
              kind "window" = all of a player's held-out matches pooled

Metrics
    re-ID       rank of the true player among all gallery players ("all") and among the
                gallery players of the query's own team ("teammates": team identity can't help)
    probes      linear probes on gallery vectors: position group, team, league (+ majority rate)
    neighbours  share of each player's k nearest neighbours from the same team / league,
                with the share expected under random neighbours
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from women_player_embedding.config import EvalConfig

# Per player-match columns every embedding table of samples carries.
SAMPLE_COLS: list[str] = ["match_id", "player_id", "team_id", "minutes", "split", "is_sample"]


@dataclass(frozen=True)
class EmbeddingTable:
    """Rows of `meta` aligned with `vecs` (n x d)."""

    meta: pd.DataFrame
    vecs: np.ndarray

    def __post_init__(self) -> None:
        if len(self.meta) != len(self.vecs):
            raise ValueError(f"meta has {len(self.meta)} rows but vecs has {len(self.vecs)}")

    def subset(self, mask: np.ndarray | pd.Series) -> EmbeddingTable:
        m = np.asarray(mask, dtype=bool)
        return EmbeddingTable(self.meta[m].reset_index(drop=True), self.vecs[m])


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def aggregate(
    samples: EmbeddingTable, by: Sequence[str], weight: str = "minutes"
) -> EmbeddingTable:
    """Weighted mean of (normalised) sample vectors per group, e.g. per player.

    The model path (M2) uses this to turn player-match embeddings into player profiles.
    """
    meta = samples.meta.reset_index(drop=True)
    v = l2_normalize(samples.vecs) * meta[weight].to_numpy()[:, None]
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(meta[list(by)]))
    sums = np.zeros((len(uniques), v.shape[1]))
    np.add.at(sums, codes, v)
    out_meta = pd.DataFrame(list(uniques), columns=list(by))
    out_meta[weight] = np.bincount(codes, weights=meta[weight].to_numpy())
    return EmbeddingTable(
        out_meta, (sums / out_meta[weight].to_numpy()[:, None]).astype(np.float32)
    )


def profiles(samples: EmbeddingTable, player_ids: pd.Series) -> np.ndarray:
    """Minutes-weighted player profiles (`aggregate`), rows in `player_ids` order."""
    prof = aggregate(samples, ["player_id"])
    order = pd.Series(np.arange(len(prof.meta)), index=prof.meta["player_id"])
    return prof.vecs[order.loc[np.asarray(player_ids)].to_numpy()]


def windows(queries: EmbeddingTable, by: Sequence[str] = ("player_id",)) -> EmbeddingTable:
    """Pooled queries per group (e.g. a player's held-out matches), with her main team."""
    w = aggregate(queries, by)
    w.meta["team_id"] = w.meta["player_id"].map(main_team(queries.meta))
    return w


def knn(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(indices, cosine similarities) of each row's k nearest other rows, most similar first."""
    z = l2_normalize(x)
    sims = z @ z.T
    np.fill_diagonal(sims, -np.inf)
    nn = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return nn, np.take_along_axis(sims, nn, axis=1)


def reid_metrics(
    gallery: EmbeddingTable, queries: EmbeddingTable, ks: Sequence[int], teammates_only: bool
) -> dict[str, float]:
    """Top-k accuracy and MRR of retrieving each query's player from the gallery (cosine)."""
    g_ids = gallery.meta["player_id"].to_numpy()
    g_team = gallery.meta["team_id"].to_numpy()
    pos = {pid: i for i, pid in enumerate(g_ids)}
    true = np.array([pos.get(pid, -1) for pid in queries.meta["player_id"]])
    q_team = queries.meta["team_id"].to_numpy()
    valid = true >= 0
    if teammates_only:
        valid &= g_team[np.clip(true, 0, None)] == q_team  # skip players who changed team
    if not valid.any():
        return {"n": 0.0}
    sims = l2_normalize(queries.vecs[valid]) @ l2_normalize(gallery.vecs).T
    true_v, q_team_v = true[valid], q_team[valid]
    if teammates_only:
        sims = np.where(g_team[None, :] == q_team_v[:, None], sims, -np.inf)
    true_sim = sims[np.arange(len(true_v)), true_v]
    ranks = (sims > true_sim[:, None]).sum(axis=1) + 1
    out = {"n": float(len(ranks)), "mrr": float(np.mean(1.0 / ranks))}
    for k in ks:
        out[f"top{k}"] = float(np.mean(ranks <= k))
    candidates = (
        (g_team[None, :] == q_team_v[:, None]).sum(axis=1) if teammates_only else len(g_ids)
    )
    out["chance_top1"] = float(np.mean(1.0 / np.asarray(candidates, dtype=float)))
    return out


@dataclass(frozen=True)
class LinearEraser:
    """LEACE (Belrose et al., 2023): least-squares edit after which no linear classifier
    can predict the concept better than a constant (on the fitting data).

        x' = x - W^+ P W (x - mean)

    W whitens x, and P projects onto the span of the whitened cross-covariance between x and
    the one-hot concept. Fit on gallery profiles; applying it needs no labels, so queries can
    be erased without knowing whose they are.
    """

    mean: np.ndarray
    proj: np.ndarray  # (d, d) = W^+ P W

    @classmethod
    def fit(cls, x: np.ndarray, labels: pd.Series, eps: float = 1e-8) -> LinearEraser:
        x = np.asarray(x, dtype=np.float64)
        mean = x.mean(axis=0)
        xc = x - mean
        z = pd.get_dummies(labels.astype(str)).to_numpy(dtype=np.float64)
        zc = z - z.mean(axis=0)
        evals, evecs = np.linalg.eigh(xc.T @ xc / len(x))
        keep = evals > eps * evals.max()
        v, lam = evecs[:, keep], evals[keep]
        w = v @ np.diag(lam**-0.5) @ v.T
        w_pinv = v @ np.diag(lam**0.5) @ v.T
        u, s, _ = np.linalg.svd(w @ (xc.T @ zc / len(x)), full_matrices=False)
        u = u[:, s > eps * max(s.max(), eps)]
        return cls(mean=mean, proj=w_pinv @ (u @ u.T) @ w)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - (x - self.mean) @ self.proj.T).astype(np.float32)


def probe_accuracy(x: np.ndarray, labels: pd.Series, folds: int, seed: int = 0) -> dict[str, float]:
    """Cross-validated logistic-regression accuracy, ignoring classes rarer than `folds`."""
    counts = labels.value_counts()
    keep = labels.isin(counts[counts >= folds].index).to_numpy()
    y = labels.to_numpy()[keep]
    if len(np.unique(y)) < 2:
        return {"acc": float("nan"), "majority": float("nan"), "n_classes": 0.0}
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    acc = cross_val_score(clf, x[keep], y, cv=cv, scoring="accuracy")
    return {
        "acc": float(acc.mean()),
        "majority": float(pd.Series(y).value_counts(normalize=True).iloc[0]),
        "n_classes": float(len(np.unique(y))),
    }


def neighbour_shares(x: np.ndarray, groups: dict[str, pd.Series], k: int) -> dict[str, float]:
    """Share of k nearest neighbours (cosine, excluding self) that share each group label."""
    nn, _ = knn(x, k)
    out: dict[str, float] = {}
    n = len(x)
    for name, labels in groups.items():
        lab = labels.to_numpy()
        out[f"same_{name}"] = float(np.mean(lab[nn] == lab[:, None]))
        sizes = pd.Series(lab).map(pd.Series(lab).value_counts()).to_numpy()
        out[f"same_{name}_random"] = float(np.mean((sizes - 1) / (n - 1)))
    return out


def evaluate_embeddings(
    gallery: EmbeddingTable,
    queries: dict[str, EmbeddingTable],
    cfg: EvalConfig,
    prefix: str = "",
) -> dict[str, float]:
    """All metrics, flat. `gallery.meta` needs player_id, team_id, position_group, league.

    Re-ID is reported separately for outfield players and goalkeepers (GK event vocabularies
    are so distinct that they would inflate the outfield numbers).
    """
    metrics: dict[str, float] = {}
    is_gk = (gallery.meta["position_group"] == "GK").to_numpy()
    gk_ids = set(gallery.meta.loc[is_gk, "player_id"])
    for kind, q in queries.items():
        q_gk = q.meta["player_id"].isin(gk_ids).to_numpy()
        for pop, mask in (("outfield", ~q_gk), ("gk", q_gk)):
            for scope in ("all", "teammates"):
                if pop == "gk" and scope == "teammates":
                    continue  # ~2-3 keepers per team: not meaningful
                res = reid_metrics(gallery, q.subset(mask), cfg.ks, scope == "teammates")
                for m, v in res.items():
                    metrics[f"{prefix}reid/{kind}/{pop}/{scope}/{m}"] = v

    out = gallery.subset(~is_gk)
    labels = {
        "position": out.meta["position_group"],
        "team": out.meta["team_id"].astype(str),
        "league": out.meta["league"],
    }
    for name, lab in labels.items():
        for m, v in probe_accuracy(out.vecs, lab, cfg.probe_folds).items():
            metrics[f"{prefix}probe/{name}/{m}"] = v
    nb = neighbour_shares(out.vecs, labels, cfg.n_neighbors)
    metrics.update({f"{prefix}neighbours/{k}": v for k, v in nb.items()})
    return metrics


def summary_table(metrics: dict[str, float], split: str) -> pd.DataFrame:
    """Compact human-readable view of the headline numbers."""
    rows = []
    for kind in ("match", "window"):
        for scope in ("all", "teammates"):
            base = f"{split}/reid/{kind}/outfield/{scope}"
            rows.append(
                {
                    "query": kind,
                    "candidates": scope,
                    "n": metrics.get(f"{base}/n"),
                    "top1": metrics.get(f"{base}/top1"),
                    "top5": metrics.get(f"{base}/top5"),
                    "mrr": metrics.get(f"{base}/mrr"),
                    "chance_top1": metrics.get(f"{base}/chance_top1"),
                }
            )
    return pd.DataFrame(rows)


def main_team(pm: pd.DataFrame) -> pd.Series:
    """player_id -> team with most minutes in `pm`."""
    by = pm.groupby(["player_id", "team_id"], as_index=False)["minutes"].sum()
    top = by.sort_values(["minutes", "team_id"], ascending=[False, True])
    return top.drop_duplicates("player_id").set_index("player_id")["team_id"]


def gallery_players(
    samples: pd.DataFrame, metadata: pd.DataFrame, min_minutes: float
) -> pd.DataFrame:
    """Gallery membership: players with >= `min_minutes` train minutes (from metadata).

    `samples` (match_id, player_id, team_id, minutes, split) only decides each player's
    gallery team (most train minutes). Returns player_id, team_id, position_group, league.
    """
    info = metadata.set_index("player_id")
    ids = info.index[info["train_minutes"] >= min_minutes]
    train = samples[(samples["split"] == "train") & samples["player_id"].isin(ids)]
    g = pd.DataFrame({"player_id": np.sort(train["player_id"].unique())})
    g["team_id"] = g["player_id"].map(main_team(train))
    g["position_group"] = g["player_id"].map(info["position_group"])
    g["league"] = g["player_id"].map(info["competition_name"])
    return g.reset_index(drop=True)


def sample_eval_sets(
    samples: EmbeddingTable, metadata: pd.DataFrame, split: str, min_gallery_minutes: float
) -> tuple[EmbeddingTable, dict[str, EmbeddingTable]]:
    """Gallery + queries from per-player-match vectors (the model path).

    `samples.meta` needs match_id, player_id, team_id, minutes, split, is_sample. Gallery
    profiles are minutes-weighted means of train samples; queries are `split` samples
    ("match") and their per-player pooled mean ("window").
    """
    meta = samples.meta
    gm = gallery_players(meta, metadata, min_gallery_minutes)
    in_gallery = meta["player_id"].isin(gm["player_id"])
    train = samples.subset((meta["split"] == "train") & meta["is_sample"] & in_gallery)
    gm = gm[gm["player_id"].isin(train.meta["player_id"])].reset_index(drop=True)
    gallery = EmbeddingTable(gm, profiles(train, gm["player_id"]))

    q = samples.subset((meta["split"] == split) & meta["is_sample"] & in_gallery)
    q_match = EmbeddingTable(
        q.meta[["match_id", "player_id", "team_id", "minutes"]].reset_index(drop=True), q.vecs
    )
    return gallery, {"match": q_match, "window": windows(q)}
