"""Foot/side invariance by mirror symmetrisation (no retraining).

Mirroring a player-match flips the pitch across its long axis (y -> 80 - y, also for end
locations) and swaps left/right body parts. A mirrored left-footed left winger is then a
right-footed right winger with the same actions, which is an ordinary in-distribution input.

The symmetric embedding of a sequence is normalise(e(seq) + e(mirror(seq))) with unit-normalised
e. Mirroring twice is the identity, so the result is exactly invariant to mirroring: absolute
side and absolute foot carry no signal any more. The relation between them survives (a
left-footer on the right stays different from a left-footer on the left), because both flip
together.

`run_mirror_eval` compares the raw and the symmetric vector of `export.model_run`: re-ID and
probes on val/test, mirrored queries against the raw gallery (how mirror-sensitive the raw
model is), and neighbour agreement in foot / side / position / league on the export population.
Writes `outputs/<model_run>/mirror/metrics.json`.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import numpy as np
import pandas as pd

from women_player_embedding.config import Config
from women_player_embedding.dataset import TokenStore
from women_player_embedding.evaluate import (
    EmbeddingTable,
    aggregate,
    evaluate_embeddings,
    l2_normalize,
    sample_eval_sets,
)
from women_player_embedding.features import CAT_FIELDS

log = logging.getLogger(__name__)

Y_FIELDS: tuple[str, ...] = ("y", "end_y")  # normalised to [0, 1] across the pitch
MIRROR_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "body_part": (("Left Foot", "Right Foot"), ("Left Hand", "Right Hand")),
}
SAMPLE_COLS = ["match_id", "player_id", "team_id", "minutes", "split", "is_sample"]


def mirror_store(store: TokenStore) -> TokenStore:
    """Copy of `store` with every sequence mirrored (y flipped, left/right tokens swapped)."""
    if store.vocab is None:
        raise ValueError("mirroring needs the vocabulary (TokenStore.load)")
    cat, cont = store.cat.copy(), store.cont.copy()
    for f in Y_FIELDS:
        j = store.cont_fields.index(f)
        cont[:, j] = 1.0 - cont[:, j]
    for field, pairs in MIRROR_PAIRS.items():
        j = CAT_FIELDS.index(field)
        ids = {v: i + 2 for i, v in enumerate(store.vocab[field])}
        col, out = cat[:, j], cat[:, j].copy()
        for a, b in pairs:
            if a in ids and b in ids:
                out[col == ids[a]] = ids[b]
                out[col == ids[b]] = ids[a]
        cat[:, j] = out
    return dataclasses.replace(store, cat=cat, cont=cont)


def symmetrize(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mirror-invariant combination of a sequence's and its mirror's embedding."""
    return l2_normalize(l2_normalize(a) + l2_normalize(b)).astype(np.float32)


def side_of(position: str) -> str:
    p = str(position)
    return "left" if "Left" in p else "right" if "Right" in p else "centre"


def attribute_agreement(
    x: np.ndarray, labels: pd.Series, k: int, only: str | None = None
) -> tuple[float, float]:
    """(share of k nearest neighbours with the same label, share expected at random),
    over all players or only those whose label is `only`."""
    z = l2_normalize(x)
    sims = z @ z.T
    np.fill_diagonal(sims, -np.inf)
    nn = np.argsort(-sims, axis=1)[:, :k]
    lab = labels.astype(str).to_numpy()
    mask = np.ones(len(lab), dtype=bool) if only is None else lab == only
    same = lab[nn] == lab[:, None]
    freq = pd.Series(lab).value_counts(normalize=True)
    return float(same[mask].mean()), float(freq.loc[lab[mask]].mean())


def sample_vectors(
    rcfg: Config, store: TokenStore, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(raw, mirrored) retrieval vectors of `rcfg`'s best checkpoint for store rows."""
    from women_player_embedding.train import embed_rows, inference_device, load_best

    device = inference_device()
    model = load_best(rcfg, store).to(device)
    pick = 0 if rcfg.train.retrieval == "pre_head" else 1
    args = (rows, rcfg.features.max_len, rcfg.train.eval_batch_size, device)
    raw = embed_rows(model, store, *args)[pick]
    mirrored = embed_rows(model, mirror_store(store), *args)[pick]
    return raw, mirrored


def embed_all(cfg: Config) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(sample meta, raw, mirrored) for every qualifying player-match of export.model_run."""
    from women_player_embedding.index import run_config

    store = TokenStore.load(cfg.data.features_dir)
    rows = np.flatnonzero(store.index["is_sample"].to_numpy())
    meta = store.index.iloc[rows][SAMPLE_COLS].reset_index(drop=True)
    return meta, *sample_vectors(run_config(cfg), store, rows)


VARIANTS = ("symmetric", "full")  # foot/side-agnostic (default) | with foot and side


def player_profiles(rcfg: Config, player_ids: pd.Series) -> dict[str, np.ndarray]:
    """L2-normalised season profiles per variant, rows in `player_ids` order.

    A profile is the minutes-weighted mean of normalised player-match vectors over all
    qualifying club matches; "symmetric" uses the mirror-symmetrised match vectors.
    """
    store = TokenStore.load(rcfg.data.features_dir)
    idx = store.index
    rows = np.flatnonzero((idx["is_sample"] & idx["player_id"].isin(player_ids)).to_numpy())
    raw, mirrored = sample_vectors(rcfg, store, rows)
    meta = idx.iloc[rows][["player_id", "minutes"]].reset_index(drop=True)
    out = {}
    for name, vecs in (("symmetric", symmetrize(raw, mirrored)), ("full", raw)):
        prof = aggregate(EmbeddingTable(meta, vecs), ["player_id"])
        order = pd.Series(np.arange(len(prof.meta)), index=prof.meta["player_id"])
        out[name] = l2_normalize(prof.vecs[order.loc[player_ids.to_numpy()].to_numpy()])
    return {k: v.astype(np.float32) for k, v in out.items()}


SUMMARY: dict[str, str] = {
    "test match MRR": "test/reid/match/outfield/all/mrr",
    "test mates MRR": "test/reid/match/outfield/teammates/mrr",
    "test window top1": "test/reid/window/outfield/all/top1",
    "val mates MRR": "val/reid/match/outfield/teammates/mrr",
    "position probe": "test/probe/position/acc",
    "team probe": "test/probe/team/acc",
    "league probe": "test/probe/league/acc",
    "mirrored-query MRR": "mirror_query/test/reid/match/outfield/all/mrr",
    "foot NN, left-footers": "nn/foot_left",
    "foot NN, all": "nn/foot",
    "side NN": "nn/side",
    "position NN": "nn/position",
    "league NN": "nn/league",
}


def run_mirror_eval(cfg: Config) -> dict[str, float]:
    from women_player_embedding.train import run_dir

    meta, raw, mirrored = embed_all(cfg)
    players = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")
    variants = {"raw": raw, "symmetric": symmetrize(raw, mirrored)}
    min_g = cfg.eval.min_gallery_minutes
    metrics: dict[str, float] = {}
    for name, vecs in variants.items():
        table = EmbeddingTable(meta, vecs)
        for split in ("val", "test"):
            g, q = sample_eval_sets(table, players, split, min_g)
            metrics |= evaluate_embeddings(g, q, cfg.eval, prefix=f"{name}/{split}/")

    # Mirror sensitivity of the raw model: raw gallery, mirrored test queries.
    g, _ = sample_eval_sets(EmbeddingTable(meta, raw), players, "test", min_g)
    _, qm = sample_eval_sets(EmbeddingTable(meta, mirrored), players, "test", min_g)
    res = evaluate_embeddings(g, qm, cfg.eval, prefix="mirror_query/test/")
    metrics |= {f"raw/{k}": v for k, v in res.items() if "/reid/" in k}

    # Neighbour agreement on the export population (season profiles over all matches).
    pop = players[players["minutes"] >= cfg.export.min_minutes].reset_index(drop=True)
    attrs = {
        "foot": pop["preferred_foot"],
        "side": pop["main_position"].map(side_of),
        "position": pop["position_group"],
        "league": pop["competition_name"],
    }
    k = cfg.eval.n_neighbors
    for name, vecs in variants.items():
        prof = aggregate(EmbeddingTable(meta, vecs), ["player_id"])
        order = pd.Series(np.arange(len(prof.meta)), index=prof.meta["player_id"])
        x = prof.vecs[order.loc[pop["player_id"]].to_numpy()]
        for a, labels in attrs.items():
            same, rnd = attribute_agreement(x, labels, k)
            metrics[f"{name}/nn/{a}"], metrics[f"{name}/nn/{a}_random"] = same, rnd
        same, rnd = attribute_agreement(x, attrs["foot"], k, only="left")
        metrics[f"{name}/nn/foot_left"], metrics[f"{name}/nn/foot_left_random"] = same, rnd

    out = run_dir(cfg.model_copy(update={"run_name": cfg.export.model_run})) / "mirror"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True))
    with pd.option_context("display.width", 200):
        log.info("mirror symmetrisation (%s):\n%s", cfg.export.model_run, summary_frame(metrics))
    return metrics


def summary_frame(metrics: dict[str, float]) -> pd.DataFrame:
    rows = {}
    for label, key in SUMMARY.items():
        row = {v: metrics.get(f"{v}/{key}") for v in ("raw", "symmetric")}
        rnd = metrics.get(f"raw/{key}_random")
        row["random"] = rnd
        rows[label] = row
    return pd.DataFrame(rows).T.round(3)
