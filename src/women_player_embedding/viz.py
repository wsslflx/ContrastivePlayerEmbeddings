"""Interactive map of the player embedding spaces (baseline and model) as one HTML file.

Population: players with at least `eval.min_gallery_minutes` minutes over the whole season.
Each player's vector pools all of her qualifying matches (train + val + test): this is an
exploration view, not an evaluation, so no split is held out here.

Projections (PCA 2D/3D, UMAP 2D) are only for looking. The neighbour lists are computed with
cosine similarity in the full embedding space, which is what retrieval will use.

The page is written to `outputs/viz/player_space.html` and stays local: it contains values
derived from StatsBomb data, which must not be redistributed.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from women_player_embedding.baseline import fit_baseline, load_counts, pool
from women_player_embedding.config import Config
from women_player_embedding.dataset import TokenStore
from women_player_embedding.evaluate import EmbeddingTable, aggregate, l2_normalize
from women_player_embedding.features import POSITION_GROUP_ORDER
from women_player_embedding.stats import STATS, player_stats
from women_player_embedding.train import embed_rows, load_best, run_dir

log = logging.getLogger(__name__)

TEMPLATE = Path(__file__).with_name("viz_template.html")
N_NEIGHBOURS = 10


def population(meta: pd.DataFrame, min_minutes: float) -> pd.DataFrame:
    keep = meta[meta["minutes"] >= min_minutes].copy()
    keep["position_group"] = pd.Categorical(
        keep["position_group"], categories=[*POSITION_GROUP_ORDER, "UNK"]
    )
    return keep.sort_values(["position_group", "player_name"]).reset_index(drop=True)


def baseline_vectors(cfg: Config, players: pd.Series) -> np.ndarray:
    """Baseline fitted exactly as in evaluation (train profiles), applied to full seasons."""
    counts, meta = load_counts(cfg)
    embedder, _, _ = fit_baseline(cfg, counts, meta)
    season = pool(counts[counts["player_id"].isin(players)], ["player_id"])
    season = season.set_index("player_id").loc[players.to_numpy()].reset_index()
    return embedder.transform(season)


def model_vectors(cfg: Config, players: pd.Series, device: torch.device) -> np.ndarray:
    store = TokenStore.load(cfg.data.features_dir)
    model = load_best(cfg, store).to(device)
    idx = store.index
    rows = np.flatnonzero((idx["is_sample"] & idx["player_id"].isin(players)).to_numpy())
    rep, z = embed_rows(model, store, rows, cfg.features.max_len, cfg.train.eval_batch_size, device)
    vecs = rep if cfg.train.retrieval == "pre_head" else z
    meta = idx.iloc[rows][["player_id", "minutes"]].reset_index(drop=True)
    prof = aggregate(EmbeddingTable(meta, vecs), ["player_id"])
    order = pd.Series(np.arange(len(prof.meta)), index=prof.meta["player_id"])
    return prof.vecs[order.loc[players.to_numpy()].to_numpy()]


def projections(x: np.ndarray, seed: int = 0) -> dict[str, Any]:
    import umap

    z = l2_normalize(x)
    pca = PCA(n_components=3, random_state=seed).fit(z)
    p = pca.transform(z)
    u = umap.UMAP(
        n_neighbors=15,
        min_dist=0.15,
        metric="cosine",
        random_state=seed,
        n_jobs=1,
        compatibility_layout=True,  # pin the 0.5.x layout; the default changes in a later release
    ).fit_transform(z)
    return {
        "pca2": np.round(p[:, :2], 4).tolist(),
        "pca3": np.round(p, 4).tolist(),
        "umap2": np.round(np.asarray(u), 4).tolist(),
        "pca_var": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    }


def neighbours(x: np.ndarray, k: int) -> tuple[list[list[int]], list[list[float]]]:
    z = l2_normalize(x)
    sims = z @ z.T
    np.fill_diagonal(sims, -np.inf)
    nn = np.argsort(-sims, axis=1)[:, :k]
    return nn.tolist(), np.round(np.take_along_axis(sims, nn, axis=1), 3).tolist()


def space_payload(name: str, label: str, x: np.ndarray) -> dict[str, Any]:
    nn, sims = neighbours(x, N_NEIGHBOURS)
    log.info("projecting %s (%d x %d)", name, *x.shape)
    return {"key": name, "label": label, "dim": int(x.shape[1]), "nn": nn, "sims": sims} | (
        projections(x)
    )


def _rows(df: pd.DataFrame, decimals: int) -> list[list[float | None]]:
    """Rounded rows with NaN -> None (JSON null)."""
    arr = df.to_numpy(dtype=float).round(decimals)
    return [[None if np.isnan(v) else float(v) for v in row] for row in arr]


def stats_payload(cfg: Config, players: pd.DataFrame) -> dict[str, Any]:
    values, pct, heat = player_stats(cfg, players)
    return {
        "defs": [{"key": s.key, "label": s.label, "group": s.group, "fmt": s.fmt} for s in STATS],
        "values": _rows(values, 2),
        "pct": _rows(pct, 0),
        "heat": _rows(heat, 3),
        "grid": [cfg.baseline.grid_x, cfg.baseline.grid_y],
    }


def build_viz(cfg: Config, out: Path | None = None) -> Path:
    meta = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")
    players = population(meta, cfg.eval.min_gallery_minutes)
    ids = players["player_id"]

    spaces = [space_payload("baseline", "Stats baseline", baseline_vectors(cfg, ids))]
    best = run_dir(cfg) / "best" / "model.safetensors"
    if best.exists():
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if torch.cuda.is_available():
            device = torch.device("cuda")
        x = model_vectors(cfg, ids, device)
        spaces.insert(0, space_payload("model", f"Model · {cfg.run_name}", x))
    else:
        log.warning("No checkpoint at %s: page shows the baseline only", best)

    payload = {
        "generated": date.today().isoformat(),
        "min_minutes": cfg.eval.min_gallery_minutes,
        "players": [
            {
                "id": int(r["player_id"]),
                "name": str(r["player_name"]),
                "team": str(r["team_name"]),
                "league": str(r["competition_name"]),
                "pos": str(r["position_group"]),
                "position": str(r["main_position"]),
                "foot": str(r["preferred_foot"]),
                "minutes": round(float(r["minutes"])),
            }
            for r in players.to_dict("records")
        ],
        "spaces": spaces,
        "stats": stats_payload(cfg, players),
    }
    out = out or cfg.train.output_dir / "viz" / "player_space.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(TEMPLATE.read_text().replace("/*__DATA__*/null", data))
    log.info("Wrote %s (%d players, spaces: %s)", out, len(players), [s["key"] for s in spaces])
    return out
