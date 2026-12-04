"""Interactive map of the player embedding spaces (baseline and model) as one HTML file.

Population: players with at least `export.min_minutes` minutes over the whole season (the
same players as the export).
Each player's vector pools all of her qualifying matches (train + val + test): this is an
exploration view, not an evaluation, so no split is held out here.

Projections (PCA 2D/3D, UMAP 2D) are only for looking. The neighbour lists are computed with
cosine similarity in the full embedding space, which is what retrieval will use.

The page is written to `outputs/viz/player_space.html`. It holds aggregated analysis only
(season stats, percentiles, projections, neighbour lists: no events, no embedding vectors) and
carries the StatsBomb logo and attribution, so it can be published as analysis
(`scripts/publish_viz.sh`, GitHub Pages). `check_publishable` enforces that before upload.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from women_player_embedding.baseline import season_baseline
from women_player_embedding.config import Config
from women_player_embedding.evaluate import knn, l2_normalize
from women_player_embedding.features import POSITION_GROUP_ORDER, load_player_metadata
from women_player_embedding.stats import STATS, player_stats
from women_player_embedding.train import run_dir

log = logging.getLogger(__name__)

TEMPLATE = Path(__file__).with_name("viz_template.html")
N_NEIGHBOURS = 10
# Everything the published page may contain (checked by `check_publishable`).
PAYLOAD_KEYS = {"generated", "min_minutes", "repo_url", "players", "spaces", "stats"}
SPACE_KEYS = {"key", "label", "dim", "nn", "sims", "pca2", "pca3", "umap2", "pca_var"}
PLAYER_KEYS = {"id", "name", "team", "league", "pos", "position", "foot", "minutes"}
STATS_KEYS = {"defs", "values", "pct", "heat", "grid"}
MAX_PROJECTION_DIM = 3


def population(meta: pd.DataFrame, min_minutes: float) -> pd.DataFrame:
    keep = meta[meta["minutes"] >= min_minutes].copy()
    keep["position_group"] = pd.Categorical(
        keep["position_group"], categories=[*POSITION_GROUP_ORDER, "UNK"]
    )
    return keep.sort_values(["position_group", "player_name"]).reset_index(drop=True)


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
    nn, sims = knn(x, k)
    return nn.tolist(), np.round(sims, 3).tolist()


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


def stats_payload(cfg: Config, players: pd.DataFrame, season: pd.DataFrame) -> dict[str, Any]:
    values, pct, heat = player_stats(cfg, players, season)
    return {
        "defs": [{"key": s.key, "label": s.label, "group": s.group, "fmt": s.fmt} for s in STATS],
        "values": _rows(values, 2),
        "pct": _rows(pct, 0),
        "heat": _rows(heat, 3),
        "grid": [cfg.baseline.grid_x, cfg.baseline.grid_y],
    }


def logo_data_uri(path: Path) -> str:
    """The StatsBomb logo inlined, so the page stays one self-contained file ("" if absent)."""
    if not path.exists():
        log.warning("StatsBomb logo %s missing: the page can't be published without it", path)
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def read_payload(page: str) -> dict[str, Any]:
    match = re.search(r"const DATA = (\{.*?\});\n", page, re.S)
    if match is None:
        raise ValueError("no embedded DATA payload found")
    return json.loads(match.group(1).replace("<\\/", "</"))


def check_publishable(path: Path) -> None:
    """Fail unless the page is safe to publish: StatsBomb logo + attribution present and the
    payload holds only the aggregated fields we intend to share (no events, no embedding
    vectors beyond 2D/3D projections)."""
    page = path.read_text()
    problems = []
    if 'src="data:image/png;base64,' not in page:
        problems.append("StatsBomb logo not embedded (viz.logo)")
    if "StatsBomb Public Data User Agreement" not in page:
        problems.append("attribution text missing")
    data = read_payload(page)
    if set(data) != PAYLOAD_KEYS:
        problems.append(f"unexpected payload keys: {sorted(set(data) ^ PAYLOAD_KEYS)}")
    for sp in data.get("spaces", []):
        if set(sp) - SPACE_KEYS:
            problems.append(f"space {sp.get('key')}: extra fields {sorted(set(sp) - SPACE_KEYS)}")
        for view in ("pca2", "pca3", "umap2"):
            if any(len(row) > MAX_PROJECTION_DIM for row in sp.get(view, [])):
                problems.append(f"space {sp.get('key')}: {view} has more than 3 dimensions")
    if any(set(p) - PLAYER_KEYS for p in data.get("players", [])):
        problems.append("player records carry unexpected fields")
    if set(data.get("stats", {})) - STATS_KEYS:
        problems.append("stats payload carries unexpected fields")
    if problems:
        raise ValueError(f"{path} is not publishable:\n- " + "\n- ".join(problems))
    log.info("%s is publishable (%.1f MB, %d players)", path, len(page) / 1e6, len(data["players"]))


def build_viz(cfg: Config, out: Path | None = None) -> Path:
    players = population(load_player_metadata(cfg.data.features_dir), cfg.export.min_minutes)
    ids = players["player_id"]
    embedder, season = season_baseline(cfg, ids)

    spaces = [space_payload("baseline", "Stats baseline", embedder.transform(season))]
    best = run_dir(cfg) / "best" / "model.safetensors"
    if best.exists():
        from women_player_embedding.index import run_config
        from women_player_embedding.mirror import player_profiles

        prof = player_profiles(run_config(cfg, cfg.run_name), ids)
        spaces = [
            space_payload("model", "Model · foot-agnostic", prof["symmetric"]),
            space_payload("model_full", "Model · with foot/side", prof["full"]),
            *spaces,
        ]
    else:
        log.warning("No checkpoint at %s: page shows the baseline only", best)

    payload = {
        "generated": date.today().isoformat(),
        "min_minutes": cfg.export.min_minutes,
        "repo_url": cfg.viz.repo_url,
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
        "stats": stats_payload(cfg, players, season),
    }
    out = out or cfg.train.output_dir / "viz" / "player_space.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    out.write_text(page.replace("/*__LOGO__*/", logo_data_uri(cfg.viz.logo)))
    log.info("Wrote %s (%d players, spaces: %s)", out, len(players), [s["key"] for s in spaces])
    return out
