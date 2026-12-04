"""Non-deep baseline: aggregated style statistics + heatmaps -> standardise -> PCA.

Everything starts from a *count table*: one row per player-match holding only summable
quantities (event counts, sums of lengths/xG, minutes, possession minutes). Any grouping
(a single match, a player's train matches, a test window) is then a sum of rows, and the
features are computed from the pooled counts. This keeps small-sample ratios honest (pooled,
not averaged) and lets the same code embed a single match or a whole season.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from women_player_embedding.config import BaselineConfig, Config, dump_config
from women_player_embedding.evaluate import (
    EmbeddingTable,
    evaluate_embeddings,
    gallery_players,
    main_team,
    summary_table,
)
from women_player_embedding.features import PITCH_X, PITCH_Y, load_player_metadata
from women_player_embedding.utils import init_wandb

log = logging.getLogger(__name__)

GOAL_X, GOAL_Y = PITCH_X, PITCH_Y / 2
TOUCH_TYPES = frozenset(
    {
        "Pass",
        "Carry",
        "Ball Receipt*",
        "Dribble",
        "Shot",
        "Miscontrol",
        "Dispossessed",
        "Clearance",
        "Ball Recovery",
        "Interception",
        "Block",
        "Shield",
        "50/50",
        "Goal Keeper",
    }
)
DEF_KINDS: dict[str, str] = {
    "pressure": "Pressure",
    "recovery": "Ball Recovery",
    "interception": "Interception",
    "block": "Block",
    "clearance": "Clearance",
    "dribbled_past": "Dribbled Past",
    "foul": "Foul Committed",
}
ACTION_KINDS: dict[str, str] = {
    "pass": "Pass",
    "carry": "Carry",
    "dribble": "Dribble",
    "shot": "Shot",
    "miscontrol": "Miscontrol",
    "dispossessed": "Dispossessed",
}
KEY = ["match_id", "player_id"]


def _dist_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    return pd.Series(np.hypot(GOAL_X - x, GOAL_Y - y), index=x.index)


def _in_box(x: pd.Series, y: pd.Series) -> pd.Series:
    return (x >= 102) & (y >= 18) & (y <= 62)


def _grid_cells(x: pd.Series, y: pd.Series, gx: int, gy: int, fold: bool) -> pd.Series:
    """Flat cell id on a gx * gy grid. `fold` maps y to distance from the centre line."""
    yy = (y - GOAL_Y).abs() * 2 if fold else y  # folded y in [0, PITCH_Y] as well
    ix = (x / PITCH_X * gx).astype(int).clip(0, gx - 1)
    iy = (yy / PITCH_Y * gy).astype(int).clip(0, gy - 1)
    return ix * gy + iy


def count_table(e: pd.DataFrame, player_matches: pd.DataFrame, cfg: BaselineConfig) -> pd.DataFrame:
    """One row per (match, player) with summable counts. `e` = events_clean."""
    t = e["type"]
    open_play = ~e["set_piece"]
    c: dict[str, pd.Series] = {}

    touch = t.isin(TOUCH_TYPES) & open_play
    c["touches"] = touch
    for name, typ in ACTION_KINDS.items():
        c[f"act_{name}"] = (t == typ) & open_play
    c["actions"] = pd.concat([c[f"act_{k}"] for k in ACTION_KINDS], axis=1).any(axis=1)
    c["receipts"] = t == "Ball Receipt*"

    tackle = (t == "Duel") & (e["duel_type"] == "Tackle")
    aerial = ((t == "Duel") & (e["duel_type"] == "Aerial Lost")) | e["aerial_won"]
    defs = {k: t == v for k, v in DEF_KINDS.items()} | {"tackle": tackle, "aerial": aerial}
    for name, m in defs.items():
        c[f"def_{name}"] = m
    c["def_actions"] = pd.concat(list(defs.values()), axis=1).any(axis=1)
    c["def_counterpress"] = (t == "Pressure") & e["counterpress"]
    c["tackle_won"] = tackle & e["outcome"].isin(
        ["Duel:Won", "Duel:Success In Play", "Duel:Success Out"]
    )
    c["aerial_won"] = e["aerial_won"]

    # Open-play passing geometry.
    p = (t == "Pass") & open_play
    dx, dy = e["end_x"] - e["x"], e["end_y"] - e["y"]
    d0, d1 = _dist_to_goal(e["x"], e["y"]), _dist_to_goal(e["end_x"], e["end_y"])
    progressive = (d1 <= 0.75 * d0) & (dx > 0)
    c["pass"] = p
    c["pass_complete"] = p & (e["outcome"] == "Pass:Complete")
    c["pass_len_sum"] = p * e["pass_length"].fillna(0)
    c["pass_long"] = p & (e["pass_length"] >= 32)
    c["pass_forward"] = p & (dx > dy.abs())
    c["pass_backward"] = p & (-dx > dy.abs())
    c["pass_progressive"] = p & progressive
    c["pass_final_third"] = p & (e["end_x"] >= 80) & (e["x"] < 80)
    c["pass_into_box"] = p & _in_box(e["end_x"], e["end_y"]) & ~_in_box(e["x"], e["y"])
    c["pass_high"] = p & (e["pass_height"] == "High Pass")
    c["pass_low"] = p & (e["pass_height"] == "Low Pass")
    c["pass_cross"] = p & e["pass_cross"]
    c["pass_switch"] = p & e["pass_switch"]
    c["pass_cut_back"] = p & e["pass_cut_back"]
    c["pass_through"] = p & (e["technique"] == "Pass:Through Ball")
    c["pass_shot_assist"] = p & e["pass_shot_assist"]
    c["pass_under_pressure"] = p & e["under_pressure"]
    c["pass_head"] = p & (e["body_part"] == "Head")
    c["pass_left"] = p & (e["body_part"] == "Left Foot")
    c["pass_foot"] = p & e["body_part"].isin(["Left Foot", "Right Foot"])

    car = t == "Carry"
    c["carry"] = car
    c["carry_len_sum"] = car * np.hypot(dx, dy).fillna(0)
    c["carry_progressive"] = car & progressive & (dx >= 5)
    c["carry_final_third"] = car & (e["end_x"] >= 80) & (e["x"] < 80)
    c["carry_into_box"] = car & _in_box(e["end_x"], e["end_y"]) & ~_in_box(e["x"], e["y"])

    dr = t == "Dribble"
    c["dribble"] = dr
    c["dribble_complete"] = dr & (e["outcome"] == "Dribble:Complete")

    # Output stats over all phases (set pieces included), for the readable season stats.
    any_shot = t == "Shot"
    xg = e["shot_statsbomb_xg"].fillna(0)
    c["shots_all"] = any_shot
    c["goals"] = any_shot & (e["outcome"] == "Shot:Goal")
    c["npxg"] = (any_shot & (e["shot_type"] != "Penalty")) * xg
    c["assists"] = (t == "Pass") & e["pass_goal_assist"].fillna(False).astype(bool)
    c["key_passes"] = (t == "Pass") & e["pass_shot_assist"].fillna(False).astype(bool)

    sh = any_shot & open_play
    c["shot"] = sh
    c["shot_xg_sum"] = sh * xg
    c["shot_dist_sum"] = sh * d0.fillna(0)
    c["shot_head"] = sh & (e["body_part"] == "Head")
    c["shot_first_time"] = sh & e["shot_first_time"]

    c["receipt_under_pressure"] = c["receipts"] & e["under_pressure"]
    c["receipt_final_third"] = c["receipts"] & (e["x"] >= 80)
    c["receipt_in_box"] = c["receipts"] & _in_box(e["x"], e["y"])
    c["touch_x_sum"] = touch * e["x"].fillna(0)
    c["touch_width_sum"] = touch * (e["y"] - 40).abs().fillna(0)

    # Heatmaps (raw and side-folded), for touches and defensive actions.
    for fold in (False, True):
        cell = _grid_cells(e["x"].fillna(60), e["y"].fillna(40), cfg.grid_x, cfg.grid_y, fold)
        tag = "fold" if fold else "raw"
        for kind, m in (("touch", touch), ("def", c["def_actions"])):
            for k in range(cfg.grid_x * cfg.grid_y):
                c[f"heat_{kind}_{tag}_{k:02d}"] = m & (cell == k)

    frame = pd.DataFrame({k: v.astype(float) for k, v in c.items()})
    frame[KEY] = e[KEY].to_numpy()
    counts = frame.groupby(KEY, sort=True).sum().reset_index()

    # Team possession share per match: share of the match's passes made by the team.
    team_pass = e[t == "Pass"].groupby(["match_id", "team_id"]).size().rename("n")
    share = (team_pass / team_pass.groupby("match_id").transform("sum")).rename("poss_share")
    pm = player_matches[[*KEY, "team_id", "minutes"]].merge(
        share.reset_index(), on=["match_id", "team_id"], how="left"
    )
    pm["poss_share"] = pm["poss_share"].fillna(0.5)
    pm["own_poss_min"] = pm["minutes"] * pm["poss_share"]
    pm["opp_poss_min"] = pm["minutes"] * (1 - pm["poss_share"])
    return pm.drop(columns="poss_share").merge(counts, on=KEY, how="left").fillna(0.0)


# Ratio features: (name, numerator, denominator).
RATIOS: tuple[tuple[str, str, str], ...] = (
    ("pass_completion", "pass_complete", "pass"),
    ("pass_mean_len", "pass_len_sum", "pass"),
    ("pass_long_share", "pass_long", "pass"),
    ("pass_forward_share", "pass_forward", "pass"),
    ("pass_backward_share", "pass_backward", "pass"),
    ("pass_progressive_share", "pass_progressive", "pass"),
    ("pass_final_third_share", "pass_final_third", "pass"),
    ("pass_into_box_share", "pass_into_box", "pass"),
    ("pass_high_share", "pass_high", "pass"),
    ("pass_low_share", "pass_low", "pass"),
    ("pass_cross_share", "pass_cross", "pass"),
    ("pass_switch_share", "pass_switch", "pass"),
    ("pass_cut_back_share", "pass_cut_back", "pass"),
    ("pass_through_share", "pass_through", "pass"),
    ("pass_shot_assist_share", "pass_shot_assist", "pass"),
    ("pass_under_pressure_share", "pass_under_pressure", "pass"),
    ("pass_head_share", "pass_head", "pass"),
    ("pass_left_foot_share", "pass_left", "pass_foot"),
    ("carry_mean_len", "carry_len_sum", "carry"),
    ("carry_progressive_share", "carry_progressive", "carry"),
    ("carry_final_third_share", "carry_final_third", "carry"),
    ("carry_into_box_share", "carry_into_box", "carry"),
    ("dribble_success", "dribble_complete", "dribble"),
    ("shot_mean_xg", "shot_xg_sum", "shot"),
    ("shot_mean_dist", "shot_dist_sum", "shot"),
    ("shot_head_share", "shot_head", "shot"),
    ("shot_first_time_share", "shot_first_time", "shot"),
    ("tackle_success", "tackle_won", "def_tackle"),
    ("aerial_win_share", "aerial_won", "def_aerial"),
    ("counterpress_share", "def_counterpress", "def_pressure"),
    ("receipt_pressure_share", "receipt_under_pressure", "receipts"),
    ("receipt_final_third_share", "receipt_final_third", "receipts"),
    ("receipt_box_share", "receipt_in_box", "receipts"),
    ("receipt_share_of_touches", "receipts", "touches"),
    ("touch_mean_x", "touch_x_sum", "touches"),
    ("touch_mean_width", "touch_width_sum", "touches"),
)
# Volumes: (name, numerator, exposure). In "shares" mode exposure is possession time.
VOLUMES: tuple[tuple[str, str, str], ...] = (
    ("touches_rate", "touches", "own_poss_min"),
    ("actions_rate", "actions", "own_poss_min"),
    ("shots_rate", "shot", "own_poss_min"),
    ("xg_rate", "shot_xg_sum", "own_poss_min"),
    ("def_actions_rate", "def_actions", "opp_poss_min"),
)


def mix_columns(counts: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Action-mix and defensive-mix shares (only used in "shares" mode)."""
    act = [(f"mix_{k}", f"act_{k}", "actions") for k in ACTION_KINDS]
    def_kinds = [*DEF_KINDS, "tackle", "aerial"]
    dmix = [(f"defmix_{k}", f"def_{k}", "def_actions") for k in def_kinds]
    return act + dmix


def heat_columns(counts: pd.DataFrame, side_agnostic: bool) -> list[str]:
    tag = "fold" if side_agnostic else "raw"
    return [c for c in counts.columns if c.startswith("heat_") and f"_{tag}_" in c]


@dataclass
class BaselineEmbedder:
    """Fit on player-level pooled counts; embed any pooled count rows."""

    cfg: BaselineConfig
    priors: dict[str, float] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    scaler: StandardScaler | None = None
    pca: PCA | None = None

    def _ratio(self, df: pd.DataFrame, name: str, num: str, den: str) -> pd.Series:
        k = self.cfg.shrinkage
        prior = self.priors[name]
        return (df[num] + k * prior) / (df[den] + k)

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Feature matrix from pooled counts (rows = any grouping)."""
        cfg = self.cfg
        cols: dict[str, pd.Series] = {}
        minutes = df["minutes"].clip(lower=1.0)
        ratios = list(RATIOS)
        if cfg.volume_mode == "shares":
            ratios += mix_columns(df)
        for name, num, den in ratios:
            cols[name] = self._ratio(df, name, num, den)
        for name, num, exposure in VOLUMES:
            denom = df[exposure] if cfg.volume_mode == "shares" else df["minutes"]
            cols[name] = df[num] / denom.clip(lower=1.0) * 90
        heat = heat_columns(df, cfg.side_agnostic)
        if cfg.volume_mode == "shares":
            touch_tot = df["touches"].clip(lower=1.0)
            def_tot = df["def_actions"].clip(lower=1.0)
            for h in heat:
                cols[h] = df[h] / (touch_tot if "_touch_" in h else def_tot)
        else:
            for name, num, _ in mix_columns(df):
                cols[f"{name}_per90"] = df[num] / minutes * 90
            for h in heat:
                cols[h] = df[h] / minutes * 90
        return pd.DataFrame(cols, index=df.index)

    def fit(self, player_counts: pd.DataFrame) -> BaselineEmbedder:
        ratios = list(RATIOS) + mix_columns(player_counts)
        self.priors = {
            name: float(player_counts[num].sum() / max(player_counts[den].sum(), 1e-9))
            for name, num, den in ratios
        }
        x = self.features(player_counts)
        self.feature_names = list(x.columns)
        self.scaler = StandardScaler().fit(x.to_numpy())
        z = self.scaler.transform(x.to_numpy())
        n_comp = min(self.cfg.pca_dim, z.shape[0], z.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=0).fit(z)
        return self

    def transform(self, counts: pd.DataFrame) -> np.ndarray:
        if self.scaler is None or self.pca is None:
            raise RuntimeError("BaselineEmbedder.fit must be called first")
        x = self.features(counts)[self.feature_names].to_numpy()
        return self.pca.transform(self.scaler.transform(x)).astype(np.float32)


def pool(counts: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum count rows per group (e.g. per player over a split)."""
    num = counts.drop(columns=[c for c in ("match_id", "team_id") if c not in by])
    return num.groupby(by, sort=True).sum(numeric_only=True).reset_index()


# --------------------------------------------------------------------------------------
# Experiment runner
# --------------------------------------------------------------------------------------


def load_counts(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per player-match count table (+ split, is_sample) and the player metadata."""
    fdir = cfg.data.features_dir
    e = pd.read_parquet(fdir / "events_clean.parquet")
    pm = pd.read_parquet(cfg.data.processed_dir / "player_matches.parquet")
    splits = pd.read_parquet(fdir / "splits.parquet")
    tokens = pd.read_parquet(fdir / "token_index.parquet", columns=[*KEY, "is_sample"])
    meta = load_player_metadata(fdir)
    counts = count_table(e, pm, cfg.baseline)
    counts = counts.merge(splits[["match_id", "split"]], on="match_id").merge(
        tokens, on=KEY, how="left"
    )
    counts["is_sample"] = counts["is_sample"].fillna(False).astype(bool)
    return counts, meta


def fit_baseline(
    cfg: Config, counts: pd.DataFrame, meta: pd.DataFrame
) -> tuple[BaselineEmbedder, pd.DataFrame, pd.DataFrame]:
    """Fit on train-split profiles of gallery players. Returns embedder, gallery meta/counts."""
    gallery_meta = gallery_players(counts, meta, cfg.eval.min_gallery_minutes)
    train = counts[counts["split"] == "train"]
    g_counts = pool(train[train["player_id"].isin(gallery_meta["player_id"])], ["player_id"])
    g_counts = g_counts.set_index("player_id").loc[gallery_meta["player_id"]].reset_index()
    return BaselineEmbedder(cfg.baseline).fit(g_counts), gallery_meta, g_counts


def season_baseline(cfg: Config, player_ids: pd.Series) -> tuple[BaselineEmbedder, pd.DataFrame]:
    """Baseline fitted as in evaluation (train profiles) + pooled counts over all club
    matches per player, indexed by player_id in `player_ids` order. One count-table pass feeds
    the baseline vectors, the style features and the readable season stats."""
    counts, meta = load_counts(cfg)
    embedder, _, _ = fit_baseline(cfg, counts, meta)
    season = pool(counts[counts["player_id"].isin(player_ids)], ["player_id"])
    return embedder, season.set_index("player_id").reindex(np.asarray(player_ids)).fillna(0.0)


def run_baseline(cfg: Config) -> dict[str, float]:
    """Fit the baseline on train-split player profiles and evaluate on val and test."""
    counts, meta = load_counts(cfg)
    embedder, gallery_meta, g_counts = fit_baseline(cfg, counts, meta)
    gallery = EmbeddingTable(gallery_meta, embedder.transform(g_counts))
    log.info(
        "baseline %s: %d features -> %d dims, gallery %d players",
        cfg.baseline.model_dump(),
        len(embedder.feature_names),
        gallery.vecs.shape[1],
        len(gallery_meta),
    )

    metrics: dict[str, float] = {
        "gallery/n_players": float(len(gallery_meta)),
        "baseline/n_features": float(len(embedder.feature_names)),
    }
    for split in ("val", "test"):
        q = counts[(counts["split"] == split) & counts["is_sample"]]
        q = q[q["player_id"].isin(gallery_meta["player_id"])].reset_index(drop=True)
        q_match = EmbeddingTable(q[[*KEY, "team_id", "minutes"]], embedder.transform(q))
        w_counts = pool(q, ["player_id"])
        w_meta = w_counts[["player_id", "minutes"]].copy()
        w_meta["team_id"] = w_meta["player_id"].map(main_team(q))
        q_window = EmbeddingTable(w_meta, embedder.transform(w_counts))
        metrics |= evaluate_embeddings(
            gallery, {"match": q_match, "window": q_window}, cfg.eval, prefix=f"{split}/"
        )

    out_dir = cfg.train.output_dir / cfg.run_name / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    emb = gallery_meta.copy()
    emb["embedding"] = list(gallery.vecs)
    emb.to_parquet(out_dir / "gallery_embeddings.parquet", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True))
    dump_config(cfg, out_dir / "config.yaml")
    for split in ("val", "test"):
        log.info("%s re-ID (outfield):\n%s", split, summary_table(metrics, split).round(3))
    log.info(
        "probes: %s",
        {k: round(v, 3) for k, v in metrics.items() if k.startswith("test/probe/")},
    )
    log.info(
        "neighbours: %s",
        {k: round(v, 3) for k, v in metrics.items() if k.startswith("test/neighbours/")},
    )
    run = init_wandb(cfg, "baseline", tags=("baseline",))
    run.summary.update(metrics)
    run.finish()
    return metrics
