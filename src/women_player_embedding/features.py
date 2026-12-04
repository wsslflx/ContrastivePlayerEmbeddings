"""Milestone 1 feature stage: chronological splits, cleaned events, event tokens, metadata.

Outputs (in `DataConfig.features_dir`):
    splits.parquet           match_id -> split ("train" | "val" | "test"), chronological per league
    events_clean.parquet     player events (admin events dropped) + derived columns
    tokens.safetensors       `cat` int32 [n_tokens, n_cat_fields], `cont` float32 [n_tokens, n_cont]
    token_index.parquet      one row per player-match sample: offset/length into the token arrays
    vocab.json               categorical vocabularies + feature names (0 = PAD, 1 = NONE)
    player_metadata.parquet  players + position group, preferred foot, set-piece taking, ...
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from safetensors.numpy import save_file

from women_player_embedding.config import Config, FeatureConfig

log = logging.getLogger(__name__)

# Bookkeeping events that say nothing about how a player plays.
ADMIN_TYPES: frozenset[str] = frozenset(
    {
        "Starting XI",
        "Half Start",
        "Half End",
        "Substitution",
        "Tactical Shift",
        "Player On",
        "Player Off",
        "Injury Stoppage",
        "Referee Ball-Drop",
        "Bad Behaviour",
        "Own Goal For",
    }
)
SET_PIECE_PASS_TYPES: frozenset[str] = frozenset(
    {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}
)
SET_PIECE_SHOT_TYPES: frozenset[str] = frozenset({"Free Kick", "Penalty", "Corner", "Kick Off"})

POSITION_GROUPS: dict[str, str] = {
    "Goalkeeper": "GK",
    "Left Center Back": "CB",
    "Right Center Back": "CB",
    "Center Back": "CB",
    "Left Back": "FB",
    "Right Back": "FB",
    "Left Wing Back": "FB",
    "Right Wing Back": "FB",
    "Left Defensive Midfield": "DM",
    "Right Defensive Midfield": "DM",
    "Center Defensive Midfield": "DM",
    "Left Center Midfield": "CM",
    "Right Center Midfield": "CM",
    "Center Midfield": "CM",
    "Left Attacking Midfield": "AM",
    "Right Attacking Midfield": "AM",
    "Center Attacking Midfield": "AM",
    "Left Wing": "W",
    "Right Wing": "W",
    "Left Midfield": "W",
    "Right Midfield": "W",
    "Center Forward": "CF",
    "Left Center Forward": "CF",
    "Right Center Forward": "CF",
    "Secondary Striker": "CF",
}
POSITION_GROUP_ORDER: tuple[str, ...] = ("GK", "CB", "FB", "DM", "CM", "AM", "W", "CF")

# Raw columns read from events.parquet (missing ones are tolerated and treated as empty).
EVENT_COLUMNS: tuple[str, ...] = (
    "match_id",
    "index",
    "period",
    "minute",
    "second",
    "timestamp_s",
    "type",
    "team_id",
    "player_id",
    "play_pattern",
    "location_x",
    "location_y",
    "duration",
    "under_pressure",
    "counterpress",
    "out",
    "pass_end_location_x",
    "pass_end_location_y",
    "carry_end_location_x",
    "carry_end_location_y",
    "shot_end_location_x",
    "shot_end_location_y",
    "goalkeeper_end_location_x",
    "goalkeeper_end_location_y",
    "pass_length",
    "pass_angle",
    "pass_height",
    "pass_type",
    "pass_technique",
    "pass_body_part",
    "pass_outcome",
    "pass_cross",
    "pass_switch",
    "pass_cut_back",
    "pass_shot_assist",
    "pass_goal_assist",
    "pass_aerial_won",
    "ball_receipt_outcome",
    "dribble_outcome",
    "dribble_nutmeg",
    "duel_type",
    "duel_outcome",
    "shot_type",
    "shot_technique",
    "shot_body_part",
    "shot_outcome",
    "shot_statsbomb_xg",
    "shot_first_time",
    "shot_aerial_won",
    "goalkeeper_type",
    "goalkeeper_technique",
    "goalkeeper_body_part",
    "goalkeeper_outcome",
    "interception_outcome",
    "50_50_outcome",
    "clearance_body_part",
    "clearance_aerial_won",
    "miscontrol_aerial_won",
    "ball_recovery_recovery_failure",
    "ball_recovery_offensive",
    "foul_committed_type",
)

# (event type, source column, value when missing). Outcomes are prefixed with the type
# because e.g. "Won" means different things for a duel and an interception.
_OUTCOME_SOURCES: tuple[tuple[str, str, str | None], ...] = (
    ("Pass", "pass_outcome", "Complete"),
    ("Ball Receipt*", "ball_receipt_outcome", "Complete"),
    ("Dribble", "dribble_outcome", None),
    ("Duel", "duel_outcome", None),
    ("Shot", "shot_outcome", None),
    ("Goal Keeper", "goalkeeper_outcome", None),
    ("Interception", "interception_outcome", None),
    ("50/50", "50_50_outcome", None),
)
_SUBTYPE_SOURCES: tuple[tuple[str, str, str | None], ...] = (
    ("Pass", "pass_type", "Open Play"),
    ("Duel", "duel_type", None),
    ("Shot", "shot_type", None),
    ("Goal Keeper", "goalkeeper_type", None),
    ("Foul Committed", "foul_committed_type", None),
)
_TECHNIQUE_SOURCES: tuple[tuple[str, str, str | None], ...] = (
    ("Pass", "pass_technique", None),
    ("Shot", "shot_technique", None),
    ("Goal Keeper", "goalkeeper_technique", None),
)
_BODY_PART_SOURCES: tuple[tuple[str, str, str | None], ...] = (
    ("Pass", "pass_body_part", None),
    ("Shot", "shot_body_part", None),
    ("Clearance", "clearance_body_part", None),
    ("Goal Keeper", "goalkeeper_body_part", None),
)

CAT_FIELDS: tuple[str, ...] = (
    "type",
    "subtype",
    "outcome",
    "technique",
    "body_part",
    "play_pattern",
    "pass_height",
)
FLAG_FIELDS: tuple[str, ...] = (
    "under_pressure",
    "counterpress",
    "set_piece",
    "has_end",
    "aerial_won",
    "out",
    "pass_cross",
    "pass_switch",
    "pass_cut_back",
    "pass_shot_assist",
    "pass_goal_assist",
    "dribble_nutmeg",
    "shot_first_time",
    "ball_recovery_recovery_failure",
    "ball_recovery_offensive",
)
CONT_FIELDS: tuple[str, ...] = (
    "x",
    "y",
    "end_x",
    "end_y",
    "dt_prev",
    "game_time",
    "duration_log",
    *FLAG_FIELDS,
)
PAD_ID, NONE_ID = 0, 1
PITCH_X, PITCH_Y = 120.0, 80.0
DT_CAP_S = 300.0
DURATION_CAP_S = 20.0


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------


def load_player_metadata(features_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(features_dir / "player_metadata.parquet")


def side_of(position: str) -> str:
    """Pitch side of a StatsBomb position name: left / right / centre."""
    p = str(position)
    return "left" if "Left" in p else "right" if "Right" in p else "centre"


def make_splits(matches: pd.DataFrame, train_frac: float, val_frac: float) -> pd.DataFrame:
    """Chronological split per competition: earliest matches train, latest test.

    Deterministic: ties on date are broken by kick-off then match_id.
    """
    parts = []
    for _, g in matches.groupby("competition_id", sort=True):
        g = g.sort_values(["match_date", "kick_off", "match_id"], na_position="last")
        pos = np.arange(len(g)) / len(g)
        split = np.where(
            pos < train_frac, "train", np.where(pos < train_frac + val_frac, "val", "test")
        )
        parts.append(
            g[["match_id", "competition_id", "match_date"]]
            .assign(split=split)
            .reset_index(drop=True)
        )
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# Event cleaning + derived columns
# --------------------------------------------------------------------------------------


def load_player_events(events_path: Path) -> pd.DataFrame:
    """Read the columns we need; keep player events only, sorted by match and index."""
    import pyarrow.parquet as pq

    available = set(pq.read_schema(events_path).names)
    cols = [c for c in EVENT_COLUMNS if c in available]
    e = pd.read_parquet(events_path, columns=cols)
    for c in EVENT_COLUMNS:
        if c not in e:
            e[c] = pd.NA
    e = e[e["player_id"].notna() & ~e["type"].isin(ADMIN_TYPES)].copy()
    e["player_id"] = e["player_id"].astype("int64")
    return e.sort_values(["match_id", "index"]).reset_index(drop=True)


def _per_type(
    e: pd.DataFrame, sources: tuple[tuple[str, str, str | None], ...], prefix: bool
) -> pd.Series:
    out = pd.Series(pd.NA, index=e.index, dtype="string")
    for typ, col, default in sources:
        mask = e["type"] == typ
        if not mask.any():
            continue
        vals = e.loc[mask, col].astype("string")
        if default is not None:
            vals = vals.fillna(default)
        out.loc[mask] = (typ + ":" + vals) if prefix else vals
    return out


def _num(e: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(e[col], errors="coerce").astype(float)


def _bool(e: pd.DataFrame, col: str) -> pd.Series:
    return e[col].fillna(False).astype(bool)


def add_derived_columns(e: pd.DataFrame) -> pd.DataFrame:
    """Unified categorical fields, end location, set-piece and aerial flags, timing."""
    e = e.copy()
    e["outcome"] = _per_type(e, _OUTCOME_SOURCES, prefix=True)
    e["subtype"] = _per_type(e, _SUBTYPE_SOURCES, prefix=True)
    e["technique"] = _per_type(e, _TECHNIQUE_SOURCES, prefix=True)
    e["body_part"] = _per_type(e, _BODY_PART_SOURCES, prefix=False)

    end_x = pd.Series(np.nan, index=e.index)
    end_y = pd.Series(np.nan, index=e.index)
    for src in ("pass", "carry", "shot", "goalkeeper"):
        end_x = end_x.fillna(_num(e, f"{src}_end_location_x"))
        end_y = end_y.fillna(_num(e, f"{src}_end_location_y"))
    e["has_end"] = end_x.notna()
    e["x"] = _num(e, "location_x")
    e["y"] = _num(e, "location_y")
    e["end_x"] = end_x.fillna(e["x"])
    e["end_y"] = end_y.fillna(e["y"])

    is_sp_pass = (e["type"] == "Pass") & e["pass_type"].isin(SET_PIECE_PASS_TYPES)
    is_sp_shot = (e["type"] == "Shot") & e["shot_type"].isin(SET_PIECE_SHOT_TYPES)
    e["set_piece"] = is_sp_pass | is_sp_shot
    e["aerial_won"] = (
        _bool(e, "pass_aerial_won")
        | _bool(e, "shot_aerial_won")
        | _bool(e, "clearance_aerial_won")
        | _bool(e, "miscontrol_aerial_won")
    )
    for c in FLAG_FIELDS:
        e[c] = _bool(e, c)

    # Seconds since the player's previous event in the same period (capped).
    for c in ("timestamp_s", "duration", "pass_length", "shot_statsbomb_xg", "minute", "second"):
        e[c] = _num(e, c)
    e = e.sort_values(["match_id", "player_id", "index"])
    prev_t = e.groupby(["match_id", "player_id", "period"])["timestamp_s"].shift()
    e["dt_prev_s"] = (e["timestamp_s"] - prev_t).clip(lower=0).fillna(DT_CAP_S)
    e = e.sort_values(["match_id", "index"]).reset_index(drop=True)
    e["game_minute"] = e["minute"] + e["second"] / 60.0
    return e


# --------------------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------------------


def build_vocab(e: pd.DataFrame) -> dict[str, list[str]]:
    """Sorted values per categorical field; id = position + 2 (0 = PAD, 1 = NONE)."""
    return {f: sorted(e[f].dropna().astype(str).unique().tolist()) for f in CAT_FIELDS}


def encode_categoricals(e: pd.DataFrame, vocab: dict[str, list[str]]) -> np.ndarray:
    out = np.full((len(e), len(CAT_FIELDS)), NONE_ID, dtype=np.int32)
    for j, f in enumerate(CAT_FIELDS):
        lookup = {v: i + 2 for i, v in enumerate(vocab[f])}
        codes = e[f].astype("string").map(lookup)
        out[:, j] = codes.fillna(NONE_ID).astype(np.int32).to_numpy()
    return out


def continuous_features(e: pd.DataFrame) -> np.ndarray:
    """Continuous token features, roughly in [0, 1]. Order = CONT_FIELDS."""
    cols = {
        "x": e["x"] / PITCH_X,
        "y": e["y"] / PITCH_Y,
        "end_x": e["end_x"] / PITCH_X,
        "end_y": e["end_y"] / PITCH_Y,
        "dt_prev": np.log1p(e["dt_prev_s"].clip(upper=DT_CAP_S)) / np.log1p(DT_CAP_S),
        "game_time": e["game_minute"] / 120.0,
        "duration_log": np.log1p(e["duration"].fillna(0).clip(0, DURATION_CAP_S))
        / np.log1p(DURATION_CAP_S),
    }
    for f in FLAG_FIELDS:
        cols[f] = e[f].astype(np.float32)
    arr = np.stack([np.asarray(cols[f], dtype=np.float32) for f in CONT_FIELDS], axis=1)
    return np.nan_to_num(arr, nan=0.0)


def build_tokens(
    e: pd.DataFrame, vocab: dict[str, list[str]]
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Token arrays sorted by (match, player, event index) plus a per-sample index."""
    for c in ("timestamp_s", "duration", "pass_length", "shot_statsbomb_xg", "minute", "second"):
        e[c] = _num(e, c)
    e = e.sort_values(["match_id", "player_id", "index"]).reset_index(drop=True)
    cat = encode_categoricals(e, vocab)
    cont = continuous_features(e)
    grp = e.groupby(["match_id", "player_id"], sort=False)
    index = grp.agg(team_id=("team_id", "first"), length=("index", "size")).reset_index()
    index["offset"] = np.concatenate([[0], np.cumsum(index["length"].to_numpy())[:-1]])
    return cat, cont, index


# --------------------------------------------------------------------------------------
# Player metadata
# --------------------------------------------------------------------------------------


def preferred_foot(e: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Left-foot share of open-play foot passes, with a label when there is enough data."""
    passes = e[(e["type"] == "Pass") & ~e["set_piece"]]
    counts = (
        passes[passes["body_part"].isin(["Left Foot", "Right Foot"])]
        .groupby(["player_id", "body_part"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Left Foot", "Right Foot"], fill_value=0)
    )
    n = counts.sum(axis=1)
    share = counts["Left Foot"] / n
    label = np.select(
        [
            n < cfg.foot_min_passes,
            share >= cfg.foot_left_threshold,
            share <= cfg.foot_right_threshold,
        ],
        ["unknown", "left", "right"],
        default="two-footed",
    )
    return pd.DataFrame(
        {"foot_passes": n, "left_foot_share": share, "preferred_foot": label}
    ).reset_index()


def set_piece_taking(e: pd.DataFrame) -> pd.DataFrame:
    sp = e[e["set_piece"]]
    kinds = {
        "corners_taken": (sp["type"] == "Pass") & (sp["pass_type"] == "Corner"),
        "free_kick_passes": (sp["type"] == "Pass") & (sp["pass_type"] == "Free Kick"),
        "free_kick_shots": (sp["type"] == "Shot") & (sp["shot_type"] == "Free Kick"),
        "penalties_taken": (sp["type"] == "Shot") & (sp["shot_type"] == "Penalty"),
    }
    return pd.DataFrame({k: m.groupby(sp["player_id"]).sum() for k, m in kinds.items()})


def player_metadata(
    e: pd.DataFrame,
    players: pd.DataFrame,
    player_matches: pd.DataFrame,
    splits: pd.DataFrame,
    cfg: FeatureConfig,
) -> pd.DataFrame:
    """Players table enriched for filtering/probing. `player_id` stays the stable key.

    `birth_date` is an explicit hook for external metadata (not available in StatsBomb).
    """
    pm = player_matches.merge(splits[["match_id", "split"]], on="match_id")
    train_min = pm[pm["split"] == "train"].groupby("player_id")["minutes"].sum()
    meta = players.copy()
    meta["position_group"] = meta["main_position"].map(POSITION_GROUPS).fillna("UNK")
    meta = meta.merge(preferred_foot(e, cfg), on="player_id", how="left")
    meta["preferred_foot"] = meta["preferred_foot"].fillna("unknown")
    sp = set_piece_taking(e)
    meta = meta.merge(sp, left_on="player_id", right_index=True, how="left")
    for c in sp.columns:
        meta[c] = meta[c].fillna(0).astype(int)
        meta[f"{c}_per90"] = meta[c] / meta["minutes"].clip(lower=1) * 90
    meta["train_minutes"] = meta["player_id"].map(train_min).fillna(0.0)
    meta["birth_date"] = pd.Series(pd.NaT, index=meta.index, dtype="datetime64[ns]")
    return meta


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def build_features(cfg: Config) -> dict[str, Path]:
    dc, fc = cfg.data, cfg.features
    proc, out = dc.processed_dir, dc.features_dir
    out.mkdir(parents=True, exist_ok=True)
    matches = pd.read_parquet(proc / "matches.parquet")
    player_matches = pd.read_parquet(proc / "player_matches.parquet")
    players = pd.read_parquet(proc / "players.parquet")

    splits = make_splits(matches, fc.train_frac, fc.val_frac)
    log.info("splits: %s", splits["split"].value_counts().to_dict())

    e = add_derived_columns(load_player_events(proc / "events.parquet"))
    vocab = build_vocab(e)
    cat, cont, index = build_tokens(e, vocab)
    index = index.merge(splits[["match_id", "split"]], on="match_id", how="left").merge(
        player_matches[["match_id", "player_id", "minutes", "main_position"]],
        on=["match_id", "player_id"],
        how="left",
    )
    index["minutes"] = index["minutes"].fillna(0.0)
    index["position_group"] = index["main_position"].map(POSITION_GROUPS).fillna("UNK")
    index["is_sample"] = (index["minutes"] >= fc.min_sample_minutes) & (
        index["length"] >= fc.min_sample_events
    )

    meta = player_metadata(e, players, player_matches, splits, fc)

    paths = {
        "splits": out / "splits.parquet",
        "events_clean": out / "events_clean.parquet",
        "tokens": out / "tokens.safetensors",
        "token_index": out / "token_index.parquet",
        "vocab": out / "vocab.json",
        "player_metadata": out / "player_metadata.parquet",
    }
    splits.to_parquet(paths["splits"], index=False)
    keep = [c for c in e.columns if c not in ("pass_end_location_x", "pass_end_location_y")]
    e[keep].to_parquet(paths["events_clean"], index=False, compression="zstd")
    save_file({"cat": cat, "cont": cont}, str(paths["tokens"]))
    index.to_parquet(paths["token_index"], index=False)
    vocab_doc: dict[str, Any] = {
        "cat_fields": list(CAT_FIELDS),
        "cont_fields": list(CONT_FIELDS),
        "pad_id": PAD_ID,
        "none_id": NONE_ID,
        "vocab": vocab,
        "cat_sizes": {f: len(v) + 2 for f, v in vocab.items()},
    }
    paths["vocab"].write_text(json.dumps(vocab_doc, indent=1))
    meta.to_parquet(paths["player_metadata"], index=False)
    log.info(
        "tokens: %d over %d player-matches (%d samples); vocab sizes %s",
        len(cat),
        len(index),
        int(index["is_sample"].sum()),
        vocab_doc["cat_sizes"],
    )
    return paths
