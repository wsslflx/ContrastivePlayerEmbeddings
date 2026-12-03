"""Player index (M4): one embedding per player, similarity search, Parquet export.

`build_export` writes, under `export.output_dir`:
    players.parquet           one row per player (>= `export.min_minutes` club minutes): stable
                              `player_id` (StatsBomb id), name, team, league, position, side,
                              foot, minutes, set-piece rates and two L2-normalised float32
                              vectors: `embedding` (foot/side-agnostic, the default) and
                              `embedding_full` (keeps preferred foot and pitch side)
    player_style_stats.parquet  interpretable per-player style features (the baseline's 104
                              ratios/volumes/heatmap shares), for explaining neighbours
    player_season_stats.parquet readable season stats (per 90 / success rates, see
                              `stats.STATS`) and their percentiles within the position group
    manifest.json             model run, git commit, dims, sizes, attribution

Each player's vector is the minutes-weighted mean of her normalised player-match embeddings
over all qualifying club matches (train + val + test), from `export.model_run`'s best
checkpoint and retrieval vector. The default vector is mirror-symmetrised (`mirror.py`): it
ignores absolute foot and pitch side, which otherwise dominate the neighbours (94 % of a
left-footer's neighbours were left-footed); foot and side are filters instead.

Similarity is cosine; with ~1.1k players an exact search over a NumPy matrix takes
microseconds, so there is no ANN index.

The files hold values derived from StatsBomb data: keep them local / inside the project
(StatsBomb's licence forbids redistributing the data). Credit StatsBomb with their logo in
anything published.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from women_player_embedding.config import Config, ModelConfig
from women_player_embedding.evaluate import l2_normalize

log = logging.getLogger(__name__)

ATTRIBUTION = (
    "Data: StatsBomb Open Data (https://github.com/statsbomb/open-data), used under the "
    "StatsBomb Public Data User Agreement. Credit StatsBomb with their logo when publishing."
)
PLAYER_COLUMNS = [
    "player_id",
    "player_name",
    "team_id",
    "team_name",
    "league",
    "position_group",
    "main_position",
    "side",
    "preferred_foot",
    "left_foot_share",
    "minutes",
    "n_matches",
    "n_teams",
    "corners_taken_per90",
    "free_kick_passes_per90",
    "free_kick_shots_per90",
    "penalties_taken_per90",
    "birth_date",
]


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------


def run_config(cfg: Config, run: str | None = None) -> Config:
    """`cfg` with model architecture + retrieval vector of a run's checkpoint
    (default `export.model_run`)."""
    run = run or cfg.export.model_run
    path = cfg.train.output_dir / run / "best" / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: train `{run}` first or set export.model_run")
    saved = yaml.safe_load(path.read_text())
    train = cfg.train.model_copy(update={"retrieval": saved["train"]["retrieval"]})
    return cfg.model_copy(
        update={"run_name": run, "model": ModelConfig(**saved["model"]), "train": train}
    )


def style_stats(cfg: Config, player_ids: pd.Series) -> pd.DataFrame:
    """Baseline style features per player over all club matches (interpretable columns)."""
    from women_player_embedding.baseline import fit_baseline, load_counts, pool

    counts, meta = load_counts(cfg)
    embedder, _, _ = fit_baseline(cfg, counts, meta)  # priors/feature list from train profiles
    season = pool(counts[counts["player_id"].isin(player_ids)], ["player_id"])
    feats = embedder.features(season)[embedder.feature_names]
    feats.insert(0, "player_id", season["player_id"].to_numpy())
    return feats.reset_index(drop=True)


def season_stats_table(cfg: Config, players: pd.DataFrame) -> pd.DataFrame:
    """`<stat>` values + `<stat>_pct` percentiles (within position group), one row per player."""
    from women_player_embedding.stats import player_stats

    values, pct, _ = player_stats(cfg, players)
    table = values.join(pct.add_suffix("_pct"))
    return table.rename_axis("player_id").reset_index()


EMBEDDING_COLUMNS: dict[str, str] = {"symmetric": "embedding", "full": "embedding_full"}
Variant = Literal["symmetric", "full"]


def build_export(cfg: Config) -> Path:
    from women_player_embedding.mirror import player_profiles, side_of
    from women_player_embedding.utils import git_info

    rcfg = run_config(cfg)
    meta = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")
    players = meta[meta["minutes"] >= cfg.export.min_minutes].sort_values("player_id")
    players = players.rename(columns={"competition_name": "league"}).reset_index(drop=True)
    players["side"] = players["main_position"].map(side_of)
    ids = players["player_id"]
    profiles = player_profiles(rcfg, ids)

    out = cfg.export.output_dir
    out.mkdir(parents=True, exist_ok=True)
    table = players[PLAYER_COLUMNS].copy()
    for variant, col in EMBEDDING_COLUMNS.items():
        table[col] = list(profiles[variant])
    table.to_parquet(out / "players.parquet", index=False)
    stats = style_stats(cfg, ids)
    stats.to_parquet(out / "player_style_stats.parquet", index=False)
    season = season_stats_table(cfg, players)
    season.to_parquet(out / "player_season_stats.parquet", index=False)
    manifest = {
        "created": date.today().isoformat(),
        "model_run": rcfg.run_name,
        "retrieval": rcfg.train.retrieval,
        "dim": int(profiles["symmetric"].shape[1]),
        "embeddings": {
            "embedding": "default: mirror-symmetrised, ignores absolute foot and pitch side",
            "embedding_full": "raw model vector, keeps preferred foot and pitch side",
        },
        "similarity": "cosine (embeddings are L2-normalised: dot product)",
        "n_players": len(table),
        "min_minutes": cfg.export.min_minutes,
        "competitions": [c.name for c in cfg.data.competitions],
        "style_stat_columns": [c for c in stats.columns if c != "player_id"],
        "season_stat_columns": [c for c in season.columns if c != "player_id"],
        "git": git_info(),
        "attribution": ATTRIBUTION,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("Wrote %d players (%s, 2 vectors) to %s", len(table), rcfg.run_name, out)
    return out


# --------------------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------------------


def normalize_name(s: str) -> str:
    """Lower case, no accents/apostrophes, punctuation as spaces: 'Bonmatí' -> 'bonmati'."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"['\u2019`]", "", s.lower())  # women's -> womens
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())  # other punctuation -> space


# Common short names -> the league names StatsBomb uses (normalised).
LEAGUE_ALIASES: dict[str, str] = {
    "wsl": "fa womens super league",
    "fawsl": "fa womens super league",
    "fbl": "frauen bundesliga",
    "bundesliga": "frauen bundesliga",
    "frauen-bundesliga": "frauen bundesliga",
    "serie a": "serie a women",
    "liga f": "liga f",
    "nwsl": "nwsl",
}


def matches_words(value: str, needle: str) -> bool:
    """Needle occurs at a word start of value (normalised): 'city' ~ 'Manchester City', but
    'liga' !~ 'Frauen Bundesliga'."""
    return (
        re.search(r"(^|\s)" + re.escape(normalize_name(needle)), normalize_name(value)) is not None
    )


class PlayerNotFound(LookupError):
    def __init__(self, query: str, candidates: list[str], ambiguous: bool) -> None:
        self.query, self.candidates, self.ambiguous = query, candidates, ambiguous
        what = "matches several players" if ambiguous else "matches no player"
        hint = f"; did you mean: {', '.join(candidates)}" if candidates else ""
        super().__init__(f"{query!r} {what}{hint}")


class SimilarFilters(BaseModel):
    """Metadata filters for the candidates (not the query player). Text matches ignore case
    and accents and match at word starts ('city' -> 'Manchester City WFC'); leagues also
    accept short names (WSL, FBL, Bundesliga, Serie A, Liga F, NWSL)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    leagues: tuple[str, ...] = ()
    positions: tuple[Literal["GK", "CB", "FB", "DM", "CM", "AM", "W", "CF"], ...] = ()
    teams: tuple[str, ...] = ()
    foot: Literal["left", "right"] | None = None
    side: Literal["left", "right", "centre"] | None = None  # from the main position
    min_minutes: float = Field(default=0.0, ge=0)
    exclude_same_team: bool = False


@dataclass(frozen=True)
class PlayerIndex:
    players: pd.DataFrame  # PLAYER_COLUMNS, row-aligned with `vecs`
    vecs: np.ndarray  # (n, d), L2-normalised

    @classmethod
    def load(cls, export_dir: Path, variant: Variant = "symmetric") -> PlayerIndex:
        """`variant`: "symmetric" (default, ignores foot/side) or "full" (keeps them)."""
        path = export_dir / "players.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `wpe export` first")
        df = pd.read_parquet(path)
        col = EMBEDDING_COLUMNS[variant]
        if col not in df:
            raise KeyError(f"{path} has no {col!r}: re-run `wpe export`")
        vecs = l2_normalize(np.stack(list(df[col])).astype(np.float32))
        df = df.drop(columns=[c for c in EMBEDDING_COLUMNS.values() if c in df])
        return cls(df.reset_index(drop=True), vecs)

    def find(self, query: str | int) -> int:
        """Row of a player by id or name (exact, then all-words, accent-insensitive)."""
        ids = self.players["player_id"]
        if isinstance(query, int) or str(query).isdigit():
            hit = np.flatnonzero(ids.to_numpy() == int(query))
            if len(hit):
                return int(hit[0])
            raise PlayerNotFound(str(query), [], ambiguous=False)
        names = self.players["player_name"].map(normalize_name)
        q = normalize_name(str(query))
        exact = np.flatnonzero((names == q).to_numpy())
        if len(exact) == 1:
            return int(exact[0])
        words = q.split()
        hits = np.flatnonzero(names.map(lambda n: all(w in n for w in words)).to_numpy())
        if len(hits) == 1:
            return int(hits[0])
        if len(hits) > 1:
            raise PlayerNotFound(str(query), self._labels(hits[:10]), ambiguous=True)
        close = difflib.get_close_matches(q, names.tolist(), n=5, cutoff=0.6)
        rows = [int(np.flatnonzero((names == c).to_numpy())[0]) for c in close]
        raise PlayerNotFound(str(query), self._labels(rows), ambiguous=False)

    def _labels(self, rows: np.ndarray | list[int]) -> list[str]:
        p = self.players.iloc[list(rows)]
        return [f"{n} ({t})" for n, t in zip(p["player_name"], p["team_name"], strict=True)]

    def candidate_mask(self, row: int, filters: SimilarFilters) -> np.ndarray:
        p = self.players
        mask = np.ones(len(p), dtype=bool)
        mask[row] = False

        def contains_any(col: str, needles: tuple[str, ...]) -> np.ndarray:
            vals = p[col].astype(str)
            return vals.map(lambda v: any(matches_words(v, n) for n in needles)).to_numpy()

        if filters.leagues:
            aliases = tuple(LEAGUE_ALIASES.get(normalize_name(n), n) for n in filters.leagues)
            mask &= contains_any("league", aliases)
        if filters.teams:
            mask &= contains_any("team_name", filters.teams)
        if filters.positions:
            mask &= p["position_group"].isin(filters.positions).to_numpy()
        if filters.foot:
            mask &= (p["preferred_foot"] == filters.foot).to_numpy()
        if filters.side:
            mask &= (p["side"] == filters.side).to_numpy()
        if filters.min_minutes:
            mask &= (p["minutes"] >= filters.min_minutes).to_numpy()
        if filters.exclude_same_team:
            mask &= (p["team_id"] != p["team_id"].iloc[row]).to_numpy()
        return mask

    def similar(
        self, query: str | int, k: int = 10, filters: SimilarFilters | None = None
    ) -> tuple[pd.Series, pd.DataFrame]:
        """(query player row, top-k candidates with cosine similarity and rank)."""
        row = self.find(query)
        filters = filters or SimilarFilters()
        sims = self.vecs @ self.vecs[row]
        mask = self.candidate_mask(row, filters)
        cand = np.flatnonzero(mask)
        top = cand[np.argsort(-sims[cand], kind="stable")[:k]]
        out = self.players.iloc[top].copy()
        out.insert(0, "rank", np.arange(1, len(top) + 1))
        out["similarity"] = sims[top].round(3)
        return self.players.iloc[row], out.reset_index(drop=True)


def similar_players(
    player_name: str | int,
    k: int = 10,
    filters: SimilarFilters | dict | None = None,
    export_dir: Path = Path("outputs/export"),
    with_foot: bool = False,
) -> pd.DataFrame:
    """Top-k players who play most like `player_name` (name or StatsBomb player id).

    By default similarity ignores preferred foot and pitch side (use the `foot` / `side`
    filters for those); `with_foot=True` searches the full vector that keeps them.

    >>> similar_players("Aitana Bonmatí", k=5, filters={"leagues": ["WSL"], "positions": ["CM"]})
    """
    f = SimilarFilters.model_validate(filters) if isinstance(filters, dict) else filters
    variant: Variant = "full" if with_foot else "symmetric"
    _, out = PlayerIndex.load(export_dir, variant).similar(player_name, k, f)
    return out


DISPLAY = [
    "rank",
    "player_name",
    "team_name",
    "league",
    "position_group",
    "side",
    "preferred_foot",
    "minutes",
    "similarity",
]


def format_result(query: pd.Series, result: pd.DataFrame, with_foot: bool = False) -> str:
    mode = "keeping foot and side" if with_foot else "ignoring foot and side"
    head = (
        f"Players most similar to {query['player_name']} ({query['team_name']}, "
        f"{query['league']}, {query['position_group']}, {query['preferred_foot']} foot, "
        f"{round(query['minutes'])} min), {mode}"
    )
    if result.empty:
        return head + "\n(no players match the filters)"
    view = result[DISPLAY].copy()
    view["minutes"] = view["minutes"].round().astype(int)
    view.columns = ["#", "player", "team", "league", "pos", "side", "foot", "min", "cosine"]
    return head + "\n" + view.to_string(index=False)
