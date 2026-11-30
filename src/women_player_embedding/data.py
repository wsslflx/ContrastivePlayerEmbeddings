"""StatsBomb open data: cached download and one-off conversion to Parquet.

Raw layout (gzipped JSON, mirrors the open-data repo; never re-downloaded once cached):
    {raw_dir}/competitions.json.gz
    {raw_dir}/matches/{competition_id}/{season_id}.json.gz
    {raw_dir}/lineups/{match_id}.json.gz
    {raw_dir}/events/{match_id}.json.gz

Processed tables ({processed_dir}/*.parquet):
    matches         one row per match (teams, score, date, competition)
    events          one row per event, nested fields flattened (see `flatten_event`)
    appearances     one row per (match, player, position spell) with elapsed start/end seconds
    player_matches  one row per (match, player): minutes, main position, started
    players         one row per player: stable `player_id` + metadata for the search index

Coordinates: StatsBomb already reports every event from the acting team's perspective,
attacking left -> right on a 120 x 80 pitch, so no direction flip is needed at this stage.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from women_player_embedding.config import DataConfig

log = logging.getLogger(__name__)

# Game-clock minute at which each period starts (lineup "from"/"to" use this clock).
PERIOD_CLOCK_OFFSET_MIN: dict[int, int] = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}
# Period 5 is the penalty shootout: it does not count towards minutes played.
PLAYING_PERIODS: tuple[int, ...] = (1, 2, 3, 4)

# Sub-objects we drop while flattening: Starting XI / Tactical Shift lineups duplicate the
# lineups file, and shot freeze frames are large and outside the current scope.
_DROP_KEYS: frozenset[str] = frozenset({"tactics_lineup", "shot_freeze_frame"})


# --------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------


def _read_gz_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _write_gz_json_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb") as f:
        f.write(payload)
    tmp.replace(path)


def fetch_json(url: str, dest: Path, retries: int = 3, timeout: float = 60.0) -> Any:
    """Return parsed JSON from the gzipped cache at `dest`, downloading it on a miss."""
    if dest.exists():
        return _read_gz_json(dest)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = resp.read()
            parsed = json.loads(payload)  # validate before caching
            _write_gz_json_atomic(dest, payload)
            return parsed
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last_err = err
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts") from last_err


def download(cfg: DataConfig) -> list[int]:
    """Download (or load from cache) competitions, matches, lineups and events.

    Returns the match ids of all configured competitions.
    """
    raw = cfg.raw_dir
    comps = fetch_json(f"{cfg.base_url}/competitions.json", raw / "competitions.json.gz")
    available = {(c["competition_id"], c["season_id"]): c for c in comps}

    match_ids: list[int] = []
    for comp in cfg.competitions:
        key = (comp.competition_id, comp.season_id)
        if key not in available:
            raise ValueError(f"{comp.name} {key} is not in StatsBomb competitions.json")
        if available[key].get("match_available_360"):
            log.info("%s has 360 data available (not downloaded)", comp.name)
        rel = f"matches/{comp.competition_id}/{comp.season_id}.json"
        matches = fetch_json(f"{cfg.base_url}/{rel}", raw / f"{rel}.gz", cfg.download_retries)
        log.info("%s: %d matches", comp.name, len(matches))
        match_ids.extend(m["match_id"] for m in matches)

    jobs = [
        (f"{cfg.base_url}/{kind}/{mid}.json", raw / kind / f"{mid}.json.gz")
        for mid in match_ids
        for kind in ("lineups", "events")
    ]
    missing = [(url, dest) for url, dest in jobs if not dest.exists()]
    log.info("%d files cached, %d to download", len(jobs) - len(missing), len(missing))
    if missing:
        with ThreadPoolExecutor(max_workers=cfg.download_workers) as pool:
            futures = [
                pool.submit(fetch_json, url, dest, cfg.download_retries) for url, dest in missing
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="download"):
                fut.result()  # surface errors (each future discards its parsed payload)
    return match_ids


# --------------------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------------------


def parse_timestamp(ts: str) -> float:
    """'HH:MM:SS.fff' (time since period start) -> seconds."""
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_clock(clock: str) -> float:
    """'MM:SS' game clock (e.g. '67:19', period 2 starts at '45:00') -> seconds."""
    m, s = clock.split(":")
    return int(m) * 60 + float(s)


def _is_id_name(d: dict[str, Any]) -> bool:
    return set(d) == {"id", "name"}


def _flatten_into(out: dict[str, Any], prefix: str, value: Any) -> None:
    if prefix in _DROP_KEYS:
        return
    if isinstance(value, dict):
        if _is_id_name(value):
            out[prefix] = value["name"]
            out[f"{prefix}_id"] = value["id"]
        else:
            for k, v in value.items():
                _flatten_into(out, f"{prefix}_{k}", v)
    elif isinstance(value, list):
        if prefix.endswith("location") and all(isinstance(v, int | float) for v in value):
            for axis, v in zip(("x", "y", "z"), value, strict=False):
                out[f"{prefix}_{axis}"] = float(v)
        elif prefix == "related_events":
            out[prefix] = list(value)
        else:
            out[prefix] = json.dumps(value)
    else:
        out[prefix] = value


def flatten_event(event: dict[str, Any]) -> dict[str, Any]:
    """Flatten one StatsBomb event into a flat dict of scalar columns.

    Rules: `{id, name}` objects become `<key>` (name) + `<key>_id`; other nested objects are
    joined with `_` (e.g. `pass.height` -> `pass_height`); `*location` lists become
    `_x/_y(/_z)`; `related_events` stays a list; other lists become JSON strings.
    """
    out: dict[str, Any] = {}
    for k, v in event.items():
        _flatten_into(out, k, v)
    if "timestamp" in out:
        out["timestamp_s"] = parse_timestamp(out["timestamp"])
    return out


def period_durations(events: Iterable[dict[str, Any]]) -> dict[int, float]:
    """Seconds played per period, from 'Half End' events (fallback: latest event)."""
    half_end: dict[int, float] = {}
    latest: dict[int, float] = {}
    for ev in events:
        p = ev["period"]
        t = parse_timestamp(ev["timestamp"])
        latest[p] = max(latest.get(p, 0.0), t)
        if ev["type"]["name"] == "Half End":
            half_end[p] = max(half_end.get(p, 0.0), t)
    return {p: half_end.get(p, latest[p]) for p in sorted(latest)}


def _elapsed(clock_s: float, period: int, durations: dict[int, float]) -> float:
    """Game-clock seconds in `period` -> seconds of actual play since kick-off."""
    before = sum(d for p, d in durations.items() if p < period and p in PLAYING_PERIODS)
    within = clock_s - PERIOD_CLOCK_OFFSET_MIN[period] * 60
    return before + min(max(within, 0.0), durations.get(period, 0.0))


def parse_lineups(
    match_id: int, lineups: list[dict[str, Any]], durations: dict[int, float]
) -> list[dict[str, Any]]:
    """One row per position spell. Unused substitutes (no spells) are skipped."""
    match_end = sum(d for p, d in durations.items() if p in PLAYING_PERIODS)
    rows: list[dict[str, Any]] = []
    for team in lineups:
        for pl in team["lineup"]:
            for spell in pl["positions"]:
                from_period = spell["from_period"]
                start = _elapsed(parse_clock(spell["from"]), from_period, durations)
                if spell["to"] is None:
                    end = match_end
                else:
                    to_period = spell["to_period"] or from_period
                    end = _elapsed(parse_clock(spell["to"]), to_period, durations)
                rows.append(
                    {
                        "match_id": match_id,
                        "team_id": team["team_id"],
                        "team_name": team["team_name"],
                        "player_id": pl["player_id"],
                        "player_name": pl["player_name"],
                        "player_nickname": pl.get("player_nickname"),
                        "jersey_number": pl.get("jersey_number"),
                        "country": (pl.get("country") or {}).get("name"),
                        "position_id": spell["position_id"],
                        "position": spell["position"],
                        "from_period": from_period,
                        "to_period": spell["to_period"],
                        "start_reason": spell["start_reason"],
                        "end_reason": spell["end_reason"],
                        "start_s": start,
                        "end_s": end,
                        "minutes": max(end - start, 0.0) / 60.0,
                    }
                )
    return rows


def parse_match(m: dict[str, Any]) -> dict[str, Any]:
    def name(obj: Any, key: str = "name") -> Any:
        return obj.get(key) if isinstance(obj, dict) else None

    def managers(team: dict[str, Any]) -> str | None:
        ms = team.get("managers") or []
        return "; ".join(x.get("name", "") for x in ms) or None

    home, away = m["home_team"], m["away_team"]
    return {
        "match_id": m["match_id"],
        "match_date": m.get("match_date"),
        "kick_off": m.get("kick_off"),
        "competition_id": m["competition"]["competition_id"],
        "competition_name": m["competition"]["competition_name"],
        "country_name": m["competition"].get("country_name"),
        "season_id": m["season"]["season_id"],
        "season_name": m["season"]["season_name"],
        "match_week": m.get("match_week"),
        "competition_stage": name(m.get("competition_stage")),
        "home_team_id": home["home_team_id"],
        "home_team_name": home["home_team_name"],
        "away_team_id": away["away_team_id"],
        "away_team_name": away["away_team_name"],
        "home_score": m.get("home_score"),
        "away_score": m.get("away_score"),
        "stadium": name(m.get("stadium")),
        "referee": name(m.get("referee")),
        "home_managers": managers(home),
        "away_managers": managers(away),
    }


# --------------------------------------------------------------------------------------
# Build Parquet
# --------------------------------------------------------------------------------------


def _iter_matches(cfg: DataConfig) -> Iterator[dict[str, Any]]:
    for comp in cfg.competitions:
        path = cfg.raw_dir / "matches" / str(comp.competition_id) / f"{comp.season_id}.json.gz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `wpe download` first")
        yield from _read_gz_json(path)


def _events_table(match_id: int, events: list[dict[str, Any]]) -> pa.Table:
    rows = [flatten_event(e) for e in events]
    df = pd.DataFrame.from_records(rows)  # union of keys across events
    df.insert(0, "match_id", match_id)
    return pa.Table.from_pandas(df, preserve_index=False)


def _finalize_events(tables: list[pa.Table]) -> pa.Table:
    table = pa.concat_tables(tables, promote_options="permissive")
    cols = {}
    for name, col in zip(table.column_names, table.columns, strict=True):
        if pa.types.is_null(col.type):
            continue  # never populated
        if pa.types.is_boolean(col.type):
            col = pc.fill_null(col, False)  # StatsBomb omits false flags
        cols[name] = col
    return pa.table(cols)


def union_minutes(starts: Iterable[float], ends: Iterable[float]) -> float:
    """Total minutes covered by possibly overlapping [start, end] second intervals."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted((s, e) for s, e in zip(starts, ends, strict=True) if e > s):
        if cur_e is None or s > cur_e:
            if cur_e is not None and cur_s is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None and cur_s is not None:
        total += cur_e - cur_s
    return total / 60.0


def player_matches_from_appearances(app: pd.DataFrame) -> pd.DataFrame:
    """Aggregate position spells to one row per (match, player).

    Minutes are the union of spell intervals: upstream lineups occasionally contain spells
    with inconsistent periods that overlap, and summing them would double-count.
    """
    keys = ["match_id", "team_id", "player_id"]
    by_pos = app.groupby([*keys, "position"], as_index=False)["minutes"].sum()
    main = by_pos.sort_values("minutes", ascending=False).drop_duplicates(keys)
    groups = app.groupby(keys, sort=False)
    minutes = groups.size().reset_index()[keys]  # group keys, same order as iteration
    minutes["minutes"] = [union_minutes(g["start_s"], g["end_s"]) for _, g in groups]
    agg = app.groupby(keys, as_index=False).agg(
        started=("start_reason", lambda s: bool((s == "Starting XI").any())),
        player_name=("player_name", "first"),
        team_name=("team_name", "first"),
    )
    main = main[[*keys, "position"]].rename(columns={"position": "main_position"})
    return agg.merge(minutes, on=keys).merge(main, on=keys)


def players_from_player_matches(pm: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per player: stable `player_id` plus metadata for filtering the index.

    Hooks for later enrichment (not filled here): birth date / age, preferred foot (derived
    from pass body parts in the feature stage), external ids.
    """
    pm = pm.merge(matches[["match_id", "competition_name", "season_name"]], on="match_id")
    by_pos = pm.groupby(["player_id", "main_position"], as_index=False)["minutes"].sum()
    main_pos = by_pos.sort_values("minutes", ascending=False).drop_duplicates("player_id")
    by_team = pm.groupby(["player_id", "team_id", "team_name"], as_index=False)["minutes"].sum()
    main_team = by_team.sort_values("minutes", ascending=False).drop_duplicates("player_id")
    by_comp = pm.groupby(["player_id", "competition_name"], as_index=False)["minutes"].sum()
    main_comp = by_comp.sort_values("minutes", ascending=False).drop_duplicates("player_id")
    agg = pm.groupby("player_id", as_index=False).agg(
        player_name=("player_name", lambda s: s.mode().iloc[0]),
        n_matches=("match_id", "nunique"),
        n_teams=("team_id", "nunique"),
        minutes=("minutes", "sum"),
    )
    return (
        agg.merge(main_pos[["player_id", "main_position"]], on="player_id")
        .merge(main_team[["player_id", "team_id", "team_name"]], on="player_id")
        .merge(main_comp[["player_id", "competition_name"]], on="player_id")
        .sort_values("player_id")
        .reset_index(drop=True)
    )


def build_parquet(cfg: DataConfig) -> dict[str, Path]:
    """Convert the cached raw JSON into Parquet tables. Idempotent; overwrites outputs."""
    out_dir = cfg.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = pd.DataFrame([parse_match(m) for m in _iter_matches(cfg)])
    if matches["match_id"].duplicated().any():
        raise ValueError("Duplicate match ids across competitions")

    event_tables: list[pa.Table] = []
    app_rows: list[dict[str, Any]] = []
    for mid in tqdm(matches["match_id"].tolist(), desc="parse"):
        ev_path = cfg.raw_dir / "events" / f"{mid}.json.gz"
        lu_path = cfg.raw_dir / "lineups" / f"{mid}.json.gz"
        if not (ev_path.exists() and lu_path.exists()):
            raise FileNotFoundError(f"Match {mid} not cached: run `wpe download` first")
        events = _read_gz_json(ev_path)
        event_tables.append(_events_table(mid, events))
        app_rows.extend(parse_lineups(mid, _read_gz_json(lu_path), period_durations(events)))

    appearances = pd.DataFrame(app_rows)
    player_matches = player_matches_from_appearances(appearances)
    players = players_from_player_matches(player_matches, matches)

    paths = {
        name: out_dir / f"{name}.parquet"
        for name in ("matches", "events", "appearances", "player_matches", "players")
    }
    pq.write_table(_finalize_events(event_tables), paths["events"], compression="zstd")
    for name, df in (
        ("matches", matches),
        ("appearances", appearances),
        ("player_matches", player_matches),
        ("players", players),
    ):
        df.to_parquet(paths[name], index=False, compression="zstd")
    log.info(
        "Wrote %d matches, %d players, %d player-matches to %s",
        len(matches),
        len(players),
        len(player_matches),
        out_dir,
    )
    return paths
