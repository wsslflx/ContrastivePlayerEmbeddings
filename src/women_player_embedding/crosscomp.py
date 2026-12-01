"""Cross-competition re-ID: recognise club players from their national-team matches.

Gallery: the usual club profiles (train split, >= `eval.min_gallery_minutes`).
Queries: the same players' matches at the national-team tournaments in `cfg.xcomp`
(different teammates, tactics, opponents and competition). These tournaments are test data
only: they are tokenised with the club vocabulary and never used to train or fit anything.

Scopes
    all    rank among all gallery players
    squad  rank among gallery players from the same national squad. Nationality correlates
           with league (most Spain players are in Liga F), so this is the scope league
           identity can't help, like "teammates" in the club evaluation.

Each method is scored raw and after a linear league eraser (`evaluate.LinearEraser`, fitted
on gallery profiles). A reference block scores the club test split for the same players, so
the gap between club and national-team re-ID shows how much depends on context.

Outputs `outputs/<run_name>/xcomp/metrics.json`; keys `{method}/{raw|erased}/...`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import save_file

from women_player_embedding.baseline import KEY, count_table, fit_baseline, load_counts
from women_player_embedding.config import Config, DataConfig
from women_player_embedding.data import build_parquet, download
from women_player_embedding.dataset import TokenStore
from women_player_embedding.evaluate import (
    EmbeddingTable,
    LinearEraser,
    aggregate,
    evaluate_embeddings,
    gallery_players,
    l2_normalize,
    main_team,
    reid_metrics,
)
from women_player_embedding.features import (
    CAT_FIELDS,
    add_derived_columns,
    build_tokens,
    load_player_events,
)

log = logging.getLogger(__name__)

QUERY_COLS = ["match_id", "player_id", "team_id", "minutes", "tournament"]


def xcomp_data_config(cfg: Config) -> DataConfig:
    return cfg.data.model_copy(
        update={"competitions": cfg.xcomp.competitions, "processed_name": cfg.xcomp.processed_name}
    )


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def oov_rate(e: pd.DataFrame, vocab: dict[str, list[str]]) -> dict[str, float]:
    """Share of non-missing categorical values that the club vocabulary doesn't know."""
    out = {}
    for f in CAT_FIELDS:
        vals = e[f].dropna().astype(str)
        out[f] = float((~vals.isin(set(vocab[f]))).mean()) if len(vals) else 0.0
    return out


def prepare_xcomp(cfg: Config) -> Path:
    """Download + Parquet + tokens (club vocabulary) for the national-team tournaments."""
    xdc = xcomp_data_config(cfg)
    download(xdc)
    build_parquet(xdc)
    club_vocab = json.loads((cfg.data.features_dir / "vocab.json").read_text())
    matches = pd.read_parquet(xdc.processed_dir / "matches.parquet")
    pm = pd.read_parquet(xdc.processed_dir / "player_matches.parquet")

    e = add_derived_columns(load_player_events(xdc.processed_dir / "events.parquet"))
    cat, cont, index = build_tokens(e, club_vocab["vocab"])
    oov = oov_rate(e, club_vocab["vocab"])
    log.info("out-of-vocabulary share per field: %s", {k: round(v, 4) for k, v in oov.items()})

    tournament = matches["competition_name"] + " " + matches["season_name"]
    index["tournament"] = index["match_id"].map(pd.Series(tournament.values, matches["match_id"]))
    index = index.merge(
        pm[["match_id", "player_id", "minutes", "main_position"]],
        on=["match_id", "player_id"],
        how="left",
    )
    index["minutes"] = index["minutes"].fillna(0.0)
    index["split"] = "xcomp"
    fc = cfg.features
    index["is_sample"] = (index["minutes"] >= fc.min_sample_minutes) & (
        index["length"] >= fc.min_sample_events
    )

    out = xdc.features_dir
    out.mkdir(parents=True, exist_ok=True)
    save_file({"cat": cat, "cont": cont}, str(out / "tokens.safetensors"))
    index.to_parquet(out / "token_index.parquet", index=False)
    (out / "vocab.json").write_text(json.dumps(club_vocab, indent=1))
    (out / "oov.json").write_text(json.dumps(oov, indent=1))
    keep = [c for c in e.columns if c not in ("pass_end_location_x", "pass_end_location_y")]
    e[keep].to_parquet(out / "events_clean.parquet", index=False, compression="zstd")
    log.info(
        "xcomp: %d matches, %d player-matches (%d samples) -> %s",
        len(matches),
        len(index),
        int(index["is_sample"].sum()),
        out,
    )
    return out


def load_xcomp_index(cfg: Config) -> pd.DataFrame:
    path = xcomp_data_config(cfg).features_dir / "token_index.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `wpe xcomp-prepare` first")
    return pd.read_parquet(path)


# --------------------------------------------------------------------------------------
# Embeddings per method: gallery, club test queries, national-team queries
# --------------------------------------------------------------------------------------


Method = tuple[EmbeddingTable, EmbeddingTable, EmbeddingTable]


def baseline_method(cfg: Config, xindex: pd.DataFrame) -> Method:
    counts, meta = load_counts(cfg)
    embedder, gallery_meta, g_counts = fit_baseline(cfg, counts, meta)
    gallery = EmbeddingTable(gallery_meta, embedder.transform(g_counts))

    q = counts[(counts["split"] == "test") & counts["is_sample"]].reset_index(drop=True)
    club = EmbeddingTable(q[[*KEY, "team_id", "minutes"]], embedder.transform(q))

    xdir = xcomp_data_config(cfg)
    e = pd.read_parquet(xdir.features_dir / "events_clean.parquet")
    pm = pd.read_parquet(xdir.processed_dir / "player_matches.parquet")
    xc = count_table(e, pm, cfg.baseline).merge(
        xindex[[*KEY, "is_sample", "tournament"]], on=KEY, how="inner"
    )
    xc = xc[xc["is_sample"]].reset_index(drop=True)
    return gallery, club, EmbeddingTable(xc[QUERY_COLS], embedder.transform(xc))


def model_method(cfg: Config, xindex: pd.DataFrame) -> Method:
    """Club vectors from `eval/sample_embeddings.parquet` (`wpe evaluate`), national-team
    vectors embedded here with the same checkpoint and retrieval vector."""
    import torch

    from women_player_embedding.train import embed_rows, load_best, run_dir

    path = run_dir(cfg) / "eval" / "sample_embeddings.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `wpe evaluate` for {cfg.run_name} first")
    s = pd.read_parquet(path)
    vecs = np.stack(list(s.pop("embedding"))).astype(np.float32)
    expected = cfg.model.embed_dim if cfg.train.retrieval == "post_head" else cfg.model.d_model
    if vecs.shape[1] != expected:
        raise ValueError(
            f"{path} has {vecs.shape[1]}-d vectors but retrieval={cfg.train.retrieval} is "
            f"{expected}-d: re-run `wpe evaluate` with the same retrieval setting"
        )
    samples = EmbeddingTable(s, vecs)
    meta = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")
    gm = gallery_players(s, meta, cfg.eval.min_gallery_minutes)
    train = samples.subset(
        (s["split"] == "train") & s["is_sample"] & s["player_id"].isin(gm["player_id"])
    )
    prof = aggregate(train, ["player_id"])
    order = pd.Series(np.arange(len(prof.meta)), index=prof.meta["player_id"])
    gm = gm[gm["player_id"].isin(order.index)].reset_index(drop=True)
    gallery = EmbeddingTable(gm, prof.vecs[order.loc[gm["player_id"]].to_numpy()])
    test = samples.subset((s["split"] == "test") & s["is_sample"])
    club = EmbeddingTable(test.meta[[*KEY, "team_id", "minutes"]], test.vecs)

    xstore = TokenStore.load(xcomp_data_config(cfg).features_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")
    model = load_best(cfg, xstore).to(device)
    rows = np.flatnonzero(xindex["is_sample"].to_numpy())
    rep, z = embed_rows(
        model, xstore, rows, cfg.features.max_len, cfg.train.eval_batch_size, device
    )
    x = rep if cfg.train.retrieval == "pre_head" else z
    return gallery, club, EmbeddingTable(xindex.iloc[rows][QUERY_COLS].reset_index(drop=True), x)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def with_squad_teams(gallery: EmbeddingTable, national: pd.Series) -> EmbeddingTable:
    """Gallery whose team_id is each player's national team (-1 if she has none)."""
    meta = gallery.meta.copy()
    meta["team_id"] = meta["player_id"].map(national).fillna(-1).astype("int64")
    return EmbeddingTable(meta, gallery.vecs)


def windows(q: EmbeddingTable, by: list[str]) -> EmbeddingTable:
    w = aggregate(q, by)
    w.meta["team_id"] = w.meta["player_id"].map(main_team(q.meta))
    return w


def xcomp_metrics(
    gallery: EmbeddingTable, club: EmbeddingTable, xq: EmbeddingTable, cfg: Config
) -> dict[str, float]:
    ks = cfg.eval.ks
    outfield = gallery.meta.loc[gallery.meta["position_group"] != "GK", "player_id"]
    xq = xq.subset(xq.meta["player_id"].isin(outfield))
    national = main_team(xq.meta)
    squad_gallery = with_squad_teams(gallery, national)

    out: dict[str, float] = {"n_players": float(xq.meta["player_id"].nunique())}
    tournaments = ["all", *sorted(xq.meta["tournament"].unique())]
    for t in tournaments:
        q = xq if t == "all" else xq.subset(xq.meta["tournament"] == t)
        key = "all" if t == "all" else t.lower().replace("'", "").replace(" ", "_")
        for kind, qq in (("match", q), ("window", windows(q, ["player_id", "tournament"]))):
            for scope, g in (("all", gallery), ("squad", squad_gallery)):
                res = reid_metrics(g, qq, ks, teammates_only=scope == "squad")
                out |= {f"xcomp/{key}/{kind}/{scope}/{m}": v for m, v in res.items()}

    # Reference: club test re-ID for the same players (does context explain the gap?)
    ref = club.subset(club.meta["player_id"].isin(national.index))
    for scope in ("all", "teammates"):
        res = reid_metrics(gallery, ref, ks, teammates_only=scope == "teammates")
        out |= {f"club_ref/match/{scope}/{m}": v for m, v in res.items()}
    return out


def score_method(
    gallery: EmbeddingTable,
    club: EmbeddingTable,
    xq: EmbeddingTable,
    cfg: Config,
) -> dict[str, float]:
    """Raw and league-erased versions: x-comp re-ID + full club test harness."""
    out: dict[str, float] = {}
    norm: Callable[[np.ndarray], np.ndarray] = l2_normalize
    eraser = LinearEraser.fit(norm(gallery.vecs), gallery.meta["league"])
    for tag, f in (("raw", norm), ("erased", lambda v: eraser(norm(v)))):
        g = EmbeddingTable(gallery.meta, f(gallery.vecs))
        c = EmbeddingTable(club.meta, f(club.vecs))
        x = EmbeddingTable(xq.meta, f(xq.vecs))
        club_queries = {"match": c, "window": windows(c, ["player_id"])}
        out |= {f"{tag}/{k}": v for k, v in xcomp_metrics(g, c, x, cfg).items()}
        out |= {
            f"{tag}/{k}": v
            for k, v in evaluate_embeddings(g, club_queries, cfg.eval, "test/").items()
        }
    return out


SUMMARY: dict[str, str] = {
    "xcomp match top1": "xcomp/all/match/all/top1",
    "xcomp match MRR": "xcomp/all/match/all/mrr",
    "xcomp window top1": "xcomp/all/window/all/top1",
    "xcomp squad MRR": "xcomp/all/match/squad/mrr",
    "WWC23 match MRR (sel)": "xcomp/womens_world_cup_2023/match/all/mrr",
    "WWC23 squad MRR (sel)": "xcomp/womens_world_cup_2023/match/squad/mrr",
    "Euro25 match MRR (test)": "xcomp/uefa_womens_euro_2025/match/all/mrr",
    "Euro25 squad MRR (test)": "xcomp/uefa_womens_euro_2025/match/squad/mrr",
    "club ref match MRR": "club_ref/match/all/mrr",
    "club mates MRR": "test/reid/match/outfield/teammates/mrr",
    "league probe": "test/probe/league/acc",
    "same-league NN": "test/neighbours/same_league",
    "position probe": "test/probe/position/acc",
}


def summary_frame(metrics: dict[str, float]) -> pd.DataFrame:
    methods = sorted({k.split("/")[0] for k in metrics if "/" in k})
    rows = {}
    for m in methods:
        for tag in ("raw", "erased"):
            rows[f"{m}/{tag}"] = {
                name: metrics.get(f"{m}/{tag}/{key}") for name, key in SUMMARY.items()
            }
    return pd.DataFrame(rows)


def run_xcomp(cfg: Config) -> dict[str, float]:
    from women_player_embedding.train import run_dir

    xindex = load_xcomp_index(cfg)
    metrics: dict[str, float] = {}
    methods: dict[str, Callable[[Config, pd.DataFrame], Method]] = {"baseline": baseline_method}
    if (run_dir(cfg) / "best" / "model.safetensors").exists():
        methods["model"] = model_method
    else:
        log.warning("No checkpoint for %s: scoring the baseline only", cfg.run_name)
    for name, fn in methods.items():
        gallery, club, xq = fn(cfg, xindex)
        log.info("%s: gallery %d, national-team queries %d", name, len(gallery.meta), len(xq.meta))
        metrics |= {f"{name}/{k}": v for k, v in score_method(gallery, club, xq, cfg).items()}

    out = run_dir(cfg) / "xcomp"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True))
    meta_cols = {k: v for k, v in metrics.items() if k.endswith("/xcomp/all/match/all/n")}
    log.info("national-team match queries: %s", meta_cols)
    with pd.option_context("display.width", 200):
        log.info("cross-competition summary (outfield):\n%s", summary_frame(metrics).round(3))
    return metrics


def xcomp_sizes(cfg: Config) -> pd.DataFrame:
    """How many gallery players appear in each tournament (for sizing the test)."""
    meta = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")
    gallery = meta[meta["train_minutes"] >= cfg.eval.min_gallery_minutes]
    x = load_xcomp_index(cfg)
    x = x[x["is_sample"] & x["player_id"].isin(gallery["player_id"])]
    return x.groupby("tournament").agg(
        players=("player_id", "nunique"), samples=("player_id", "size")
    )
