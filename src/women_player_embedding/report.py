"""Compare runs: headline metrics, mean +- std over seeds.

Runs are grouped by name with a trailing `-s<seed>` stripped, so `m2-s0`, `m2-s1`, `m2-s2`
form one column. Two tables:
    val   for choosing variants: `<run>/best/val_metrics.json` (model runs, written during
          training) and `<run>/baseline/metrics.json`
    test  for the final comparison only: `<run>/eval/test_metrics.json` (`wpe evaluate`) and
          the baseline. Variants are never selected on this table.
    xcomp cross-competition re-ID (`<run>/xcomp/metrics.json`, `wpe xcomp`): national-team
          queries against the club gallery, raw and league-erased, model and baseline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from women_player_embedding.crosscomp import SUMMARY as XCOMP_HEADLINE

HEADLINE: dict[str, str] = {
    "match top1": "reid/match/outfield/all/top1",
    "match MRR": "reid/match/outfield/all/mrr",
    "window top1": "reid/window/outfield/all/top1",
    "mates match top1": "reid/match/outfield/teammates/top1",
    "mates match MRR": "reid/match/outfield/teammates/mrr",
    "mates window top1": "reid/window/outfield/teammates/top1",
    "GK match top1": "reid/match/gk/all/top1",
    "position probe": "probe/position/acc",
    "team probe": "probe/team/acc",
    "league probe": "probe/league/acc",
    "same-team NN": "neighbours/same_team",
    "same-league NN": "neighbours/same_league",
}
MODEL_FILES: dict[str, str] = {"val": "best/val_metrics.json", "test": "eval/test_metrics.json"}


def group_name(run: str) -> str:
    """Seeds form one group: `m2-final-s1` -> `m2-final`."""
    return re.sub(r"-s\d+$", "", run)


def collect(output_dir: Path, split: str) -> pd.DataFrame:
    rows = []
    paths = sorted(output_dir.glob(f"*/{MODEL_FILES[split]}")) + sorted(
        output_dir.glob("*/baseline/metrics.json")
    )
    for path in paths:
        run = path.parent.parent.name
        kind = "baseline" if path.parent.name == "baseline" else "model"
        m = json.loads(path.read_text())
        row = {"group": f"{kind}:{group_name(run)}", "run": run}
        row |= {name: m.get(f"{split}/{key}") for name, key in HEADLINE.items()}
        rows.append(row)
    return pd.DataFrame(rows)


def collect_xcomp(output_dir: Path) -> pd.DataFrame:
    """One row per run x method x (raw | erased). The baseline repeats in every run."""
    rows = []
    for path in sorted(output_dir.glob("*/xcomp/metrics.json")):
        run = path.parent.parent.name
        m = json.loads(path.read_text())
        methods = {k.split("/")[0] for k in m}
        # model runs also score the default baseline; baseline-only runs keep their name
        baseline_name = "default" if "model" in methods else group_name(run)
        for method in sorted(methods):
            name = group_name(run) if method == "model" else baseline_name
            for tag in ("raw", "erased"):
                row = {"group": f"{method}:{name}/{tag}", "run": run}
                row |= {c: m.get(f"{method}/{tag}/{k}") for c, k in XCOMP_HEADLINE.items()}
                rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base = df["group"].str.startswith("baseline:")
    return pd.concat([df[~base], df[base].drop_duplicates("group")])  # baseline once


def summarize(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """mean +- std per group (std omitted for single runs)."""
    cols = cols or list(HEADLINE)
    out = {}
    for group, g in df.groupby("group", sort=True):
        cells = {"n_runs": str(len(g))}
        for c in cols:
            v = g[c].astype(float).dropna()
            if v.empty:
                cells[c] = "-"
            else:
                cells[c] = f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f}±{v.std():.3f}"
        out[group] = cells
    return pd.DataFrame(out)


def print_report(output_dir: Path) -> None:
    for split in ("val", "test"):
        df = collect(output_dir, split)
        print(f"\n=== {split} ===")
        if df.empty:
            print(f"No runs with {split} metrics under {output_dir}")
            continue
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            print(summarize(df).to_string())
    df = collect_xcomp(output_dir)
    print("\n=== xcomp (national-team queries, outfield) ===")
    if df.empty:
        print(f"No runs with xcomp metrics under {output_dir} (run `wpe xcomp`)")
        return
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(summarize(df, list(XCOMP_HEADLINE)).to_string())
