"""Compare runs: headline metrics, mean +- std over seeds.

Runs are grouped by name with a trailing `-s<seed>` stripped, so `m2-s0`, `m2-s1`, `m2-s2`
form one column. Two tables:
    val   for choosing variants: `<run>/best/val_metrics.json` (model runs, written during
          training) and `<run>/baseline/metrics.json`
    test  for the final comparison only: `<run>/eval/test_metrics.json` (`wpe evaluate`) and
          the baseline. Variants are never selected on this table.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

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


def collect(output_dir: Path, split: str) -> pd.DataFrame:
    rows = []
    paths = sorted(output_dir.glob(f"*/{MODEL_FILES[split]}")) + sorted(
        output_dir.glob("*/baseline/metrics.json")
    )
    for path in paths:
        is_baseline = path.parent.name == "baseline"
        run = path.parent.parent.name
        kind = "baseline" if is_baseline else "model"
        m = json.loads(path.read_text())
        row = {"group": f"{kind}:{re.sub(r'-s\d+$', '', run)}", "run": run}
        row |= {name: m.get(f"{split}/{key}") for name, key in HEADLINE.items()}
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """mean +- std per group (std omitted for single runs)."""
    cols = list(HEADLINE)
    out = {}
    for group, g in df.groupby("group", sort=True):
        cells = {"n_runs": str(len(g))}
        for c in cols:
            v = g[c].astype(float)
            v = v.dropna()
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
