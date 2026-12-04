"""Command line entry point: `wpe <command> [--config X.yaml]`.

Commands: download, build (Parquet), features (splits/tokens/metadata), prepare (all three),
baseline (fit + evaluate the stats baseline), train, evaluate (best checkpoint of
`run_name` on val + test), report (table over all runs in the output dir),
viz (interactive HTML map of the embedding spaces for `run_name`), profile,
xcomp-prepare (national-team tournaments as test data), xcomp (cross-competition re-ID for
`run_name` + baseline, raw and league-erased), export (player index + Parquet export from
`export.model_run`), similar (players who play like X, see `wpe similar --help`),
mirror-eval (foot/side-invariant vector by mirror symmetrisation vs raw, for export.model_run).

Secrets such as WANDB_API_KEY are read from `.env` (see `.env.example`).

All settings come from the YAML config (+ `WPE_*` env overrides); the CLI only picks the
command and the config file. Set `WPE_TYPECHECK=1` to enable runtime jaxtyping/beartype
shape checks on the model (debug runs only: it slows the hot path).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
from collections.abc import Callable
from pathlib import Path

from women_player_embedding.config import Config, load_config
from women_player_embedding.utils import setup_logging

Handler = Callable[[Config, list[str]], None]


def _call(target: str, section: str | None = None) -> Handler:
    """Handler running `module:function` on the config (or one of its sections). Imports
    lazily, so light commands such as `similar` don't load torch."""
    module, func = target.split(":")

    def run(cfg: Config, _rest: list[str]) -> None:
        fn = getattr(importlib.import_module(f"women_player_embedding.{module}"), func)
        fn(getattr(cfg, section) if section else cfg)

    return run


def _prepare(cfg: Config, rest: list[str]) -> None:
    for name in ("download", "build", "features"):
        COMMANDS[name](cfg, rest)


def _report(cfg: Config, _rest: list[str]) -> None:
    from women_player_embedding.report import print_report

    print_report(cfg.train.output_dir)


def _xcomp_prepare(cfg: Config, _rest: list[str]) -> None:
    from women_player_embedding.crosscomp import prepare_xcomp, xcomp_sizes

    prepare_xcomp(cfg)
    print(xcomp_sizes(cfg).to_string())


def similar_parser() -> argparse.ArgumentParser:
    """Query options of `wpe similar`: inputs of one search, not settings (no config)."""
    p = argparse.ArgumentParser(prog="wpe similar", description="Players who play like X.")
    p.add_argument("player", help="name (accents/case ignored, parts ok) or StatsBomb player id")
    p.add_argument("-k", type=int, default=10, help="number of results (default 10)")
    p.add_argument("--league", action="append", default=[], help="repeatable, substring")
    p.add_argument("--team", action="append", default=[], help="repeatable, substring")
    p.add_argument(
        "--position",
        action="append",
        default=[],
        help="position group, repeatable: GK CB FB DM CM AM W CF",
    )
    p.add_argument("--foot", choices=["left", "right"])
    p.add_argument("--side", choices=["left", "right", "centre"], help="from the main position")
    p.add_argument(
        "--with-foot",
        action="store_true",
        help="use the vector that keeps preferred foot and pitch side (default ignores them)",
    )
    p.add_argument("--min-minutes", type=float, default=0.0)
    p.add_argument("--exclude-same-team", action="store_true")
    return p


def _similar(cfg: Config, rest: list[str]) -> None:
    from women_player_embedding.index import (
        PlayerIndex,
        PlayerNotFound,
        SimilarFilters,
        format_result,
    )

    q = similar_parser().parse_args(rest)
    filters = SimilarFilters(
        leagues=tuple(q.league),
        teams=tuple(q.team),
        positions=tuple(p.upper() for p in q.position),
        foot=q.foot,
        side=q.side,
        min_minutes=q.min_minutes,
        exclude_same_team=q.exclude_same_team,
    )
    try:
        index = PlayerIndex.load(cfg.export.output_dir, "full" if q.with_foot else "symmetric")
        player, result = index.similar(q.player, q.k, filters)
    except PlayerNotFound as err:
        raise SystemExit(str(err)) from None
    print(format_result(player, result, q.with_foot))


COMMANDS: dict[str, Handler] = {
    "download": _call("data:download", "data"),
    "build": _call("data:build_parquet", "data"),
    "features": _call("features:build_features"),
    "prepare": _prepare,
    "baseline": _call("baseline:run_baseline"),
    "train": _call("train:train"),
    "evaluate": _call("train:evaluate_run"),
    "report": _report,
    "viz": _call("viz:build_viz"),
    "profile": _call("profile:run_profile"),
    "xcomp-prepare": _xcomp_prepare,
    "xcomp": _call("crosscomp:run_xcomp"),
    "export": _call("index:build_export"),
    "similar": _similar,
    "mirror-eval": _call("mirror:run_mirror_eval"),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wpe", description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args, rest = parser.parse_known_args(argv)
    if rest and args.command != "similar":
        parser.error(f"unrecognized arguments: {' '.join(rest)}")

    from dotenv import load_dotenv

    load_dotenv(override=False)  # .env -> os.environ (WANDB_API_KEY, WPE_* overrides)
    for key in [k for k, v in os.environ.items() if k.startswith("WANDB_") and not v.strip()]:
        del os.environ[key]  # unfilled placeholders in .env mean "not set"
    setup_logging()
    cfg = load_config(args.config if args.config.exists() else None)
    if not args.config.exists():
        logging.getLogger(__name__).warning("%s not found, using defaults", args.config)

    if os.environ.get("WPE_TYPECHECK") == "1":
        from jaxtyping import install_import_hook

        with install_import_hook("women_player_embedding.model", "beartype.beartype"):
            import women_player_embedding.model  # noqa: F401

    COMMANDS[args.command](cfg, rest)


if __name__ == "__main__":
    main()
