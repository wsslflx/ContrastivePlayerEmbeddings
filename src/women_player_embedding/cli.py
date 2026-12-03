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
import logging
import os
from pathlib import Path

from women_player_embedding.config import load_config
from women_player_embedding.utils import setup_logging

COMMANDS = (
    "download",
    "build",
    "prepare",
    "features",
    "baseline",
    "train",
    "evaluate",
    "report",
    "viz",
    "profile",
    "xcomp-prepare",
    "xcomp",
    "export",
    "similar",
    "mirror-eval",
)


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wpe", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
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

    if args.command in ("download", "prepare"):
        from women_player_embedding.data import download

        download(cfg.data)
    if args.command in ("build", "prepare"):
        from women_player_embedding.data import build_parquet

        build_parquet(cfg.data)
    if args.command in ("features", "prepare"):
        from women_player_embedding.features import build_features

        build_features(cfg)
    if args.command == "baseline":
        from women_player_embedding.baseline import run_baseline

        run_baseline(cfg)
    if args.command == "train":
        from women_player_embedding.train import train

        train(cfg)
    if args.command == "evaluate":
        from women_player_embedding.train import evaluate_run

        evaluate_run(cfg)
    if args.command == "report":
        from women_player_embedding.report import print_report

        print_report(cfg.train.output_dir)
    if args.command == "viz":
        from women_player_embedding.viz import build_viz

        build_viz(cfg)
    if args.command == "xcomp-prepare":
        from women_player_embedding.crosscomp import prepare_xcomp, xcomp_sizes

        prepare_xcomp(cfg)
        print(xcomp_sizes(cfg).to_string())
    if args.command == "xcomp":
        from women_player_embedding.crosscomp import run_xcomp

        run_xcomp(cfg)
    if args.command == "export":
        from women_player_embedding.index import build_export

        build_export(cfg)
    if args.command == "similar":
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
            variant = "full" if q.with_foot else "symmetric"
            index = PlayerIndex.load(cfg.export.output_dir, variant)
            player, result = index.similar(q.player, q.k, filters)
        except PlayerNotFound as err:
            raise SystemExit(str(err)) from None
        print(format_result(player, result, q.with_foot))
    if args.command == "mirror-eval":
        from women_player_embedding.mirror import run_mirror_eval

        run_mirror_eval(cfg)
    if args.command == "profile":
        from women_player_embedding.profile import run_profile

        run_profile(cfg)


if __name__ == "__main__":
    main()
