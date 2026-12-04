.PHONY: publish-viz export setup check test test-all data features baseline baseline-ablations train evaluate report sweep viz profile sweep-m3 xcomp-prepare xcomp

CONFIG ?= configs/default.yaml

setup:
	uv sync
	uv run pre-commit install

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run ty check

test:
	uv run pytest -m "not gpu and not slow"

test-all:
	uv run pytest

data:
	uv run wpe prepare --config $(CONFIG)

features:
	uv run wpe features --config $(CONFIG)

baseline:
	uv run wpe baseline --config $(CONFIG)

baseline-ablations:
	WPE_RUN_NAME=bl-per90 WPE_BASELINE__VOLUME_MODE=per90 uv run wpe baseline --config $(CONFIG)
	WPE_RUN_NAME=bl-sideagn WPE_BASELINE__SIDE_AGNOSTIC=true uv run wpe baseline --config $(CONFIG)

train:
	uv run wpe train --config $(CONFIG)

evaluate:  # scores outputs/<run_name>/best on val + test
	uv run wpe evaluate --config $(CONFIG)

report:
	uv run wpe report --config $(CONFIG)

sweep-m3:  # M3 league-invariance variants (needs `uv run wpe xcomp-prepare` once)
	./scripts/m3_sweep.sh

xcomp-prepare:
	uv run wpe xcomp-prepare --config $(CONFIG)

xcomp:  # cross-competition re-ID for run_name (needs `wpe evaluate` first)
	uv run wpe xcomp --config $(CONFIG)

sweep:
	./scripts/m2_sweep.sh

viz:  # outputs/viz/player_space.html for run_name (e.g. WPE_RUN_NAME=m2-default make viz)
	uv run wpe viz --config $(CONFIG)

export:  # player index + Parquet export from export.model_run -> outputs/export
	uv run wpe export --config $(CONFIG)

publish-viz:  # build + check the map; add PUSH=1 to publish it to GitHub Pages (gh-pages)
	./scripts/publish_viz.sh $(if $(PUSH),--push,)

profile:
	uv run wpe profile --config $(CONFIG)
