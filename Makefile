.PHONY: setup check test test-all data features baseline baseline-ablations train profile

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

profile:
	uv run wpe profile --config $(CONFIG)
