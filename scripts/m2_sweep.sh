#!/usr/bin/env bash
# M2 variant comparison on the val split (~30 min per run on a 16 GB Apple-silicon Mac).
# Each line: run name + WPE_* overrides relative to configs/default.yaml.
# Selection uses val only; the test split is scored afterwards for the chosen variant.
set -euo pipefail
cd "$(dirname "$0")/.."

run() {
  local name=$1; shift
  if [[ -f "outputs/$name/best/val_metrics.json" && -f "outputs/$name/last/trainer_state.json" ]] \
     && grep -q '"epoch": 29' "outputs/$name/last/trainer_state.json"; then
    echo "skip $name (done)"; return
  fi
  echo "=== $name: $* ==="
  env WPE_RUN_NAME="$name" WPE_WANDB__TAGS='["m2-sweep"]' "$@" uv run wpe train
}

run m2-default
run m2-temp005     WPE_TRAIN__TEMPERATURE=0.05
run m2-temp02      WPE_TRAIN__TEMPERATURE=0.2
run m2-meanpool    WPE_MODEL__POOLING=mean
run m2-noaug       WPE_TRAIN__CROP_MIN_FRAC=1.0 WPE_TRAIN__EVENT_DROPOUT=0 WPE_TRAIN__JITTER=0
run m2-strongaug   WPE_TRAIN__CROP_MIN_FRAC=0.4 WPE_TRAIN__EVENT_DROPOUT=0.2 WPE_TRAIN__JITTER=3
run m2-2layers     WPE_MODEL__N_LAYERS=2
run m2-fewmates    WPE_TRAIN__TEAMS_PER_BATCH=16 WPE_TRAIN__PLAYERS_PER_TEAM=4
uv run wpe report
