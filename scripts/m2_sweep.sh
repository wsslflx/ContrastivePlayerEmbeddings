#!/usr/bin/env bash
# M2 variant comparison on the val split (~30 min per run on a 16 GB Apple-silicon Mac).
# Each line: run name + WPE_* overrides relative to configs/default.yaml.
# Selection uses val only; the test split is scored afterwards for the chosen variant.
# The sweep ran against the pre-M2 defaults, pinned in BASE so it stays reproducible now that
# configs/default.yaml holds the winner (no augmentation, post-head retrieval).
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=(WPE_TRAIN__CROP_MIN_FRAC=0.6 WPE_TRAIN__EVENT_DROPOUT=0.1 WPE_TRAIN__JITTER=1.5
      WPE_TRAIN__RETRIEVAL=pre_head)
keep_awake=()
command -v caffeinate >/dev/null && keep_awake=(caffeinate -i)

run() {
  local name=$1; shift
  if [[ -f "outputs/$name/best/val_metrics.json" && -f "outputs/$name/last/trainer_state.json" ]] \
     && grep -q '"epoch": 29' "outputs/$name/last/trainer_state.json"; then
    echo "skip $name (done)"; return
  fi
  echo "=== $name: $* ==="
  "${keep_awake[@]}" env WPE_RUN_NAME="$name" WPE_WANDB__TAGS='["m2-sweep"]' "${BASE[@]}" "$@" \
    uv run wpe train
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
