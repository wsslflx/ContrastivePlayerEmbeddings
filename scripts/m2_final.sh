#!/usr/bin/env bash
# Final M2 runs for the chosen variant: train seeds 0,1,2, score each best checkpoint on
# val + test (the only place the test split is used), then print the report.
#
# Usage:   scripts/m2_final.sh <name> [WPE_KEY=value ...]
# Example: scripts/m2_final.sh m2-final WPE_TRAIN__TEMPERATURE=0.05
# Runtime: ~3 x 20 min on a 16 GB Apple-silicon Mac. Log: outputs/<name>.log
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: scripts/m2_final.sh <name> [WPE_KEY=value ...]}
shift
keep_awake=()
command -v caffeinate >/dev/null && keep_awake=(caffeinate -i)  # macOS: no idle sleep

{
  for seed in 0 1 2; do
    run="$name-s$seed"
    echo "=== $run: $* ==="
    "${keep_awake[@]}" env WPE_RUN_NAME="$run" WPE_TRAIN__SEED="$seed" \
      WPE_WANDB__TAGS='["m2-final"]' "$@" uv run wpe train
    env WPE_RUN_NAME="$run" "$@" uv run wpe evaluate
  done
  uv run wpe report
} 2>&1 | tee "outputs/$name.log"
