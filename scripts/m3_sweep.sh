#!/usr/bin/env bash
# M3 league-invariance variants on top of the M2 winner (configs/default.yaml), one seed each.
# Per run: train -> evaluate (writes the club embeddings xcomp needs) -> xcomp. ~25 min/run on
# a 16 GB Apple-silicon Mac. Needs `uv run wpe xcomp-prepare` once beforehand.
#
# Selection protocol: choose on the val table + the WWC 2023 rows of xcomp
# (outputs/<run>/xcomp/metrics.json, keys */xcomp/womens_world_cup_2023/*). The club test
# table and Euro 2025 are reported for the final candidate only.
set -euo pipefail
cd "$(dirname "$0")/.."

keep_awake=()
command -v caffeinate >/dev/null && keep_awake=(caffeinate -i)

run() {
  local name=$1; shift
  if [[ -f "outputs/$name/xcomp/metrics.json" ]]; then
    echo "skip $name (done)"; return
  fi
  echo "=== $name: $* ==="
  "${keep_awake[@]}" env WPE_RUN_NAME="$name" WPE_WANDB__TAGS='["m3-sweep"]' "$@" uv run wpe train
  env WPE_RUN_NAME="$name" "$@" uv run wpe evaluate
  env WPE_RUN_NAME="$name" "$@" uv run wpe xcomp
}

{
  run m3-leaguebatch   WPE_TRAIN__BATCH_GROUPING=league
  run m3-adv01         WPE_TRAIN__ADV_LEAGUE_WEIGHT=0.1
  run m3-adv03         WPE_TRAIN__ADV_LEAGUE_WEIGHT=0.3
  run m3-leaguebatch-adv01 WPE_TRAIN__BATCH_GROUPING=league WPE_TRAIN__ADV_LEAGUE_WEIGHT=0.1
  uv run wpe report
} 2>&1 | tee -a outputs/m3-sweep.log
