#!/usr/bin/env bash
# Publish the interactive player map to GitHub Pages (branch gh-pages).
#
#   scripts/publish_viz.sh           build + check + prepare the site locally (dry run)
#   scripts/publish_viz.sh --push    ... and force-push it as a single commit to gh-pages
#
# The page holds aggregated analysis only (season stats, percentiles, projections, neighbour
# lists) plus the StatsBomb logo and attribution; `viz.check_publishable` refuses anything
# else. gh-pages is rewritten as one commit per publish, so no old versions pile up there.
# One-time setup: GitHub repo -> Settings -> Pages -> Deploy from branch `gh-pages`, `/ (root)`.
set -euo pipefail
cd "$(dirname "$0")/.."

push=false
[[ "${1:-}" == "--push" ]] && push=true

run=$(uv run python -c "from women_player_embedding.config import load_config; \
print(load_config('configs/default.yaml').export.model_run)")
page=outputs/viz/player_space.html

echo "=== building the map from $run ==="
WPE_RUN_NAME="$run" uv run wpe viz
uv run python -c "from pathlib import Path; from women_player_embedding.utils import setup_logging; \
setup_logging(); from women_player_embedding.viz import check_publishable; \
check_publishable(Path('$page'))"

site=$(mktemp -d)
cp "$page" "$site/index.html"
touch "$site/.nojekyll"  # serve the file as is
commit=$(git rev-parse --short HEAD)
git -C "$site" init -q -b gh-pages
git -C "$site" add index.html .nojekyll
git -C "$site" commit -q -m "Publish player map ($run, source $commit)"

if $push; then
  git -C "$site" push -q --force "$(git remote get-url origin)" gh-pages
  echo "Pushed. The page updates within a minute or two at the GitHub Pages URL."
else
  echo "Dry run: site prepared in $site (open $site/index.html). Re-run with --push to publish."
fi
