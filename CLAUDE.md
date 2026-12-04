# CLAUDE.md

Contrastive player embeddings from StatsBomb women's football event data (part 1 of a
larger project; part 2 will be a GraphRAG scouting assistant consuming these embeddings).

## Stack
uv (never pip/poetry/conda) · ruff · ty · pre-commit · pydantic(-settings) · jaxtyping +
beartype · accelerate · torch.profiler · W&B · pytest · GitHub Actions.

## Commands
- `make setup` – `uv sync` + install git hooks
- `make check` – ruff check, ruff format --check, ty check (same as CI)
- `make test` – `uv run pytest -m "not gpu and not slow"` (CI subset; also runs on pre-push)
- `make data` – `wpe prepare`: download StatsBomb JSON (cached, gzipped) + Parquet + features
- `make features` / `make baseline` – rebuild splits/tokens/metadata; fit + evaluate the
  stats baseline
- `make train` / `make evaluate` / `make report` – train (best checkpoint by val), score
  `best/` on val+test, print val and test tables over all runs (seeds grouped by `-s<N>`)
- `make sweep` – `scripts/m2_sweep.sh`, M2 variant comparison on val (~25 min/run on MPS)
- `make xcomp-prepare` – national-team tournaments (WWC 2023, Euro 2025) as test-only data
  (club vocabulary, never trained on); `make xcomp` – cross-competition re-ID for `run_name`
  + baseline, raw and LEACE league-erased (needs `wpe evaluate` first)
- `make sweep-m3` – `scripts/m3_sweep.sh`, league-invariance variants (league-pure batches,
  adversarial league head). Select on val + WWC 2023; Euro 2025 and club test are final-only
- `make export` – player index + Parquet export (`outputs/export/`: players.parquet with
  `embedding`, player_style_stats.parquet, manifest.json) from `export.model_run`;
  `uv run wpe similar "<name>" -k 10 --league WSL ...` / `index.similar_players(...)` to search
- `uv run wpe mirror-eval` – foot/side-agnostic (mirror-symmetrised) vs full vector for
  `export.model_run`. The export's `embedding` is the symmetric default, `embedding_full`
  keeps foot/side; `wpe similar --with-foot` switches. Keep both in sync when changing models
- `node scripts/viz_probe.mjs "<file url>#view=pca3" rotate` – headless interaction check of the
  visualisation (no exceptions, rotating must not change the selection)
- `make publish-viz` – build the map and run `viz.check_publishable` (dry run);
  `make publish-viz PUSH=1` force-pushes it to the `gh-pages` branch (GitHub Pages). Publishing
  is the user's call: never push without being asked
- `make profile` – torch.profiler trace of a few training steps

## Conventions
- **Config**: every hyperparameter/path lives in `src/women_player_embedding/config.py`
  (pydantic, `extra="forbid"`, `frozen=True`). Load via `load_config(yaml)`; env vars
  `WPE_SECTION__KEY` take priority over the YAML (e.g. `WPE_RUN_NAME=x`). No loose dicts or
  new argparse flags; add a config field instead. Exception: the query options of `wpe similar`
  (inputs of one search, validated by `index.SimilarFilters`).
- **Tensors**: annotate tensor args/returns with jaxtyping shapes, reusing the dim names in
  `model.py` (`batch seq field feat model embed`). Single-dim strings need a leading space
  (`Int[Tensor, " seq"]`) to keep ruff F821 quiet. Runtime checks are on in tests
  (`tests/conftest.py` import hook) and with `WPE_TYPECHECK=1`, never in the hot path.
- **Devices**: never hardcode `.cuda()`/device strings; use the `Accelerator` from `train.py`.
  Mixed precision comes from `train.mixed_precision` (`auto` = bf16 on capable CUDA).
- **Training loop**: no `.item()`/`.cpu()` per step; sync only at log intervals.
- **Data**: `data/` is gitignored. StatsBomb's licence forbids redistributing the data:
  never commit raw/processed data or publish it. Only the player map is public (aggregated
  analysis, checked by `viz.check_publishable`); new payload fields must be added to its
  allow-lists deliberately. The export (embeddings) and `outputs/` stay local. Splits are by match and stored by id.
- **Stable ids**: `player_id` is StatsBomb's player id; keep it as the join key for exports.
- **Secrets**: never commit `.env`, W&B keys or credentials.
- **Evaluation**: every embedding method goes through `evaluate.evaluate_embeddings` (gallery =
  train-split profiles ≥ 450 min; queries = val/test player-matches and pooled windows). Report
  teammates-only re-ID next to global re-ID; it is the metric team identity can't inflate.
- **Splits** are chronological per league (`features/splits.parquet`); never re-split randomly.
  Choose variants on val (`best/val_metrics.json`); run `wpe evaluate` (test) only for the
  final candidates.
- **W&B**: credentials live in `.env` (gitignored, loaded by the CLI); without a key runs log
  offline (`wandb sync wandb/`). Tests force `WANDB_MODE=disabled`.
- Tests: mark network/long tests `slow`, GPU tests `gpu`.
- Attribution: any published plot/README must credit StatsBomb **with their logo** (licence §1.4):
  `imgs/statsbomb-logo.png` (`viz.logo`, inlined into the map).
