"""Test setup: runtime shape checking, offline W&B, tiny configs, a synthetic token store."""

from __future__ import annotations

import os

import pandas as pd
import pytest
from jaxtyping import install_import_hook

os.environ["WANDB_MODE"] = "disabled"

# Must run before anything imports these modules so that every jaxtyping annotation
# (functions and the Batch dataclass) is checked at runtime by beartype during tests.
with install_import_hook(
    ["women_player_embedding.model", "women_player_embedding.dataset"], "beartype.beartype"
):
    import women_player_embedding.dataset  # noqa: F401
    import women_player_embedding.model  # noqa: F401

from women_player_embedding.config import (  # noqa: E402
    Config,
    EvalConfig,
    FeatureConfig,
    ModelConfig,
    TrainConfig,
    WandbConfig,
)
from women_player_embedding.dataset import TokenStore, synthetic_store  # noqa: E402


@pytest.fixture
def store() -> TokenStore:
    return synthetic_store(n_players=24, n_teams=3, matches_per_player=5, seq_len=40)


@pytest.fixture
def metadata(store: TokenStore) -> pd.DataFrame:
    idx = store.index
    meta = idx.groupby("player_id", as_index=False).agg(
        position_group=("position_group", "first"), team_id=("team_id", "first")
    )
    meta["competition_name"] = meta["team_id"].map({0: "A", 1: "A", 2: "B"})
    train_min = idx[idx["split"] == "train"].groupby("player_id")["minutes"].sum()
    meta["train_minutes"] = meta["player_id"].map(train_min)
    return meta


@pytest.fixture
def tiny_cfg(tmp_path) -> Config:
    return Config(
        run_name="test",
        features=FeatureConfig(max_len=32),
        model=ModelConfig(d_model=16, n_heads=2, n_layers=1, embed_dim=8, fourier_freqs=2),
        train=TrainConfig(
            teams_per_batch=3,
            players_per_team=4,
            views_per_player=2,
            epochs=2,
            warmup_steps=2,
            log_every=1,
            eval_batch_size=16,
            output_dir=tmp_path / "outputs",
            mixed_precision="no",
        ),
        eval=EvalConfig(min_gallery_minutes=90, probe_folds=2),
        wandb=WandbConfig(mode="disabled"),
    )
