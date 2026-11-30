"""Test setup: runtime shape checking on the model, offline W&B, tiny configs."""

from __future__ import annotations

import os

import pytest
from jaxtyping import install_import_hook

os.environ.setdefault("WANDB_MODE", "disabled")

# Must run before anything imports the model module so that every jaxtyping annotation
# is checked at runtime by beartype during tests.
with install_import_hook("women_player_embedding.model", "beartype.beartype"):
    import women_player_embedding.model  # noqa: F401

from women_player_embedding.config import (  # noqa: E402
    Config,
    ModelConfig,
    TrainConfig,
    WandbConfig,
)


@pytest.fixture
def tiny_cfg(tmp_path) -> Config:
    return Config(
        run_name="test",
        model=ModelConfig(
            n_event_types=8, n_cont_features=3, d_model=16, n_heads=2, n_layers=1, embed_dim=8
        ),
        train=TrainConfig(
            batch_size=8,
            max_steps=6,
            warmup_steps=2,
            log_every=2,
            eval_every=3,
            checkpoint_every=3,
            synthetic_players=32,
            synthetic_seq_len=12,
            output_dir=tmp_path / "outputs",
            mixed_precision="no",
        ),
        wandb=WandbConfig(mode="disabled"),
    )
