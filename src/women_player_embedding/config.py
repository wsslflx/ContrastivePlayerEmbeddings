"""Typed, frozen configuration. Every hyperparameter and path lives here.

Load order (highest priority first): YAML file passed to `load_config` > env vars
(`WPE_` prefix, nested with `__`, e.g. `WPE_TRAIN__LR=1e-3`) > defaults below.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Competition(_Frozen):
    competition_id: int
    season_id: int
    name: str


DEFAULT_COMPETITIONS: tuple[Competition, ...] = (
    Competition(competition_id=37, season_id=281, name="WSL 2023/24"),
    Competition(competition_id=131, season_id=281, name="Serie A Women 2023/24"),
    Competition(competition_id=135, season_id=281, name="Frauen-Bundesliga 2023/24"),
    Competition(competition_id=182, season_id=281, name="Liga F 2023/24"),
    Competition(competition_id=49, season_id=107, name="NWSL 2023"),
)


class DataConfig(_Frozen):
    base_url: str = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
    data_dir: Path = Path("data")
    competitions: tuple[Competition, ...] = DEFAULT_COMPETITIONS
    download_workers: int = Field(default=8, ge=1, le=32)
    download_retries: int = Field(default=3, ge=1)

    @property
    def raw_dir(self) -> Path:
        """Gzipped raw JSON, mirroring the open-data repo layout."""
        return self.data_dir / "raw" / "statsbomb"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


class ModelConfig(_Frozen):
    n_event_types: int = Field(default=64, ge=1)
    n_cont_features: int = Field(default=6, ge=1)
    d_model: int = Field(default=128, ge=8)
    n_heads: int = Field(default=4, ge=1)
    n_layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    embed_dim: int = Field(default=64, ge=2)
    max_len: int = Field(default=256, ge=1)


class TrainConfig(_Frozen):
    seed: int = 0
    batch_size: int = Field(default=64, ge=2)
    lr: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=0.05, ge=0)
    warmup_steps: int = Field(default=100, ge=0)
    max_steps: int = Field(default=2000, ge=1)
    grad_clip: float | None = 1.0
    grad_accum_steps: int = Field(default=1, ge=1)
    temperature: float = Field(default=0.1, gt=0)
    # "auto" = bf16 on CUDA devices that support it, otherwise full precision.
    mixed_precision: Literal["auto", "no", "bf16", "fp16"] = "auto"
    compile: bool = False
    num_workers: int = Field(default=0, ge=0)
    log_every: int = Field(default=20, ge=1)
    eval_every: int = Field(default=200, ge=1)
    checkpoint_every: int = Field(default=500, ge=1)
    output_dir: Path = Path("outputs")
    resume: Path | None = None
    # Synthetic data sizes, used until the real event dataset lands (milestone 2).
    synthetic_players: int = Field(default=512, ge=2)
    synthetic_seq_len: int = Field(default=64, ge=1)


class WandbConfig(_Frozen):
    project: str = "women-player-embedding"
    entity: str | None = None
    # None defers to the WANDB_MODE env var (online when unset).
    mode: Literal["online", "offline", "disabled"] | None = None
    tags: tuple[str, ...] = ()


class ProfileConfig(_Frozen):
    wait: int = Field(default=1, ge=0)
    warmup: int = Field(default=3, ge=0)
    active: int = Field(default=5, ge=1)
    output_dir: Path = Path("outputs/profile")


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        extra="forbid",
        frozen=True,
        env_prefix="WPE_",
        env_nested_delimiter="__",
    )

    run_name: str = "dev"
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    wandb: WandbConfig = WandbConfig()
    profile: ProfileConfig = ProfileConfig()


def load_config(path: Path | str | None = None) -> Config:
    """Build a validated `Config` from an optional YAML file (plus env overrides)."""
    if path is None:
        return Config()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a mapping, got {type(raw).__name__}")
    return Config(**raw)


def dump_config(cfg: Config, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
