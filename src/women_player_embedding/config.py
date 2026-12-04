"""Typed, frozen configuration. Every hyperparameter and path lives here.

Priority (highest first): env vars (`WPE_` prefix, nested with `__`, e.g.
`WPE_TRAIN__LR=1e-3`) > YAML file passed to `load_config` > defaults below. Env wins so a
single value can be overridden for one run without editing the YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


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

# National-team tournaments around the club seasons. Test data only (cross-competition re-ID):
# never used for training, vocabularies or baseline fitting.
DEFAULT_XCOMP_COMPETITIONS: tuple[Competition, ...] = (
    Competition(competition_id=72, season_id=107, name="Women's World Cup 2023"),
    Competition(competition_id=53, season_id=315, name="UEFA Women's Euro 2025"),
)


class DataConfig(_Frozen):
    base_url: str = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
    data_dir: Path = Path("data")
    competitions: tuple[Competition, ...] = DEFAULT_COMPETITIONS
    download_workers: int = Field(default=8, ge=1, le=32)
    download_retries: int = Field(default=3, ge=1)
    # Folder under data_dir for the Parquet tables (raw JSON cache is shared).
    processed_name: str = "processed"

    @property
    def raw_dir(self) -> Path:
        """Gzipped raw JSON, mirroring the open-data repo layout."""
        return self.data_dir / "raw" / "statsbomb"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / self.processed_name

    @property
    def features_dir(self) -> Path:
        """Derived artefacts: splits, token arrays, vocabularies, player metadata."""
        return self.processed_dir / "features"


class FeatureConfig(_Frozen):
    # Chronological split per league: first `train_frac` of matches train, next `val_frac`
    # val, rest test.
    train_frac: float = Field(default=0.70, gt=0, lt=1)
    val_frac: float = Field(default=0.15, gt=0, lt=1)
    # A player-match becomes a training/query sample only above these thresholds.
    min_sample_minutes: float = Field(default=30.0, ge=0)
    min_sample_events: int = Field(default=20, ge=1)
    # Sequences longer than this are cropped (at load time; tokens are stored in full).
    max_len: int = Field(default=320, ge=1)
    # Preferred foot: share of left-foot open-play passes among left+right.
    foot_min_passes: int = Field(default=50, ge=1)
    foot_left_threshold: float = Field(default=0.55, gt=0, lt=1)
    foot_right_threshold: float = Field(default=0.35, gt=0, lt=1)

    @model_validator(mode="after")
    def _check(self) -> FeatureConfig:
        if self.train_frac + self.val_frac >= 1:
            raise ValueError("train_frac + val_frac must be < 1 (test gets the rest)")
        if self.foot_right_threshold >= self.foot_left_threshold:
            raise ValueError("foot_right_threshold must be below foot_left_threshold")
        return self


class BaselineConfig(_Frozen):
    # "shares": style ratios + possession-adjusted volumes; "per90": raw per-90 volumes.
    volume_mode: Literal["shares", "per90"] = "shares"
    # Fold y onto distance from the pitch's long axis, so left/right mirror images match.
    side_agnostic: bool = False
    # Heatmap grid over the 120 x 80 pitch (x bins, y bins).
    grid_x: int = Field(default=6, ge=1)
    grid_y: int = Field(default=4, ge=1)
    # Pseudo-count shrinkage of ratios towards the global mean (tames tiny denominators).
    shrinkage: float = Field(default=5.0, ge=0)
    pca_dim: int = Field(default=32, ge=1)


class EvalConfig(_Frozen):
    # Gallery = one profile per player from train matches with at least this many minutes.
    min_gallery_minutes: float = Field(default=450.0, ge=0)
    ks: tuple[int, ...] = (1, 5, 10)
    n_neighbors: int = Field(default=10, ge=1)
    probe_folds: int = Field(default=5, ge=2)


class ModelConfig(_Frozen):
    d_model: int = Field(default=128, ge=8)
    n_heads: int = Field(default=4, ge=1)
    n_layers: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    # Output size of the projection head (the contrastive space).
    embed_dim: int = Field(default=64, ge=2)
    pooling: Literal["attention", "mean"] = "attention"
    # Fourier features for the 4 pitch coordinates: frequencies 2^0 .. 2^(n-1) (x pi).
    fourier_freqs: int = Field(default=6, ge=0)


class TrainConfig(_Frozen):
    seed: int = 0
    # Batch = teams_per_batch x players_per_team x views_per_player player-matches.
    teams_per_batch: int = Field(default=8, ge=1)
    players_per_team: int = Field(default=8, ge=1)
    views_per_player: int = Field(default=2, ge=2)
    epochs: int = Field(default=30, ge=1)
    # Hard cap on optimiser steps (smoke tests / profiling); None = epochs decide.
    max_steps: int | None = Field(default=None, ge=1)
    lr: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=0.05, ge=0)
    warmup_steps: int = Field(default=200, ge=0)
    grad_clip: float | None = 1.0
    grad_accum_steps: int = Field(default=1, ge=1)
    temperature: float = Field(default=0.1, gt=0)
    # Training sequences are cropped to at most this many events (eval uses features.max_len).
    # Attention memory grows with length^2: 192 needs ~1/3 of 320's GPU memory on MPS.
    max_train_len: int = Field(default=192, ge=1)
    # Augmentations (train only).
    crop_min_frac: float = Field(default=0.6, gt=0, le=1)
    event_dropout: float = Field(default=0.1, ge=0, lt=1)
    jitter: float = Field(default=1.5, ge=0)  # std of coordinate noise, pitch units
    # Which vector is used for retrieval/evaluation.
    retrieval: Literal["pre_head", "post_head"] = "pre_head"
    # League invariance (M3). "league": all teams in a batch come from one league, so league
    # features can't separate in-batch negatives. "mixed": teams from any league.
    batch_grouping: Literal["mixed", "league"] = "mixed"
    # Weight of an adversarial league classifier on the retrieval vector, trained through a
    # gradient-reversal layer (the encoder learns to make league unpredictable). 0 = off.
    adv_league_weight: float = Field(default=0.0, ge=0)
    # Checkpoint selection metric (val split, outfield players).
    select_metric: str = "val/reid/match/outfield/teammates/mrr"
    # "auto" = bf16 on CUDA devices that support it, otherwise full precision.
    mixed_precision: Literal["auto", "no", "bf16", "fp16"] = "auto"
    compile: bool = False
    eval_batch_size: int = Field(default=256, ge=1)
    # Pad batches to a multiple of this length (bounds distinct shapes -> allocator cache).
    pad_multiple: int = Field(default=32, ge=1)
    # Release cached accelerator memory every N steps (MPS/CUDA); 0 = never.
    empty_cache_every: int = Field(default=50, ge=0)
    log_every: int = Field(default=20, ge=1)
    eval_every_epochs: int = Field(default=1, ge=1)
    output_dir: Path = Path("outputs")
    resume: Path | None = None

    @property
    def batch_size(self) -> int:
        return self.teams_per_batch * self.players_per_team * self.views_per_player


class XCompConfig(_Frozen):
    """Cross-competition re-ID: club gallery, national-team matches as queries."""

    competitions: tuple[Competition, ...] = DEFAULT_XCOMP_COMPETITIONS
    processed_name: str = "processed/xcomp"


class ExportConfig(_Frozen):
    """Player index + Parquet export (M4) for similarity search and the GraphRAG part."""

    # Checkpoint the index is built from (outputs/<model_run>/best). m2-final-s0 has the best
    # val score of the three final seeds; M3 variants did not beat it.
    model_run: str = "m2-final-s0"
    # Players need this many club minutes (all splits) to be in the index.
    min_minutes: float = Field(default=450.0, ge=0)
    output_dir: Path = Path("outputs/export")


class VizConfig(_Frozen):
    """Interactive player map (`wpe viz`), also published to GitHub Pages."""

    # StatsBomb logo, embedded into the page (required attribution, licence 1.4).
    logo: Path = Path("imgs/statsbomb-logo.png")
    repo_url: str = "https://github.com/wsslflx/ContrastivePlayerEmbeddings"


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

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Env before init (= YAML values), so `WPE_*` overrides the config file.
        return env_settings, init_settings, dotenv_settings, file_secret_settings

    run_name: str = "dev"
    data: DataConfig = DataConfig()
    features: FeatureConfig = FeatureConfig()
    baseline: BaselineConfig = BaselineConfig()
    eval: EvalConfig = EvalConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    xcomp: XCompConfig = XCompConfig()
    export: ExportConfig = ExportConfig()
    viz: VizConfig = VizConfig()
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
