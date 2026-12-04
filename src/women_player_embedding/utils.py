"""Small shared helpers: logging, seeding, git provenance, W&B runs."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from accelerate.utils import set_seed

if TYPE_CHECKING:
    from women_player_embedding.config import Config

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT)


def seed_everything(seed: int) -> None:
    """Seed python/numpy/torch on all devices (DataLoaders run without workers)."""
    set_seed(seed)


def git_info(repo: Path | None = None) -> dict[str, str | bool | None]:
    """Commit hash and dirty flag of the working tree, or Nones outside a git repo."""
    cwd = repo or Path.cwd()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def _wandb_logged_in() -> bool:
    netrc = Path.home() / ".netrc"
    try:
        return "api.wandb.ai" in netrc.read_text()
    except OSError:
        return False


WandbMode = Literal["online", "offline", "disabled"]


def resolve_wandb_mode(configured: str | None) -> WandbMode:
    """Config value > WANDB_MODE env > "online"; online without credentials -> offline.

    Credentials come from WANDB_API_KEY (e.g. in `.env`) or a prior `wandb login`. Falling
    back avoids wandb's interactive login prompt blocking a run.
    """
    raw = configured or os.environ.get("WANDB_MODE") or "online"
    if raw not in ("online", "offline", "disabled"):
        raise ValueError(f"Unsupported W&B mode {raw!r}")
    mode: WandbMode = raw
    if mode == "online" and not os.environ.get("WANDB_API_KEY") and not _wandb_logged_in():
        logging.getLogger(__name__).warning(
            "W&B mode is online but WANDB_API_KEY is empty (.env) and no `wandb login` found; "
            "logging offline instead (sync later with `wandb sync wandb/`)."
        )
        return "offline"
    return mode


def init_wandb(cfg: Config, job_type: str, tags: tuple[str, ...] = ()) -> Any:
    """W&B run named `<run_name>` (train) or `<run_name>-<job_type>`, config + git logged."""
    import wandb

    return wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.run_name if job_type == "train" else f"{cfg.run_name}-{job_type}",
        mode=resolve_wandb_mode(cfg.wandb.mode),
        job_type=job_type,
        tags=[*cfg.wandb.tags, *tags],
        config={**cfg.model_dump(mode="json"), "git": git_info()},
    )
