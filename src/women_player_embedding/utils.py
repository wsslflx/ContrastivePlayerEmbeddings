"""Small shared helpers: logging, seeding, git provenance."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from accelerate.utils import set_seed

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT)


def seed_everything(seed: int) -> torch.Generator:
    """Seed python/numpy/torch (all devices) and return a generator for DataLoaders."""
    set_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def seed_worker(worker_id: int) -> None:
    """DataLoader `worker_init_fn`: derive numpy/python seeds from torch's per-worker seed."""
    import random

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002  (seeds the legacy global RNG on purpose)
    random.seed(worker_seed)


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
