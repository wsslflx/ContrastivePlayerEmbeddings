"""Small shared helpers: logging, seeding, git provenance."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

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
