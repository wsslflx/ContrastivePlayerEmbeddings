"""Profile a few training steps with torch.profiler (after warmup).

Writes a Chrome/TensorBoard trace to `cfg.profile.output_dir` and logs the top ops.
Open the trace in https://ui.perfetto.dev or `tensorboard --logdir <output_dir>`.
"""

from __future__ import annotations

import logging
from itertools import cycle

import torch
from torch.profiler import ProfilerActivity, record_function, schedule, tensorboard_trace_handler

from women_player_embedding.config import Config
from women_player_embedding.dataset import TokenStore
from women_player_embedding.model import supcon_loss
from women_player_embedding.train import build_components

log = logging.getLogger(__name__)


def run_profile(cfg: Config, store: TokenStore | None = None) -> torch.profiler.profile:
    pc = cfg.profile
    c = build_components(cfg, store)
    acc = c.accelerator
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    pc.output_dir.mkdir(parents=True, exist_ok=True)

    n_steps = pc.wait + pc.warmup + pc.active
    batches = cycle(c.train_loader)
    c.model.train()
    with torch.profiler.profile(
        activities=activities,
        schedule=schedule(wait=pc.wait, warmup=pc.warmup, active=pc.active, repeat=1),
        on_trace_ready=tensorboard_trace_handler(str(pc.output_dir)),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for _ in range(n_steps):
            with record_function("data"):
                b = next(batches).to(acc.device)
            with record_function("forward"):
                _, z = c.model(b.cat, b.cont, b.mask)
                loss = supcon_loss(z, b.labels, cfg.train.temperature)
            with record_function("backward"):
                acc.backward(loss)
            with record_function("optimizer"):
                c.optimizer.step()
                c.optimizer.zero_grad(set_to_none=True)
            prof.step()

    sort_key = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
    log.info("\n%s", prof.key_averages().table(sort_by=sort_key, row_limit=15))
    log.info("Trace written to %s", pc.output_dir)
    return prof
