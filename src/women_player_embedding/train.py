"""Contrastive training loop (accelerate + W&B).

Until milestone 2 lands, training runs on `SyntheticPairs`: each synthetic "player" has a
fixed event-type distribution and spatial centre, and every sample is two independent views
of the same player. This exercises the whole loop (loss, eval, checkpoints, resume, logging).
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from women_player_embedding.config import Config, ModelConfig, TrainConfig, dump_config
from women_player_embedding.model import EventEncoder, info_nce
from women_player_embedding.utils import git_info, seed_everything, seed_worker

log = logging.getLogger(__name__)

View = tuple[Int[Tensor, " seq"], Float[Tensor, "seq feat"], Bool[Tensor, " seq"]]


class SyntheticPairs(Dataset[tuple[View, View]]):
    """Two views per synthetic player; deterministic given `seed`."""

    def __init__(self, n_players: int, seq_len: int, model_cfg: ModelConfig, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.seq_len = seq_len
        self.n_feat = model_cfg.n_cont_features
        self.type_logits = torch.randn(n_players, model_cfg.n_event_types, generator=g) * 2.0
        self.centres = torch.rand(n_players, self.n_feat, generator=g)
        self.seed = seed

    def __len__(self) -> int:
        return self.type_logits.shape[0]

    def _view(self, idx: int, g: torch.Generator) -> View:
        probs = torch.softmax(self.type_logits[idx], dim=-1)
        types = torch.multinomial(probs, self.seq_len, replacement=True, generator=g)
        cont = self.centres[idx] + 0.1 * torch.randn(self.seq_len, self.n_feat, generator=g)
        length = int(torch.randint(self.seq_len // 2, self.seq_len + 1, (1,), generator=g))
        mask = torch.arange(self.seq_len) < length
        return types, cont, mask

    def __getitem__(self, index: int) -> tuple[View, View]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        return self._view(index, g), self._view(index, g)


@dataclass
class Components:
    accelerator: Accelerator
    model: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    train_loader: DataLoader[Any]
    val_loader: DataLoader[Any]


def resolve_mixed_precision(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16"
    return "no"


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """No weight decay on biases, norms and embeddings (all params with ndim < 2 + Embedding)."""
    decay, no_decay = [], []
    no_decay_ids = {
        id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()
    }
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or id(p) in no_decay_ids else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def warmup_cosine(cfg: TrainConfig) -> Any:
    def fn(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return fn


def build_components(cfg: Config) -> Components:
    tc = cfg.train
    accelerator = Accelerator(
        mixed_precision=resolve_mixed_precision(tc.mixed_precision),
        gradient_accumulation_steps=tc.grad_accum_steps,
    )
    generator = seed_everything(tc.seed)

    train_ds = SyntheticPairs(tc.synthetic_players, tc.synthetic_seq_len, cfg.model, tc.seed)
    val_ds = SyntheticPairs(
        max(2, tc.synthetic_players // 4), tc.synthetic_seq_len, cfg.model, tc.seed + 1
    )
    loader_kw: dict[str, Any] = {
        "batch_size": tc.batch_size,
        "num_workers": tc.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "persistent_workers": tc.num_workers > 0,
    }
    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=True, generator=generator, **loader_kw
    )
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=True, **loader_kw)

    model: nn.Module = EventEncoder(cfg.model)
    optimizer = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=tc.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(tc))
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, val_loader
    )
    if tc.compile:
        model = torch.compile(model)  # type: ignore[assignment]
    return Components(accelerator, model, optimizer, scheduler, train_loader, val_loader)


def contrastive_step(model: nn.Module, batch: Any, temperature: float) -> Tensor:
    (ta, ca, ma), (tb, cb, mb) = batch
    return info_nce(model(ta, ca, ma), model(tb, cb, mb), temperature)


@torch.no_grad()
def evaluate(c: Components, temperature: float) -> dict[str, float]:
    """Mean val loss and in-batch top-1 retrieval accuracy (view A -> view B)."""
    c.model.eval()
    losses, hits, total = [], 0, 0
    for (ta, ca, ma), (tb, cb, mb) in c.val_loader:
        za, zb = c.model(ta, ca, ma), c.model(tb, cb, mb)
        losses.append(info_nce(za, zb, temperature))
        pred = (za @ zb.T).argmax(dim=1)
        hits += int((pred == torch.arange(len(pred), device=pred.device)).sum())
        total += len(pred)
    c.model.train()
    loss = torch.stack(losses).mean().item() if losses else float("nan")
    return {"val/loss": loss, "val/top1": hits / max(total, 1)}


def save_checkpoint(c: Components, cfg: Config, step: int) -> Path:
    ckpt = cfg.train.output_dir / cfg.run_name / "checkpoints" / f"step_{step:07d}"
    c.accelerator.save_state(str(ckpt), safe_serialization=True)  # model/opt/sched/RNG
    if c.accelerator.is_main_process:
        (ckpt / "trainer_state.json").write_text(json.dumps({"step": step}))
        dump_config(cfg, ckpt / "config.yaml")
    return ckpt


def load_checkpoint(c: Components, path: Path) -> int:
    c.accelerator.load_state(str(path))
    return int(json.loads((path / "trainer_state.json").read_text())["step"])


def _init_wandb(cfg: Config, accelerator: Accelerator) -> Any:
    if not accelerator.is_main_process:
        return None
    import wandb

    return wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.run_name,
        mode=cfg.wandb.mode,
        tags=list(cfg.wandb.tags),
        config={**cfg.model_dump(mode="json"), "git": git_info()},
    )


def train(cfg: Config) -> dict[str, float]:
    """Run training; returns the final eval metrics."""
    tc = cfg.train
    c = build_components(cfg)
    acc = c.accelerator
    log.info(
        "torch %s | device %s | mixed precision %s | git %s",
        torch.__version__,
        acc.device,
        acc.mixed_precision,
        git_info(),
    )
    log.info("config: %s", cfg.model_dump(mode="json"))
    run = _init_wandb(cfg, acc)

    step = load_checkpoint(c, tc.resume) if tc.resume else 0
    if step:
        log.info("Resumed from %s at step %d", tc.resume, step)

    c.model.train()
    running = torch.zeros((), device=acc.device)
    n_since_log, t0 = 0, time.perf_counter()
    metrics: dict[str, float] = {}
    while step < tc.max_steps:
        for batch in c.train_loader:
            with acc.accumulate(c.model):
                loss = contrastive_step(c.model, batch, tc.temperature)
                acc.backward(loss)
                if acc.sync_gradients and tc.grad_clip is not None:
                    acc.clip_grad_norm_(c.model.parameters(), tc.grad_clip)
                c.optimizer.step()
                c.scheduler.step()
                c.optimizer.zero_grad(set_to_none=True)
            running += loss.detach()
            n_since_log += 1
            if not acc.sync_gradients:
                continue
            step += 1

            if step % tc.log_every == 0 or step == tc.max_steps:
                mean_loss = (running / n_since_log).item()  # single sync per log interval
                if not math.isfinite(mean_loss):
                    raise FloatingPointError(f"Non-finite loss {mean_loss} at step {step}")
                dt = time.perf_counter() - t0
                metrics = {
                    "train/loss": mean_loss,
                    "train/lr": float(c.scheduler.get_last_lr()[0]),
                    "train/samples_per_s": n_since_log * tc.batch_size * 2 / dt,
                }
                if torch.cuda.is_available():
                    metrics["sys/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                log.info("step %d %s", step, {k: round(v, 4) for k, v in metrics.items()})
                if run is not None:
                    run.log(metrics, step=step)
                running.zero_()
                n_since_log, t0 = 0, time.perf_counter()

            if step % tc.eval_every == 0 or step == tc.max_steps:
                ev = evaluate(c, tc.temperature)
                metrics.update(ev)
                log.info("eval step %d %s", step, ev)
                if run is not None:
                    run.log(ev, step=step)

            if step % tc.checkpoint_every == 0 or step == tc.max_steps:
                save_checkpoint(c, cfg, step)

            if step >= tc.max_steps:
                break

    acc.wait_for_everyone()
    if run is not None:
        run.finish()
    return metrics
