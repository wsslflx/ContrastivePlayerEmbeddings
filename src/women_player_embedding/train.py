"""Contrastive training of the event encoder (accelerate + W&B).

Per epoch: team-aware batches of augmented train player-matches -> SupCon loss. After each
evaluation interval the whole M1 harness runs on the val split; the checkpoint with the best
`train.select_metric` is kept as `best/`. `wpe evaluate` then scores `best/` on test once.

Single-device by design (the model is ~1M parameters): batches are moved to the accelerator
device manually instead of sharding the custom batch sampler across processes.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader

from women_player_embedding.config import Config, TrainConfig, dump_config
from women_player_embedding.dataset import (
    SequenceDataset,
    TeamBatchSampler,
    TokenStore,
    collate,
)
from women_player_embedding.evaluate import (
    EmbeddingTable,
    evaluate_embeddings,
    sample_eval_sets,
    summary_table,
)
from women_player_embedding.model import EventEncoder, LeagueAdversary, supcon_loss
from women_player_embedding.utils import git_info, resolve_wandb_mode, seed_everything

log = logging.getLogger(__name__)


@dataclass
class Components:
    accelerator: Accelerator
    model: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    train_loader: DataLoader[Any]
    sampler: TeamBatchSampler
    store: TokenStore
    metadata: pd.DataFrame
    total_steps: int
    # League adversary (train.adv_league_weight > 0): classifier + player_id -> league index.
    adversary: nn.Module | None = None
    league_ids: torch.Tensor | None = None  # sorted player ids
    league_of_player: torch.Tensor | None = None  # league index, aligned with league_ids

    def league_labels(self, players: torch.Tensor) -> torch.Tensor:
        assert self.league_ids is not None and self.league_of_player is not None
        return self.league_of_player[torch.searchsorted(self.league_ids, players)]


def resolve_mixed_precision(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16"
    return "no"


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """No weight decay on biases, norms, embeddings and the pooling query."""
    no_decay_ids = {
        id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()
    }
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or id(p) in no_decay_ids else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def warmup_cosine(cfg: TrainConfig, total_steps: int) -> Any:
    def fn(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return fn


def build_model(cfg: Config, store: TokenStore) -> EventEncoder:
    return EventEncoder(cfg.model, store.cat_sizes, len(store.cont_fields), store.coord_idx)


def build_components(
    cfg: Config, store: TokenStore | None = None, metadata: pd.DataFrame | None = None
) -> Components:
    tc = cfg.train
    accelerator = Accelerator(
        mixed_precision=resolve_mixed_precision(tc.mixed_precision),
        gradient_accumulation_steps=tc.grad_accum_steps,
    )
    seed_everything(tc.seed)
    if store is None:
        store = TokenStore.load(cfg.data.features_dir)
    if metadata is None:
        metadata = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")

    idx = store.index
    rows = np.flatnonzero(((idx["split"] == "train") & idx["is_sample"]).to_numpy())
    players = idx["player_id"].to_numpy()[rows]
    teams = idx["team_id"].to_numpy()[rows]
    player_league = metadata.set_index("player_id")["competition_name"]
    sampler = TeamBatchSampler(
        teams, players, tc, seed=tc.seed, team_league=team_leagues(teams, players, player_league)
    )
    dataset = SequenceDataset(store, rows, players, tc.max_train_len, tc, seed=tc.seed)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=partial(collate, pad_multiple=tc.pad_multiple),
        num_workers=0,
    )

    total_steps = tc.max_steps or tc.epochs * len(sampler) // tc.grad_accum_steps
    model: nn.Module = build_model(cfg, store)
    trainable = nn.ModuleList([model])
    adversary: nn.Module | None = None
    league_ids = league_of_player = None
    if tc.adv_league_weight > 0:
        leagues = sorted(player_league.loc[np.unique(players)].astype(str).unique())
        d_in = cfg.model.embed_dim if tc.retrieval == "post_head" else cfg.model.d_model
        adversary = LeagueAdversary(d_in, len(leagues))
        trainable.append(adversary)
        ids = np.unique(players)
        code = {lg: i for i, lg in enumerate(leagues)}
        league_ids = torch.from_numpy(ids.astype(np.int64)).to(accelerator.device)
        league_of_player = torch.tensor(
            [code[str(player_league.loc[p])] for p in ids], device=accelerator.device
        )
    fused = accelerator.device.type in ("cuda", "mps")  # avoids a host sync per parameter
    optimizer = torch.optim.AdamW(param_groups(trainable, tc.weight_decay), lr=tc.lr, fused=fused)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(tc, total_steps))
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)
    if adversary is not None:
        adversary = accelerator.prepare(adversary)
    if tc.compile:
        model = torch.compile(model)  # type: ignore[assignment]
    return Components(
        accelerator,
        model,
        optimizer,
        scheduler,
        loader,
        sampler,
        store,
        metadata,
        total_steps,
        adversary,
        league_ids,
        league_of_player,
    )


def team_leagues(
    teams: np.ndarray, players: np.ndarray, player_league: pd.Series
) -> dict[int, str]:
    """team_id -> most common league among its training samples' players."""
    df = pd.DataFrame({"team": teams, "league": player_league.reindex(players).to_numpy()})
    df = df.dropna()
    return df.groupby("team")["league"].agg(lambda s: s.mode().iloc[0]).to_dict()


# --------------------------------------------------------------------------------------
# Embedding + evaluation
# --------------------------------------------------------------------------------------


def inference_device() -> torch.device:
    """Device for embedding outside training: accelerate's choice (CUDA > MPS > CPU)."""
    return Accelerator(mixed_precision="no").device


def release_cache(device: torch.device) -> None:
    """Return cached allocator blocks to the system (no-op on CPU)."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def embed_rows(
    model: nn.Module,
    store: TokenStore,
    rows: np.ndarray,
    max_len: int,
    batch_size: int,
    device: torch.device,
    pad_multiple: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """(pre-head rep, post-head z) for store rows, in the order of `rows`."""
    was_training = model.training
    model.eval()
    lengths = store.index["length"].to_numpy()[rows]
    order = np.argsort(lengths, kind="stable")  # similar lengths per batch -> less padding
    ds = SequenceDataset(store, rows[order], np.zeros(len(rows), dtype=np.int64), max_len, None)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, pad_multiple=pad_multiple),
    )
    reps, zs = [], []
    for batch in loader:
        b = batch.to(device)
        rep, z = model(b.cat, b.cont, b.mask)
        reps.append(rep.float().cpu())
        zs.append(z.float().cpu())
    model.train(was_training)
    release_cache(device)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return torch.cat(reps).numpy()[inv], torch.cat(zs).numpy()[inv]


def evaluate_model(
    model: nn.Module,
    store: TokenStore,
    metadata: pd.DataFrame,
    cfg: Config,
    splits: tuple[str, ...],
    device: torch.device,
) -> tuple[dict[str, float], dict[str, EmbeddingTable]]:
    """Full M1 harness on the given held-out splits, for both retrieval vectors.

    Metrics for `train.retrieval` are prefixed `{split}/`, the other vector `{split}/alt/`.
    Also returns the per-sample tables (keyed by vector name) for export.
    """
    idx = store.index
    keep = idx["is_sample"].to_numpy() & idx["split"].isin(("train", *splits)).to_numpy()
    rows = np.flatnonzero(keep)
    rep, z = embed_rows(model, store, rows, cfg.features.max_len, cfg.train.eval_batch_size, device)
    meta = idx.iloc[rows][
        ["match_id", "player_id", "team_id", "minutes", "split", "is_sample"]
    ].reset_index(drop=True)
    tables = {"pre_head": EmbeddingTable(meta, rep), "post_head": EmbeddingTable(meta, z)}
    metrics: dict[str, float] = {}
    for name, table in tables.items():
        tag = "" if name == cfg.train.retrieval else "alt/"
        for split in splits:
            gallery, queries = sample_eval_sets(
                table, metadata, split, cfg.eval.min_gallery_minutes
            )
            metrics |= evaluate_embeddings(gallery, queries, cfg.eval, prefix=f"{split}/{tag}")
    return metrics, tables


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------


def run_dir(cfg: Config) -> Path:
    return cfg.train.output_dir / cfg.run_name


def save_best(c: Components, cfg: Config, metrics: dict[str, float], epoch: int) -> Path:
    out = run_dir(cfg) / "best"
    out.mkdir(parents=True, exist_ok=True)
    model = c.accelerator.unwrap_model(c.model)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out / "model.safetensors"))
    dump_config(cfg, out / "config.yaml")
    (out / "val_metrics.json").write_text(
        json.dumps({"epoch": epoch, **metrics}, indent=1, sort_keys=True)
    )
    return out


def load_best(cfg: Config, store: TokenStore) -> EventEncoder:
    model = build_model(cfg, store)
    model.load_state_dict(load_file(str(run_dir(cfg) / "best" / "model.safetensors")))
    return model


def save_last(c: Components, cfg: Config, state: dict[str, Any]) -> None:
    out = run_dir(cfg) / "last"
    c.accelerator.save_state(str(out), safe_serialization=True)  # model/opt/sched/RNG
    if c.accelerator.is_main_process:
        (out / "trainer_state.json").write_text(json.dumps(state))
        dump_config(cfg, out / "config.yaml")


def _init_wandb(cfg: Config, accelerator: Accelerator, job_type: str) -> Any:
    if not accelerator.is_main_process:
        return None
    import wandb

    return wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.run_name if job_type == "train" else f"{cfg.run_name}-{job_type}",
        mode=resolve_wandb_mode(cfg.wandb.mode),
        job_type=job_type,
        tags=list(cfg.wandb.tags),
        config={**cfg.model_dump(mode="json"), "git": git_info()},
    )


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def train(
    cfg: Config, store: TokenStore | None = None, metadata: pd.DataFrame | None = None
) -> dict[str, float]:
    """Train; returns the best val metrics (by `train.select_metric`)."""
    tc = cfg.train
    c = build_components(cfg, store, metadata)
    acc = c.accelerator
    n_params = sum(p.numel() for p in c.model.parameters())
    log.info(
        "torch %s | device %s | mp %s | params %.2fM | %d batches/epoch x %d | git %s",
        torch.__version__,
        acc.device,
        acc.mixed_precision,
        n_params / 1e6,
        len(c.sampler),
        tc.batch_size,
        git_info(),
    )
    log.info("config: %s", cfg.model_dump(mode="json"))
    run = _init_wandb(cfg, acc, "train")
    if run is not None:
        run.summary["n_params"] = n_params

    step, start_epoch, best_score, best_metrics = 0, 0, -math.inf, {}
    if tc.resume:
        acc.load_state(str(tc.resume))
        st = json.loads((tc.resume / "trainer_state.json").read_text())
        step, start_epoch, best_score = st["step"], st["epoch"] + 1, st["best_score"]
        log.info("Resumed from %s: epoch %d, step %d", tc.resume, start_epoch, step)

    c.model.train()
    running = torch.zeros((), device=acc.device)
    running_adv = torch.zeros(2, device=acc.device)  # adversary loss, accuracy
    n_since_log, t0 = 0, time.perf_counter()
    done = False
    for epoch in range(start_epoch, tc.epochs):
        c.sampler.set_epoch(epoch)
        for batch in c.train_loader:
            b = batch.to(acc.device)
            with acc.accumulate(c.model):
                rep, z = c.model(b.cat, b.cont, b.mask)
                loss = supcon_loss(z, b.labels, tc.temperature)
                total = loss
                if c.adversary is not None:
                    logits = c.adversary(z if tc.retrieval == "post_head" else rep).float()
                    y = c.league_labels(b.labels)
                    adv_loss = F.cross_entropy(logits, y)
                    total = loss + tc.adv_league_weight * adv_loss
                    hit = (logits.argmax(dim=-1) == y).float().mean()
                    running_adv += torch.stack([adv_loss.detach(), hit.detach()])
                acc.backward(total)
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
            if tc.empty_cache_every and step % tc.empty_cache_every == 0:
                release_cache(acc.device)
            if step % tc.log_every == 0:
                mean_loss = (running / n_since_log).item()  # one sync per log interval
                if not math.isfinite(mean_loss):
                    raise FloatingPointError(f"Non-finite loss {mean_loss} at step {step}")
                dt = time.perf_counter() - t0
                logs = {
                    "train/loss": mean_loss,
                    "train/lr": float(c.scheduler.get_last_lr()[0]),
                    "train/samples_per_s": n_since_log * tc.batch_size / dt,
                    "train/epoch": epoch,
                }
                if c.adversary is not None:
                    adv_loss_mean, adv_acc = (running_adv / n_since_log).tolist()
                    logs["train/adv_league_loss"] = adv_loss_mean
                    logs["train/adv_league_acc"] = adv_acc
                    running_adv.zero_()
                if acc.device.type == "cuda":
                    logs["sys/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                elif acc.device.type == "mps":
                    logs["sys/mps_driver_mem_gb"] = torch.mps.driver_allocated_memory() / 1e9
                log.info("step %d %s", step, {k: round(v, 4) for k, v in logs.items()})
                if run is not None:
                    run.log(logs, step=step)
                running.zero_()
                n_since_log, t0 = 0, time.perf_counter()
            if tc.max_steps is not None and step >= tc.max_steps:
                done = True
                break

        last_epoch = done or epoch == tc.epochs - 1
        if (epoch + 1) % tc.eval_every_epochs == 0 or last_epoch:
            t_eval = time.perf_counter()
            metrics, _ = evaluate_model(c.model, c.store, c.metadata, cfg, ("val",), acc.device)
            score = metrics.get(tc.select_metric, -math.inf)
            if not math.isfinite(score):
                raise KeyError(f"select_metric {tc.select_metric!r} missing or not finite")
            improved = score > best_score
            if improved:
                best_score, best_metrics = score, metrics
                if acc.is_main_process:
                    save_best(c, cfg, metrics, epoch)
            log.info(
                "epoch %d eval (%.0fs): %s=%.4f%s\n%s",
                epoch,
                time.perf_counter() - t_eval,
                tc.select_metric,
                score,
                " (best)" if improved else "",
                summary_table(metrics, "val").round(3),
            )
            if run is not None:
                run.log({**metrics, "val/select_score": score, "train/epoch": epoch}, step=step)
        save_last(c, cfg, {"step": step, "epoch": epoch, "best_score": best_score})
        if done:
            break

    acc.wait_for_everyone()
    if run is not None:
        run.summary.update({f"best/{k}": v for k, v in best_metrics.items()})
        run.finish()
    return best_metrics


def evaluate_run(
    cfg: Config, store: TokenStore | None = None, metadata: pd.DataFrame | None = None
) -> dict[str, float]:
    """Score `best/` of `cfg.run_name` on val + test; write metrics and embeddings."""
    store = store or TokenStore.load(cfg.data.features_dir)
    if metadata is None:
        metadata = pd.read_parquet(cfg.data.features_dir / "player_metadata.parquet")
    acc = Accelerator(mixed_precision="no")
    model = acc.prepare(load_best(cfg, store))
    metrics, tables = evaluate_model(model, store, metadata, cfg, ("val", "test"), acc.device)
    out = run_dir(cfg) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True))
    t = tables[cfg.train.retrieval]
    emb = t.meta.copy()
    emb["embedding"] = list(t.vecs)
    emb.to_parquet(out / "sample_embeddings.parquet", index=False)
    log.info("test re-ID (outfield):\n%s", summary_table(metrics, "test").round(3))
    run = _init_wandb(cfg, acc, "eval")
    if run is not None:
        run.summary.update(metrics)
        run.finish()
    return metrics
