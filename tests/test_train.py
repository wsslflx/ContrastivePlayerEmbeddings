from __future__ import annotations

import json
import math

import pandas as pd
import torch

from women_player_embedding.config import Config
from women_player_embedding.dataset import Batch, SequenceDataset, TokenStore, collate
from women_player_embedding.model import supcon_loss
from women_player_embedding.train import build_components, build_model, evaluate_run, train


def test_smoke_train_evaluate_and_resume(
    tiny_cfg: Config, store: TokenStore, metadata: pd.DataFrame
) -> None:
    best = train(tiny_cfg, store, metadata)
    sel = tiny_cfg.train.select_metric
    assert math.isfinite(best[sel])
    assert "val/alt/reid/match/outfield/all/top1" in best  # other retrieval vector too

    run = tiny_cfg.train.output_dir / "test"
    assert (run / "best" / "model.safetensors").exists()
    assert json.loads((run / "best" / "val_metrics.json").read_text())[sel] == best[sel]
    assert json.loads((run / "last" / "trainer_state.json").read_text())["epoch"] == 1

    metrics = evaluate_run(tiny_cfg, store, metadata)
    assert math.isfinite(metrics["test/reid/match/outfield/all/top1"])
    assert metrics["test/reid/window/outfield/all/n"] > 0
    assert (run / "eval" / "sample_embeddings.parquet").exists()

    resumed = tiny_cfg.model_copy(
        update={"train": tiny_cfg.train.model_copy(update={"resume": run / "last", "epochs": 3})}
    )
    train(resumed, store, metadata)
    assert json.loads((run / "last" / "trainer_state.json").read_text())["epoch"] == 2


def _batch(store: TokenStore, rows: list[int]) -> Batch:
    items = [(*store.slice(r), int(store.index["player_id"].iloc[r])) for r in rows]
    return collate(items)


def test_initial_loss_matches_log_batch(tiny_cfg: Config, store: TokenStore) -> None:
    torch.manual_seed(0)
    model = build_model(tiny_cfg, store).eval()
    rows = list(range(0, 64))  # ~13 players x 5 matches
    b = _batch(store, rows)
    _, z = model(b.cat, b.cont, b.mask)
    loss = supcon_loss(z, b.labels, temperature=1.0).item()
    assert abs(loss - math.log(len(rows) - 1)) < 0.5


def test_overfits_single_batch(tiny_cfg: Config, store: TokenStore) -> None:
    torch.manual_seed(0)
    model = build_model(tiny_cfg, store)
    b = _batch(store, list(range(0, 32)))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        _, z = model(b.cat, b.cont, b.mask)
        loss = supcon_loss(z, b.labels, 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    # With several positives per anchor SupCon's floor is mean(log n_pos), not 0.
    same = b.labels[:, None] == b.labels[None, :]
    n_pos = same.sum(dim=1) - 1
    floor = torch.log(n_pos[n_pos > 0].float()).mean().item()
    assert first is not None
    assert loss.item() - floor < 0.25 * (first - floor)


def test_smoke_train_league_batches_and_adversary(
    tiny_cfg: Config, store: TokenStore, metadata: pd.DataFrame
) -> None:
    tc = tiny_cfg.train.model_copy(
        update={"batch_grouping": "league", "adv_league_weight": 0.5, "epochs": 1}
    )
    cfg = tiny_cfg.model_copy(update={"run_name": "adv", "train": tc})
    c = build_components(cfg, store, metadata)
    assert c.adversary is not None
    leagues = metadata.set_index("player_id")["competition_name"]
    dataset = c.train_loader.dataset
    assert isinstance(dataset, SequenceDataset)
    for batch in c.sampler:
        pids = store.index["player_id"].to_numpy()[dataset.rows[batch]]
        assert leagues.loc[pids].nunique() == 1
    best = train(cfg, store, metadata)
    assert math.isfinite(best[cfg.train.select_metric])
