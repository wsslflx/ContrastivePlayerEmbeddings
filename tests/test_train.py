from __future__ import annotations

import math

import torch

from women_player_embedding.config import Config
from women_player_embedding.model import EventEncoder, info_nce
from women_player_embedding.train import SyntheticPairs, train


def test_smoke_train_and_resume(tiny_cfg: Config) -> None:
    metrics = train(tiny_cfg)
    assert math.isfinite(metrics["train/loss"])
    assert 0.0 <= metrics["val/top1"] <= 1.0

    ckpt_root = tiny_cfg.train.output_dir / "test" / "checkpoints"
    ckpts = sorted(ckpt_root.iterdir())
    assert [p.name for p in ckpts] == ["step_0000003", "step_0000006"]
    assert any(p.suffix == ".safetensors" for p in ckpts[-1].iterdir())

    resumed = tiny_cfg.model_copy(
        update={"train": tiny_cfg.train.model_copy(update={"resume": ckpts[0], "max_steps": 8})}
    )
    metrics = train(resumed)
    assert (ckpt_root / "step_0000008").exists()


def test_initial_loss_matches_log_batch(tiny_cfg: Config) -> None:
    torch.manual_seed(0)
    ds = SyntheticPairs(64, 12, tiny_cfg.model, seed=0)
    model = EventEncoder(tiny_cfg.model)
    a = [ds[i][0] for i in range(64)]
    b = [ds[i][1] for i in range(64)]
    za = model(*(torch.stack(x) for x in zip(*a, strict=True)))
    zb = model(*(torch.stack(x) for x in zip(*b, strict=True)))
    # temperature 1 so random-ish embeddings give ~ln(batch)
    assert abs(info_nce(za, zb, 1.0).item() - math.log(64)) < 0.5


def test_overfits_single_batch(tiny_cfg: Config) -> None:
    torch.manual_seed(0)
    ds = SyntheticPairs(16, 12, tiny_cfg.model, seed=0)
    batch_a = [torch.stack(x) for x in zip(*[ds[i][0] for i in range(16)], strict=True)]
    batch_b = [torch.stack(x) for x in zip(*[ds[i][1] for i in range(16)], strict=True)]
    model = EventEncoder(tiny_cfg.model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = info_nce(model(*batch_a), model(*batch_b), 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert first is not None
    assert loss.item() < 0.1 * first
