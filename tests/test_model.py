from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from jaxtyping import TypeCheckError

from women_player_embedding.config import ModelConfig
from women_player_embedding.model import (
    EventEncoder,
    LeagueAdversary,
    grad_reverse,
    masked_mean,
    supcon_loss,
)

CAT_SIZES = (6, 5, 4)
N_CONT = 10
COORDS = (0, 1, 2, 3)


Pooling = Literal["attention", "mean"]


def _model(pooling: Pooling = "attention") -> EventEncoder:
    cfg = ModelConfig(
        d_model=16,
        n_heads=2,
        n_layers=1,
        embed_dim=8,
        dropout=0.0,
        fourier_freqs=3,
        pooling=pooling,
    )
    return EventEncoder(cfg, CAT_SIZES, N_CONT, COORDS)


def _inputs(b: int = 4, s: int = 10) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cat = torch.stack([torch.randint(1, n, (b, s)) for n in CAT_SIZES], dim=-1)
    cont = torch.rand(b, s, N_CONT)
    mask = torch.ones(b, s, dtype=torch.bool)
    mask[0, 6:] = False
    cat[0, 6:] = 0
    return cat, cont, mask


@pytest.mark.parametrize("pooling", ["attention", "mean"])
def test_encoder_shapes_and_norm(pooling: Pooling) -> None:
    rep, z = _model(pooling)(*_inputs())
    assert rep.shape == (4, 16) and z.shape == (4, 8)
    assert torch.allclose(z.norm(dim=-1), torch.ones(4), atol=1e-5)


@pytest.mark.parametrize("pooling", ["attention", "mean"])
def test_padding_does_not_change_output(pooling: Pooling) -> None:
    model = _model(pooling).eval()
    cat, cont, mask = _inputs()
    rep1, _ = model(cat, cont, mask)
    cont2 = cont.clone()
    cont2[0, 6:] = 123.0  # garbage in padded positions
    rep2, _ = model(cat, cont2, mask)
    assert torch.allclose(rep1, rep2, atol=1e-5)
    # and equals running the unpadded sequence alone
    rep_alone, _ = model(cat[:1, :6], cont[:1, :6], mask[:1, :6])
    assert torch.allclose(rep1[:1], rep_alone, atol=1e-5)


def test_runtime_shape_check_rejects_mismatch() -> None:
    cat, cont, mask = _inputs()
    with pytest.raises(TypeCheckError):
        _model()(cat, cont[:, :5], mask)  # seq mismatch


def test_masked_mean() -> None:
    h = torch.tensor([[[1.0], [3.0], [100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert masked_mean(h, mask).item() == 2.0


def test_supcon_random_is_about_log_batch() -> None:
    torch.manual_seed(0)
    b = 64
    z = torch.nn.functional.normalize(torch.randn(b, 64), dim=-1)
    labels = torch.arange(b) // 2
    loss = supcon_loss(z, labels, temperature=1.0).item()
    assert abs(loss - math.log(b - 1)) < 0.3


def test_supcon_perfect_clusters_low_and_ignores_singletons() -> None:
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3])  # label 3 has no positive
    z = torch.nn.functional.one_hot(labels, 4).float()
    assert supcon_loss(z, labels, temperature=0.05).item() < 1e-3
    no_pos = supcon_loss(z.requires_grad_(), torch.arange(7), temperature=0.1)
    assert no_pos.item() == 0.0 and no_pos.requires_grad


def test_gradients_finite_and_nonzero() -> None:
    model = _model()
    cat, cont, mask = _inputs(b=6)
    _, z = model(cat, cont, mask)
    loss = supcon_loss(z, torch.tensor([0, 0, 1, 1, 2, 2]), 0.1)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_grad_reverse_and_adversary() -> None:
    x = torch.randn(5, 8, requires_grad=True)
    y = grad_reverse(x)
    assert torch.equal(y, x)
    y.sum().backward()
    assert x.grad is not None and torch.equal(x.grad, -torch.ones_like(x))
    adv = LeagueAdversary(8, n_leagues=3)
    assert adv(torch.randn(5, 8)).shape == (5, 3)
