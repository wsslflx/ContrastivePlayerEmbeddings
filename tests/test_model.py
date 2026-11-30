from __future__ import annotations

import math

import pytest
import torch
from jaxtyping import TypeCheckError

from women_player_embedding.config import ModelConfig
from women_player_embedding.model import EventEncoder, info_nce, masked_mean

CFG = ModelConfig(
    n_event_types=8, n_cont_features=3, d_model=16, n_heads=2, n_layers=1, embed_dim=8, dropout=0
)


def _inputs(b: int = 4, s: int = 10) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    types = torch.randint(0, CFG.n_event_types, (b, s))
    cont = torch.randn(b, s, CFG.n_cont_features)
    mask = torch.ones(b, s, dtype=torch.bool)
    mask[0, 6:] = False
    return types, cont, mask


def test_encoder_shape_and_norm() -> None:
    z = EventEncoder(CFG)(*_inputs())
    assert z.shape == (4, CFG.embed_dim)
    assert torch.allclose(z.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_padding_does_not_change_output() -> None:
    model = EventEncoder(CFG).eval()
    types, cont, mask = _inputs()
    z1 = model(types, cont, mask)
    types2, cont2 = types.clone(), cont.clone()
    types2[0, 6:] = 0
    cont2[0, 6:] = 123.0  # garbage in padded positions
    z2 = model(types2, cont2, mask)
    assert torch.allclose(z1, z2, atol=1e-5)


def test_runtime_shape_check_rejects_mismatch() -> None:
    types, cont, mask = _inputs()
    with pytest.raises(TypeCheckError):
        EventEncoder(CFG)(types, cont[:, :5], mask)  # seq mismatch


def test_masked_mean() -> None:
    h = torch.tensor([[[1.0], [3.0], [100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert masked_mean(h, mask).item() == 2.0


def test_info_nce_random_is_about_log_batch() -> None:
    torch.manual_seed(0)
    b = 64
    z = torch.nn.functional.normalize(torch.randn(b, 32), dim=-1)
    z2 = torch.nn.functional.normalize(torch.randn(b, 32), dim=-1)
    loss = info_nce(z, z2, temperature=1.0).item()
    assert abs(loss - math.log(b)) < 0.3


def test_info_nce_perfect_alignment_is_low() -> None:
    z = torch.eye(8)
    assert info_nce(z, z, temperature=0.05).item() < 1e-3


def test_gradients_finite_and_nonzero() -> None:
    model = EventEncoder(CFG)
    types, cont, mask = _inputs()
    loss = info_nce(model(types, cont, mask), model(types, cont, mask), 0.1)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
