"""Event-sequence encoder and contrastive loss.

Dimension names used across the codebase:
    batch  sequences in a batch        seq    events per sequence
    field  categorical fields/event    feat   continuous features/event
    model  Transformer hidden size     embed  projection-head output size
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from women_player_embedding.config import ModelConfig


class FourierFeatures(nn.Module):
    """[sin, cos](2^k * pi * c) for k < n_freqs, for each selected coordinate column."""

    coord_idx: Tensor
    freqs: Tensor

    def __init__(self, coord_idx: Sequence[int], n_freqs: int) -> None:
        super().__init__()
        self.register_buffer("coord_idx", torch.tensor(list(coord_idx), dtype=torch.long))
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freqs)) * math.pi)
        self.out_dim = 2 * len(coord_idx) * n_freqs

    def forward(self, cont: Float[Tensor, "batch seq feat"]) -> Float[Tensor, "batch seq four"]:
        c = cont[..., self.coord_idx].unsqueeze(-1) * self.freqs  # b s coords freqs
        return torch.cat([c.sin(), c.cos()], dim=-1).flatten(-2)


class AttentionPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d_model))
        self.key = nn.Linear(d_model, d_model)

    def forward(
        self, h: Float[Tensor, "batch seq model"], mask: Bool[Tensor, "batch seq"]
    ) -> Float[Tensor, "batch model"]:
        scores = self.key(h) @ self.query / math.sqrt(h.shape[-1])
        scores = scores.masked_fill(~mask, float("-inf"))
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (w * h).sum(dim=1)


def masked_mean(
    h: Float[Tensor, "batch seq model"], mask: Bool[Tensor, "batch seq"]
) -> Float[Tensor, "batch model"]:
    w = mask.unsqueeze(-1).to(h.dtype)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


class EventEncoder(nn.Module):
    """Tokens -> Transformer -> pooled representation -> projection head.

    Returns `(rep, z)`: `rep` is the pooled pre-head representation (used for retrieval by
    default), `z` the L2-normalised projection the contrastive loss is computed on.
    No learned position-index embeddings: order/time come from the `game_time` and `dt_prev`
    features, so cropping and event dropout don't shift anything.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        cat_sizes: Sequence[int],
        n_cont: int,
        coord_idx: Sequence[int],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.cat_emb = nn.ModuleList([nn.Embedding(n, d, padding_idx=0) for n in cat_sizes])
        self.fourier = FourierFeatures(coord_idx, cfg.fourier_freqs)
        self.cont_mlp = nn.Sequential(
            nn.Linear(n_cont + self.fourier.out_dim, d), nn.GELU(), nn.Linear(d, d)
        )
        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=4 * d,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.pool = AttentionPool(d) if cfg.pooling == "attention" else None
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.embed_dim))

    def forward(
        self,
        cat: Int[Tensor, "batch seq field"],
        cont: Float[Tensor, "batch seq feat"],
        mask: Bool[Tensor, "batch seq"],
    ) -> tuple[Float[Tensor, "batch model"], Float[Tensor, "batch embed"]]:
        h = sum(emb(cat[..., i]) for i, emb in enumerate(self.cat_emb))
        h = h + self.cont_mlp(torch.cat([cont, self.fourier(cont)], dim=-1))
        h = self.in_drop(self.in_norm(h))
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = self.out_norm(h)
        rep = self.pool(h, mask) if self.pool is not None else masked_mean(h, mask)
        z = F.normalize(self.head(rep), dim=-1)
        return rep, z


def grad_reverse(x: Tensor) -> Tensor:
    """Identity in the forward pass, negated gradient in the backward pass."""
    return 2 * x.detach() - x


class LeagueAdversary(nn.Module):
    """League classifier behind a gradient-reversal layer (Ganin & Lempitsky, 2015).

    The classifier minimises its cross-entropy; the reversed gradient pushes the encoder to
    make the league unpredictable from the input vector. The loss weight sets the strength.
    """

    def __init__(self, d_in: int, n_leagues: int, d_hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, n_leagues)
        )

    def forward(self, x: Float[Tensor, "batch dim"]) -> Float[Tensor, "batch league"]:
        return self.net(grad_reverse(x))


def supcon_loss(
    z: Float[Tensor, "batch embed"], labels: Int[Tensor, " batch"], temperature: float
) -> Float[Tensor, ""]:
    """Supervised contrastive loss (Khosla et al., 2020), "L_out" variant.

    Every other sample with the same label is a positive; all non-self samples are in the
    denominator. With exactly two views per label this is SimCLR's NT-Xent loss. Anchors
    without positives are ignored (a batch without any positives gives a zero loss).
    """
    sim = (z @ z.T) / temperature
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    n_pos = pos.sum(dim=1)
    has_pos = n_pos > 0
    if not bool(has_pos.any()):
        return z.sum() * 0.0
    pos_log_prob = log_prob.masked_fill(~pos, 0.0).sum(dim=1)
    return -(pos_log_prob[has_pos] / n_pos[has_pos]).mean()
