"""Event-sequence encoder and contrastive loss.

Skeleton: a small Transformer over event tokens with masked mean pooling. The real token
featurisation (categorical attributes, relative time, ...) is designed in milestone 2.

Dimension names used across the codebase:
    batch  sequences in a batch        seq    events per sequence
    feat   continuous features/event   embed  output embedding size
    model  Transformer hidden size
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn

from women_player_embedding.config import ModelConfig


class EventEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.type_emb = nn.Embedding(cfg.n_event_types, cfg.d_model)
        self.cont_proj = nn.Linear(cfg.n_cont_features, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.embed_dim),
        )

    def forward(
        self,
        event_types: Int[Tensor, "batch seq"],
        cont: Float[Tensor, "batch seq feat"],
        mask: Bool[Tensor, "batch seq"],
    ) -> Float[Tensor, "batch embed"]:
        """Return L2-normalised sequence embeddings. `mask` is True for real events."""
        positions = torch.arange(event_types.shape[1], device=event_types.device)
        h = self.type_emb(event_types) + self.cont_proj(cont) + self.pos_emb(positions)
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = self.norm(h)
        pooled = masked_mean(h, mask)
        return F.normalize(self.head(pooled), dim=-1)


def masked_mean(
    h: Float[Tensor, "batch seq model"], mask: Bool[Tensor, "batch seq"]
) -> Float[Tensor, "batch model"]:
    w = mask.unsqueeze(-1).to(h.dtype)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def info_nce(
    z_a: Float[Tensor, "batch embed"],
    z_b: Float[Tensor, "batch embed"],
    temperature: float,
) -> Float[Tensor, ""]:
    """Symmetric InfoNCE: row i of `z_a` and `z_b` are positives, all others negatives.

    For random embeddings the expected loss is about ln(batch).
    """
    logits = (z_a @ z_b.T) / temperature
    labels = torch.arange(z_a.shape[0], device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
