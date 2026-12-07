"""Backbone + optional linear projection.

forward() returns the un-normalised embedding e. The margin loss and the retrieval DB both
L2-normalise this same e, so training and retrieval use one vector (plan: "수식 정합성").
With L2-normalised vectors, Euclidean distance and cosine similarity give the same ranking.
"""
from __future__ import annotations

import torch.nn as nn

from orca.models.backbones import Backbone


class Embedder(nn.Module):
    def __init__(self, backbone: Backbone, embedding_dim: int | None, freeze_backbone: bool = False):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.proj = nn.Linear(backbone.out_dim, embedding_dim) if embedding_dim else nn.Identity()
        self.dim = embedding_dim or backbone.out_dim
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x):
        return self.proj(self.backbone(x))
