"""ArcFace and Sub-center ArcFace (E2).

logits_c = s * cos(theta_c + m) for the true class, s * cos(theta_c) otherwise, where
cos(theta_c) is the max over the K sub-centres of class c (K=1 gives plain ArcFace).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MarginHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int, subcenters: int = 1,
                 margin: float = 0.35, scale: float = 64.0):
        super().__init__()
        self.num_classes, self.k = num_classes, subcenters
        self.margin, self.scale = margin, scale
        self.weight = nn.Parameter(torch.empty(num_classes * subcenters, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        # keep cos(theta + m) monotonic when theta + m > pi
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def cosine(self, emb):
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight.float()))
        return cos.view(-1, self.num_classes, self.k).amax(dim=2)

    def forward(self, emb, labels):
        cos = self.cosine(emb).clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt(1.0 - cos * cos)
        phi = cos * math.cos(self.margin) - sin * math.sin(self.margin)
        phi = torch.where(cos > self.th, phi, cos - self.mm)
        onehot = F.one_hot(labels, self.num_classes).bool()
        logits = self.scale * torch.where(onehot, phi, cos)
        return F.cross_entropy(logits, labels)


def build_loss(cfg: dict, embedding_dim: int, num_classes: int) -> MarginHead | None:
    if cfg["loss"] == "none":
        return None
    k = cfg["subcenters"] if cfg["loss"] == "subcenter_arcface" else 1
    return MarginHead(embedding_dim, num_classes, k, cfg["margin"], cfg["scale"])
