"""Metric-learning losses (E2, E6 / step 3).

  arcface / subcenter_arcface
      logits_c = s * cos(theta_c + m) for the true class, s * cos(theta_c) otherwise, where
      cos(theta_c) is the max over the K sub-centres of class c (K=1 gives plain ArcFace).
  triplet   batch-hard triplet loss on cosine distance (IDOW's best loss).
  infonce   supervised contrastive InfoNCE (SupCon): every other sample of the same class in the
            batch is a positive (NIDS-Net trains its adapter with InfoNCE on templates).

triplet and infonce need several samples per class in a batch: the engine uses a P x K sampler.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_LOSSES = ("triplet", "infonce")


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


class BatchHardTriplet(nn.Module):
    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin

    def forward(self, emb, labels):
        e = F.normalize(emb.float(), dim=1)
        dist = 1.0 - e @ e.t()
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        pos = same & ~eye
        valid = pos.any(dim=1)
        if not valid.any():
            return emb.sum() * 0.0
        hardest_pos = dist.masked_fill(~pos, -1.0).amax(dim=1)
        hardest_neg = dist.masked_fill(same, 4.0).amin(dim=1)
        return F.relu(hardest_pos - hardest_neg + self.margin)[valid].mean()


class SupConInfoNCE(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.t = temperature

    def forward(self, emb, labels):
        e = F.normalize(emb.float(), dim=1)
        logits = e @ e.t() / self.t
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        logits = logits.masked_fill(eye, -1e9)
        pos = (labels[:, None] == labels[None, :]) & ~eye
        valid = pos.any(dim=1)
        if not valid.any():
            return emb.sum() * 0.0
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        mean_pos = (log_prob * pos).sum(dim=1) / pos.sum(dim=1).clamp(min=1)
        return -mean_pos[valid].mean()


def build_loss(cfg: dict, embedding_dim: int, num_classes: int) -> nn.Module | None:
    loss = cfg["loss"]
    if loss == "none":
        return None
    if loss in ("arcface", "subcenter_arcface"):
        k = cfg["subcenters"] if loss == "subcenter_arcface" else 1
        return MarginHead(embedding_dim, num_classes, k, cfg["margin"], cfg["scale"])
    if loss == "triplet":
        return BatchHardTriplet(cfg["triplet_margin"])
    if loss == "infonce":
        return SupConInfoNCE(cfg["temperature"])
    raise ValueError(f"Unknown loss {loss!r}")
