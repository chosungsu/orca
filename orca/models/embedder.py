"""Backbone -> (adapter) -> pooling -> (projection).

pooling (step 1):
  cls         the backbone's pooled feature (DINOv2 cls token)
  patch_mean  mean of the patch tokens. With bbox-only annotations this is the box-region
              feature average (FFA without masks); set region_pad: 0 so query crops are exactly the box.
  cls_patch   concatenation of the two (2D)

adapter (step 3, "DAFA attention", NIDS-Net Weight Adapter form):
  a = sigmoid(W2 ReLU(W1 t)),  t' = ratio * (a ⊙ t) + (1 - ratio) * t
  applied to every patch token before pooling (background suppression) and to the cls token.
  W2 starts at zero with bias +4, so a ≈ 0.98 and the adapter starts close to identity.

forward() returns the un-normalised embedding e. The margin loss and the retrieval DB both
L2-normalise this same e, so training and retrieval use one vector (plan: "수식 정합성").
"""
from __future__ import annotations

import torch
import torch.nn as nn

from orca.models.backbones import Backbone


class WeightAdapter(nn.Module):
    def __init__(self, dim: int, reduction: int = 4, ratio: float = 0.6):
        super().__init__()
        self.ratio = ratio
        self.net = nn.Sequential(nn.Linear(dim, dim // reduction), nn.ReLU(inplace=True),
                                 nn.Linear(dim // reduction, dim))
        nn.init.zeros_(self.net[2].weight)
        nn.init.constant_(self.net[2].bias, 4.0)

    def forward(self, t):
        a = torch.sigmoid(self.net(t))
        return self.ratio * (a * t) + (1.0 - self.ratio) * t


class Embedder(nn.Module):
    def __init__(self, backbone: Backbone, embedding_dim: int | None, pooling: str = "cls",
                 adapter: str = "none", adapter_ratio: float = 0.6, trainable_blocks: int = -1):
        super().__init__()
        if pooling not in ("cls", "patch_mean", "cls_patch"):
            raise ValueError(f"pooling must be cls|patch_mean|cls_patch, got {pooling!r}")
        if adapter not in ("none", "weight"):
            raise ValueError(f"adapter must be none|weight, got {adapter!r}")
        self.backbone = backbone
        self.pooling = pooling
        self.trainable_blocks = trainable_blocks
        d = backbone.out_dim
        self.adapter = WeightAdapter(d, ratio=adapter_ratio) if adapter == "weight" else None
        feat_dim = 2 * d if pooling == "cls_patch" else d
        self.proj = nn.Linear(feat_dim, embedding_dim) if embedding_dim else nn.Identity()
        self.dim = embedding_dim or feat_dim
        backbone.set_trainable_blocks(trainable_blocks)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.trainable_blocks == 0:
            self.backbone.eval()
        return self

    def head_parameters(self):
        params = list(self.proj.parameters())
        if self.adapter is not None:
            params += list(self.adapter.parameters())
        return params

    @property
    def needs_patches(self) -> bool:
        """True when the embedding needs every patch token (adapter applied before pooling)."""
        return self.adapter is not None and self.pooling != "cls"

    def backbone_features(self, x) -> dict:
        # a frozen backbone needs no autograd graph (saves memory in head-only training)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable_blocks != 0):
            return self.backbone.features(x)

    def embed_features(self, f: dict):
        """Backbone features -> embedding. f has "cls" and either "patches" (B, N, D) or the
        precomputed "patch_mean" (B, D); the latter is only valid when needs_patches is False."""
        cls = f["cls"]
        if self.adapter is not None:
            cls = self.adapter(cls)
        if self.pooling == "cls":
            feat = cls
        else:
            if "patches" in f:
                patches = f["patches"].float()
                if self.adapter is not None:
                    patches = self.adapter(patches)
                pm = patches.mean(dim=1)
            else:
                if self.needs_patches:
                    raise ValueError("adapter on patch tokens needs the full patch tokens")
                pm = f["patch_mean"]
            feat = pm if self.pooling == "patch_mean" else torch.cat([cls, pm], dim=1)
        return self.proj(feat)

    def forward(self, x):
        return self.embed_features(self.backbone_features(x))
