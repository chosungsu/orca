"""Backbone registry (E1).

Names:
  dinov2_vits14 | dinov2_vitb14 | dinov2_vitl14   torch.hub, facebookresearch/dinov2 (original code path)
  timm:<model name>                               any timm model, pooled feature (num_classes=0)
  aliases below                                    short names for the E1 comparison
"""
from __future__ import annotations

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ALIASES = {
    "resnet50_in1k": "timm:resnet50.a1_in1k",                        # supervised ImageNet
    "vitb16_in1k": "timm:vit_base_patch16_224.augreg2_in21k_ft_in1k",  # supervised ImageNet
    "clip_vitb16": "timm:vit_base_patch16_clip_224.openai",
    "siglip2_vitb16": "timm:vit_base_patch16_siglip_224.v2_webli",
    "dinov3_vitb16": "timm:vit_base_patch16_dinov3.lvd1689m",        # needs timm >= 1.0.20
    "dinov2_vitb14_timm": "timm:vit_base_patch14_dinov2.lvd142m",
}


class Backbone(nn.Module):
    def __init__(self, model: nn.Module, out_dim: int, mean, std, name: str):
        super().__init__()
        self.model = model
        self.out_dim = out_dim
        self.mean, self.std = tuple(mean), tuple(std)
        self.name = name

    def forward(self, x):
        return self.model(x)


def build_backbone(name: str, pretrained: bool = True, img_size: int = 224) -> Backbone:
    full = ALIASES.get(name, name)
    if full.startswith("dinov2_"):
        model = torch.hub.load("facebookresearch/dinov2", full, pretrained=pretrained)
        return Backbone(model, model.embed_dim, IMAGENET_MEAN, IMAGENET_STD, name)
    if full.startswith("timm:"):
        import timm

        tname = full[len("timm:"):]
        try:
            model = timm.create_model(tname, pretrained=pretrained, num_classes=0, img_size=img_size)
        except TypeError:  # CNNs take no img_size
            model = timm.create_model(tname, pretrained=pretrained, num_classes=0)
        dcfg = timm.data.resolve_model_data_config(model)
        return Backbone(model, model.num_features, dcfg["mean"], dcfg["std"], name)
    raise ValueError(f"Unknown backbone {name!r}; use dinov2_*, timm:<name> or one of {list(ALIASES)}")
