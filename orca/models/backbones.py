"""Backbone registry (E1) with token access for pooling and partial fine-tuning.

Names:
  dinov2_vits14 | dinov2_vitb14 | dinov2_vitl14   torch.hub, facebookresearch/dinov2 (original code path)
  timm:<model name>                               any timm model
  aliases below                                    short names for the E1 comparison

Backbone.features(x) returns {"cls": (B, D), "patches": (B, N, D)}:
  cls      the model's own pooled feature (DINOv2: normalised cls token; timm: forward_head pre-logits)
  patches  normalised patch tokens (ViT) or the flattened last feature map (CNN)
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

# modules after the last block that should train together with the last blocks (LP-FT)
_TAIL_MODULES = ("norm", "fc_norm", "head_drop", "attn_pool", "head")


class Backbone(nn.Module):
    def __init__(self, model: nn.Module, out_dim: int, mean, std, name: str, kind: str):
        super().__init__()
        self.model = model
        self.out_dim = out_dim
        self.mean, self.std = tuple(mean), tuple(std)
        self.name = name
        self.kind = kind  # "dinov2_hub" | "timm"

    def features(self, x) -> dict:
        if self.kind == "dinov2_hub":
            d = self.model.forward_features(x)
            return {"cls": d["x_norm_clstoken"], "patches": d["x_norm_patchtokens"]}
        f = self.model.forward_features(x)
        cls = self.model.forward_head(f, pre_logits=True)
        if f.ndim == 4:                      # CNN: (B, C, H, W) -> (B, HW, C)
            patches = f.flatten(2).transpose(1, 2)
        else:                                # ViT: drop cls/register tokens
            patches = f[:, getattr(self.model, "num_prefix_tokens", 1):]
        return {"cls": cls, "patches": patches}

    def forward(self, x):
        return self.features(x)["cls"]

    def set_trainable_blocks(self, n: int) -> None:
        """n = -1: everything trainable; 0: frozen; n > 0: only the last n blocks + final norm/head."""
        if n < 0:
            for p in self.model.parameters():
                p.requires_grad_(True)
            return
        for p in self.model.parameters():
            p.requires_grad_(False)
        if n == 0:
            return
        blocks = getattr(self.model, "blocks", None)
        if blocks is None:
            raise ValueError(f"{self.name}: partial fine-tuning needs a ViT with .blocks; "
                             "use trainable_blocks 0 or -1")
        blocks = list(blocks)
        if len(blocks) == 1 and isinstance(blocks[0], nn.ModuleList):  # chunked DINOv2 blocks
            blocks = list(blocks[0])
        for blk in blocks[-n:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for name in _TAIL_MODULES:
            mod = getattr(self.model, name, None)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad_(True)


def build_backbone(name: str, pretrained: bool = True, img_size: int = 224) -> Backbone:
    full = ALIASES.get(name, name)
    if full.startswith("dinov2_"):
        model = torch.hub.load("facebookresearch/dinov2", full, pretrained=pretrained)
        return Backbone(model, model.embed_dim, IMAGENET_MEAN, IMAGENET_STD, name, "dinov2_hub")
    if full.startswith("timm:"):
        import timm

        tname = full[len("timm:"):]
        try:
            model = timm.create_model(tname, pretrained=pretrained, num_classes=0, img_size=img_size)
        except TypeError:  # CNNs take no img_size
            model = timm.create_model(tname, pretrained=pretrained, num_classes=0)
        dcfg = timm.data.resolve_model_data_config(model)
        return Backbone(model, model.num_features, dcfg["mean"], dcfg["std"], name, "timm")
    raise ValueError(f"Unknown backbone {name!r}; use dinov2_*, timm:<name> or one of {list(ALIASES)}")
