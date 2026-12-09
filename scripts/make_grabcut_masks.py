"""Step 1-1: foreground masks for the train close-ups with GrabCut.

Each train annotation's bbox is the GrabCut rectangle (inset by a small margin). The mask is
computed on the bbox crop downscaled to MAX_SIDE, saved as a PNG (255 = foreground), and summarised.

  python scripts/make_grabcut_masks.py

Pass criterion (plan 1-1): the foreground covers at least PASS_FILL of the bbox area.
Outputs: cache/masks/<ann_id>.png and outputs/masks/grabcut_summary.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orca.config import load_config  # noqa: E402
from orca.data.coco import ImageResolver, load_image  # noqa: E402

MAX_SIDE = 384      # crop is downscaled so its long side is at most this
INSET = 0.04        # GrabCut rectangle is the bbox shrunk by 4% per side
ITERS = 5
PASS_FILL = 0.90


def grabcut_mask(crop_rgb: np.ndarray) -> np.ndarray:
    h, w = crop_rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    dx, dy = int(w * INSET), int(h * INSET)
    rect = (dx, dy, max(1, w - 2 * dx), max(1, h - 2 * dy))
    cv2.grabCut(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, ITERS,
                cv2.GC_INIT_WITH_RECT)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def main():
    cfg = load_config([str(ROOT / "configs/paths/local.yaml")])
    coco = json.load(open(ROOT / "data/train_annotation_coco.json", encoding="utf-8"))
    images = {im["id"]: im for im in coco["images"]}
    resolver = ImageResolver(Path(cfg["train_dir"]))
    out_mask = ROOT / "cache" / "masks"
    out_mask.mkdir(parents=True, exist_ok=True)
    rows = []
    for ann in coco["annotations"]:
        info = images[ann["image_id"]]
        src, _ = resolver(info["file_name"])
        if src is None:
            raise FileNotFoundError(info["file_name"])
        im = load_image(src)
        x, y, bw, bh = ann["bbox"]
        crop = im.crop((int(x), int(y), int(x + bw), int(y + bh)))
        s = min(1.0, MAX_SIDE / max(crop.size))
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BILINEAR)
        mask = grabcut_mask(np.asarray(crop.convert("RGB")))
        Image.fromarray(mask).save(out_mask / f"{ann['id']}.png")
        fill = float((mask > 0).mean())
        rows.append({"ann_id": ann["id"], "image_id": ann["image_id"], "src_file": info["file_name"],
                     "label": ann["category_id"] - 1, "fill": round(fill, 4),
                     "pass": fill >= PASS_FILL})
        if len(rows) % 100 == 0:
            print(f"{len(rows)}/{len(coco['annotations'])}", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "masks"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "grabcut_summary.csv", index=False, encoding="utf-8")
    print(f"masks {len(df)}  pass (fill >= {PASS_FILL}): {int(df['pass'].sum())} "
          f"({df['pass'].mean():.3f})  fill median {df['fill'].median():.3f}  "
          f"5th pct {df['fill'].quantile(0.05):.3f}")


if __name__ == "__main__":
    main()
