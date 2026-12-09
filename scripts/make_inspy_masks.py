"""Step 1-1 candidates with InSPyReNet (transparent-background, arXiv 2022.09).

  A. inspy     : InSPyReNet saliency map thresholded at 0.5
  B. inspy_gc  : GrabCut initialised from the saliency map (sure fg >= 0.8, sure bg < 0.1 or outside
                 the inset box, rest probable), then largest connected component + hole filling

Same bbox crops as make_grabcut_masks.py (downscaled to MAX_SIDE). Writes cache/masks_inspy/<ann>.png,
cache/masks_inspy_gc/<ann>.png and outputs/masks/inspy_summary.csv (fill per method).

  python scripts/make_inspy_masks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from transparent_background import Remover

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orca.config import load_config  # noqa: E402
from orca.data.coco import ImageResolver, load_image  # noqa: E402

MAX_SIDE = 384
INSET = 0.04
ITERS = 5


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask > 0)
    if n == 0:
        return mask
    sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
    keep = lab == (int(np.argmax(sizes)) + 1)
    return (ndimage.binary_fill_holes(keep) * 255).astype(np.uint8)


def main():
    cfg = load_config([str(ROOT / "configs/paths/local.yaml")])
    coco = json.load(open(ROOT / "data/train_annotation_coco.json", encoding="utf-8"))
    images = {im["id"]: im for im in coco["images"]}
    resolver = ImageResolver(Path(cfg["train_dir"]))
    remover = Remover(mode="base")  # InSPyReNet base checkpoint; downloaded on first use
    dirs = {k: ROOT / "cache" / f"masks_{k}" for k in ("inspy", "inspy_gc")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for ann in coco["annotations"]:
        info = images[ann["image_id"]]
        src, _ = resolver(info["file_name"])
        im = load_image(src)
        x, y, bw, bh = ann["bbox"]
        crop = im.crop((int(x), int(y), int(x + bw), int(y + bh)))
        s = min(1.0, MAX_SIDE / max(crop.size))
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BILINEAR)
        smap = np.asarray(remover.process(crop.convert("RGB"), type="map").convert("L"), dtype=np.float32) / 255.0
        h, w = smap.shape
        mA = np.where(smap >= 0.5, 255, 0).astype(np.uint8)
        mA = largest_component(mA)
        Image.fromarray(mA).save(dirs["inspy"] / f"{ann['id']}.png")

        dx, dy = int(w * INSET), int(h * INSET)
        rect = (dx, dy, max(1, w - 2 * dx), max(1, h - 2 * dy))
        gc = np.full((h, w), cv2.GC_BGD, np.uint8)
        gc[dy:dy + rect[3], dx:dx + rect[2]] = cv2.GC_PR_BGD
        gc[(smap >= 0.1) & (smap < 0.8)] = cv2.GC_PR_FGD
        gc[smap >= 0.8] = cv2.GC_FGD
        gc[smap < 0.1] = cv2.GC_BGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2BGR), gc, None,
                    bgd, fgd, ITERS, cv2.GC_INIT_WITH_MASK)
        mB = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        mB = largest_component(mB)
        Image.fromarray(mB).save(dirs["inspy_gc"] / f"{ann['id']}.png")

        rows.append({"ann_id": ann["id"], "label": ann["category_id"] - 1, "src_file": info["file_name"],
                     "fill_inspy": round(float((mA > 0).mean()), 4),
                     "fill_inspy_gc": round(float((mB > 0).mean()), 4)})
        if len(rows) % 100 == 0:
            print(f"{len(rows)}/{len(coco['annotations'])}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "outputs" / "masks" / "inspy_summary.csv", index=False, encoding="utf-8")
    for k in ("fill_inspy", "fill_inspy_gc"):
        print(f"{k}: in [0.3,0.98] {int(df[k].between(0.3, 0.98).sum())}/{len(df)}  median {df[k].median():.3f}")


if __name__ == "__main__":
    main()
