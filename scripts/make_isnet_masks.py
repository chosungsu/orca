"""Step 1-1 comparison: IS-Net (rembg, isnet-general-use) foreground masks on the train bbox crops.

Same crops as make_grabcut_masks.py (bbox, downscaled to MAX_SIDE). Writes cache/masks_isnet/<ann_id>.png
and outputs/masks/isnet_summary.csv with the same fill statistic.

  python scripts/make_isnet_masks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rembg import new_session, remove

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orca.config import load_config  # noqa: E402
from orca.data.coco import ImageResolver, load_image  # noqa: E402

MAX_SIDE = 384


def main():
    cfg = load_config([str(ROOT / "configs/paths/local.yaml")])
    coco = json.load(open(ROOT / "data/train_annotation_coco.json", encoding="utf-8"))
    images = {im["id"]: im for im in coco["images"]}
    resolver = ImageResolver(Path(cfg["train_dir"]))
    session = new_session("isnet-general-use")
    out_mask = ROOT / "cache" / "masks_isnet"
    out_mask.mkdir(parents=True, exist_ok=True)
    rows = []
    for ann in coco["annotations"]:
        info = images[ann["image_id"]]
        src, _ = resolver(info["file_name"])
        im = load_image(src)
        x, y, bw, bh = ann["bbox"]
        crop = im.crop((int(x), int(y), int(x + bw), int(y + bh)))
        s = min(1.0, MAX_SIDE / max(crop.size))
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BILINEAR)
        rgba = remove(crop.convert("RGB"), session=session, only_mask=True)
        alpha = np.asarray(rgba.convert("L"))
        mask = np.where(alpha >= 128, 255, 0).astype(np.uint8)
        Image.fromarray(mask).save(out_mask / f"{ann['id']}.png")
        fill = float((mask > 0).mean())
        rows.append({"ann_id": ann["id"], "label": ann["category_id"] - 1, "src_file": info["file_name"],
                     "fill": round(fill, 4), "in_range": 0.3 <= fill <= 0.98})
        if len(rows) % 100 == 0:
            print(f"{len(rows)}/{len(coco['annotations'])}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "outputs" / "masks" / "isnet_summary.csv", index=False, encoding="utf-8")
    print(f"isnet masks {len(df)}  in [0.3,0.98]: {int(df['in_range'].sum())} ({df['in_range'].mean():.3f})  "
          f"fill median {df['fill'].median():.3f}")


if __name__ == "__main__":
    main()
