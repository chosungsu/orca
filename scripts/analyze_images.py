import json
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.join(os.path.dirname(script_dir), "data")
output_dir = os.path.join(root_dir, "others")
os.makedirs(output_dir, exist_ok=True)

datasets = {
    "train": {
        "json": os.path.join(root_dir, "example1_annotation_coco_remapped.json"),
        "img_dir": os.path.join(root_dir, "train"),
    },
    "valid": {
        "json": os.path.join(root_dir, "validation1_10_coco_remapped.json"),
        "img_dir": os.path.join(root_dir, "valid"),
    },
}

for name, info in datasets.items():
    annotation_file = info["json"]
    img_dir = info["img_dir"]

    if not os.path.exists(annotation_file):
        print(f"Skipping {annotation_file} (not found)")
        continue

    print(f"Processing {name}...")

    with open(annotation_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    widths = []
    heights = []
    missing = 0

    for img in coco["images"]:
        file_name = img["file_name"]
        img_path = os.path.join(img_dir, file_name)
        if not os.path.exists(img_path):
            missing += 1
            continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
        except Exception as e:
            print(f"  [WARN] Cannot read {img_path}: {e}")
            missing += 1

    if not widths:
        print(f"  No valid images found for {name}")
        continue

    stats = {
        "width_mean": float(np.mean(widths)),
        "width_std": float(np.std(widths)),
        "width_min": float(np.min(widths)),
        "width_max": float(np.max(widths)),
        "height_mean": float(np.mean(heights)),
        "height_std": float(np.std(heights)),
        "height_min": float(np.min(heights)),
        "height_max": float(np.max(heights)),
        "count": len(widths),
        "missing": missing,
    }

    output_file = os.path.join(output_dir, f"image_distribution_{name}.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4, ensure_ascii=False)
    print(f"  Stats saved to {output_file}")