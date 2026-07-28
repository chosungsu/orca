"""Prepare a Deformable DETR-ready COCO folder from the product dataset."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent / "data"
TRAIN_SRC_DIR = ROOT / "train_cropped"
VAL_SRC_DIR = ROOT / "valid"
TRAIN_JSON_SRC = ROOT / "example1_annotation_coco_cropped.json"
VAL_JSON_SRC = ROOT / "validation1_10_coco_remapped_ver2.json"
OUT_ROOT = ROOT / "deformable_detr_coco"


def remap_to_zero_based(coco: dict) -> dict:
    out = copy.deepcopy(coco)
    for cat in out.get("categories", []):
        cat["id"] = int(cat["id"]) - 1
    for ann in out.get("annotations", []):
        ann["category_id"] = int(ann["category_id"]) - 1
    return out


def copy_images(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(src_dir.iterdir()):
        if src.is_file():
            shutil.copy2(src, dst_dir / src.name)
            copied += 1
    return copied


def main() -> None:
    if not TRAIN_SRC_DIR.exists():
        raise FileNotFoundError(TRAIN_SRC_DIR)
    if not VAL_SRC_DIR.exists():
        raise FileNotFoundError(VAL_SRC_DIR)

    annotations_dir = OUT_ROOT / "annotations"
    train_dst_dir = OUT_ROOT / "train2017"
    val_dst_dir = OUT_ROOT / "val2017"

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    annotations_dir.mkdir(parents=True, exist_ok=True)
    train_count = copy_images(TRAIN_SRC_DIR, train_dst_dir)
    val_count = copy_images(VAL_SRC_DIR, val_dst_dir)

    with TRAIN_JSON_SRC.open("r", encoding="utf-8") as f:
        train_coco = json.load(f)
    with VAL_JSON_SRC.open("r", encoding="utf-8") as f:
        val_coco = json.load(f)

    train_coco = remap_to_zero_based(train_coco)
    val_coco = remap_to_zero_based(val_coco)

    train_json_dst = annotations_dir / "instances_train2017.json"
    val_json_dst = annotations_dir / "instances_val2017.json"

    with train_json_dst.open("w", encoding="utf-8") as f:
        json.dump(train_coco, f, ensure_ascii=False, indent=2)
    with val_json_dst.open("w", encoding="utf-8") as f:
        json.dump(val_coco, f, ensure_ascii=False, indent=2)

    print(f"Prepared COCO root: {OUT_ROOT}")
    print(f"train images: {train_count}")
    print(f"val images: {val_count}")
    print(f"train json: {train_json_dst}")
    print(f"val json: {val_json_dst}")


if __name__ == "__main__":
    main()
