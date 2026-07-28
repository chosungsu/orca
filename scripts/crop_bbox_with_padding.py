"""Crop train images using bbox annotations with fixed padding."""

import copy
import json
import os
from pathlib import Path

from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent / "data"
COCO_JSON = ROOT_DIR / "example1_annotation_coco_remapped.json"
INPUT_IMG_DIR = ROOT_DIR / "train"
OUTPUT_IMG_DIR = ROOT_DIR / "train_cropped"
OUTPUT_JSON = ROOT_DIR / "example1_annotation_coco_cropped.json"

PADDING_PX = 10


def crop_with_padding(image: Image.Image, bbox, padding_px: int):
    x, y, w, h = bbox
    x1 = max(0, int(round(x - padding_px)))
    y1 = max(0, int(round(y - padding_px)))
    x2 = min(image.width, int(round(x + w + padding_px)))
    y2 = min(image.height, int(round(y + h + padding_px)))

    if x2 <= x1:
        x2 = min(image.width, x1 + 1)
    if y2 <= y1:
        y2 = min(image.height, y1 + 1)

    cropped = image.crop((x1, y1, x2, y2))

    # Shift the original bbox into the cropped image space.
    new_x1 = max(0.0, x - x1)
    new_y1 = max(0.0, y - y1)
    new_x2 = min(float(x2 - x1), x + w - x1)
    new_y2 = min(float(y2 - y1), y + h - y1)

    new_bbox = [new_x1, new_y1, max(1.0, new_x2 - new_x1), max(1.0, new_y2 - new_y1)]
    return cropped, new_bbox, (x1, y1, x2, y2)


def main():
    OUTPUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    with COCO_JSON.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    img_id_to_ann = {ann["image_id"]: ann for ann in coco["annotations"]}

    new_coco = copy.deepcopy(coco)
    new_coco["images"] = []
    new_coco["annotations"] = []

    processed = 0
    skipped = 0

    for img in coco["images"]:
        img_id = img["id"]
        ann = img_id_to_ann.get(img_id)
        if ann is None:
            skipped += 1
            continue

        src_path = INPUT_IMG_DIR / img["file_name"]
        if not src_path.exists():
            print(f"[SKIP] missing image: {img['file_name']}")
            skipped += 1
            continue

        try:
            with Image.open(src_path) as im:
                cropped, new_bbox, crop_coords = crop_with_padding(im, ann["bbox"], PADDING_PX)
                out_path = OUTPUT_IMG_DIR / img["file_name"]
                cropped.save(out_path)

            new_img = copy.deepcopy(img)
            new_img["width"] = cropped.width
            new_img["height"] = cropped.height
            new_img["crop_coords"] = list(crop_coords)
            new_img["original_file_name"] = img["file_name"]
            new_coco["images"].append(new_img)

            new_ann = copy.deepcopy(ann)
            new_ann["bbox"] = [float(v) for v in new_bbox]
            if "area" in new_ann:
                new_ann["area"] = float(new_bbox[2] * new_bbox[3])
            new_coco["annotations"].append(new_ann)

            processed += 1
            if processed % 100 == 0:
                print(f"processed {processed}/{len(coco['images'])}")
        except Exception as e:
            print(f"[ERROR] {img['file_name']}: {e}")
            skipped += 1

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(new_coco, f, ensure_ascii=False, indent=2)

    print(f"done: processed={processed}, skipped={skipped}")
    print(f"images -> {OUTPUT_IMG_DIR}")
    print(f"json   -> {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
