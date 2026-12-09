"""Step 1-2: synthetic cart-like scenes from the train close-ups only.

Each scene holds 2-8 products pasted at random scale and position onto a background. A product is
its InSPyReNet foreground mask (cache/masks_inspy) applied to its bbox crop from the train image.
Backgrounds: a procedural canvas (gradient, grid lines, noise, blobs) or the area of another train
image outside its product boxes. Some products get a cross-shaped occluder band (cart frame).

Labels: every product gets its class (train label) and a class-agnostic box (tight box of the mask).

Outputs (cache/synth/): train/ (3,000 scenes) and select/ (300 scenes), each with images and a
COCO-style annotation json (category 1 = product; class label kept in "label").

  python scripts/make_synth_scenes.py --train 3000 --select 300
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orca.config import load_config  # noqa: E402
from orca.data.coco import ImageResolver, load_image  # noqa: E402

CANVAS_W, CANVAS_H = 1024, 768
MIN_H, MAX_H = 60, 230        # product box height on the canvas (px)
MAX_IOU = 0.25                # reject placements that overlap a placed product more than this
PROB_CUTOUT = 0.35            # share of scenes that get a cart-frame occluder band
PROB_IMAGE_BG = 0.5           # share of scenes whose background is a train image
MAX_CACHED = 32              # full-size train images kept in memory


def get_image(src: str, cache: dict):
    """Full-size train image, kept for the most recent MAX_CACHED sources only (memory bound)."""
    if src in cache:
        cache[src] = cache.pop(src)  # move to most recent
        return cache[src]
    while len(cache) >= MAX_CACHED:
        cache.pop(next(iter(cache)))
    cache[src] = load_image(src)
    return cache[src]


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def procedural_background(rng: random.Random, nrng: np.random.Generator) -> Image.Image:
    base = np.array([rng.randint(60, 230) for _ in range(3)], np.float32)
    grad = np.linspace(0, 1, CANVAS_H, dtype=np.float32)[:, None, None] * rng.uniform(-40, 40)
    canvas = base[None, None, :] + grad
    step = rng.randint(40, 90)
    line = rng.uniform(-45, 45)
    canvas[::step, :, :] += line
    canvas[:, ::step, :] += line
    for _ in range(rng.randint(2, 6)):  # soft blobs
        cx, cy = rng.randrange(CANVAS_W), rng.randrange(CANVAS_H)
        r = rng.randint(60, 220)
        yy, xx = np.ogrid[:CANVAS_H, :CANVAS_W]
        m = ((xx - cx) ** 2 + (yy - cy) ** 2 < r * r)[..., None]
        canvas = np.where(m, canvas * rng.uniform(0.7, 1.2), canvas)
    canvas += nrng.normal(0, rng.uniform(3, 12), canvas.shape)
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))


MAX_BLANK_FRAC = 0.20  # a background whose product boxes cover more of the image is not used


def image_background(train_items, rng: random.Random, resolver, cache: dict):
    """Another train image with its product boxes blanked, resized to the canvas.
    Returns None when the blanked area is too large (the caller falls back to a procedural canvas)."""
    rec = rng.choice(train_items)
    im = get_image(rec["src"], cache).convert("RGB").copy()
    arr = np.asarray(im).copy()
    blank = np.zeros(arr.shape[:2], bool)
    for bx in rec["boxes"]:
        x1, y1, x2, y2 = [int(v) for v in bx]
        blank[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    if blank.mean() > MAX_BLANK_FRAC:
        return None
    arr[blank] = 128
    bg = Image.fromarray(arr).resize((CANVAS_W, CANVAS_H), Image.BILINEAR)
    return bg.filter(ImageFilter.GaussianBlur(2.0))


def load_product(item, cache: dict):
    """(rgb crop, mask) at a fixed working size. The mask is InSPyReNet alone (cache/masks_inspy)."""
    im = get_image(item["src"], cache).convert("RGB")
    x, y, w, h = item["bbox"]
    crop = im.crop((x, y, x + w, y + h))
    mask = Image.open(ROOT / "cache" / "masks_inspy" / f"{item['ann_id']}.png").convert("L")
    mask = mask.resize(crop.size, Image.BILINEAR)
    return crop, mask


def paste_scene(bg: Image.Image, items, rng: random.Random, cache: dict, allow_occluder: bool):
    scene = bg.copy()
    boxes, anns = [], []
    n = rng.randint(2, 8)
    tries = 0
    while len(anns) < n and tries < 200:
        tries += 1
        item = rng.choice(items)
        crop, mask = load_product(item, cache)
        h = rng.randint(MIN_H, MAX_H)
        w = max(8, round(crop.width * h / crop.height))
        if w > CANVAS_W - 8:
            continue
        x0 = rng.randint(0, CANVAS_W - w)
        y0 = rng.randint(0, CANVAS_H - h)
        box = [x0, y0, x0 + w, y0 + h]
        if any(box_iou(box, b) > MAX_IOU for b in boxes):
            continue
        rgb = crop.resize((w, h), Image.BILINEAR)
        m = mask.resize((w, h), Image.BILINEAR).point(lambda v: 255 if v >= 128 else 0)
        scene.paste(rgb, (x0, y0), m)
        # tight box of the visible mask
        mb = m.getbbox()
        if mb is None:
            continue
        tight = [x0 + mb[0], y0 + mb[1], x0 + mb[2], y0 + mb[3]]
        boxes.append(box)
        anns.append({"label": int(item["label"]), "class_name": item["class_name"],
                     "bbox": [tight[0], tight[1], tight[2] - tight[0], tight[3] - tight[1]],
                     "box_xyxy": tight, "occluded": False})
    if allow_occluder and anns and rng.random() < PROB_CUTOUT:
        # cart-frame occluder: a vertical and a horizontal band of background gray across one product
        target = rng.choice(anns)
        x1, y1, x2, y2 = target["box_xyxy"]
        bw, bh = x2 - x1, y2 - y1
        t = rng.uniform(0.10, 0.25)
        draw = ImageDraw.Draw(scene)
        draw.rectangle([x1 + bw * 0.5 - bw * t / 2, y1, x1 + bw * 0.5 + bw * t / 2, y2], fill=(150, 150, 150))
        draw.rectangle([x1, y1 + bh * 0.5 - bh * t / 2, x2, y1 + bh * 0.5 + bh * t / 2], fill=(150, 150, 150))
        target["occluded"] = True
    return scene, anns


def build_split(name, n, train_items, bg_items, resolver, out_root: Path, seed: int):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    cache = {}  # LRU of full-size images
    img_dir = out_root / name
    img_dir.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    ann_id = 1
    for k in range(n):
        bg = image_background(bg_items, rng, resolver, cache) if rng.random() < PROB_IMAGE_BG else None
        if bg is None:
            bg = procedural_background(rng, nrng)
        scene, anns = paste_scene(bg, train_items, rng, cache, allow_occluder=True)
        fname = f"{name}_{k:05d}.jpg"
        scene.save(img_dir / fname, quality=92)
        images.append({"id": k + 1, "file_name": fname, "width": CANVAS_W, "height": CANVAS_H})
        for a in anns:
            annotations.append({"id": ann_id, "image_id": k + 1, "category_id": 1, "label": a["label"],
                                "class_name": a["class_name"], "bbox": a["bbox"], "area": a["bbox"][2] * a["bbox"][3],
                                "iscrowd": 0, "occluded": a["occluded"]})
            ann_id += 1
        if (k + 1) % 250 == 0:
            print(f"{name}: {k + 1}/{n}", flush=True)
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "product"}]}
    with open(out_root / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False)
    print(f"{name}: scenes {len(images)}  boxes {len(annotations)}  "
          f"boxes/scene {len(annotations) / max(1, len(images)):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--select", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config([str(ROOT / "configs/paths/local.yaml")])
    coco = json.load(open(ROOT / "data/train_annotation_coco.json", encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    resolver = ImageResolver(Path(cfg["train_dir"]))
    images = {im["id"]: im for im in coco["images"]}
    items, by_img = [], {}
    for a in coco["annotations"]:
        info = images[a["image_id"]]
        src, _ = resolver(info["file_name"])
        if src is None:
            raise FileNotFoundError(info["file_name"])
        it = {"ann_id": a["id"], "src": str(src), "bbox": [int(v) for v in a["bbox"]],
              "label": a["category_id"] - 1,
              "class_name": cats.get(a["category_id"], str(a["category_id"]))}
        items.append(it)
        by_img.setdefault(str(src), []).append([a["bbox"][0], a["bbox"][1],
                                                 a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
    bg_items = [{"src": s, "boxes": b} for s, b in by_img.items()]
    out_root = ROOT / "cache" / "synth"
    build_split("train", args.train, items, bg_items, resolver, out_root, seed=args.seed + 1)
    build_split("select", args.select, items, bg_items, resolver, out_root, seed=args.seed + 2)


if __name__ == "__main__":
    main()
