"""COCO loading, image lookup and the crop cache.

Train: one crop per train bbox annotation (bbox + fixed px margin). Only `bbox` is used;
`segmentation` is ignored. Originals are never modified.
Valid: one query crop per GT box (region protocol), plus a scene table for the legacy protocol.

Labels always come from the COCO category ids (id 1..N -> label 0..N-1), never from file names.
Image files are found by their JSON file name, or by the name with the leading "<number>) "
removed (folders may number products differently from the JSON, e.g. "95)" vs "100)" or
"01)" vs "1)"). `train_dir` may be one folder or a list of folders.

Train JSON entries are skipped, and counted in the report, when:
  - no image file is found for them (the JSON may list images that are not on disk yet),
  - another entry with the exact file name already claims the same image (duplicate entry),
  - their bbox is empty.
width/height of 0 in the JSON means "unknown" and is not checked.
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm.auto import tqdm

from orca.config import resolve_path

PREFIX_RE = re.compile(r"^\d+\)\s*")
CACHE_VERSION = 2


def strip_prefix(name: str) -> str:
    return PREFIX_RE.sub("", name)


class ImageResolver:
    """Find an image in one or more folders by its COCO file name.

    Returns (path, exact) where exact says the file name matched without prefix stripping,
    or (None, False) when no file is found.
    """

    def __init__(self, roots):
        roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
        self.roots = [Path(r) for r in roots]
        for r in self.roots:
            if not r.is_dir():
                raise FileNotFoundError(f"Image folder not found: {r}")
        self._by_name, self._by_key = {}, {}
        for r in self.roots:
            for f in r.iterdir():
                if f.is_file():
                    self._by_name.setdefault(f.name, f)
                    key = strip_prefix(f.name)
                    if key in self._by_key and self._by_key[key] != f:
                        raise ValueError(f"Two files map to {key!r}: {self._by_key[key]} and {f}")
                    self._by_key[key] = f

    def __call__(self, file_name: str):
        if file_name in self._by_name:
            return self._by_name[file_name], True
        found = self._by_key.get(strip_prefix(file_name))
        return (found, False) if found is not None else (None, False)


def file_fingerprint(path: Path) -> str:
    st = Path(path).stat()
    return f"{st.st_size}-{int(st.st_mtime)}"


def load_image(path: Path) -> Image.Image:
    """RGB image with EXIF orientation applied (same as cv2.imread); safe for non-ASCII paths."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_coco(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def class_names_from(coco: dict) -> list[str]:
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    ids = [c["id"] for c in cats]
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("Category ids must be contiguous 1..N")
    return [c["name"] for c in cats]


def _downscale(im: Image.Image, max_side: int) -> Image.Image:
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)
    return im


def _check_size(im: Image.Image, img_info: dict, path: Path) -> None:
    w, h = img_info.get("width"), img_info.get("height")
    if w and h and (im.width, im.height) != (w, h):
        raise ValueError(
            f"{path.name}: image is {im.width}x{im.height} but the JSON says {w}x{h}; "
            "bbox coordinates would be wrong")


def _crop(im: Image.Image, x1, y1, x2, y2) -> Image.Image:
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(im.width, int(round(x2))), min(im.height, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("empty crop")
    return im.crop((x1, y1, x2, y2))


def prepare_cache(cfg: dict, verbose: bool = True) -> dict:
    """Build (or reuse) the crop cache and return the index tables.

    Returns dict with: train (DataFrame), regions (DataFrame), scenes (DataFrame), class_names.
    """
    train_json, valid_json = resolve_path(cfg["train_json"]), resolve_path(cfg["valid_json"])
    train_dirs = cfg["train_dir"] if isinstance(cfg["train_dir"], list) else [cfg["train_dir"]]
    train_dirs = [resolve_path(d) for d in train_dirs]
    valid_dir = resolve_path(cfg["valid_dir"])
    key = f"v{CACHE_VERSION}_m{cfg['crop_margin_px']}_p{cfg['region_pad']}_s{cfg['cache_max_side']}"
    cache = resolve_path(cfg["cache_dir"]) / key
    meta_path = cache / "meta.json"
    meta_now = {
        "train_json": str(train_json), "train_json_fp": file_fingerprint(train_json),
        "valid_json": str(valid_json), "valid_json_fp": file_fingerprint(valid_json),
        "train_dir": [str(d) for d in train_dirs], "valid_dir": str(valid_dir),
    }

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("sources") == meta_now:
            return _read_cache(cache, meta)
        if verbose:
            print(f"[cache] sources changed, rebuilding {cache}")
    if cache.exists():
        shutil.rmtree(cache)

    train_coco, valid_coco = load_coco(train_json), load_coco(valid_json)
    class_names = class_names_from(train_coco)
    if class_names_from(valid_coco) != class_names:
        raise ValueError("Train and validation JSON have different category lists")

    (cache / "train").mkdir(parents=True, exist_ok=True)
    (cache / "regions").mkdir(parents=True, exist_ok=True)
    max_side = cfg["cache_max_side"]

    # ---- train crops (bbox only) ----
    resolve = ImageResolver(train_dirs)
    images = {img["id"]: img for img in train_coco["images"]}
    anns_by_img: dict[int, list] = {}
    for ann in train_coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Resolve every entry first; an image claimed by an exact file-name match wins over
    # entries that only match after prefix stripping (e.g. "01) X.01.jpg" vs "1) X.01.jpg").
    report = {"json_images": len(images), "json_annotations": len(train_coco["annotations"]),
              "missing_files": [], "duplicate_entries": [], "images_without_boxes": [],
              "empty_boxes": 0}
    claimed: dict[Path, tuple[int, bool]] = {}
    for img_id, info in images.items():
        src, exact = resolve(info["file_name"])
        if src is None:
            report["missing_files"].append(info["file_name"])
            continue
        prev = claimed.get(src)
        if prev is None or (exact and not prev[1]):
            if prev is not None:
                report["duplicate_entries"].append(images[prev[0]]["file_name"])
            claimed[src] = (img_id, exact)
        else:
            report["duplicate_entries"].append(info["file_name"])
    selected = {img_id: src for src, (img_id, _) in claimed.items()}

    rows = []
    m = cfg["crop_margin_px"]
    for img_id, src in tqdm(sorted(selected.items()), desc="[cache] train crops", disable=not verbose):
        anns = anns_by_img.get(img_id, [])
        if not anns:
            report["images_without_boxes"].append(images[img_id]["file_name"])
            continue
        im = load_image(src)
        _check_size(im, images[img_id], src)
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 1 or h <= 1:
                report["empty_boxes"] += 1
                continue
            crop = _downscale(_crop(im, x - m, y - m, x + w + m, y + h + m), max_side)
            out = cache / "train" / f"{ann['id']:06d}.jpg"
            crop.save(out, quality=95)
            rows.append({
                "path": str(out), "label": ann["category_id"] - 1,
                "class_name": class_names[ann["category_id"] - 1],
                "image_id": img_id, "ann_id": ann["id"], "src_file": src.name,
                "box_w": w, "box_h": h,
            })
    train_df = pd.DataFrame(rows)
    present = set(train_df["label"])
    report["classes_without_train_boxes"] = [n for i, n in enumerate(class_names) if i not in present]
    report["train_crops"] = len(train_df)

    # ---- validation regions + scenes ----
    resolve = ImageResolver(valid_dir)
    images = {img["id"]: img for img in valid_coco["images"]}
    anns_by_img = {}
    for ann in valid_coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    region_rows, scene_rows = [], []
    pad = cfg["region_pad"]
    for img_id in tqdm(sorted(anns_by_img), desc="[cache] valid regions", disable=not verbose):
        info, anns = images[img_id], anns_by_img[img_id]
        src, _ = resolve(info["file_name"])
        if src is None:
            raise FileNotFoundError(f"Validation image {info['file_name']!r} not found in {valid_dir}")
        im = load_image(src)
        _check_size(im, info, src)
        for ann in anns:
            x, y, w, h = ann["bbox"]
            crop = _downscale(
                _crop(im, x - pad * w, y - pad * h, x + w + pad * w, y + h + pad * h), max_side)
            out = cache / "regions" / f"{ann['id']:06d}.jpg"
            crop.save(out, quality=95)
            region_rows.append({
                "path": str(out), "label": ann["category_id"] - 1,
                "class_name": class_names[ann["category_id"] - 1],
                "image_id": img_id, "ann_id": ann["id"], "src_file": src.name,
                "box_w": w, "box_h": h, "box_size": float(np.sqrt(w * h)),
            })
        # legacy protocol: the whole scene, labelled by its first annotation
        first = anns[0]
        scene_rows.append({
            "path": str(src), "label": first["category_id"] - 1,
            "class_name": class_names[first["category_id"] - 1],
            "image_id": img_id, "src_file": src.name, "num_boxes": len(anns),
            "box_size": float(np.sqrt(first["bbox"][2] * first["bbox"][3])),
        })
    regions_df, scenes_df = pd.DataFrame(region_rows), pd.DataFrame(scene_rows)

    train_df.to_csv(cache / "train.csv", index=False, encoding="utf-8")
    regions_df.to_csv(cache / "regions.csv", index=False, encoding="utf-8")
    scenes_df.to_csv(cache / "scenes.csv", index=False, encoding="utf-8")
    with open(cache / "train_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    meta = {"sources": meta_now, "class_names": class_names}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"[cache] {len(train_df)} train crops, {len(regions_df)} regions, "
              f"{len(scenes_df)} scenes -> {cache}")
        print_train_report(report, cache)
    return _read_cache(cache, meta)


def print_train_report(report: dict, cache: Path) -> None:
    print(f"[cache] train JSON: {report['json_images']} images, {report['json_annotations']} boxes "
          f"-> {report['train_crops']} crops used")
    for key, label in (("missing_files", "entries without an image file"),
                       ("duplicate_entries", "duplicate entries for an image already used"),
                       ("images_without_boxes", "images without boxes")):
        items = report[key]
        if items:
            print(f"[cache]   skipped {len(items)} {label}, e.g. {items[:3]}")
    if report["empty_boxes"]:
        print(f"[cache]   skipped {report['empty_boxes']} empty boxes")
    if report["classes_without_train_boxes"]:
        print(f"[cache]   WARNING: no train boxes for {report['classes_without_train_boxes']} "
              "(these classes can never be predicted)")
    print(f"[cache]   full list: {cache / 'train_report.json'}")


def _read_cache(cache: Path, meta: dict) -> dict:
    out = {"class_names": meta["class_names"], "cache": cache}
    for name in ("train", "regions", "scenes"):
        out[name] = pd.read_csv(cache / f"{name}.csv", encoding="utf-8")
    shots = Counter(out["train"]["label"])
    for name in ("regions", "scenes"):
        out[name]["shots"] = out[name]["label"].map(lambda l: shots.get(l, 0))
    return out
