"""Step 1-5: box refinement for the class-agnostic detector, measured on the synthetic selection scenes.

Two steps:
  1. maps:   run InSPyReNet (transparent-background, base) on each selection scene -> cache/select_maps/<id>.png
  2. refine: for each detector box (score >= 0.1), tighten it to the bounding box of the saliency
             map inside the box, if that keeps at least MIN_FILL of the box area. Otherwise keep the box.

Metric: mean IoU of one-to-one matched boxes (IoU >= 0.5), plus recall/precision at 0.5, before and after.
Rule (plan 1-5): adopt refinement only if the mean matched IoU rises by at least 0.03.

Caveat: synthetic ground-truth boxes are the tight box of the same kind of mask (scripts/make_synth_scenes.py
uses cache/masks_inspy), so mask-based refinement is favoured on this set. The real validation boxes are not
built that way, so this gain is an upper bound and is re-checked in step 1-7.

  python -m orca.box_refine maps
  python -m orca.box_refine refine
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from orca.detect import average_precision, iou_matrix

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "cache/select_maps"
OUT = ROOT / "outputs/detect/frcnn_synth/refine"
SCORE_THR = 0.1
MIN_FILL = 0.5      # the refined box must keep at least this share of the detector box as foreground
MAP_THR = 128       # saliency threshold on the 0-255 map
TARGET_GAIN = 0.03


def make_maps():
    from transparent_background import Remover

    MAPS.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(ROOT / "cache/synth/select.json", encoding="utf-8"))
    remover = Remover(mode="base")
    for i, info in enumerate(meta["images"]):
        img = Image.open(ROOT / "cache/synth/select" / info["file_name"]).convert("RGB")
        m = remover.process(img, type="map").convert("L")
        m.save(MAPS / f"{info['id']}.png")
        if (i + 1) % 50 == 0:
            print(f"maps {i + 1}/{len(meta['images'])}", flush=True)
    print("maps done")


def tighten(box, smap):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(smap.shape[1], x2), min(smap.shape[0], y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return box
    sub = smap[y1:y2, x1:x2] >= MAP_THR
    ys, xs = np.nonzero(sub)
    if len(xs) == 0:
        return box
    fill = len(xs) / float((x2 - x1) * (y2 - y1))
    if fill < MIN_FILL:
        return box
    return [x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1]


def matched_ious(preds: dict, gts: dict):
    ious = []
    for k, P in preds.items():
        G = gts.get(k, np.zeros((0, 4)))
        if len(P) == 0 or len(G) == 0:
            continue
        M = iou_matrix(P[:, :4], G)
        pairs = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0]
        pu, gu = set(), set()
        for i, j in pairs:
            if M[i, j] < 0.5:
                break
            if i in pu or j in gu:
                continue
            pu.add(i)
            gu.add(j)
            ious.append(M[i, j])
    return ious


def refine_run():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(ROOT / "cache/synth/select.json", encoding="utf-8"))
    gts = {im["id"]: [] for im in meta["images"]}
    for a in meta["annotations"]:
        x, y, w, h = a["bbox"]
        gts[a["image_id"]].append([x, y, x + w, y + h])
    gts = {k: np.array(v, float).reshape(-1, 4) for k, v in gts.items()}

    det = pd.read_csv(ROOT / "outputs/detect/frcnn_synth/select_detections.csv")
    det = det[det.score >= SCORE_THR]
    base, refined = {}, {}
    n_changed, n_total = 0, 0
    for k, g in det.groupby("image_id"):
        arr = g[["x1", "y1", "x2", "y2", "score"]].to_numpy(float)
        base[k] = arr
        smap = np.asarray(Image.open(MAPS / f"{k}.png").convert("L"), dtype=np.uint8)
        new = arr.copy()
        for r in range(len(arr)):
            nb = tighten(arr[r, :4], smap)
            n_total += 1
            if list(nb) != list(arr[r, :4]):
                n_changed += 1
            new[r, :4] = nb
        refined[k] = new

    ib = matched_ious(base, gts)
    ir = matched_ious(refined, gts)
    res = {"score_thr": SCORE_THR, "min_fill": MIN_FILL, "map_thr": MAP_THR,
           "boxes": n_total, "boxes_changed": n_changed,
           "matched_mean_iou_base": float(np.mean(ib)), "matched_mean_iou_refined": float(np.mean(ir)),
           "matched_n": len(ib)}
    res["gain"] = res["matched_mean_iou_refined"] - res["matched_mean_iou_base"]
    for name, preds in (("base", base), ("refined", refined)):
        ap = average_precision(preds, gts, iou_thr=0.5)
        res[f"{name}_recall@0.5"] = ap["recall"]
        res[f"{name}_precision@0.5"] = ap["precision"]
    res["adopt_refinement"] = bool(res["gain"] >= TARGET_GAIN)
    json.dump(res, open(OUT / "refine_metrics.json", "w", encoding="utf-8"), indent=2)
    for key, v in res.items():
        print(f"{key}: {v}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["maps", "refine"])
    args = p.parse_args(argv)
    if args.cmd == "maps":
        make_maps()
    else:
        refine_run()


if __name__ == "__main__":
    main()
