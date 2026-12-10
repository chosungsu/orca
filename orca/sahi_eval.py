"""Step 1-4: decide whether SAHI-style tiled inference helps the class-agnostic detector.

Compares, on the synthetic selection scenes only (cache/synth/select.json):
  full    : the detector on the whole 1024x768 scene (already saved by orca.detect_train eval)
  tiles   : the detector on overlapping 512x512 tiles (stride 256), boxes shifted back to scene coords
  merged  : full + tiles, class-agnostic NMS (IoU 0.5)

Rule (plan 1-4, selection recall): adopt tiling only if merged recall@0.5 beats full recall@0.5 by at
least 0.005 at the working score threshold 0.1 without lowering precision by more than 0.02.

  python -m orca.sahi_eval --ckpt outputs/detect/frcnn_synth/last.pt --out outputs/detect/frcnn_synth/sahi
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from orca.detect import average_precision, greedy_nms
from orca.detect_train import ROOT, build_model

TILE = 512
STRIDE = 256
NMS_IOU = 0.5
THRS = (0.05, 0.1, 0.3)


def tile_origins(w: int, h: int):
    xs = list(range(0, max(1, w - TILE) + 1, STRIDE))
    ys = list(range(0, max(1, h - TILE) + 1, STRIDE))
    if xs[-1] + TILE < w:
        xs.append(w - TILE)
    if ys[-1] + TILE < h:
        ys.append(h - TILE)
    return [(x, y) for y in ys for x in xs]


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    m = build_model(load_coco=False)
    m.load_state_dict(torch.load(ROOT / args.ckpt, map_location="cpu"))
    m.eval()

    meta = json.load(open(ROOT / "cache/synth/select.json", encoding="utf-8"))
    gts = {im["id"]: [] for im in meta["images"]}
    for a in meta["annotations"]:
        x, y, w, h = a["bbox"]
        gts[a["image_id"]].append([x, y, x + w, y + h])
    gts = {k: np.array(v, float).reshape(-1, 4) for k, v in gts.items()}

    full = pd.read_csv(ROOT / args.full_csv)
    full_preds = {k: g[["x1", "y1", "x2", "y2", "score"]].to_numpy(float)
                  for k, g in full.groupby("image_id")}

    tile_preds, rows = {}, []
    t0 = time.time()
    for i, info in enumerate(meta["images"]):
        img = Image.open(ROOT / "cache/synth" / "select" / info["file_name"]).convert("RGB")
        W, H = img.size
        parts = []
        for x0, y0 in tile_origins(W, H):
            crop = img.crop((x0, y0, x0 + TILE, y0 + TILE))
            res = m([TF.to_tensor(crop)])[0]
            b = res["boxes"].numpy().astype(float)
            s = res["scores"].numpy().astype(float)
            if len(b):
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
                parts.append(np.concatenate([b, s[:, None]], axis=1))
        arr = np.concatenate(parts, axis=0) if parts else np.zeros((0, 5))
        tile_preds[info["id"]] = greedy_nms(arr, NMS_IOU, max_det=1000)
        for x1, y1, x2, y2, s in tile_preds[info["id"]]:
            rows.append({"image_id": info["id"], "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": s})
        if (i + 1) % 50 == 0:
            print(f"tiles {i + 1}/{len(meta['images'])} ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(out / "tile_detections.csv", index=False)

    merged = {}
    for k in gts:
        f = full_preds.get(k, np.zeros((0, 5)))
        t = tile_preds.get(k, np.zeros((0, 5)))
        merged[k] = greedy_nms(np.concatenate([f, t], axis=0), NMS_IOU, max_det=1000)

    result = {"tile": TILE, "stride": STRIDE, "nms_iou": NMS_IOU, "n_images": len(gts), "modes": {}}
    for name, preds in (("full", full_preds), ("tiles", tile_preds), ("merged", merged)):
        result["modes"][name] = {}
        for thr in THRS:
            kept = {k: v[v[:, 4] >= thr] for k, v in preds.items()}
            ap = average_precision(kept, gts, iou_thr=0.5)
            result["modes"][name][str(thr)] = {"recall@0.5": ap["recall"], "precision@0.5": ap["precision"],
                                               "n_pred": ap["n_pred"]}
        result["modes"][name]["AP50"] = average_precision(preds, gts, iou_thr=0.5)["AP"]

    base = result["modes"]["full"]["0.1"]
    mer = result["modes"]["merged"]["0.1"]
    d_rec = mer["recall@0.5"] - base["recall@0.5"]
    d_prec = mer["precision@0.5"] - base["precision@0.5"]
    adopt = d_rec >= 0.005 and d_prec >= -0.02
    result["decision"] = {"threshold": 0.1, "delta_recall": d_rec, "delta_precision": d_prec,
                          "adopt_sahi": bool(adopt)}
    json.dump(result, open(out / "sahi_metrics.json", "w", encoding="utf-8"), indent=2)
    for name in ("full", "tiles", "merged"):
        v = result["modes"][name]["0.1"]
        print(f"{name:7s} thr0.1 recall {v['recall@0.5']:.4f}  precision {v['precision@0.5']:.4f}  pred {v['n_pred']}")
    print(f"decision: adopt_sahi={adopt}  d_recall={d_rec:+.4f}  d_precision={d_prec:+.4f}")
    print(f"saved -> {out / 'sahi_metrics.json'}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="outputs/detect/frcnn_synth/last.pt")
    p.add_argument("--full-csv", default="outputs/detect/frcnn_synth/select_detections.csv")
    p.add_argument("--out", default="outputs/detect/frcnn_synth/sahi")
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
