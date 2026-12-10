"""Step 1-7: cumulative test on the 40 validation scenes (180 ground-truth boxes). FIRST and ONLY use of
the validation scenes. All thresholds and modes were fixed in steps 1-1 to 1-6 on synthetic data.

Cumulative table (class-agnostic, IoU 0.5 unless stated):
  full      : Faster R-CNN (step 1-3)
  +sahi     : full + tiles merged (step 1-4 mode; not adopted there)
  +refine   : full with mask-tightened boxes (step 1-5; not adopted there)
  +judge    : full filtered by the DINOv2 judge (step 1-6)
  pipeline  : the adopted configuration = full + judge (SAHI and refinement were not adopted)

Criteria (plan 1-7): pipeline recall@0.5 >= 0.80 and precision@0.5 >= 0.30 (score threshold 0.1).

  python -m orca.val_test
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from orca.config import resolve_path  # noqa: F401  (kept for path conventions)
from orca.data.coco import ImageResolver
from orca.detect import average_precision, greedy_nms
from orca.detect_train import ROOT, build_model
from orca.judge import crop_tensor, embed, PROB_THR
from orca.models.backbones import build_backbone
from orca.sahi_eval import tile_origins, TILE, NMS_IOU
from orca.box_refine import tighten

VALID_DIR = Path("D:/Downloads/VISION-plj/cj-competition-be/dataset/prev/valid")
VALID_JSON = ROOT / "data/validation1_10_coco.json"
CKPT = ROOT / "outputs/detect/frcnn_synth/last.pt"
JUDGE = ROOT / "cache/judge/judge_lr.pkl"
OUT = ROOT / "outputs/val_test"
SCORE_THR = 0.1


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    coco = json.load(open(VALID_JSON, encoding="utf-8"))
    images = sorted(coco["images"], key=lambda im: im["id"])
    gts = {im["id"]: [] for im in images}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gts[a["image_id"]].append([x, y, x + w, y + h])
    gts = {k: np.array(v, float).reshape(-1, 4) for k, v in gts.items()}
    resolver = ImageResolver(VALID_DIR)

    m = build_model(load_coco=False)
    m.load_state_dict(torch.load(CKPT, map_location="cpu"))
    m.eval()
    bb = build_backbone("dinov2_vits14", pretrained=True)
    clf = pickle.load(open(JUDGE, "rb"))
    from orca.box_refine import MAP_THR  # noqa: F401
    from transparent_background import Remover
    remover = Remover(mode="base")

    full, tiles, refine, judge_in = {}, {}, {}, {}
    cache_dict = {}
    with torch.no_grad():
        for info in images:
            path, _ = resolver(info["file_name"])
            img = Image.open(path).convert("RGB")
            W, H = img.size
            res = m([TF.to_tensor(img)])[0]
            f = torch.cat([res["boxes"], res["scores"][:, None]], dim=1).numpy().astype(float)
            full[info["id"]] = f
            parts = []
            for x0, y0 in tile_origins(W, H):
                crop = img.crop((x0, y0, x0 + TILE, y0 + TILE))
                r = m([TF.to_tensor(crop)])[0]
                b = r["boxes"].numpy().astype(float)
                s = r["scores"].numpy().astype(float)
                if len(b):
                    b[:, [0, 2]] += x0
                    b[:, [1, 3]] += y0
                    parts.append(np.concatenate([b, s[:, None]], axis=1))
            t = np.concatenate(parts, 0) if parts else np.zeros((0, 5))
            tiles[info["id"]] = greedy_nms(t, NMS_IOU, max_det=1000)
            # saliency map for mask-tightened boxes
            sm = remover.process(img, type="map").convert("L")
            smap = np.asarray(sm, dtype=np.uint8)
            base = f[f[:, 4] >= SCORE_THR]
            new = base.copy()
            for rr in range(len(base)):
                new[rr, :4] = tighten(base[rr, :4], smap)
            refine[info["id"]] = new
            judge_in[info["id"]] = (img, base)
            print(f"{info['file_name']}: full {len(f)} tiles {len(tiles[info['id']])}", flush=True)

    # judge on the base boxes (score >= 0.1)
    judged = {}
    with torch.no_grad():
        for k, (img, base) in judge_in.items():
            if len(base) == 0:
                judged[k] = base
                continue
            ts = [crop_tensor(img, base[r, :4]) for r in range(len(base))]
            X = embed(bb, ts)
            p = clf.predict_proba(X)[:, 1]
            judged[k] = base[p >= PROB_THR]

    merged = {}
    for k in full:
        merged[k] = greedy_nms(np.concatenate([full[k][full[k][:, 4] >= SCORE_THR], tiles[k]], 0), NMS_IOU, 1000)

    def thr(d, t=SCORE_THR):
        return {k: v[v[:, 4] >= t] if len(v) else v for k, v in d.items()}

    modes = {"full": full, "+sahi": merged, "+refine": refine, "+judge": judged, "pipeline": judged}
    result = {"n_images": len(images), "n_gt": int(sum(len(v) for v in gts.values())), "score_thr": SCORE_THR,
              "modes": {}}
    for name, preds in modes.items():
        p = thr(preds)
        ap50 = average_precision(p, gts, iou_thr=0.5)
        ap75 = average_precision(p, gts, iou_thr=0.75)
        result["modes"][name] = {"recall@0.5": ap50["recall"], "precision@0.5": ap50["precision"],
                                 "n_pred": ap50["n_pred"], "n_tp": ap50["n_tp"],
                                 "AP50": ap50["AP"], "AP75": ap75["AP"]}
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in result["modes"][name].items()})
    pl = result["modes"]["pipeline"]
    result["criteria"] = {"recall_ge_0.80": pl["recall@0.5"] >= 0.80, "precision_ge_0.30": pl["precision@0.5"] >= 0.30}
    json.dump(result, open(OUT / "val_metrics.json", "w", encoding="utf-8"), indent=2)
    print(result["criteria"])
    print(f"saved -> {OUT / 'val_metrics.json'}")


if __name__ == "__main__":
    main()
