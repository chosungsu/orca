"""Step 1-6: product-vs-background judge on detector boxes.

A binary classifier on frozen DINOv2 ViT-S/14 CLS features of each box crop, trained only on the
synthetic TRAIN scenes (cache/synth/train.json):
  positives: ground-truth product boxes
  negatives: random boxes that overlap no product box (IoU < 0.05)
Logistic regression (sklearn), probability threshold fixed at 0.5 before looking at selection scenes.

Applied to the step 1-3 detector boxes (score >= 0.1) on the synthetic selection scenes.
Rule (plan 1-6): precision on selection >= 0.6 after the judge.

  python -m orca.judge train
  python -m orca.judge apply
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from orca.detect import average_precision, iou_matrix
from orca.models.backbones import build_backbone

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/detect/frcnn_synth/judge"
FEAT = ROOT / "cache/judge"
N_POS, N_NEG = 4000, 4000
PROB_THR = 0.5
SCORE_THR = 0.1
SEED = 0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_tensor(im: Image.Image, box) -> torch.Tensor:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(im.width, max(x2, x1 + 2)), min(im.height, max(y2, y1 + 2))
    c = im.crop((x1, y1, x2, y2))
    s = 224 / max(c.width, c.height)
    c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (224, 224), (128, 128, 128))  # pad, keep aspect ratio
    canvas.paste(c, ((224 - c.width) // 2, (224 - c.height) // 2))
    arr = (np.asarray(canvas, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


@torch.no_grad()
def embed(backbone, tensors, batch=32):
    feats = []
    for i in range(0, len(tensors), batch):
        x = torch.stack(tensors[i:i + batch])
        feats.append(backbone.features(x)["cls"].numpy())
    return np.concatenate(feats, axis=0)


def train_split_samples(rng: random.Random):
    meta = json.load(open(ROOT / "cache/synth/train.json", encoding="utf-8"))
    imgs = {im["id"]: im for im in meta["images"]}
    gts = {}
    for a in meta["annotations"]:
        x, y, w, h = a["bbox"]
        gts.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    items = []
    pos_pool = [(k, b) for k, v in gts.items() for b in v]
    for k, b in rng.sample(pos_pool, N_POS):
        items.append((imgs[k]["file_name"], b, 1))
    neg = 0
    while neg < N_NEG:
        k = rng.choice(list(gts))
        W, H = 1024, 768
        h = rng.randint(24, 230)
        w = rng.randint(24, 230)
        x1 = rng.randint(0, W - w)
        y1 = rng.randint(0, H - h)
        b = np.array([[x1, y1, x1 + w, y1 + h]], float)
        g = np.array(gts[k], float)
        if iou_matrix(b, g).max() >= 0.05:
            continue
        items.append((imgs[k]["file_name"], [x1, y1, x1 + w, y1 + h], 0))
        neg += 1
    return items


def train_judge():
    FEAT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    items = train_split_samples(rng)
    bb = build_backbone("dinov2_vits14", pretrained=True)
    cache = {}
    tensors, labels = [], []
    for fname, box, y in items:
        if fname not in cache:
            cache[fname] = Image.open(ROOT / "cache/synth/train" / fname).convert("RGB")
        tensors.append(crop_tensor(cache[fname], box))
        labels.append(y)
        if len(cache) > 32:
            cache.pop(next(iter(cache)))
    X = embed(bb, tensors)
    y = np.array(labels)
    np.savez(FEAT / "train_feats.npz", X=X, y=y)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
    clf.fit(X, y)
    p = clf.predict_proba(X)[:, 1]
    res = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
           "train_auc": float(roc_auc_score(y, p)), "train_acc_at_0.5": float(((p >= PROB_THR) == y).mean())}
    import pickle
    pickle.dump(clf, open(FEAT / "judge_lr.pkl", "wb"))
    json.dump(res, open(OUT / "train_metrics.json", "w"), indent=2)
    print(res)


def apply_judge():
    import pickle
    clf = pickle.load(open(FEAT / "judge_lr.pkl", "rb"))
    bb = build_backbone("dinov2_vits14", pretrained=True)
    meta = json.load(open(ROOT / "cache/synth/select.json", encoding="utf-8"))
    imgs = {im["id"]: im for im in meta["images"]}
    gts = {im["id"]: [] for im in meta["images"]}
    for a in meta["annotations"]:
        x, y, w, h = a["bbox"]
        gts[a["image_id"]].append([x, y, x + w, y + h])
    gts = {k: np.array(v, float).reshape(-1, 4) for k, v in gts.items()}

    det = pd.read_csv(ROOT / "outputs/detect/frcnn_synth/select_detections.csv")
    det = det[det.score >= SCORE_THR]
    base, kept_preds = {}, {}
    tensors, keys = [], []
    cache = {}
    for k, g in det.groupby("image_id"):
        arr = g[["x1", "y1", "x2", "y2", "score"]].to_numpy(float)
        base[k] = arr
        if k not in cache:
            cache[k] = Image.open(ROOT / "cache/synth/select" / imgs[k]["file_name"]).convert("RGB")
        for r in range(len(arr)):
            tensors.append(crop_tensor(cache[k], arr[r, :4]))
            keys.append((k, r))
        if len(cache) > 32:
            cache.pop(next(iter(cache)))
    Xs = embed(bb, tensors)
    P = clf.predict_proba(Xs)[:, 1]
    per = {k: [] for k in base}
    for (k, r), p in zip(keys, P):
        per[k].append((r, p))
    for k, arr in base.items():
        keep = [r for r, p in per[k] if p >= PROB_THR]
        kept_preds[k] = arr[keep] if keep else np.zeros((0, 5))

    res = {"prob_thr": PROB_THR, "score_thr": SCORE_THR, "boxes_before": int(sum(len(v) for v in base.values())),
           "boxes_after": int(sum(len(v) for v in kept_preds.values()))}
    for name, preds in (("before", base), ("after", kept_preds)):
        ap = average_precision(preds, gts, iou_thr=0.5)
        res[f"{name}_recall@0.5"] = ap["recall"]
        res[f"{name}_precision@0.5"] = ap["precision"]
        res[f"{name}_n_pred"] = ap["n_pred"]
    res["adopt_judge"] = bool(res["after_precision@0.5"] >= 0.6)
    json.dump(res, open(OUT / "select_metrics.json", "w"), indent=2)
    for key, v in res.items():
        print(f"{key}: {v}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "apply"])
    args = p.parse_args(argv)
    torch.set_num_threads(8)
    train_judge() if args.cmd == "train" else apply_judge()


if __name__ == "__main__":
    main()
