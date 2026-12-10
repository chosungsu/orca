"""Step 1-3: class-agnostic product detector trained on the synthetic train scenes only.

Model: torchvision Faster R-CNN with MobileNetV3-Large FPN, COCO-pretrained weights from the local
torch hub cache. The box predictor is replaced by a 2-way head (background / product).
Training data: cache/synth/train.json (3,000 scenes, built from the 608 train close-ups).
Selection data: cache/synth/select.json (300 scenes). The validation scenes are not read here.

Selection criterion (plan 1-3): recall@IoU0.5 >= 0.90 on the selection scenes.

  python -m orca.detect_train train --epochs 4 --out outputs/detect/frcnn_synth
  python -m orca.detect_train eval --ckpt outputs/detect/frcnn_synth/last.pt --out outputs/detect/frcnn_synth
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from orca.detect import average_precision

ROOT = Path(__file__).resolve().parent.parent
COCO_WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
FREEZE_BELOW = 9  # backbone blocks with index < 9 stay frozen (CPU budget)


class SceneDataset(Dataset):
    def __init__(self, split: str, train: bool):
        meta = json.load(open(ROOT / "cache/synth" / f"{split}.json", encoding="utf-8"))
        self.dir = ROOT / "cache/synth" / split
        self.images = meta["images"]
        self.boxes = {im["id"]: [] for im in self.images}
        for a in meta["annotations"]:
            x, y, w, h = a["bbox"]
            self.boxes[a["image_id"]].append([x, y, x + w, y + h])
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        im = Image.open(self.dir / info["file_name"]).convert("RGB")
        b = np.array(self.boxes[info["id"]], dtype=np.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
            w = im.width
            b = np.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], axis=1)
        t = TF.to_tensor(im)
        tgt = {"boxes": torch.from_numpy(b), "labels": torch.ones(len(b), dtype=torch.int64),
               "image_id": info["id"]}
        return t, tgt


def collate(batch):
    return tuple(zip(*batch))


def build_model(load_coco: bool = True):
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, num_classes=91,
                                          min_size=512, max_size=768, box_detections_per_img=100,
                                          box_score_thresh=0.01)
    if load_coco:
        sd = torch.load(COCO_WEIGHTS, map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith("roi_heads.box_predictor")}
        missing, _ = m.load_state_dict(sd, strict=False)
        assert all(k.startswith("roi_heads.box_predictor") for k in missing), missing
    m.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
    return m


def freeze_early(m):
    for name, p in m.backbone.body.named_parameters():
        idx = int(name.split(".")[0])
        p.requires_grad = idx >= FREEZE_BELOW


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    ds = SceneDataset("train", train=True)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate)
    m = build_model()
    freeze_early(m)
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    total = args.epochs * len(dl)
    warm = min(200, total // 10)

    def lr_at(it):
        if it < warm:
            return args.lr * (0.1 + 0.9 * it / warm)
        return args.lr * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))

    hist = open(out / "history.csv", "w", newline="", encoding="utf-8")
    wr = csv.writer(hist)
    wr.writerow(["epoch", "iter", "loss", "lr", "sec"])
    it = 0
    t0 = time.time()
    for ep in range(args.epochs):
        for imgs, tgts in dl:
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            losses = m(list(imgs), [{"boxes": t["boxes"], "labels": t["labels"]} for t in tgts])
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            it += 1
            if it % 20 == 0 or it == 1:
                wr.writerow([ep, it, f"{loss.item():.4f}", f"{lr_at(it):.6f}", f"{time.time() - t0:.0f}"])
                hist.flush()
                print(f"ep {ep} it {it}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        torch.save(m.state_dict(), out / "last.pt")
        print(f"epoch {ep} done -> {out / 'last.pt'}", flush=True)
    hist.close()


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(args.threads)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    m = build_model(load_coco=False)
    m.load_state_dict(torch.load(ROOT / args.ckpt, map_location="cpu"))
    m.eval()
    ds = SceneDataset("select", train=False)
    gts, preds, rows = {}, {}, []
    t0 = time.time()
    for i in range(len(ds)):
        img, tgt = ds[i]
        res = m([img])[0]
        key = tgt["image_id"]
        gts[key] = tgt["boxes"].numpy().reshape(-1, 4).astype(float)
        arr = torch.cat([res["boxes"], res["scores"][:, None]], dim=1).numpy().astype(float)
        preds[key] = arr
        for x1, y1, x2, y2, s in arr:
            rows.append({"image_id": key, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": s})
        if (i + 1) % 50 == 0:
            print(f"eval {i + 1}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)

    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "select_detections.csv", index=False)
    metrics = {"ckpt": args.ckpt, "n_images": len(ds), "by_score_thr": {}}
    for thr in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
        kept = {k: v[v[:, 4] >= thr] for k, v in preds.items()}
        ap = average_precision(kept, gts, iou_thr=0.5)
        metrics["by_score_thr"][str(thr)] = {"recall@0.5": ap["recall"], "precision@0.5": ap["precision"],
                                             "n_pred": ap["n_pred"], "n_tp": ap["n_tp"]}
    metrics["AP50"] = average_precision(preds, gts, iou_thr=0.5)["AP"]
    metrics["recall_at_0.3_IoU"] = average_precision(preds, gts, iou_thr=0.3)["recall"]
    json.dump(metrics, open(out / "select_metrics.json", "w", encoding="utf-8"), indent=2)
    for thr, v in metrics["by_score_thr"].items():
        print(f"thr {thr}: recall@0.5 {v['recall@0.5']:.3f}  precision@0.5 {v['precision@0.5']:.3f}  "
              f"pred {v['n_pred']}")
    print(f"AP50 {metrics['AP50']:.3f}  -> {out / 'select_metrics.json'}")


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=0.01)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--out", default="outputs/detect/frcnn_synth")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--threads", type=int, default=8)
    e.add_argument("--out", default="outputs/detect/frcnn_synth")
    args = p.parse_args(argv)
    if args.cmd == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
