"""End-to-end check: detector boxes -> DINOv2 identifier -> score threshold tau (rejection).

Each holdout fold checkpoint reports only its own scene half (the other half was used for its
selection), so the detections are split the same way: every validation scene is reported once.

  python -m orca.endtoend --detections outputs/detect/gdino_base_zeroshot/detections.csv \
      --checkpoints outputs/cpu/d/d_adapter/seed42/fold0/checkpoint.pt \
                    outputs/cpu/d/d_adapter/seed42/fold1/checkpoint.pt \
      --run-name gdino_base_nn1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from orca.config import DEFAULTS, resolve_path
from orca.data.augment import build_transform
from orca.data.coco import _crop, _downscale, load_coco, load_image, prepare_cache, ImageResolver
from orca.data.datasets import ImageDataset, augmented_dataset
from orca.detect import iou_matrix
from orca.engine import Evaluator, build_model, get_device, load_model_state, unwrap
from orca.features import _compute
from orca.retrieval import EmbeddingIndex

TAUS = [round(t, 2) for t in np.arange(0.0, 0.91, 0.05)]


def load_identifier(ckpt_path: str, device):
    ckpt = torch.load(resolve_path(ckpt_path), map_location="cpu", weights_only=False)
    old = ckpt["cfg"]
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in old.items() if k in DEFAULTS})
    # The checkpoint stores only the trainable head/adapter, not the frozen DINOv2 weights, so the
    # backbone must come from its pretrained weights (pretrained=False would be a random network).
    cfg["pretrained"] = True
    data = prepare_cache(cfg, verbose=False)
    if data["class_names"] != ckpt["class_names"]:
        raise ValueError("Checkpoint classes differ from the current annotation files")
    model, _ = build_model(cfg, len(data["class_names"]))
    load_model_state(model, ckpt["model"])
    model.to(device).eval()
    return cfg, data, model


def identifier_scores(cfg, data, model, device, paths: list[str], method: str = "nn1"):
    """Class scores (N, num_classes) for query crops, using the same DB as Evaluator.run."""
    m = unwrap(model)
    mean, std = m.backbone.mean, m.backbone.std
    db = augmented_dataset(data["train"], cfg["db_augs"], cfg["img_size"], mean, std,
                           cfg["downscale_range"], cfg["resize_mode"], cfg["db_scales"],
                           seed=cfg["seeds"][0] * 1000)
    # same embedding path as Evaluator.run (cached patch features when feature_cache is on)
    ev = Evaluator(data, cfg, device)
    db_emb, db_lab = ev._embed(model, db, "DB", None)
    index = EmbeddingIndex(db_emb, db_lab, len(data["class_names"]), cfg["center_features"])
    tf = build_transform("query", cfg["img_size"], mean, std, resize_mode=cfg["resize_mode"])
    # detection crops have no class labels, and the feature cache is keyed by labels, so compute
    # their features directly (same backbone -> embed_features path as the cached evaluation)
    f = _compute(m, ImageDataset(paths, np.zeros(len(paths), dtype=np.int64), tf), cfg, device,
                 m.needs_patches, "embed detections")
    with torch.no_grad():
        q_emb = m.embed_features({k: v.to(device) for k, v in f.items() if k != "label"})
    q_emb = q_emb.float().cpu().numpy()
    return index.scores(q_emb, method, cfg["search_k"])


def match_scene(det: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Greedy class-agnostic matching in descending detector score (as in average_precision).
    Returns, per detection, the index of its matched GT box or -1."""
    out = np.full(len(det), -1)
    if len(det) == 0 or len(gt) == 0:
        return out
    ious = iou_matrix(det[:, :4], gt)
    used = np.zeros(len(gt), bool)
    for i in np.argsort(-det[:, 4]):
        cand = np.where(used, -1.0, ious[i])
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            out[i] = j
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detections", default="outputs/detect/gdino_base_zeroshot/detections.csv")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--valid-dir", default="data/valid")
    p.add_argument("--valid-json", default="data/validation1_10_coco.json")
    p.add_argument("--method", default="nn1")
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-dir", default="outputs/endtoend")
    p.add_argument("--device", default="cpu")
    p.add_argument("--all-scenes", action="store_true",
                   help="final model (trained on all references, no holdout): report every validation scene")
    args = p.parse_args(argv)

    dets_all = pd.read_csv(resolve_path(args.detections))
    coco = load_coco(resolve_path(args.valid_json))
    images = {im["id"]: im for im in coco["images"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    resolver = ImageResolver(resolve_path(args.valid_dir))
    out_dir = resolve_path(args.output_dir) / args.run_name
    crop_dir = out_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    rows, gt_rows, per_fold = [], [], []
    for ckpt_path in args.checkpoints:
        fold_dir = resolve_path(ckpt_path).parent
        if args.all_scenes:
            scenes = {info["file_name"] for info in images.values()}
        else:
            scenes = set(pd.read_csv(fold_dir / "predictions_nn1.csv", encoding="utf-8")["src_file"])
        cfg, data, model = load_identifier(ckpt_path, get_device({"device": args.device}))
        device = get_device({"device": args.device})

        crop_paths, meta = [], []
        for img_id, info in sorted(images.items()):
            if info["file_name"] not in scenes:
                continue
            d = dets_all[dets_all["file_name"] == info["file_name"]].reset_index(drop=True)
            gts = anns_by_img.get(img_id, [])
            gt_boxes = np.array([[g["bbox"][0], g["bbox"][1], g["bbox"][0] + g["bbox"][2],
                                  g["bbox"][1] + g["bbox"][3]] for g in gts], dtype=float).reshape(-1, 4)
            gt_labels = np.array([g["category_id"] - 1 for g in gts], dtype=int)
            gt_rows.append((info["file_name"], gt_boxes, gt_labels))
            if len(d) == 0:
                continue
            src, _ = resolver(info["file_name"])
            im = load_image(src)
            det_arr = d[["x1", "y1", "x2", "y2", "score"]].to_numpy(dtype=float)
            det_gt = match_scene(det_arr, gt_boxes)
            for i, (x1, y1, x2, y2, s) in enumerate(det_arr):
                out = crop_dir / f"{info['file_name'][:-4]}_{i:03d}.jpg"
                _downscale(_crop(im, x1, y1, x2, y2), cfg["cache_max_side"]).save(out, quality=95)
                crop_paths.append(str(out))
                meta.append({"file_name": info["file_name"], "det_idx": i, "det_score": s,
                             "gt_idx": int(det_gt[i]),
                             "gt_label": int(gt_labels[det_gt[i]]) if det_gt[i] >= 0 else -1})

        scores = identifier_scores(cfg, data, model, device, crop_paths, args.method)
        pred = scores.argmax(1)
        conf = scores.max(1)
        for k, mrow in enumerate(meta):
            mrow.update({"fold": Path(ckpt_path).parent.name, "pred": int(pred[k]),
                         "id_score": float(conf[k]),
                         "correct": bool(mrow["gt_idx"] >= 0 and pred[k] == mrow["gt_label"])})
        rows.extend(meta)
        per_fold.append({"checkpoint": ckpt_path, "n_scenes": len(scenes), "n_dets": len(meta)})
        print(f"{ckpt_path}: {len(scenes)} scenes, {len(meta)} detections", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "detections_identified.csv", index=False, encoding="utf-8")
    n_gt = sum(len(g[1]) for g in gt_rows)
    summary = {"n_gt": n_gt, "n_detections": int(len(df)), "folds": per_fold, "sweep": []}
    # GT boxes matched by some detection (class-agnostic, IoU>=0.5), before any identification
    loc = df[df["gt_idx"] >= 0].groupby(["file_name", "gt_idx"]).ngroups
    summary["localization_recall"] = loc / n_gt
    # identification of localized GT boxes at tau=0 (no rejection)
    matched = df[df["gt_idx"] >= 0]
    summary["id_acc_given_localized"] = float(matched["correct"].mean()) if len(matched) else 0.0
    for tau in TAUS:
        kept = df[df["id_score"] >= tau]
        # a GT box counts only if its matched detection survives tau and is identified correctly
        ok = kept[(kept["gt_idx"] >= 0) & kept["correct"]]
        e2e = ok.groupby(["file_name", "gt_idx"]).ngroups / n_gt
        summary["sweep"].append({
            "tau": tau,
            "end_to_end_acc": e2e,
            "kept_dets": int(len(kept)),
            "kept_correct_dets": int(kept["correct"].sum()) if len(kept) else 0,
            "kept_precision": float(kept["correct"].mean()) if len(kept) else 0.0,
        })
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"GT {n_gt}, detections {len(df)}, localization recall {summary['localization_recall']:.4f}, "
          f"id acc (localized, no tau) {summary['id_acc_given_localized']:.4f}")
    for r in summary["sweep"]:
        print(f"tau {r['tau']:.2f}: end-to-end {r['end_to_end_acc']:.4f}  kept {r['kept_dets']}  "
              f"kept precision {r['kept_precision']:.4f}")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
