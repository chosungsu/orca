"""Run the class-agnostic detector on the validation scenes and report detection metrics.

  python -m orca.detect_eval --model google/owlv2-base-patch16-ensemble --score-thr 0.1

Writes outputs/detect/<run>/metrics.json and detections.csv. Detection ignores class labels.
Main metric: AP50 (IoU 0.5). Recall and precision are reported at the given score threshold.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from orca.config import resolve_path
from orca.data.coco import ImageResolver, load_coco, load_image
from orca.detect import GroundingDINODetector, OWLv2Detector, OWLViTDetector, average_precision


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", default="owlv2", choices=["owlv2", "owlvit", "groundingdino"])
    p.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    p.add_argument("--query", default="product")
    p.add_argument("--score-thr", type=float, default=0.1)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--max-det", type=int, default=100)
    p.add_argument("--valid-dir", default="data/valid")
    p.add_argument("--valid-json", default="data/validation1_10_coco.json")
    p.add_argument("--run-name", default="owlv2_zeroshot")
    p.add_argument("--output-dir", default="outputs/detect")
    p.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    coco = load_coco(resolve_path(args.valid_json))
    images = sorted(coco["images"], key=lambda im: im["id"])
    if args.limit:
        images = images[: args.limit]
    keep_ids = {im["id"] for im in images}
    gts = {im["id"]: [] for im in images}
    for a in coco["annotations"]:
        if a["image_id"] in keep_ids:
            x, y, w, h = a["bbox"]
            gts[a["image_id"]].append([x, y, x + w, y + h])
    gts = {k: np.array(v, dtype=float).reshape(-1, 4) for k, v in gts.items()}

    resolver = ImageResolver(resolve_path(args.valid_dir))
    cls = {"owlv2": OWLv2Detector, "owlvit": OWLViTDetector, "groundingdino": GroundingDINODetector}[args.detector]
    det = cls(args.model, args.device, args.query, args.score_thr, args.nms_iou, args.max_det)

    preds, rows = {}, []
    t0 = time.time()
    for im_info in images:
        path, _ = resolver(im_info["file_name"])
        if path is None:
            raise FileNotFoundError(f"Missing image for {im_info['file_name']}")
        img = load_image(path)
        arr = det(img)
        preds[im_info["id"]] = arr
        for x1, y1, x2, y2, s in arr:
            rows.append({"image_id": im_info["id"], "file_name": im_info["file_name"],
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": s})
        print(f"{im_info['file_name']}: {len(arr)} boxes, {len(gts[im_info['id']])} GT "
              f"({time.time() - t0:.0f}s)", flush=True)

    out_dir = resolve_path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "detections.csv", index=False, encoding="utf-8")

    metrics = {"config": vars(args), "n_images": len(images)}
    for thr in (0.5, 0.3):
        metrics[f"iou_{thr}"] = average_precision(preds, gts, iou_thr=thr)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    m = metrics["iou_0.5"]
    print(f"AP50 {m['AP']:.4f}  recall {m['recall']:.4f}  precision {m['precision']:.4f}  "
          f"(GT {m['n_gt']}, pred {m['n_pred']}, TP {m['n_tp']})")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
