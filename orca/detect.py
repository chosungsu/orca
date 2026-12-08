"""Class-agnostic product detection and detection metrics (IoU-based, COCO-style AP).

Step 0 of the detector plan: a zero-shot open-vocabulary detector (OWLv2) with the single text
query "product" finds product boxes without any training. Its boxes are then matched to the
ground-truth boxes of the validation scenes. Detection never sees class labels, so the result
measures only "where are the products", not "which product is it".

  python -m orca.detect_eval --model google/owlv2-base-patch16-ensemble --score-thr 0.1
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in xyxy format -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class OWLv2Detector:
    """Zero-shot OWLv2. Returns (N, 5) rows of x1, y1, x2, y2, score in original pixels."""

    def __init__(self, model_id: str, device: str, query: str = "product",
                 score_thr: float = 0.1, nms_iou: float = 0.5, max_det: int = 100):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = device
        self.query = query
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def __call__(self, im: Image.Image) -> np.ndarray:
        w, h = im.size
        side = max(w, h)  # OWLv2 pads the image to a square (bottom/right) before predicting
        inputs = self.processor(text=[[self.query]], images=im, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        scores = out.logits[0, :, 0].sigmoid()
        cx, cy, bw, bh = out.pred_boxes[0].unbind(-1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1) * side
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)

        keep = scores >= self.score_thr
        arr = torch.cat([boxes[keep], scores[keep][:, None]], dim=1).cpu().numpy()
        return greedy_nms(arr, self.nms_iou, self.max_det)


class OWLViTDetector:
    """Zero-shot OWL-ViT v1 (google/owlvit-*, 2022). The image is resized (squashed) to a square
    without padding, so predicted boxes are normalized to the original image size."""

    def __init__(self, model_id: str, device: str, query: str = "product",
                 score_thr: float = 0.1, nms_iou: float = 0.5, max_det: int = 100):
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        self.device = device
        self.query = query
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.processor = OwlViTProcessor.from_pretrained(model_id)
        self.model = OwlViTForObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def __call__(self, im: Image.Image) -> np.ndarray:
        w, h = im.size
        inputs = self.processor(text=[[self.query]], images=im, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        scores = out.logits[0, :, 0].sigmoid()
        cx, cy, bw, bh = out.pred_boxes[0].unbind(-1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
        boxes = boxes * torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)

        keep = scores >= self.score_thr
        arr = torch.cat([boxes[keep], scores[keep][:, None]], dim=1).cpu().numpy()
        return greedy_nms(arr, self.nms_iou, self.max_det)


class GroundingDINODetector:
    """Zero-shot Grounding DINO (open weights, e.g. IDEA-Research/grounding-dino-base).
    Same output format as OWLv2Detector. Score = max over text tokens of the sigmoid logit."""

    def __init__(self, model_id: str, device: str, query: str = "product",
                 score_thr: float = 0.1, nms_iou: float = 0.5, max_det: int = 100):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.text = query if query.endswith(".") else query + "."  # Grounding DINO expects "word." prompts
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def __call__(self, im: Image.Image) -> np.ndarray:
        w, h = im.size
        inputs = self.processor(images=im, text=self.text, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        scores = out.logits[0].sigmoid().max(dim=-1).values          # (Q,)
        cx, cy, bw, bh = out.pred_boxes[0].unbind(-1)                # normalized, no padding
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
        boxes = boxes * torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)

        keep = scores >= self.score_thr
        arr = torch.cat([boxes[keep], scores[keep][:, None]], dim=1).cpu().numpy()
        return greedy_nms(arr, self.nms_iou, self.max_det)


def greedy_nms(arr: np.ndarray, iou_thr: float, max_det: int) -> np.ndarray:
    """Class-agnostic NMS on (N, 5) rows x1,y1,x2,y2,score. numpy version, so it does not depend on
    torchvision's compiled ops (not available in this Windows CPU install)."""
    if len(arr) == 0:
        return arr.reshape(0, 5)
    order = np.argsort(-arr[:, 4])
    arr = arr[order]
    kept = []
    suppressed = np.zeros(len(arr), bool)
    ious = iou_matrix(arr[:, :4], arr[:, :4])
    for i in range(len(arr)):
        if suppressed[i]:
            continue
        kept.append(i)
        if len(kept) >= max_det:
            break
        suppressed |= ious[i] > iou_thr
        suppressed[i] = True
    return arr[kept]


def average_precision(preds: dict, gts: dict, iou_thr: float = 0.5) -> dict:
    """Class-agnostic detection AP over a dataset (COCO-style 101-point interpolation).

    preds: {image_key: (N, 5) array of x1,y1,x2,y2,score}
    gts:   {image_key: (M, 4) array of x1,y1,x2,y2}
    Greedy matching per image in descending score order; each GT box matches at most once.
    """
    n_gt = sum(len(g) for g in gts.values())
    rows = [(float(p[4]), key, p[:4]) for key, arr in preds.items() for p in arr]
    rows.sort(key=lambda r: -r[0])

    matched = {key: np.zeros(len(g), bool) for key, g in gts.items()}
    tp = np.zeros(len(rows))
    for i, (_, key, box) in enumerate(rows):
        g = gts.get(key, np.zeros((0, 4)))
        if len(g) == 0:
            continue
        ious = iou_matrix(box[None], g)[0]
        ious[matched[key]] = -1.0
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr:
            matched[key][j] = True
            tp[i] = 1.0

    if len(rows) == 0 or n_gt == 0:
        return {"AP": 0.0, "recall": 0.0, "precision": 0.0, "n_gt": n_gt, "n_pred": len(rows), "n_tp": 0}
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    # make precision monotonically non-increasing (interpolation), then sample 101 recall levels
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    levels = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, levels, side="left")
    sampled = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return {
        "AP": float(sampled.mean()),
        "recall": float(recall[-1]),          # recall over all predictions kept after thresholding
        "precision": float(cum_tp[-1] / len(rows)),
        "n_gt": int(n_gt),
        "n_pred": int(len(rows)),
        "n_tp": int(cum_tp[-1]),
    }
