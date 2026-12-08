"""Evaluation metrics (plan: 지표, E3).

Top-1 / Top-5 per query, class-mean Top-1 (classes present among the queries),
Top-1 by box size bin (sqrt of GT box area, original px) and by train-shot bin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bin_labels(edges):
    labels = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        labels.append(f"{lo}-{hi - 1}" if hi is not None else f"{lo}+")
    return labels


def _binned(values, correct, edges):
    out = {}
    names = _bin_labels(edges)
    idx = np.digitize(values, edges[1:], right=False)
    for b, name in enumerate(names):
        mask = idx == b
        out[name] = {"n": int(mask.sum()),
                     "top1": float(correct[mask].mean()) if mask.any() else None}
    return out


def evaluate_scores(scores: np.ndarray, queries: pd.DataFrame, size_bins, shot_bins,
                    class_names=None):
    labels = queries["label"].to_numpy()
    order = np.argsort(-scores, axis=1)
    pred = order[:, 0]
    top1 = pred == labels
    top5 = (order[:, :5] == labels[:, None]).any(axis=1)
    preds = queries.copy()
    preds["pred"] = pred
    preds["pred_top5"] = [" ".join(map(str, r)) for r in order[:, :5]]
    preds["correct"] = top1
    preds["correct_top5"] = top5
    if class_names is not None:
        preds["pred_name"] = [class_names[p] for p in pred]
    return metrics_from_predictions(preds, size_bins, shot_bins), preds


def metrics_from_predictions(preds: pd.DataFrame, size_bins, shot_bins) -> dict:
    """Metrics of a predictions frame (also used to merge the two holdout folds)."""
    labels = preds["label"].to_numpy()
    top1 = preds["correct"].to_numpy().astype(bool)
    top5 = preds["correct_top5"].to_numpy().astype(bool)
    per_class = pd.Series(top1).groupby(labels).mean()
    return {
        "n_queries": int(len(labels)),
        "top1": float(top1.mean()),
        "top5": float(top5.mean()),
        "class_mean_top1": float(per_class.mean()),
        "by_size": _binned(preds["box_size"].to_numpy(), top1, size_bins),
        "by_shots": _binned(preds["shots"].to_numpy(), top1, shot_bins),
    }


def flatten(metrics: dict, prefix: str = "") -> dict:
    flat = {}
    for k, v in metrics.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, key + "/"))
        else:
            flat[key] = v
    return flat
