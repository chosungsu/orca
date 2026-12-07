"""FAISS retrieval: query embeddings -> per-class scores.

Methods (all on L2-normalised embeddings, inner product = cosine):
  knn<k>     k nearest DB entries vote; ties broken by summed similarity. Classes with no vote are
             ranked after the voted ones by their best single similarity (gives a top-5).
  nn1        score of a class = its most similar DB entry (= k=1 for top-1).
  prototype  score of a class = cosine to the mean of its DB embeddings.

center=True applies SimpleShot "CL2N": L2-normalise, subtract the DB mean, L2-normalise again
(the same mean is subtracted from the queries).
"""
from __future__ import annotations

import re

import faiss
import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    faiss.normalize_L2(x)
    return x


class EmbeddingIndex:
    def __init__(self, db_emb: np.ndarray, db_labels: np.ndarray, num_classes: int,
                 center: bool = False):
        self.emb = _normalize(db_emb)
        self.mean = self.emb.mean(axis=0, keepdims=True) if center else None
        if center:
            self.emb = _normalize(self.emb - self.mean)
        self.labels = np.asarray(db_labels, dtype=np.int64)
        self.num_classes = num_classes
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)

    def _class_max(self, sims, idx):
        q = sims.shape[0]
        best = np.full((q, self.num_classes), -2.0, dtype=np.float32)
        lab = self.labels[idx]
        for r in range(q):
            np.maximum.at(best[r], lab[r], sims[r])
        return best

    def scores(self, q_emb: np.ndarray, method: str, search_k: int = 1024) -> np.ndarray:
        q = _normalize(q_emb)
        if self.mean is not None:
            q = _normalize(q - self.mean)
        if method == "prototype":
            protos = np.zeros((self.num_classes, self.emb.shape[1]), dtype=np.float32)
            np.add.at(protos, self.labels, self.emb)
            present = np.bincount(self.labels, minlength=self.num_classes) > 0
            protos = _normalize(protos)
            s = q @ protos.T
            s[:, ~present] = -2.0
            return s

        k_search = min(len(self.labels), max(search_k, 1))
        sims, idx = self.index.search(q, k_search)
        class_max = self._class_max(sims, idx)
        if method == "nn1":
            return class_max
        m = re.fullmatch(r"knn(\d+)", method)
        if not m:
            raise ValueError(f"Unknown retrieval method {method!r}")
        k = min(int(m.group(1)), k_search)
        votes = np.zeros((len(q), self.num_classes), dtype=np.float32)
        simsum = np.zeros_like(votes)
        lab = self.labels[idx[:, :k]]
        for r in range(len(q)):
            np.add.at(votes[r], lab[r], 1.0)
            np.add.at(simsum[r], lab[r], sims[r, :k])
        voted = votes + simsum / (2.0 * k + 1.0)          # simsum/(2k+1) < 1: lexicographic
        return np.where(votes > 0, 10.0 + voted, class_max)  # unvoted classes rank below voted
