from __future__ import annotations

import numpy as np
from torch.utils.data import ConcatDataset, Dataset, Sampler

from orca.data.augment import build_transform
from orca.data.coco import load_image


class ImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = np.asarray(load_image(self.paths[i]))
        img = self.transform(image=img)["image"]
        return img, self.labels[i]


def augmented_dataset(df, aug_names, img_size, mean, std, downscale_range,
                      resize_mode="squash", scales=(None,), seed=None):
    """One copy of the train crops per (augmentation, scale) pair, concatenated.
    seed: part i draws its random augmentations from seed + i (None: not reproducible)."""
    pairs = [(s, n) for s in scales for n in aug_names]
    parts = [ImageDataset(df["path"], df["label"],
                          build_transform(n, img_size, mean, std, downscale_range, resize_mode, s,
                                          None if seed is None else seed + i))
             for i, (s, n) in enumerate(pairs)]
    return ConcatDataset(parts)


def concat_labels(ds: ConcatDataset) -> np.ndarray:
    return np.concatenate([d.labels for d in ds.datasets])


class PKSampler(Sampler):
    """Batches of P classes x K samples (with replacement when a class has fewer than K).

    Needed by the pair losses (triplet, InfoNCE). Indices refer to the ConcatDataset, so the
    K samples of a class mix different augmentations of its few images.
    """

    def __init__(self, labels: np.ndarray, batch_size: int, k: int, seed: int = 0):
        if batch_size % k:
            raise ValueError(f"batch_size ({batch_size}) must be a multiple of pk_k ({k})")
        self.p, self.k = batch_size // k, k
        self.by_class = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
        if self.p > len(self.by_class):
            raise ValueError(f"batch needs {self.p} classes but only {len(self.by_class)} exist")
        self.n_batches = len(labels) // batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        classes = np.array(list(self.by_class))
        for _ in range(self.n_batches):
            batch = []
            for c in self.rng.choice(classes, self.p, replace=False):
                idx = self.by_class[c]
                batch.extend(self.rng.choice(idx, self.k, replace=len(idx) < self.k).tolist())
            yield batch
