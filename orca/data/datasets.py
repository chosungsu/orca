from __future__ import annotations

import numpy as np
from torch.utils.data import ConcatDataset, Dataset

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


def augmented_dataset(df, aug_names, img_size, mean, std, downscale_range):
    """One copy of the train crops per augmentation name, concatenated."""
    parts = [ImageDataset(df["path"], df["label"],
                          build_transform(n, img_size, mean, std, downscale_range))
             for n in aug_names]
    return ConcatDataset(parts)
