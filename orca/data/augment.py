"""Named augmentations.

The seven DB/train augmentations reproduce the original pipeline (one dataset copy each):
  original, random_crop, cutout_left, cutout_top, cutout_right, cutout_bottom, cutout_center
Every one except `original` also applies random flips, brightness/contrast and rotation.
`downscale` (E4) shrinks the crop to the size products have in cart scenes, then scales it back.

Photometric/geometric ops now run before Normalize (the original applied brightness/contrast
after normalisation).

resize_mode: squash (stretch to a square, original behaviour) | pad (keep aspect ratio, pad with 0).
scale (step 5, multi-scale DB replacing SAFA): after resizing, shrink the image so its long side
is `scale` px and scale it back, simulating how small the product is in a cart scene.
"""
from __future__ import annotations

import albumentations as A
import cv2
from albumentations.core.transforms_interface import ImageOnlyTransform
from albumentations.pytorch.transforms import ToTensorV2


class Cutout(ImageOnlyTransform):
    """Zero one half of the image, or a random centre square (mode='center')."""

    def __init__(self, mode: str, p: float = 1.0):
        super().__init__(p=p)
        self.mode = mode

    def apply(self, img, **params):
        img = img.copy()
        h, w = img.shape[:2]
        if self.mode == "left":
            img[:, : w // 2] = 0
        elif self.mode == "top":
            img[: h // 2] = 0
        elif self.mode == "right":
            img[:, w // 2:] = 0
        elif self.mode == "bottom":
            img[h // 2:] = 0
        elif self.mode == "center":
            r = self.py_random.uniform(0.1, 0.25)
            dx, dy = int(w * r), int(h * r)
            img[h // 2 - dy: h // 2 + dy, w // 2 - dx: w // 2 + dx] = 0
        else:
            raise ValueError(self.mode)
        return img

    def get_transform_init_args_names(self):
        return ("mode",)


class DownUp(ImageOnlyTransform):
    """Resize so the long side is a random value in [lo, hi] px, then back to the input size."""

    def __init__(self, lo: int, hi: int, p: float = 1.0):
        super().__init__(p=p)
        self.lo, self.hi = lo, hi

    def apply(self, img, **params):
        h, w = img.shape[:2]
        target = self.py_random.randint(self.lo, self.hi)
        s = min(1.0, target / max(h, w))
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def get_transform_init_args_names(self):
        return ("lo", "hi")


def _jitter():
    return [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.Rotate(p=0.5),
    ]


def _tail(mean, std):
    return [A.Normalize(mean=mean, std=std, max_pixel_value=255.0), ToTensorV2()]


def _resize(s: int, mode: str):
    if mode == "squash":
        return [A.Resize(s, s)]
    if mode == "pad":
        return [A.LongestMaxSize(max_size=s), A.PadIfNeeded(s, s, border_mode=cv2.BORDER_CONSTANT)]
    raise ValueError(f"resize_mode must be squash|pad, got {mode!r}")


def build_transform(name: str, img_size: int, mean, std, downscale_range=(24, 128),
                    resize_mode: str = "squash", scale: int | None = None,
                    seed: int | None = None) -> A.Compose:
    """seed: albumentations 2.x ignores the global random/numpy/torch seeds, so a reproducible
    sequence of random draws needs its own seed here (None: different on every run)."""
    s = img_size
    if name in ("original", "query"):
        ops = _resize(s, resize_mode)
    elif name == "random_crop":
        ops = [*_resize(2 * s, resize_mode), A.RandomCrop(s, s), *_jitter()]
    elif name.startswith("cutout_"):
        ops = [*_resize(s, resize_mode), Cutout(name[len("cutout_"):]), *_jitter()]
    elif name == "downscale":
        ops = [*_resize(s, resize_mode), DownUp(*downscale_range), A.HorizontalFlip(p=0.5),
               A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5)]
    elif name == "legacy_scene":
        # Exactly what the original evaluation did with a whole scene image.
        ops = [A.PadIfNeeded(min_height=384, min_width=384), A.CenterCrop(s, s), A.Resize(s, s)]
    else:
        raise ValueError(f"Unknown augmentation {name!r}")
    if scale:
        ops.append(DownUp(int(scale), int(scale)))
    return A.Compose(ops + _tail(mean, std), seed=seed)


AUG_NAMES = ["original", "random_crop", "cutout_left", "cutout_top", "cutout_right",
             "cutout_bottom", "cutout_center", "downscale"]
