"""Frozen-backbone feature cache (feature_cache: true).

With trainable_blocks: 0 the backbone is a fixed function, so its output for a given input
image never changes. The cache runs the backbone once per dataset (train augmentation views,
retrieval DB, queries), stores the result under <cache_dir>/features/, and training/evaluation
then only run the adapter + projection + loss head on the stored features. The model is the
same; only the repeated backbone forward passes are skipped.

What is stored per image:
  cls         (D,)    float32
  patch_mean  (D,)    float32
  patches     (N, D)  float16, only when the adapter is applied to patch tokens (needs_patches)

Random augmentations: training normally draws a new random_crop / cutout / flip each epoch.
With the cache, each train augmentation is drawn feature_cache_views times (view v of
augmentation j uses seed (1000 + v) * 1000 + j, the same for every training seed) and
epoch e uses view (e - 1) % views.
The DB uses seeds derived from the training seed, exactly as the uncached Evaluator does.
"""
from __future__ import annotations

import hashlib
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from orca.config import resolve_path

FEATURE_CACHE_VERSION = 3  # 3: albumentations draws seeded per Compose
_FILE_HASHES: dict = {}


def _file_hash(path) -> str:
    """Content hash, so identical crops in different crop-cache folders share features."""
    st = os.stat(path)
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _FILE_HASHES:
        with open(path, "rb") as f:
            _FILE_HASHES[key] = hashlib.sha1(f.read()).hexdigest()
    return _FILE_HASHES[key]


def _fingerprint(dataset, backbone_name: str, keep_patches: bool, extra: dict) -> str:
    """Key over everything the backbone output depends on, including the image files."""
    parts = dataset.datasets if hasattr(dataset, "datasets") else [dataset]
    files = []
    for d in parts:
        files.extend(f"{_file_hash(p)}|{lab}" for p, lab in zip(d.paths, d.labels))
    tfs = [repr(d.transform) for d in parts]
    blob = json.dumps({"v": FEATURE_CACHE_VERSION, "backbone": backbone_name,
                       "patches": keep_patches, "files": files, "tfs": tfs, **extra},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _compute(model, dataset, cfg, device, keep_patches: bool, desc: str) -> dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    use_amp = cfg["amp"] and device.type == "cuda"
    out = {"cls": [], "patch_mean": [], "label": []}
    if keep_patches:
        out["patches"] = []
    for imgs, labs in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            f = model.backbone_features(imgs.to(device, torch.float))
        patches = f["patches"].float()
        out["cls"].append(f["cls"].float().cpu())
        out["patch_mean"].append(patches.mean(dim=1).cpu())
        if keep_patches:
            out["patches"].append(patches.half().cpu())
        out["label"].append(torch.as_tensor(np.asarray(labs), dtype=torch.long))
    return {k: torch.cat(v) for k, v in out.items()}


def cached_features(model, dataset, cfg, device, rng_seed: int | None, desc: str,
                    extra: dict | None = None, load: bool = True):
    """Backbone features of `dataset`, from disk if already computed.

    rng_seed: seed the RNG before iterating (random augmentations); None for deterministic sets.
    load: False -> make sure the file exists and return its path (large patch-token caches are
          then loaded one training view at a time, see load_features).
    """
    keep = model.needs_patches
    key = _fingerprint(dataset, model.backbone.name, keep,
                       {"rng_seed": rng_seed, "img_size": cfg["img_size"], **(extra or {})})
    path = resolve_path(cfg["cache_dir"]) / "features" / f"{key}.pt"
    if path.exists():
        return load_features(path) if load else path
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    if rng_seed is not None:
        _seed(rng_seed)
    feats = _compute(model, dataset, cfg, device, keep, desc)
    random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(feats, tmp)
    os.replace(tmp, path)
    return feats if load else path


def load_features(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def load_concat(paths) -> dict:
    """Load and concatenate feature files with peak memory ~ total + one file (no double copy)."""
    paths = list(paths)
    first = load_features(paths[0])
    counts = [len(first["label"])]
    for p in paths[1:]:  # sizes from the files themselves (mmap: no full read)
        counts.append(len(torch.load(p, map_location="cpu", weights_only=True, mmap=True)["label"]))
    out = {k: torch.empty((sum(counts), *v.shape[1:]), dtype=v.dtype) for k, v in first.items()}
    pos = 0
    for i, p in enumerate(paths):
        f = first if i == 0 else load_features(p)
        n = counts[i]
        for k in out:
            out[k][pos:pos + n] = f[k]
        pos += n
        del f
        first = None
    return out


def concat_features(parts: list[dict]) -> dict:
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def embed_cached(model, feats: dict, cfg, device) -> tuple[np.ndarray, np.ndarray]:
    """Run the trainable part of the model on stored features (evaluation)."""
    model.eval()
    embs, n, bs = [], len(feats["label"]), max(256, cfg["batch_size"])
    for i in range(0, n, bs):
        batch = {k: v[i:i + bs].to(device) for k, v in feats.items() if k != "label"}
        embs.append(model.embed_features(batch).float().cpu().numpy())
    return np.concatenate(embs), feats["label"].numpy()
