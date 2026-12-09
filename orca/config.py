"""Experiment configuration.

A config is a flat dict. It is built from DEFAULTS, then each YAML file given with
--config (in order), then --set key=value overrides, then the explicit path flags.
Relative paths are resolved against the repository root.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

DB_AUGS_ALL = [
    "original",
    "random_crop",
    "cutout_left",
    "cutout_top",
    "cutout_right",
    "cutout_bottom",
    "cutout_center",
]

DEFAULTS = {
    "run_name": "baseline",
    "seeds": [42, 43, 44],
    "device": "auto",
    # ---- paths (relative to repo root unless absolute) ----
    "train_dir": "data/train",      # one folder or a list of folders
    "valid_dir": "data/valid",
    "train_json": "data/train_annotation_coco.json",  # bbox only; segmentation unused
    "valid_json": "data/validation1_10_coco.json",
    "cache_dir": "cache",
    "output_dir": "outputs",
    # ---- data ----
    "crop_margin_px": 20,        # margin around the train bbox (px of the original image)
    "cache_max_side": 512,       # cached crops are downscaled so the long side is at most this
    "region_pad": 0.1,           # context added around each validation GT box (fraction of box w/h)
    "eval_protocol": "region",   # region: one query per GT box | legacy_scene: whole scene, first box label
    "img_size": 224,
    "resize_mode": "squash",     # squash (stretch to square) | pad (keep aspect ratio)
    # ---- model ----
    "backbone": "dinov2_vitb14",
    "pretrained": True,
    "trainable_blocks": 0,       # 0: backbone frozen (head only) | N: last N blocks (LP-FT) | -1: all
    "pooling": "cls",            # cls | patch_mean | cls_patch
    "adapter": "none",           # none | weight (DAFA attention, NIDS-Net Weight Adapter form)
    "adapter_ratio": 0.6,
    "embedding_dim": 256,        # null -> use the raw (pooled) feature
    "init_checkpoint": None,  # LP-FT: start from this checkpoint; "{seed}" is replaced
    # ---- loss ----
    "loss": "subcenter_arcface", # none | arcface | subcenter_arcface | triplet | infonce
    "subcenters": 3,
    "margin": 0.35,              # additive angular margin, radians (20 deg = 0.349)
    "scale": 64.0,
    "triplet_margin": 0.2,       # cosine-distance margin
    "temperature": 0.07,         # InfoNCE
    "pk_k": 4,                   # samples per class in a batch for triplet / infonce
    # ---- optimisation ----
    "epochs": 50,
    "batch_size": 24,
    "lr": 5.0e-6,                # backbone
    "head_lr": 1.0e-3,           # adapter + projection + margin head
    "weight_decay": 0.01,
    "scheduler": "cosine_restart",  # cosine_restart | cosine | none
    "restart_period": 10,
    "amp": True,
    "num_workers": 0,
    "feature_cache": False,      # frozen backbone only: run it once, store features (orca/features.py)
    "feature_cache_views": 4,    # random draws stored per train augmentation; epoch e uses view (e-1) % n
    # ---- augmentation ----
    "train_augs": list(DB_AUGS_ALL),
    "db_augs": list(DB_AUGS_ALL),
    "downscale_range": [24, 128],  # target long side (px) for the 'downscale' augmentation
    "db_scales": [None],         # multi-scale DB (step 5): e.g. [null, 128, 64, 32]; null = as is
    # ---- retrieval / evaluation ----
    "retrieval": ["nn1", "knn5", "prototype"],  # first one is the primary method (selection, logs)
    "search_k": 1024,
    "center_features": False,    # SimpleShot CL2N before retrieval (E2)
    "eval_every": 10,
    "selection": "final",        # final | holdout | valid_best (valid_best reports on the selection set)
    "holdout_fraction": 0.5,
    "holdout_seed": 0,
    "holdout_fold": 0,           # 0 | 1: which half selects (the other reports) | both: 2-fold, report all queries
    "group_folds": 5,            # grouped_kfold: number of product-level folds
    "group_fold": 0,             # grouped_kfold: which fold of products is held out this run (0 .. group_folds-1)
    "early_stop_patience": 0,    # stop after this many evaluations without improvement (0: off)
    "size_bins": [0, 96, 160, 256],  # sqrt(box area) in original-image px
    "shot_bins": [0, 1, 3, 6],       # train boxes per class: 0, 1-2, 3-5, 6+
    "save_checkpoint": True,
}

PATH_KEYS = ("train_dir", "valid_dir", "train_json", "valid_json", "cache_dir", "output_dir")


def resolve_path(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(config_files=(), overrides=(), **explicit) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    for f in config_files:
        with open(resolve_path(f), "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        _update(cfg, data, source=str(f))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        _update(cfg, {key.strip(): yaml.safe_load(value)}, source="--set")
    _update(cfg, {k: v for k, v in explicit.items() if v is not None}, source="flags")
    validate(cfg)
    return cfg


def _update(cfg: dict, data: dict, source: str) -> None:
    for key, value in data.items():
        if key not in DEFAULTS:
            raise KeyError(f"Unknown config key {key!r} (from {source})")
        cfg[key] = value


def validate(cfg: dict) -> None:
    if cfg["loss"] not in ("none", "arcface", "subcenter_arcface", "triplet", "infonce"):
        raise ValueError("loss must be none|arcface|subcenter_arcface|triplet|infonce, "
                         f"got {cfg['loss']!r}")
    if cfg["early_stop_patience"] and cfg["selection"] == "final":
        raise ValueError("early_stop_patience needs selection: holdout (or valid_best)")
    if not isinstance(cfg["db_scales"], list) or not cfg["db_scales"]:
        cfg["db_scales"] = [cfg["db_scales"]]
    if cfg["eval_protocol"] not in ("region", "legacy_scene"):
        raise ValueError("eval_protocol must be region|legacy_scene")
    if cfg["selection"] not in ("final", "holdout", "valid_best", "train_holdout", "grouped_kfold"):
        raise ValueError("selection must be final|holdout|valid_best|train_holdout|grouped_kfold")
    if cfg["selection"] == "grouped_kfold" and not 0 <= int(cfg["group_fold"]) < int(cfg["group_folds"]):
        raise ValueError("group_fold must be in 0 .. group_folds-1")
    if cfg["feature_cache"]:
        if cfg["trainable_blocks"] != 0:
            raise ValueError("feature_cache needs a frozen backbone (trainable_blocks: 0)")
        if cfg["init_checkpoint"]:
            raise ValueError("feature_cache cannot be combined with init_checkpoint")
        if int(cfg["feature_cache_views"]) < 1:
            raise ValueError("feature_cache_views must be >= 1")
    if cfg["holdout_fold"] not in (0, 1, "both"):
        raise ValueError("holdout_fold must be 0, 1 or both")
    if cfg["holdout_fold"] == "both" and cfg["selection"] != "holdout":
        raise ValueError("holdout_fold: both needs selection: holdout")
    if isinstance(cfg["seeds"], int):
        cfg["seeds"] = [cfg["seeds"]]
    if cfg["loss"] == "none":
        # Without training a projection would be random: use the raw feature.
        cfg["embedding_dim"] = None
        cfg["adapter"] = "none"
        cfg["epochs"] = 0


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", action="append", default=[],
                        help="YAML config file; may be given several times, later files win")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override one config key (value parsed as YAML)")
    parser.add_argument("--train-dir", help="folder with the train images")
    parser.add_argument("--valid-dir", help="folder with the validation scene images")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-name")


def config_from_args(args) -> dict:
    return load_config(
        args.config, args.set,
        train_dir=args.train_dir, valid_dir=args.valid_dir,
        output_dir=args.output_dir, run_name=args.run_name,
    )
