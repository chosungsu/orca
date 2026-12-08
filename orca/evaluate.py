"""Evaluate a saved checkpoint (e.g. with another protocol, DB augmentation set or kNN setting).

  python -m orca.evaluate --checkpoint outputs/baseline/seed42/checkpoint.pt \
      --config configs/paths/local.yaml --set eval_protocol=legacy_scene

Only data, augmentation and retrieval keys may be overridden; model keys come from the checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from orca.config import DEFAULTS, add_config_args, load_config, resolve_path
from orca.data.coco import prepare_cache
from orca.engine import Evaluator, build_model, get_device, load_model_state, split_queries

MODEL_KEYS = ("backbone", "embedding_dim", "loss", "subcenters", "img_size", "trainable_blocks",
              "pooling", "adapter", "adapter_ratio")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    add_config_args(parser)
    args = parser.parse_args(argv)

    ckpt = torch.load(resolve_path(args.checkpoint), map_location="cpu", weights_only=False)
    old = ckpt["cfg"]
    base = dict(DEFAULTS)
    base.update({k: v for k, v in old.items() if k in DEFAULTS})
    if "freeze_backbone" in old and "trainable_blocks" not in old:  # checkpoints before LP-FT support
        base["trainable_blocks"] = 0 if old["freeze_backbone"] else -1
    for k in ("pooling", "adapter", "init_checkpoint"):
        if k not in old:
            base[k] = {"pooling": "cls", "adapter": "none", "init_checkpoint": None}[k]
    override = load_config(args.config, args.set, train_dir=args.train_dir, valid_dir=args.valid_dir,
                           output_dir=args.output_dir, run_name=args.run_name)
    explicit = set()
    for f in args.config:
        with open(resolve_path(f), "r", encoding="utf-8") as fh:
            explicit |= set((yaml.safe_load(fh) or {}).keys())
    explicit |= {s.split("=", 1)[0].strip() for s in args.set}
    explicit |= {k for k in ("train_dir", "valid_dir", "output_dir", "run_name") if getattr(args, k)}
    cfg = dict(base)
    for k in explicit:
        if k in MODEL_KEYS:
            raise ValueError(f"{k} comes from the checkpoint and cannot be overridden")
        cfg[k] = override[k]
    # The checkpoint holds only the trained head/adapter (engine.model_state skips the frozen backbone),
    # so the frozen DINOv2 weights must be loaded from their pretrained source. pretrained=False
    # would silently evaluate a random backbone whenever features are not in the cache.
    cfg["pretrained"] = True

    data = prepare_cache(cfg)
    if data["class_names"] != ckpt["class_names"]:
        raise ValueError("Checkpoint classes differ from the current annotation files")
    device = get_device(cfg)
    model, _ = build_model(cfg, len(data["class_names"]))
    load_model_state(model, ckpt["model"])
    model.to(device)

    evaluator = Evaluator(data, cfg, device)
    _, rep_q = split_queries(evaluator.queries(), cfg)
    res = evaluator.run(model, {"report": rep_q}, cfg["retrieval"], cfg["seeds"][0])
    out_dir = Path(args.checkpoint).resolve().parent / "eval"
    out_dir.mkdir(exist_ok=True)
    tag = f"{cfg['eval_protocol']}"
    out = {}
    for (_, method), (metrics, preds) in res.items():
        out[method] = metrics
        preds.to_csv(out_dir / f"predictions_{tag}_{method}.csv", index=False, encoding="utf-8")
        print(f"{method:>10}: top1 {metrics['top1']:.4f}  top5 {metrics['top5']:.4f}  "
              f"class-mean {metrics['class_mean_top1']:.4f}  (n={metrics['n_queries']})")
    with open(out_dir / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
