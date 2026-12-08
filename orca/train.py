"""Train (or, with loss: none, just evaluate frozen features) over several seeds.

  python -m orca.train --config configs/baseline.yaml --config configs/paths/local.yaml
  python -m orca.train --config configs/e1_backbone.yaml --set backbone=siglip2_vitb16 --run-name e1_siglip2
"""
from __future__ import annotations

import argparse

from orca.config import add_config_args, config_from_args, resolve_path
from orca.data.coco import prepare_cache
from orca.engine import run_seed_folds, save_config, summarize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    run_root = resolve_path(cfg["output_dir"]) / cfg["run_name"]
    run_root.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_root / "config.yaml")
    data = prepare_cache(cfg)

    results = [run_seed_folds(cfg, data, seed, run_root / f"seed{seed}") for seed in cfg["seeds"]]
    summary = summarize(cfg, results, run_root)
    primary = cfg["retrieval"][0]
    top = summary[(summary["method"] == primary) & summary["metric"].isin(["top1", "top5", "class_mean_top1"])]
    print(f"\n=== {cfg['run_name']} ({len(results)} seeds, {primary}) ===")
    for _, r in top.iterrows():
        print(f"  {r['metric']:>16}: {100 * r['mean']:.1f} ± {100 * r['std']:.1f}")
    print(f"Results: {run_root}")


if __name__ == "__main__":
    main()
