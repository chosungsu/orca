"""Build the crop cache only (train crops + validation GT-box regions). Originals are not modified.

  python -m orca.prepare --config configs/paths/local.yaml
"""
from __future__ import annotations

import argparse

from orca.config import add_config_args, config_from_args
from orca.data.coco import prepare_cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    cfg = config_from_args(parser.parse_args(argv))
    data = prepare_cache(cfg)
    shots = data["train"]["label"].value_counts()
    print(f"classes: {len(data['class_names'])}  train crops: {len(data['train'])} "
          f"(per class min {shots.min()}, mean {shots.mean():.1f}, max {shots.max()})")
    print(f"validation: {data['scenes'].shape[0]} scenes, {len(data['regions'])} GT regions "
          f"(median box {data['regions']['box_size'].median():.0f}px)")


if __name__ == "__main__":
    main()
