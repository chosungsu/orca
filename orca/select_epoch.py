"""Choose the training epoch from the product-level k-fold runs (selection: grouped_kfold).

Each fold run writes history.csv with the selection top-1 at every evaluated epoch. The epoch with
the highest mean over folds is chosen (ties: the earlier epoch). The chosen epoch is then used to
train the final identifier on all reference images.

  python -m orca.select_epoch --histories outputs/p2/grouped_fold*/seed42/history.csv --metric eval_top1_nn1
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from orca.config import REPO_ROOT


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--histories", nargs="+", required=True, help="history.csv files (globs allowed)")
    p.add_argument("--metric", default="eval_top1_nn1")
    p.add_argument("--out", default="outputs/selection/grouped_epoch_curve.csv")
    args = p.parse_args(argv)

    paths = sorted({Path(f) for pat in args.histories for f in (glob.glob(pat) or [pat])})
    if not paths:
        raise SystemExit("no history files found")
    cols = []
    for path in paths:
        h = pd.read_csv(path)
        if args.metric not in h.columns:
            raise SystemExit(f"{path}: column {args.metric!r} missing")
        s = h.dropna(subset=[args.metric]).set_index("epoch")[args.metric].rename(path.parent.parent.name)
        cols.append(s)
    curve = pd.concat(cols, axis=1)
    if curve.isna().any().any():
        raise SystemExit("folds were evaluated at different epochs; use the same eval_every for all folds")
    curve["mean"] = curve.mean(axis=1)
    curve["std"] = curve.iloc[:, :-1].std(axis=1, ddof=1)
    best_epoch = int(curve["mean"].idxmax())  # idxmax returns the first maximum: the earlier epoch
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out, encoding="utf-8")
    print(curve.round(4).to_string())
    print(f"\nchosen epoch (max mean over {len(paths)} folds): {best_epoch}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
