"""Confidence intervals and paired comparisons between runs, from their predictions files.

  python -m orca.compare outputs/cpu/runA outputs/cpu/runB ... [--method nn1] [--baseline runA]

For each run, per-query correctness is averaged over its seeds (seed*/predictions_<method>.csv).
Queries from the same scene are correlated (same lighting, clutter, camera), so the bootstrap
resamples scenes (image_id), not single queries.

  top1 [CI]    run accuracy with a 95% scene-bootstrap interval
  diff [CI]    paired difference to the baseline run on the queries both runs report
  p_boot       two-sided bootstrap p-value of the paired difference
  b / c        queries only the run / only the baseline gets right (single-seed runs);
               p_mcnemar is the exact McNemar test on them
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from orca.config import resolve_path


def load_run(run_dir: Path, method: str) -> tuple[pd.DataFrame, int]:
    files = sorted(run_dir.glob(f"seed*/predictions_{method}.csv"))
    if not files:
        raise FileNotFoundError(f"no seed*/predictions_{method}.csv under {run_dir}")
    frames = [pd.read_csv(f, encoding="utf-8")[["ann_id", "image_id", "correct"]] for f in files]
    df = pd.concat(frames).groupby("ann_id").agg(image_id=("image_id", "first"),
                                                 correct=("correct", "mean"))
    return df, len(files)


def _scene_bootstrap(values: pd.Series, scenes: pd.Series, n_boot: int, rng) -> np.ndarray:
    """Bootstrap distribution of the query-mean of `values`, resampling whole scenes."""
    g = pd.DataFrame({"v": values.to_numpy(), "s": scenes.to_numpy()}).groupby("s")["v"]
    sums, counts = g.sum().to_numpy(), g.count().to_numpy()
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def _mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(run_dirs, method="nn1", baseline=None, n_boot=10000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    runs = {Path(d).name: load_run(resolve_path(d), method) for d in run_dirs}
    base_name = baseline or next(iter(runs))
    base, base_seeds = runs[base_name]
    rows = []
    for name, (df, n_seeds) in runs.items():
        boot = _scene_bootstrap(df["correct"], df["image_id"], n_boot, rng)
        row = {"run": name, "seeds": n_seeds, "n": len(df), "top1": df["correct"].mean(),
               "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5)}
        if name != base_name:
            common = df.index.intersection(base.index)
            d = df.loc[common, "correct"] - base.loc[common, "correct"]
            bd = _scene_bootstrap(d, df.loc[common, "image_id"], n_boot, rng)
            row.update({"n_paired": len(common), "diff": d.mean(),
                        "diff_lo": np.percentile(bd, 2.5), "diff_hi": np.percentile(bd, 97.5),
                        "p_boot": min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))})
            if n_seeds == 1 and base_seeds == 1:
                a, bb = df.loc[common, "correct"].astype(bool), base.loc[common, "correct"].astype(bool)
                b, c = int((a & ~bb).sum()), int((~a & bb).sum())
                row.update({"b": b, "c": c, "p_mcnemar": _mcnemar(b, c)})
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (output_dir/run_name)")
    ap.add_argument("--method", default="nn1")
    ap.add_argument("--baseline", help="run name to compare against (default: the first run)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", help="also write the table to this CSV")
    args = ap.parse_args(argv)
    table = compare(args.runs, args.method, args.baseline, args.n_boot)
    if args.out:
        table.to_csv(args.out, index=False)
    pct = [c for c in ("top1", "ci_lo", "ci_hi", "diff", "diff_lo", "diff_hi") if c in table]
    shown = table.copy()
    shown[pct] = (100 * shown[pct]).round(1)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(shown.to_string(index=False))


if __name__ == "__main__":
    main()
