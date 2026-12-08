"""Error analysis of a retrieval run from its predictions files.

  python scripts/error_analysis.py outputs/cpu/s2cv/s2cv_patch_mean --method prototype
  python scripts/error_analysis.py <run> --method nn1 --compare outputs/cpu/s1grid/g_patch_mean_pad0_squash_cl2nfalse

Per query, correctness is averaged over the run's seeds (seed*/predictions_<method>.csv), so a
query counts as e.g. 0.6 correct when 3 of 5 seeds get it right. Writes CSV tables and an
error gallery to <run>/analysis_<method>/ and prints a summary.

Package type is a keyword heuristic on the class name (approximate):
  ramen  cup/bowl noodle boxes    can  canned drinks    pet  PET/bottle packs
  household  tissue, towels, umbrellas    other  everything else (drink boxes, snacks, ...)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orca.config import resolve_path  # noqa: E402

RAMEN = ("면", "컵", "라면", "우동", "짬뽕", "볶이", "도시락", "왕뚜껑", "사발", "짜파", "스파게티",
         "신볶게티", "국수", "막국수")
HOUSEHOLD = ("휴지", "타월", "티슈", "롤", "우산", "나무야")


def package_type(name: str) -> str:
    if any(k in name for k in HOUSEHOLD):
        return "household"
    if any(k in name for k in RAMEN):
        return "ramen"
    if "캔" in name:
        return "can"
    if "pet" in name.lower() or "병" in name:
        return "pet"
    return "other"


def load(run: Path, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(run.glob(f"seed*/predictions_{method}.csv"))
    if not files:
        sys.exit(f"no seed*/predictions_{method}.csv under {run}")
    allp = pd.concat([pd.read_csv(f, encoding="utf-8").assign(seed=f.parent.name) for f in files])
    agg = allp.groupby("ann_id").agg(
        path=("path", "first"), label=("label", "first"), class_name=("class_name", "first"),
        image_id=("image_id", "first"), src_file=("src_file", "first"),
        box_w=("box_w", "first"), box_h=("box_h", "first"), box_size=("box_size", "first"),
        shots=("shots", "first"), top1=("correct", "mean"), top5=("correct_top5", "mean"),
        pred_mode=("pred", lambda s: s.mode().iloc[0])).reset_index()
    return agg, allp


def rank_of_true(allp: pd.DataFrame) -> pd.Series:
    def r(row):
        top = [int(x) for x in str(row["pred_top5"]).split()]
        return top.index(row["label"]) + 1 if row["label"] in top else 6
    return allp.apply(r, axis=1)


def table(df, by, name, out: Path):
    t = df.groupby(by, observed=True).agg(n=("top1", "size"), top1=("top1", "mean"),
                                          top5=("top5", "mean")).reset_index()
    t[["top1", "top5"]] = (100 * t[["top1", "top5"]]).round(1)
    t.to_csv(out / f"by_{name}.csv", index=False, encoding="utf-8")
    return t


def font(size):
    for f in ("C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def gallery(rows: pd.DataFrame, train: pd.DataFrame, names: dict, out: Path, title: str, n=12):
    """One row per query: query crop | top predicted class reference | true class reference."""
    W, H, pad = 200, 150, 10
    rows = rows.head(n)
    img = Image.new("RGB", (3 * (W + pad) + 330, 40 + len(rows) * (H + pad)), "white")
    d = ImageDraw.Draw(img)
    f, fb = font(15), font(18)
    d.text((pad, 10), title, fill="black", font=fb)
    for i, (_, r) in enumerate(rows.iterrows()):
        y = 40 + i * (H + pad)
        tiles = [r["path"],
                 train[train.label == r["pred_mode"]].path.iloc[0],
                 train[train.label == r["label"]].path.iloc[0]]
        for j, p in enumerate(tiles):
            t = Image.open(p).convert("RGB")
            t.thumbnail((W, H))
            img.paste(t, (pad + j * (W + pad), y))
            col = [(224, 123, 37), (200, 60, 60), (60, 150, 80)][j]
            d.rectangle([pad + j * (W + pad), y, pad + j * (W + pad) + t.width, y + t.height], outline=col, width=3)
        x = pad + 3 * (W + pad)
        d.text((x, y + 5), f"정답: {r['class_name']}", fill=(30, 110, 50), font=f)
        d.text((x, y + 28), f"예측: {names[r['pred_mode']]}", fill=(170, 40, 40), font=f)
        d.text((x, y + 55), f"Top-1 {100 * r['top1']:.0f}% · Top-5 {100 * r['top5']:.0f}% (시드 평균)", fill="black", font=f)
        d.text((x, y + 78), f"박스 {int(r['box_w'])}×{int(r['box_h'])}px · 참조 {int(r['shots'])}장", fill="black", font=f)
        d.text((x, y + 101), f"{r['src_file']}", fill=(110, 110, 110), font=f)
    img.save(out, quality=90)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--method", default="prototype")
    ap.add_argument("--compare", help="another run (e.g. frozen) to put next to this one by size")
    ap.add_argument("--crop-cache", default="cache/v2_m20_p0_s512")
    args = ap.parse_args(argv)

    run = resolve_path(args.run)
    out = run / f"analysis_{args.method}"
    out.mkdir(parents=True, exist_ok=True)
    q, allp = load(run, args.method)
    train = pd.read_csv(resolve_path(args.crop_cache) / "train.csv", encoding="utf-8")
    names = dict(zip(train.label, train.class_name))
    q["package"] = q["class_name"].map(package_type)
    q["pred_name"] = q["pred_mode"].map(names)
    q["pred_package"] = q["pred_name"].map(package_type)
    q["aspect"] = q["box_w"] / q["box_h"]
    ref_ar = (train.box_w / train.box_h).groupby(train.label).median()
    q["aspect_gap"] = np.abs(np.log(q["aspect"] / q["label"].map(ref_ar)))
    n_seeds = allp["seed"].nunique()

    print(f"run: {run.name}  method: {args.method}  seeds: {n_seeds}  queries: {len(q)}")
    print(f"Top-1 {100 * q.top1.mean():.1f}%  Top-5 {100 * q.top5.mean():.1f}%\n")

    # 1. rank of the true class
    ranks = rank_of_true(allp).value_counts(normalize=True).sort_index() * 100
    ranks.index = [str(i) if i <= 5 else ">5" for i in ranks.index]
    print("rank of true class (% of query-seed pairs):", ranks.round(1).to_dict())

    # 2. size / shots / package / aspect
    q["size_bin"] = pd.qcut(q["box_size"], 4)
    q["shot_bin"] = pd.cut(q["shots"], [0, 1, 5, 100], labels=["1", "2-5", "6+"])
    q["aspect_bin"] = pd.cut(q["aspect"], [0, 0.67, 1.5, 100], labels=["tall <0.67", "square", "wide >1.5"])
    q["aspect_gap_bin"] = pd.qcut(q["aspect_gap"], 3, labels=["low", "mid", "high"])
    for by, name in [("size_bin", "size"), ("shot_bin", "shots"), ("package", "package"),
                     ("aspect_bin", "aspect"), ("aspect_gap_bin", "aspect_gap")]:
        print(f"\n-- by {name}\n{table(q, by, name, out).to_string(index=False)}")
    if args.compare:
        c, _ = load(resolve_path(args.compare), args.method)
        m = q[["ann_id", "size_bin", "top1"]].merge(c[["ann_id", "top1"]], on="ann_id", suffixes=("", "_cmp"))
        t = m.groupby("size_bin", observed=True)[["top1", "top1_cmp"]].mean().mul(100).round(1)
        t.columns = [run.name, Path(args.compare).name]
        print(f"\n-- by size, vs {Path(args.compare).name}\n{t.to_string()}")

    # 3. what large boxes are
    big = q[q.size_bin == q.size_bin.cat.categories[-1]]
    print("\n-- largest-size quartile: package mix", big.package.value_counts().to_dict(),
          "| all:", q.package.value_counts().to_dict())

    # 4. confusion pairs (over all query-seed pairs)
    wrong = allp[~allp.correct.astype(bool)].copy()
    wrong["true"] = wrong["class_name"]
    wrong["pred"] = wrong["pred"].map(names)
    pairs = wrong.groupby(["true", "pred"]).size().sort_values(ascending=False).rename("count").reset_index()
    pairs["count"] = pairs["count"] / n_seeds
    pairs["same_package"] = pairs["true"].map(package_type) == pairs["pred"].map(package_type)
    pairs.to_csv(out / "confusion_pairs.csv", index=False, encoding="utf-8")
    print(f"\n-- top confusions (true -> predicted, queries per seed)\n{pairs.head(15).to_string(index=False)}")
    w = wrong.assign(sp=wrong["class_name"].map(package_type) == wrong["pred"].map(package_type))
    print(f"\nerrors predicting the same package type: {100 * w.sp.mean():.1f}% "
          f"(chance if random: {100 * (q.package.value_counts(normalize=True) ** 2).sum():.1f}%)")

    # 5. per-class
    pc = q.groupby("class_name").agg(n=("top1", "size"), top1=("top1", "mean"), shots=("shots", "first"),
                                     package=("package", "first")).sort_values(["top1", "n"])
    pc.to_csv(out / "per_class.csv", encoding="utf-8")
    never = pc[pc.top1 == 0]
    print(f"\nclasses in queries: {len(pc)}; never correct: {len(never)}; always correct: {(pc.top1 == 1).sum()}")

    # 6. galleries
    worst = q[q.top1 == 0].sort_values("box_size", ascending=False)
    gallery(worst, train, names, out / "gallery_wrong_largest.jpg",
            "항상 틀린 질의 (큰 박스부터) — 주황: 질의 · 빨강: 예측 클래스 참조 · 초록: 정답 클래스 참조")
    gallery(worst.sort_values("box_size"), train, names, out / "gallery_wrong_smallest.jpg",
            "항상 틀린 질의 (작은 박스부터)")
    q.drop(columns=["size_bin"]).to_csv(out / "queries.csv", index=False, encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
