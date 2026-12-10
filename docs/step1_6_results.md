# Step 1-6: product-vs-background judge

## Method
- Judge: logistic regression on frozen DINOv2 ViT-S/14 CLS features of each box crop (224 px, aspect-preserving pad).
- Training data: synthetic TRAIN scenes only.
  - Positives: 4,000 ground-truth product boxes.
  - Negatives: 4,000 random boxes (24–230 px) with IoU < 0.05 to every product box.
- Applied to the step 1-3 detector boxes (score ≥ 0.1) on the 300 synthetic selection scenes.
- Threshold: probability ≥ 0.5, fixed before looking at the selection scenes.
- Rule (plan 1-6): precision ≥ 0.6 on selection after the judge.

## Result (selection scenes, IoU 0.5)
| | before judge | after judge |
|---|---|---|
| recall@0.5 | 0.977 | 0.976 |
| precision@0.5 | 0.941 | 0.943 |
| predictions | 1,528 | 1,522 |

Training fit: AUC 1.000 and accuracy 1.000 on the training crops.

## Decision
**Criterion met (precision 0.943 ≥ 0.6), but the judge has almost no effect.** It removed only 6 of 1,528 boxes. Precision rose by 0.002 and recall fell by 0.001.

## Why the judge does little here
- The detector's boxes are already 94% precise on these scenes, so there are few false positives left to remove.
- The negatives are random background boxes. They are easy to tell apart from products. The training AUC of 1.000 reflects that, not a strong judge.
- The judge has not been trained on the kind of box the detector actually gets wrong (hard negatives such as partial products or overlapping boxes). This is the main gap.

## Next
- Keep the judge as an optional filter. Do not count it as a gain.
- If false positives appear on real validation scenes (step 1-7), retrain with hard negatives mined from detector false positives on the training scenes.

Outputs: `outputs/detect/frcnn_synth/judge/` (`train_metrics.json`, `select_metrics.json`), features and model in `cache/judge/`. Code: `orca/judge.py`.
