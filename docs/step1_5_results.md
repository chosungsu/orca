# Step 1-5: box refinement (mask-tightened boxes)

## Method
- Saliency: InSPyReNet (base) on each of the 300 synthetic selection scenes (`cache/select_maps/`).
- Refinement: each detector box with score ≥ 0.1 is tightened to the bounding box of the saliency map (≥ 128) inside the box, provided at least 50% of the box area is foreground. Otherwise the box is kept.
- Detector: Faster R-CNN from step 1-3 (same predictions as the step 1-3 result).
- Rule (fixed before running): adopt refinement only if the mean IoU of one-to-one matched boxes (IoU ≥ 0.5) rises by at least 0.03.

## Result (selection scenes, score ≥ 0.1)
| | base | refined |
|---|---|---|
| mean IoU of matched boxes | 0.928 | 0.943 |
| recall@0.5 | 0.977 | 0.977 |
| precision@0.5 | 0.941 | 0.941 |

- Boxes changed: 1,427 of 1,528.
- Gain: **+0.015**, below the +0.03 target.

## Decision
**Do not adopt refinement.** The gain is about half of the target. Recall and precision did not change, so refinement only moves boxes slightly and does not affect which products are found.

## Caveat (why this number may be an upper bound)
Synthetic ground-truth boxes are the tight box of the InSPyReNet mask used when the products were pasted (`scripts/make_synth_scenes.py`). Refining with InSPyReNet therefore matches the labels by construction. Real validation boxes are not drawn this way, so a real gain would likely be smaller than +0.015, not larger.

## Next
1-6 (product vs background judge). The detector's current boxes are kept as they are.

Outputs: `outputs/detect/frcnn_synth/refine/refine_metrics.json`. Code: `orca/box_refine.py`.
