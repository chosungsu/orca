# Step 1-4: SAHI (tiled inference) decision

## Question
Does tiled inference improve the class-agnostic detector on the synthetic selection scenes?

## Setup
- Model: Faster R-CNN from step 1-3 (`outputs/detect/frcnn_synth/last.pt`).
- Data: the 300 synthetic selection scenes only. The validation scenes were not used.
- Modes:
  - `full`: the detector on the whole 1024x768 scene (step 1-3 output)
  - `tiles`: overlapping 512x512 tiles, stride 256 (6 tiles per scene), boxes shifted back to scene coordinates
  - `merged`: full + tiles, class-agnostic NMS at IoU 0.5
- Adoption rule (fixed before running): adopt tiling only if merged recall@0.5 beats full by ≥ 0.005 at score threshold 0.1, and precision drops by ≤ 0.02.

## Result (score threshold 0.1, IoU 0.5)
| mode | recall@0.5 | precision@0.5 | predictions |
|---|---|---|---|
| full | 0.977 | 0.941 | 1,528 |
| tiles | 0.982 | 0.468 | 3,092 |
| merged | 0.987 | 0.476 | 3,054 |

Recall gain of merged over full: +0.010 (passes the recall part). Precision change: −0.465 (fails the precision part).

## Decision
**Do not adopt SAHI.** Tiling adds about 1.5 times more predictions per scene. Most of the extra boxes are duplicates or partial boxes that NMS does not remove, so precision falls by half. The recall gain of about 1 point does not justify that loss.

## Notes
- Recall is already 0.977 at the full-image setting, so there is little headroom for tiling to help on these scenes.
- The selection scenes are synthetic. Products here are at a size the full-image model already handles. Real cart photos could have smaller products, and this decision should be revisited on the validation set in step 1-7 if small-object misses appear.
- Output: `outputs/detect/frcnn_synth/sahi/sahi_metrics.json`, `tile_detections.csv`. Code: `orca/sahi_eval.py`.

## Next
1-5 (box refinement) on the full-image detector.
