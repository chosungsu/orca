# Step 1-7: cumulative validation test (FAILED the criteria)

## Setup
- Data: the 40 validation scenes (180 ground-truth boxes). This is the first and only use of the validation scenes in this pipeline.
- Model: Faster R-CNN trained on synthetic scenes only (step 1-3). Thresholds and modes were fixed on synthetic data in steps 1-1 to 1-6.
- Validation image size is 1080×1440 (portrait), unlike the 1024×768 synthetic scenes. The detector input is 512 px short side and max 768 px, so products are shrunk more on validation.
- Score threshold 0.1, IoU 0.5 (class-agnostic).

## Result
| mode | recall@0.5 | precision@0.5 | predictions | TP | AP50 | AP75 |
|---|---|---|---|---|---|---|
| full | 0.083 | 0.056 | 269 | 15 | 0.005 | 0.000 |
| +sahi (merged tiles) | 0.400 | 0.030 | 2,439 | 72 | 0.026 | 0.004 |
| +refine | 0.083 | 0.056 | 269 | 15 | 0.005 | 0.000 |
| +judge | 0.078 | 0.053 | 264 | 14 | 0.005 | 0.000 |
| **pipeline** (full + judge) | **0.078** | **0.053** | 264 | 14 | 0.005 | 0.000 |

Criteria (recall ≥ 0.80 and precision ≥ 0.30): **both failed.**

## Diagnosis (input size only, 40 validation scenes, full image)
| min side / max side | recall@0.5 | precision@0.5 |
|---|---|---|
| 512 / 768 (training setting) | 0.083 | 0.056 |
| 768 / 1024 | 0.217 | 0.071 |
| 1024 / 1440 | 0.200 | 0.047 |

- Larger input recovers some recall, but it stays far below 0.80.
- Product box sizes are similar on both sets (median height 149 px on validation, 131 px on synthetic), so the scale difference alone does not explain the gap.
- The likely cause is the domain gap between synthetic scenes built from train close-ups and real cart photos (lighting, real backgrounds, product arrangement). This is not confirmed.
- For comparison, the zero-shot Grounding DINO baseline from step 0 reached recall 0.700 on these same scenes, so the synthetic-trained detector transfers worse than a zero-shot detector.

## Notes
- Choosing the input size or other settings on these 40 scenes would make them a tuning set, not a test set. The diagnosis above is reported only, and no setting was changed to improve the score.
- The judge did not change the outcome (it removed about 5 boxes).

## Decision
Step 1-7 does not pass. The pipeline cannot advance to step 2 as it stands. Options are listed in the chat reply for the user to choose.
