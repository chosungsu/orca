# Step 1-3: class-agnostic detector (Faster R-CNN, synthetic train only)

## Setup
- Model: torchvision Faster R-CNN, MobileNetV3-Large FPN, COCO-pretrained weights (local torch hub cache). Box predictor replaced by a 2-class head (background / product).
- Input: 512 px short side, max 768 px. Backbone blocks 0-8 frozen; blocks 9+ and the heads trained.
- Training data: `cache/synth/train.json`, 3,000 synthetic scenes built from the 608 train close-ups (step 1-2). Augmentation: horizontal flip.
- Optimizer: SGD, momentum 0.9, weight decay 1e-4, lr 0.01 with 200-iteration warmup and cosine decay, batch 4, gradient clip 10.
- Schedule: **4 epochs** (3,000 iterations at batch 4). The plan's 10 epochs were cut to 4 because CPU training took about 2.5 s per iteration (about 2 h total).
- Selection data: `cache/synth/select.json`, 300 synthetic scenes (1,472 boxes). The validation scenes were not used.

## Result (selection scenes, IoU 0.5, class-agnostic)
| score threshold | recall@0.5 | precision@0.5 | predictions |
|---|---|---|---|
| 0.01 | 0.981 | 0.636 | 2,270 |
| 0.05 | 0.977 | 0.889 | 1,617 |
| 0.10 | 0.977 | 0.941 | 1,528 |
| 0.20 | 0.975 | 0.971 | 1,478 |
| 0.30 | 0.973 | 0.984 | 1,455 |
| 0.50 | 0.970 | 0.991 | 1,441 |

AP50 = 0.977. Plan criterion (recall@0.5 ≥ 0.90 on selection): **met** at every threshold.

Files: `outputs/detect/frcnn_synth/` (`last.pt`, `history.csv`, `select_metrics.json`, `select_detections.csv`), log `outputs/detect_frcnn_train.log`.

## Limits (read before using these numbers in the paper)
- The selection scenes come from the same generator and the same 608 products as training. The recall is therefore an in-distribution number, and it says little about real cart photos. The real test is the validation set in step 1-7.
- Synthetic scenes have flat pasted products, so the detector may rely on the paste pattern. Step 1-7 will check this.
- Only 4 epochs were trained; more epochs might change the numbers.
- RetinaNet, the second detector in the plan, has not been trained yet.

## Next
- RetinaNet comparison on the same data (about 2 h CPU, sequential).
- Then 1-4 (SAHI decision), 1-5 (box refinement), 1-6 (product-vs-background judge), 1-7 (cumulative validation test).
