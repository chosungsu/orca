# Step 1-2: synthetic cart scenes (train-only)

## Purpose
Create detector training scenes from the 608 train close-ups only. The 40 validation scenes are not used.

## Method
- Canvas 1024 x 768. Each scene holds 2-8 products (mean 4.95 per scene in train, 4.91 in select).
- Product: the train crop of its annotation, masked by the InSPyReNet foreground mask (`cache/masks_inspy`), scaled to a height of 60-230 px.
- Placement: random position; a new product is rejected if its box overlaps a placed box with IoU > 0.25.
- Background: with probability 0.5, another train image with its product boxes blanked to gray (128), resized to the canvas and blurred. If the blanked area exceeds 20% of the image, that background is rejected and a procedural canvas is used instead. Procedural canvas: color gradient, grid lines, blobs, and noise.
- Cart-frame occluder: with probability 0.35, one product gets a vertical and a horizontal gray band (width 10-25% of the box). Its annotation keeps the full box and is marked `occluded: true`.
- Label: category 1 = product (class-agnostic). The train class id is kept in `label`.
- Ground truth box: tight bounding box of the visible mask.

## Output
| split | scenes | boxes | boxes/scene | occluded boxes | box height range (px) |
|---|---|---|---|---|---|
| train | 3,000 | 14,862 | 4.95 | 1,053 (7.1%) | 24-230 |
| select | 300 | 1,472 | 4.91 | 104 (7.1%) | 22-230 |

Files: `cache/synth/train/`, `cache/synth/select/` (images), `cache/synth/train.json`, `cache/synth/select.json` (COCO). Generated with `python scripts/make_synth_scenes.py --train 3000 --select 300 --seed 0`.

## Visual check
30 random train scenes were checked (`outputs/synth/grid_train_30.png`; red = GT box, green = occluded product). Products are placed on the canvas with boxes matching their visible outline. Occluder bands are visible. Image backgrounds are accepted only when they are mostly clear; no large gray blocks were seen.

## Known limits
- Products are pasted flat; there is no perspective or lighting match.
- The occluder is a simple cross, not a real cart frame.
- Background texture from train images is partly reused, so background cues may be learned.
- Scene statistics (products per scene, box sizes) are chosen by hand, not fitted to the real cart scenes.

## Next
1-3: train the class-agnostic detector on `cache/synth/train.json`, select on `cache/synth/select.json`.
