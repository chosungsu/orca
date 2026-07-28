#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COCO_PATH="$ROOT/data/deformable_detr_coco"
OUTPUT_DIR="exps/r50_deformable_detr_product"

DEVICE="${DEVICE:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
EPOCHS="${EPOCHS:-10}"
LR_DROP="${LR_DROP:-8}"
NUM_QUERIES="${NUM_QUERIES:-100}"

python "$ROOT/scripts/prepare_deformable_detr_data.py"

cd "$ROOT/nova/Deformable-DETR"
python -u main.py \
  --output_dir "$OUTPUT_DIR" \
  --dataset_file coco \
  --coco_path "$COCO_PATH" \
  --device "$DEVICE" \
  --num_classes 110 \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --epochs "$EPOCHS" \
  --lr_drop "$LR_DROP" \
  --num_queries "$NUM_QUERIES" \
  --with_box_refine
