#!/bin/bash
# E1 (RQ1): frozen backbone + kNN, backbone만 바꿔 비교.
set -e
source "$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )/common.sh"
BACKBONES="${BACKBONES:-resnet50_in1k vitb16_in1k clip_vitb16 siglip2_vitb16 dinov2_vits14 dinov2_vitb14 dinov2_vitl14 dinov3_vitb16}"
for b in $BACKBONES; do
  python -m orca.train --config configs/e1_backbone.yaml --config "$PATHS" \
    --set backbone="$b" --run-name "e1_$b" "$@"
done
