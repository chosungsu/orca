#!/bin/bash
# E2 (RQ2): frozen kNN / SimpleShot CL2N / ArcFace / projection-only / Sub-center ArcFace.
# E3 (크기·학습 장수 구간별 정확도)는 각 실행의 summary.csv에 by_size/, by_shots/ 항목으로 함께 저장됩니다.
set -e
source "$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )/common.sh"
python -m orca.train --config configs/e1_backbone.yaml --config "$PATHS" --run-name e2_frozen "$@"
python -m orca.train --config configs/e2_frozen_cl2n.yaml --config "$PATHS" "$@"
for c in e2_arcface e2_proj_only; do
  python -m orca.train --config configs/baseline.yaml --config "configs/$c.yaml" --config "$PATHS" "$@"
done
python -m orca.train --config configs/baseline.yaml --config "$PATHS" --run-name e2_subcenter "$@"
