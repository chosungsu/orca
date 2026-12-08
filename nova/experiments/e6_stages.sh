#!/bin/bash
# 권장 학습 절차 1·2·3·5·6단계와 E6 어블레이션 (학습 범위, DAFA 어텐션, 손실, 다중 스케일 DB).
# 모든 단계는 selection: holdout이라 같은 검증 장면 절반에 보고합니다.
set -e
source "$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )/common.sh"
run() { python -m orca.train --config "$PATHS" "$@"; }

# 1. 학습 없는 기준선: cls vs 박스 영역 패치 평균
run --config configs/stages/s1_frozen.yaml --run-name s1_frozen_cls "$@"
run --config configs/stages/s1_frozen.yaml --set pooling=patch_mean --set region_pad=0 \
    --run-name s1_frozen_patch "$@"
# 2. 헤드만 학습
run --config configs/stages/s2_head_only.yaml "$@"
# 3. DAFA 어텐션 + 손실 비교
run --config configs/stages/s3_adapter.yaml "$@"
run --config configs/stages/s3_adapter.yaml --set loss=triplet --run-name s3_adapter_triplet "$@"
run --config configs/stages/s3_adapter.yaml --set loss=infonce --run-name s3_adapter_infonce "$@"
# 5. 다중 스케일 DB
run --config configs/stages/s5_multiscale_db.yaml "$@"
# 6. LP-FT (3단계 Sub-center 체크포인트에서 시작)
run --config configs/stages/s6_lpft.yaml "$@"
# 비교용: 백본 전체 미세조정 (기존 방식)
run --config configs/baseline.yaml --set selection=holdout --run-name e6_full_ft "$@"
