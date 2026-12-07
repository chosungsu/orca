#!/bin/bash
# Crop cache 생성: 학습 bbox crop + 검증 GT 박스별 영역. 원본 이미지는 수정하지 않습니다.
set -e
source "$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )/common.sh"
python -m orca.prepare --config "$PATHS" "$@"
