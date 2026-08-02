#!/bin/bash

# 에러 발생 시 스크립트 중단
set -e

# 현재 스크립트(run.sh)가 위치한 디렉토리 기준 상위 경로(프로젝트 루트) 계산
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# 학습 파이썬 스크립트 경로 지정
TRAIN_SCRIPT="$PROJECT_ROOT/scripts/train.py"

echo "=== 🚀 학습 시작 ==="
echo "Target Script: $TRAIN_SCRIPT"

# Python 학습 스크립트 실행 ($@를 통해 외부에서 넘겨주는 인자 전달 가능)
python "$TRAIN_SCRIPT" "$@"

echo "=== ✅ 학습이 정상적으로 종료되었습니다. ==="