#!/bin/bash

# 에러 발생 시 즉시 중단
set -e

# 현재 스크립트의 위치(nova 디렉토리)를 기준으로 루트 프로젝트 경로 계산
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# 파이썬 파일 경로 지정
PYTHON_SCRIPT="$PROJECT_ROOT/scripts/train_data_preparation.py"

echo "=== 1. Python 파일 실행 시작 ==="
echo "Target Script: $PYTHON_SCRIPT"

# Python 스크립트 실행
python "$PYTHON_SCRIPT"

echo "=== ✅ 데이터 준비 작업이 완료되었습니다! ==="