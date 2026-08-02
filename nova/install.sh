#!/bin/bash

# 에러 발생 시 즉시 중단
set -e

echo "=== 1. Build tool 및 필수 패키지 업그레이드 ==="
pip install --upgrade pip setuptools wheel

echo "=== 2. 의존성 패키지 설치 ==="
pip install "rembg[gpu,cli]"
pip install --upgrade albumentations
pip install pytorch-metric-learning
pip install faiss-cpu

echo "=== 3. NumPy 버전 맞춤 (NumPy < 2.0.0) ==="
# 상위 패키지들이 최신 numpy를 의존성으로 끌어오는 경우를 대비해 마지막에 지정 버전으로 조정합니다.
pip install "numpy<2.0.0"

echo "=== ✅ 모든 패키지 설치가 완료되었습니다. ==="