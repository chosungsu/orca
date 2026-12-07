#!/bin/bash

# 에러 발생 시 즉시 중단 (Pipestatus 포함)
set -eo pipefail

# 1. 압축 해제할 대상 디렉토리 생성
TARGET_DIR="data"
mkdir -p "$TARGET_DIR"

echo "=== 1. Google Drive에서 train.tar.gz 다운로드 중... ==="
rclone copy "gdrive:NOVA-plj/archive/train.tar.gz" .

# 다운로드 파일 정상 존재 여부 확인
if [ ! -f "train.tar.gz" ]; then
    echo "❌ Error: train.tar.gz 파일 다운로드에 실패했습니다."
    exit 1
fi

echo "=== 2. ./data 디렉토리에 압축 해제 중... ==="
tar -xzvf train.tar.gz -C "$TARGET_DIR"

echo "=== 3. 원본 압축 파일 삭제 중... ==="
rm -f train.tar.gz

echo "=== ✅ 모든 데이터 준비 작업이 완료되었습니다! ==="