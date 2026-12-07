#!/bin/bash
set -e
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "=== 1. pip / setuptools 업그레이드 ==="
pip install --upgrade pip setuptools wheel

echo "=== 2. 의존성 설치 (requirements.txt) ==="
pip install -r "$SCRIPT_DIR/../requirements.txt"

echo "=== ✅ 설치 완료 ==="
