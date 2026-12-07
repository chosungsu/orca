#!/bin/bash
# 베이스라인 학습 + 평가 (시드 3개). 추가 인자는 orca.train에 그대로 전달됩니다.
#   nova/run.sh --set epochs=30 --run-name baseline_e30
set -e
source "$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )/common.sh"
python -m orca.train --config configs/baseline.yaml --config "$PATHS" "$@"
