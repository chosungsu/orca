#!/bin/bash
# E4 (RQ4): DB/학습 증강 7종을 하나씩 제거, 그리고 다운스케일 증강 추가.
# Cut-paste 합성은 빈 카트 배경 이미지가 필요해 아직 구현하지 않았습니다.
set -e
source "$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )/common.sh"
ALL="original random_crop cutout_left cutout_top cutout_right cutout_bottom cutout_center"
for drop in $ALL; do
  keep="[$(for a in $ALL; do [ "$a" != "$drop" ] && printf '%s,' "$a"; done | sed 's/,$//')]"
  python -m orca.train --config configs/baseline.yaml --config "$PATHS" \
    --set "train_augs=$keep" --set "db_augs=$keep" --run-name "e4_no_$drop" "$@"
done
WITH="[$(echo $ALL | tr ' ' ','),downscale]"
python -m orca.train --config configs/baseline.yaml --config "$PATHS" \
  --set "train_augs=$WITH" --set "db_augs=$WITH" --run-name e4_plus_downscale "$@"
