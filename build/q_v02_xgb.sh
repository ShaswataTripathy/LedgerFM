#!/bin/sh
# v0.2 low-label XGBoost baselines, validation labels thinned like the training labels. Resumable: skips finished tags.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
L=results/baselines_v02.jsonl
for s in 0 1 2; do
  sf=""; [ $s != 0 ] && sf="_s$s"
  for ds in sparkov aml_hi_large aml_hi_medium aml_li_medium; do
    for lf in 0.1 0.01; do
      tag="xgb_lf${lf}${sf}_vl${lf}"
      if grep -F "\"ds\": \"$ds\"" $L 2>/dev/null | grep -qF "\"model\": \"$tag\""; then echo "[skip] $ds $tag"; continue; fi
      echo "[run ] $ds $tag $(date +%H:%M)"
      python -u models/baseline_xgb.py $ds --label-frac $lf --val-label-frac $lf --seed $s --log baselines_v02 || echo "[FAIL] $ds $tag"
    done
  done
done
echo XGB_QUEUE_DONE
