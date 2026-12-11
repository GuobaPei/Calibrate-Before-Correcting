#!/usr/bin/env bash
# The UTAL control for one protocol and benchmark, with the paper's settings: train UTAL's
# fusion network, meta-train its adaptor, then score the open-loop output, UTAL's corrector and ours.
#
#   bash baselines/utal/run.sh <gaussian|composed> <benchmark> [gpu]
#
# Needs baselines/setup.sh (it fetches UTAL); the supplied-Gaussian x8 runs also need
# `python baselines/make_x8.py data`. Outputs go to runs/utal/<protocol>_<benchmark>.
set -euo pipefail
TOP=$(cd "$(dirname "$0")/../.." && pwd)
P=${1:?protocol}; B=${2:?benchmark}; GPU=${3:-0}
PY=${PYTHON:-python}
SF=${B##*_x}
case $B in cave_*) D=cave; S=cave ;; harvard_*) D=Harvard; S=harvard ;; *) echo "unknown benchmark $B"; exit 64 ;; esac
U=$TOP/baselines/utal
OUT=$TOP/runs/utal/${P}_$B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $P in
  gaussian)  # UTAL's randomized blur pool plus the protocol's Gaussian for one batch in six
    TRAIN="$TOP/data/${D}_x$SF/train_${S}(with_up)x$SF.h5"
    $PY $U/fusion_gaussian.py --train-h5 "$TRAIN" --sf $SF --epochs 300 --batch 6 --gpu $GPU --out $OUT/fusion
    $PY $U/meta_gaussian.py --fusion-ckpt $OUT/fusion/utal_fusion_last.pth --train-h5 "$TRAIN" \
      --sf $SF --epochs 200 --batch 16 --gpu $GPU --out $OUT/meta ;;
  composed)  # every batch from the composed operator; the x8 runs rebuild it from the x4 files
    TRAIN="$TOP/data/${D}_x4/train_${S}(with_up)x4.h5"; VAL="$TOP/data/${D}_x4/validation_${S}(with_up)x4.h5"
    $PY $U/fusion_composed.py --train-h5 "$TRAIN" --val-h5 "$VAL" --ds-cfg ${D}_x$SF --sf $SF \
      --epochs 300 --batch 6 --exact-prob 1.0 --gpu $GPU --out $OUT/fusion
    $PY $U/meta_composed.py --fusion-ckpt $OUT/fusion/utal_fusion_last.pth --train-h5 "$TRAIN" \
      --ds-cfg ${D}_x$SF --sf $SF --epochs 200 --batch 16 --exact-prob 1.0 --gamma-hat 0.6 \
      --gpu $GPU --out $OUT/meta ;;
  *) echo "unknown protocol $P"; exit 64 ;;
esac
$PY $U/eval_$P.py --fusion-ckpt $OUT/fusion/utal_fusion_last.pth \
  --meta-ckpt $OUT/meta/utal_meta_adaptor_full.pth --bench $B --gpu $GPU --csv $OUT/result.csv
