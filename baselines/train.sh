#!/usr/bin/env bash
# Retrain one backbone under the composed protocol with the settings behind the
# released checkpoints.
#
#   bash baselines/train.sh <backbone> <benchmark> [gpu]
#     backbone:  edsr lso lformer mimo_sst feinfn knlconv otias specsolver s3o
#     benchmark: cave_x4 cave_x8 harvard_x4 harvard_x8
#
# The code is in third_party/ (lso/ for EDSR and LSO); the x8 benchmarks also need
# `python baselines/make_x8.py data`. Outputs go to runs/<backbone>/<benchmark>.
set -euo pipefail
TOP=$(cd "$(dirname "$0")/.." && pwd)
T=$TOP/third_party
BB=${1:?backbone}; B=${2:?benchmark}
export CUDA_VISIBLE_DEVICES=${3:-0}
# The composed protocol: anisotropic Gaussian * motion PSF, decimation, then t**0.6,
# regenerated from GT for every training and validation patch.
export LSO_REGENERATE_LRHSI=1 LSO_COMPLEX_DEGRAD=1 LSO_CX_GAMMA=0.6
export LSO_PYPHER=$TOP/lso/tools/Pypher.py
PY=${PYTHON:-python}
SF=${B##*_x}
case $B in cave_*) D=cave; H=cave; TE=test_cave ;; harvard_*) D=Harvard; H=harvard; TE=test_harvardv3 ;;
  *) echo "unknown benchmark $B"; exit 64 ;; esac
OUT=$TOP/runs/$BB/$B
mkdir -p "$OUT"
# the upstream training scripts read data/<benchmark> next to their code
for d in "$T"/*/; do
  mkdir -p "$d/data"
  for b in cave_x4 cave_x8 Harvard_x4 Harvard_x8; do ln -sfn "$TOP/data/$b" "$d/data/$b"; done
done

case $BB in
  edsr|lso)  # our EDSR backbone and LSO share lso/; x8 rebuilds its capture from the x4 files
    if [ "$BB" = edsr ]; then EXTRA="--use_flat_ttt_head --guide_dim 96"; else EXTRA="--guide_dim 128"; fi
    cd "$TOP/lso"
    BACKBONE=edsr PYTHONPATH=. $PY scripts/train_$H.py --dataset ${D}_x$SF --dataroot "$TOP/data/${D}_x4" \
      --model lso_x$SF --batchSize 16 --testBatchSize 1 --n_epochs 200 --lr 3e-4 --num_token 8 \
      --num_basis 24 --width 64 --patch_size 4 --n_resblocks 4 $EXTRA --save_root "$OUT" ;;
  lformer|mimo_sst|feinfn)  # Efficient-MIF; logs and weights under third_party/Efficient-MIF/runs
    case $BB in lformer) A=lformer ;; mimo_sst) A=MIMO_SST ;; feinfn) A=FeINFN ;; esac
    cd "$T/Efficient-MIF"
    accelerate launch --config_file configs/huggingface/accelerate.yaml accelerate_run_main.py \
      --arch $A --config_file ${A}_${B}_relaunch --dataset $B -e 200 --val_n_epoch 20 \
      --warm_up_epochs 10 --checkpoint_every_n 20 --ckpt_max_limit 5 -b 16 --num_worker 4 \
      --aug_probs 0. 0. --loss l1ssim --logger_on --log_metrics --comment cx_${B}_$A ;;
  knlconv)
    cd "$T/KNLNet"
    $PY train_$B.py --model_folder "$OUT" --epochs 200 --batch_size 8 ;;
  otias)
    case $B in cave_x4) S=train_lso_cave ;; cave_x8) S=train_lso_cave_x8 ;;
      harvard_x4) S=train_lso_harvard ;; harvard_x8) S=train_lso_harvard_x8 ;; esac
    cd "$T/OTIAS"
    $PY $S.py --data-root data/${D}_x$SF --output-dir "$OUT" --epochs 200 --batch-size 16 \
      --num-workers 4 --lr 1e-4 --weight-decay 1e-4 --val-max-batches 0 --save-every 50 ;;
  specsolver)  # keeps BestModel.pth by test-split PSNR, as upstream SpecSolver does
    case $B in cave_x4) S=SpecSolver_Train_cave_x4_lso ;; cave_x8) S=SpecSolver_Train_cave_x8 ;;
      harvard_x4) S=SpecSolver_Train_Harvard_x4_lso ;; harvard_x8) S=SpecSolver_Train_Harvard_x8 ;; esac
    cd "$T/SpecSolver"
    $PY Train/$S.py --save_root "$OUT" ;;
  s3o)  # needs the official mamba-ssm CUDA kernels; keeps the best validation checkpoint
    case $B in cave_x4) S=train_cave_h5 ;; cave_x8) S=train_cave_x8_h5 ;;
      harvard_x4) S=train_harvard_h5 ;; harvard_x8) S=train_harvard_x8_h5 ;; esac
    if [ $D = cave ]; then XA="--sel_max 0.10"; else XA="--sel_max 0.05 --n_layers 1"; fi
    cd "$T/S3O"
    S3O_REGEN_GAUSS_SF=$SF $PY -u train/$S.py \
      --train_h5 "data/${D}_x$SF/train_$H(with_up)x$SF.h5" \
      --val_h5 "data/${D}_x$SF/validation_$H(with_up)x$SF.h5" \
      --test_h5 "data/${D}_x$SF/${TE}(with_up)x$SF.h5" --eval_on val --ckpt_dir "$OUT" \
      --epochs 200 --batch_size 12 --lr 6e-4 --milestones 40 80 120 160 --gamma 0.9 --seed 24 \
      --workers 4 --sel_warmup 0.10 --sel_ramp 0.20 --grad_clip 1.0 --max_iters 0 --eval_imgs 0 $XA ;;
  *) echo "unknown backbone $BB"; exit 64 ;;
esac
