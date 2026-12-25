#!/usr/bin/env bash
# One CIFAR cell, the POSIX version of cifar_cell.ps1: one pruning method on CIFAR-10 with
# ResNet-20 (default) or VGG-16 (--model vgg16) at open_lth's settings, exactly paired family, both readouts, 40 nulls and 40 matched draws.
# Resumable at the level of one training run.
#
#   scripts/cifar_cell.sh                      # IMP, seed 0, rewind 1000, 95%: theta_k, IMP path, real + draws + nulls
#   scripts/cifar_cell.sh --sign-split         # same cell, stage 2: the sign/magnitude split, 40 more runs
#   scripts/cifar_cell.sh --seed 1 --sign-split            # a replicate, both stages
#   scripts/cifar_cell.sh --rewind 0 --sparsity 0.95       # a different cell: rewind to iteration zero
#   scripts/cifar_cell.sh --method snip --rewind 0         # an initialization-time method; use rewind 0 for those
#   scripts/cifar_cell.sh --rewind lr --sign-split         # learning-rate rewinding (IMP only): the survivors keep
#                                              # their trained values and only the schedule restarts
#   scripts/cifar_cell.sh --device mps ...                 # Apple silicon (MPS)
#   scripts/cifar_cell.sh --cache results/pruning_scores_imp95_rewind0_seed1.jsonl ...
#                                              # its own cache file, for one process per GPU on a node;
#                                              # merge afterwards with scripts/merge_caches.py
#   scripts/cifar_cell.sh --model vgg16 --rewind lr --sign-split  # VGG-16 instead of ResNet-20; results go to
#                                              # results/pruning_vgg16_<method><pct>_rewind<R>_seed<S>.json
#   scripts/cifar_cell.sh --dataset cifar100 --rewind lr --sign-split  # CIFAR-100, same settings; results go to
#                                              # results/pruning_cifar100_<method><pct>_rewind<R>_seed<S>.json
#   scripts/cifar_cell.sh --method snip --rewind 0 --diagnostics-only
#                                              # build the mask only, no training: the smoke test for a method
#
# Every option that changes the training function (device, rewind step, seed) is part of the
# cache fingerprint, so cells never share cached runs across device types or settings. The
# results file is named from the method, the sparsity, the rewind step and the seed, so cells
# never overwrite each other either. IMP at seed 0, rewind 1000 and sparsity 0.95 writes
# results/pruning_cifar_imp95.json. A cell is scored on one device type from start to finish.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"

MODEL=resnet20; DATASET=cifar10; METHOD=imp; SEED=0; REWIND=1000; SPARSITY=0.95
DEVICE="${NULLSPLIT_DEVICE:-cuda}"; SIGN=""; CACHE=""; DIAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --rewind) REWIND="$2"; shift 2 ;;
    --sparsity) SPARSITY="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --cache) CACHE="$2"; shift 2 ;;
    --sign-split) SIGN="--sign-split"; shift ;;
    --diagnostics-only) DIAG="--diagnostics-only"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

PCT="$(python -c "print(round(float('$SPARSITY')*100))")"
# Same naming as cifar_cell.ps1: IMP at 95% rewound to iteration 1000 is pruning_cifar_imp95.json
# for seed 0 and pruning_cifar_imp95_seed<S>.json otherwise; every other cell names its rewind.
# Any model other than ResNet-20, and any dataset other than CIFAR-10, gets its own prefix, so its
# files never enter the ResNet-20/CIFAR-10 macros (emit_tex_numbers.py reads
# results/pruning_cifar_*.json).
CELL="${METHOD}${PCT}_rewind${REWIND}_seed${SEED}"
if [ "$DATASET" != cifar10 ] && [ "$MODEL" != resnet20 ]; then
  OUT="results/pruning_${DATASET}_${MODEL}_${CELL}.json"
elif [ "$DATASET" != cifar10 ]; then
  OUT="results/pruning_${DATASET}_${CELL}.json"
elif [ "$MODEL" != resnet20 ]; then
  OUT="results/pruning_${MODEL}_${CELL}.json"
elif [ "$METHOD" = imp ] && [ "$REWIND" = 1000 ] && [ "$PCT" = 95 ]; then
  if [ "$SEED" = 0 ]; then OUT="results/pruning_cifar_imp95.json"
  else OUT="results/pruning_cifar_imp95_seed${SEED}.json"; fi
else
  OUT="results/pruning_cifar_${METHOD}${PCT}_rewind${REWIND}_seed${SEED}.json"
fi
# --rewind lr is learning-rate rewinding: no theta_k, the mode flag instead; the file is
# results/pruning_cifar_imp95_rewindlr_seed<S>.json and the macros carry the word Lrr.
REWIND_OPT=(--rewind-steps "$REWIND")
if [ "$REWIND" = lr ]; then REWIND_OPT=(--rewind-steps 0 --rewind-mode lr); fi
CACHE_OPT=()
if [ -n "$CACHE" ]; then CACHE_OPT=(--cache "$CACHE"); fi
echo "device $DEVICE, dataset $DATASET, model $MODEL, method $METHOD, seed $SEED, rewind $REWIND, sparsity $SPARSITY -> $OUT ${CACHE:+(cache $CACHE)}"

exec python scripts/run_pruning_case.py \
  --dataset "$DATASET" --model "$MODEL" \
  --epochs 160 --batch-size 128 \
  --optimizer sgd --lr 0.1 --momentum 0.9 --weight-decay 1e-4 \
  --milestones 80 120 --gamma 0.1 \
  "${REWIND_OPT[@]}" \
  --methods "$METHOD" --sparsities "$SPARSITY" \
  --families exact --scores accuracy loss \
  --n-nulls 40 --n-draws 40 \
  --sequential --seed "$SEED" --device "$DEVICE" \
  --out "$OUT" "${CACHE_OPT[@]}" $SIGN $DIAG
