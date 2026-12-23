#!/bin/sh
# Trains clotgpt and nanoGPT with the same settings, then compares them. Name steps to run only those:
#   compare/run.sh [blood] [nanogpt] [report]
# Settings come from the environment, such as DEVICE=mps for nanoGPT on a Mac's GPU.
set -eu
cd "$(dirname "$0")/.."

: "${CLOTGPT:=./clotgpt}" "${OUT:=out/compare}" "${DEVICE:=cpu}" "${N_LAYER:=4}" "${N_HEAD:=4}" "${N_EMBD:=192}" "${BLOCK_SIZE:=128}"
: "${BATCH_SIZE:=24}" "${DROPOUT:=0.1}" "${MAX_ITERS:=3000}" "${EVAL_INTERVAL:=250}"

for step in ${*:-blood nanogpt report}; do
  case $step in
    blood)
      "$CLOTGPT" train --out-dir "$OUT/blood" --keep-all \
        --n-layer "$N_LAYER" --n-head "$N_HEAD" --n-embd "$N_EMBD" --block-size "$BLOCK_SIZE" \
        --batch-size "$BATCH_SIZE" --dropout "$DROPOUT" --max-iters "$MAX_ITERS" \
        --eval-interval "$EVAL_INTERVAL" ;;
    nanogpt)
      uv run compare/nanogpt.py "$OUT/nanogpt" --device="$DEVICE" --eval_iters=20 \
        --n_layer="$N_LAYER" --n_head="$N_HEAD" --n_embd="$N_EMBD" --block_size="$BLOCK_SIZE" \
        --batch_size="$BATCH_SIZE" --dropout="$DROPOUT" --max_iters="$MAX_ITERS" \
        --lr_decay_iters="$MAX_ITERS" --eval_interval="$EVAL_INTERVAL" ;;
    report)
      "$CLOTGPT" compare --blood "$OUT/blood" --nanogpt "$OUT/nanogpt" --out-dir docs ;;
    *) echo "unknown step: $step" >&2; exit 2 ;;
  esac
done
