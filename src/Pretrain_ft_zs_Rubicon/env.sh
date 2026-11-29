#!/usr/bin/env bash
# Shared settings. Override by exporting before calling a script.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUBICON_WORKDIR="${RUBICON_WORKDIR:-$PWD}"   # holds configs/ data/ models/ results/
PYTHON="${PYTHON:-python}"
CELLPOSE_PYTHON="${CELLPOSE_PYTHON:-$PYTHON}"       # only for the optional image steps
SHARDS="${SHARDS:-1}"                               # number of pieces the tiles are split into
JOBS="${JOBS:-1}"                                   # shards run at the same time on this machine
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-4}"

# run_shards <python> <script> args...   (appends --shards N --shard i)
run_shards() {
  local py="$1" script="$2"; shift 2
  seq 0 $((SHARDS-1)) | xargs -P "$JOBS" -I{} "$py" -u "$CODE/$script" "$@" --shards "$SHARDS" --shard {}
}

shared_checkpoint() {
  local own="$RUBICON_WORKDIR/models/pretrain/shared/seed$1/model.pt"
  if [[ -n "${SHARED_CKPT:-}" ]]; then echo "$SHARED_CKPT"
  elif [[ -f "$own" ]]; then echo "$own"
  else echo "$CODE/weights/shared_seed0/model.pt"; fi
}
