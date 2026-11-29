#!/usr/bin/env bash
# Usage: bash 2_train.sh DATASET [SEED]      (DEVICE=cuda to use a GPU; the paper used cpu)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$PYTHON" -u "$CODE/train_model.py" --mode benchmark --dataset "${1:?dataset id}" --seed "${2:-0}" --device "${DEVICE:-cpu}"
