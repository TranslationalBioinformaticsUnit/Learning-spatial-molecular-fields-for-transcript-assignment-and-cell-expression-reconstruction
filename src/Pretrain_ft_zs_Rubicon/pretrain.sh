#!/usr/bin/env bash
# Train ONE shared model on all datasets flagged "pretraining_source": true (each already prepared).
# Usage: bash pretrain.sh [SEED]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$PYTHON" -u "$CODE/train_model.py" --mode pretrain --seed "${1:-0}" --device "${DEVICE:-cpu}"
