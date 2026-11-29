#!/usr/bin/env bash
# Usage: bash 1_prepare.sh DATASET
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$PYTHON" -u "$CODE/prepare_dataset.py" --dataset "${1:?dataset id}"
