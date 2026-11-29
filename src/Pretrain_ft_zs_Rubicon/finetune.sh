#!/usr/bin/env bash
# Fine-tune the shared model on the target RNA (1 pass + occupancy calibration), then segment it.
# Usage: bash finetune.sh DATASET DIM [SEED]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DS="${1:?dataset id}"; DIM="${2:?2, 2.5 or 3}"; SEED="${3:-0}"
CKPT="$(shared_checkpoint "$SEED")"; echo "Shared checkpoint: $CKPT"
"$PYTHON" -u "$CODE/train_model.py" --mode finetune --dataset "$DS" --seed "$SEED" --init "$CKPT" --device "${DEVICE:-cpu}"
bash "$CODE/segment.sh" "$DS" "$DIM" finetune "$SEED"
