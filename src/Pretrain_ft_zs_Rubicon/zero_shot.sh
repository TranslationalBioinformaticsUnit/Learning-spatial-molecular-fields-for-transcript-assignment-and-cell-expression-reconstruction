#!/usr/bin/env bash
# Source-only (zero-shot): segment a new dataset with the shared model, no weight updates.
# Usage: bash zero_shot.sh DATASET DIM [SEED]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DS="${1:?dataset id}"; DIM="${2:?2, 2.5 or 3}"; SEED="${3:-0}"
CKPT="$(shared_checkpoint "$SEED")"; echo "Shared checkpoint: $CKPT"
bash "$CODE/segment.sh" "$DS" "$DIM" zero_shot "$SEED" "$CKPT"
