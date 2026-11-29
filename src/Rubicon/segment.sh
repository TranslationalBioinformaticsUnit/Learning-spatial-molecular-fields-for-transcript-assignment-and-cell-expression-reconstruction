#!/usr/bin/env bash
# Usage: bash segment.sh DATASET DIM [MODE] [SEED] [CHECKPOINT]
#   DIM   2   = planar (RNA z ignored)
#         3   = volumetric XYZ
#         2.5 = XY instances with native z kept (used for annotated crops and image assistance)
#   MODE  benchmark (default) | zero_shot | finetune
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DS="${1:?dataset id}"; DIM="${2:?2, 2.5 or 3}"; MODE="${3:-benchmark}"; SEED="${4:-0}"; CKPT="${5:-}"
args=(--dataset "$DS" --mode "$MODE" --seed "$SEED")
model=(); [[ -n "$CKPT" ]] && model=(--model "$CKPT")
if [[ "$DIM" == "2.5" ]]; then
  run_shards "$PYTHON" infer_target.py "${args[@]}" "${model[@]}"
  "$PYTHON" -u "$CODE/stitch_target.py" "${args[@]}" --shards "$SHARDS" \
      --output-dir "$RUBICON_WORKDIR/results/$MODE/$DS/seed$SEED"
  echo "Result: $RUBICON_WORKDIR/results/$MODE/$DS/seed$SEED/transcript_assignments_global.parquet"
else
  run_shards "$PYTHON" infer_dimensions.py "${args[@]}" "${model[@]}" --dimension "$DIM"
  "$PYTHON" -u "$CODE/stitch_dimensions.py" "${args[@]}" --shards "$SHARDS" --dimension "$DIM"
  echo "Result: $RUBICON_WORKDIR/results/${MODE}_${DIM}d/$DS/seed$SEED/transcript_assignments_global.parquet"
fi
