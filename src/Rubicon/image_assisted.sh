#!/usr/bin/env bash
# OPTIONAL image-assisted segmentation.
# Usage: bash image_assisted.sh DATASET IMAGE_CONFIG.json [MODE] [SEED]
# Needs the RNA-only 2.5D result first:  bash segment.sh DATASET 2.5 MODE SEED
# Use the same SHARDS value as in that step.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DS="${1:?dataset id}"; CFG="${2:?image config json}"; MODE="${3:-benchmark}"; SEED="${4:-0}"
run_shards "$CELLPOSE_PYTHON" make_image_proposals.py --dataset "$DS" --image-config "$CFG"
run_shards "$PYTHON" decode_image_prior.py --dataset "$DS" --mode "$MODE" --seed "$SEED"
for kind in image_assisted image_only; do
  "$PYTHON" -u "$CODE/stitch_target.py" --dataset "$DS" --mode "$MODE" --seed "$SEED" --shards "$SHARDS" \
      --output-dir "$RUBICON_WORKDIR/results/$kind/$MODE/$DS/seed$SEED"
done
echo "Image-assisted: $RUBICON_WORKDIR/results/image_assisted/$MODE/$DS/seed$SEED/"
echo "Image-only control: $RUBICON_WORKDIR/results/image_only/$MODE/$DS/seed$SEED/"
