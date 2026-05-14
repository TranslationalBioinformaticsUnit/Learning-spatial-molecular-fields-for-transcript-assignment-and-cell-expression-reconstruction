#!/bin/bash
#SBATCH --time=120:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=120G
#SBATCH -J merge_build_filter_ablation
#SBATCH -o merge_build_filter_%A_%a.out
#SBATCH -e merge_build_filter_%A_%a.err
#SBATCH --array=0-242%100

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm

cd ../downstream_task1/scale_cellseg

################################
# Paths / settings
################################
ABLATION_ROOT=output_ablation_fullgrid/
TILES_JSON=tiles.json
MIN_TRANSCRIPTS=25

################################
# Build list of config folders
################################
RUN_DIRS=($(ls -d ${ABLATION_ROOT}/vx*))
N_RUNS=${#RUN_DIRS[@]}

TASK_ID=${SLURM_ARRAY_TASK_ID}

if (( TASK_ID >= N_RUNS )); then
  echo "Task ${TASK_ID} >= ${N_RUNS}, exiting."
  exit 0
fi

RUN_DIR=${RUN_DIRS[$TASK_ID]}

echo "========================================"
echo "TASK ID: $TASK_ID"
echo "RUN: $RUN_DIR"
echo "START: $(date)"
echo "========================================"

################################
# 1) Merge tiles
################################
python merge_tiles.py \
  --tiles_json "$TILES_JSON" \
  --tiles_root "$RUN_DIR" \
  --out_parquet "$RUN_DIR/tile_local_to_global.parquet" \
  --iou_thr 0.05 \
  --min_overlap_vox 8

################################
# 2) Build global assignments
################################
python build_global_assignments.py \
  --tiles_root "$RUN_DIR" \
  --mapping_parquet "$RUN_DIR/tile_local_to_global.parquet" \
  --out_parquet "$RUN_DIR/transcript_assignments_global.parquet"

################################
# 3) Filter cells
################################
python filter_global_cells_by_transcripts.py \
  --in_assignments "$RUN_DIR/transcript_assignments_global.parquet" \
  --min_transcripts "$MIN_TRANSCRIPTS" \
  --out_keep_ids "$RUN_DIR/keep_global_cell_ids.npy" \
  --out_filtered "$RUN_DIR/transcript_assignments_global.filtered.parquet"

echo "DONE: $RUN_DIR"
echo "END: $(date)"