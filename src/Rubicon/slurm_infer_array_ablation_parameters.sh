#!/bin/bash

#SBATCH --time=120:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=50G
#SBATCH -J cellseg_ablation
#SBATCH -o infer_ablation.out
#SBATCH -e infer_ablation.err

# Full grid:
#   VOXEL_XY:   3 values
#   KNN_R:      3 values
#   FG_THR:     3 values
#   CENTER_THR: 3 values
#   SEED_DIST:  3 values
# => N_CFG = 3*3*3*3*3 = 243
#
# With N_TILES=1679 and CHUNK=840:
#   N_CHUNKS = ceil(1679/840) = 2
#   TOTAL_TASKS = 243 * 2 = 486
#
# This is ideal if you can run ~400-500 jobs in parallel.
#SBATCH --array=0-485

source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm
set -euo pipefail

cd ../downstream_task1/scale_cellseg

################################
# Paths
################################
TILES_JSON=tiles.json
CKPT=output/implicit_field_proposals.pt
CACHE_DIR=infer_cache
BASE_OUT=output_ablation_fullgrid

################################
# Dataset size
################################
N_TILES=1679

################################
# Chunking
################################
CHUNK=840
N_CHUNKS=$(( (N_TILES + CHUNK - 1) / CHUNK ))

################################
# Full ablation grid
# Includes your current baseline:
# voxel_xy=1.0, knn_r=8.0, fg=0.65, center=0.15, seed=5
################################
VOXEL_XY_LIST=(1.0 1.5 2.0)
KNN_R_LIST=(6.0 8.0 12.0)
FG_THR_LIST=(0.40 0.55 0.65)
CENTER_THR_LIST=(0.10 0.15 0.25)
SEED_DIST_LIST=(3 5 7)

################################
# Fixed parameters
################################
VOXEL_Z=1.0
KNN_K=16
EVAL_CHUNK=32768
DEVICE=cpu
SEED_DIST_Z=1
MAX_CENTERS=10000
ASSIGN_DIST=8.0
MIN_VOXELS=20

################################
# Derived sizes
################################
N_VOX=${#VOXEL_XY_LIST[@]}
N_KNNR=${#KNN_R_LIST[@]}
N_FG=${#FG_THR_LIST[@]}
N_CENTER=${#CENTER_THR_LIST[@]}
N_SEED=${#SEED_DIST_LIST[@]}

N_CFG=$(( N_VOX * N_KNNR * N_FG * N_CENTER * N_SEED ))
TOTAL_TASKS=$(( N_CFG * N_CHUNKS ))

TASK_ID=${SLURM_ARRAY_TASK_ID}

if (( TASK_ID >= TOTAL_TASKS )); then
  echo "Task ${TASK_ID} >= TOTAL_TASKS ${TOTAL_TASKS}; exiting."
  exit 0
fi

################################
# Map task -> config + tile chunk
################################
CFG_IDX=$(( TASK_ID / N_CHUNKS ))
CHUNK_IDX=$(( TASK_ID % N_CHUNKS ))

START_ID=$(( CHUNK_IDX * CHUNK ))
END_ID=$(( START_ID + CHUNK - 1 ))
if (( END_ID >= N_TILES )); then
  END_ID=$(( N_TILES - 1 ))
fi

################################
# Unravel CFG_IDX
################################
IDX_VOX=$(( CFG_IDX / (N_KNNR * N_FG * N_CENTER * N_SEED) ))
REM=$(( CFG_IDX % (N_KNNR * N_FG * N_CENTER * N_SEED) ))

IDX_KNNR=$(( REM / (N_FG * N_CENTER * N_SEED) ))
REM=$(( REM % (N_FG * N_CENTER * N_SEED) ))

IDX_FG=$(( REM / (N_CENTER * N_SEED) ))
REM=$(( REM % (N_CENTER * N_SEED) ))

IDX_CENTER=$(( REM / N_SEED ))
IDX_SEED=$(( REM % N_SEED ))

VOXEL_XY=${VOXEL_XY_LIST[$IDX_VOX]}
KNN_R=${KNN_R_LIST[$IDX_KNNR]}
FG_THR=${FG_THR_LIST[$IDX_FG]}
CENTER_THR=${CENTER_THR_LIST[$IDX_CENTER]}
SEED_DIST=${SEED_DIST_LIST[$IDX_SEED]}

RUN_NAME="vx${VOXEL_XY}_kr${KNN_R}_fg${FG_THR}_ct${CENTER_THR}_sd${SEED_DIST}"
OUT_ROOT="${BASE_OUT}/${RUN_NAME}"

mkdir -p "$OUT_ROOT"

echo "==== ARRAY TASK ${TASK_ID} START $(date) ===="
echo "CFG_IDX      : $CFG_IDX / $((N_CFG-1))"
echo "CHUNK_IDX    : $CHUNK_IDX / $((N_CHUNKS-1))"
echo "Tiles        : $START_ID to $END_ID"
echo "RUN_NAME     : $RUN_NAME"
echo "OUT_ROOT     : $OUT_ROOT"
echo "CACHE_DIR    : $CACHE_DIR"
echo "voxel_xy     : $VOXEL_XY"
echo "voxel_z      : $VOXEL_Z"
echo "knn_k        : $KNN_K"
echo "knn_r        : $KNN_R"
echo "eval_chunk   : $EVAL_CHUNK"
echo "fg_thr       : $FG_THR"
echo "center_thr   : $CENTER_THR"
echo "seed_dist_xy : $SEED_DIST"
echo "seed_dist_z  : $SEED_DIST_Z"
echo "max_centers  : $MAX_CENTERS"
echo "assign_dist  : $ASSIGN_DIST"
echo "min_voxels   : $MIN_VOXELS"

for TID in $(seq "$START_ID" "$END_ID"); do
  echo "---- TILE ${TID} START $(date) ----"

  python infer_tile.py \
    --tiles_json "$TILES_JSON" \
    --tile_id "$TID" \
    --ckpt "$CKPT" \
    --out_root "$OUT_ROOT" \
    --cache_dir "$CACHE_DIR" \
    --eval_chunk "$EVAL_CHUNK" \
    --voxel_xy "$VOXEL_XY" \
    --voxel_z "$VOXEL_Z" \
    --knn_k "$KNN_K" \
    --knn_r "$KNN_R" \
    --decode_fg_thr "$FG_THR" \
    --center_thr "$CENTER_THR" \
    --seed_min_dist_xy "$SEED_DIST" \
    --seed_min_dist_z "$SEED_DIST_Z" \
    --max_centers "$MAX_CENTERS" \
    --decode_assign_max_dist "$ASSIGN_DIST" \
    --decode_min_instance_voxels "$MIN_VOXELS" \
    --device "$DEVICE"

  echo "---- TILE ${TID} END $(date) ----"
done

echo "==== ARRAY TASK ${TASK_ID} END $(date) ===="