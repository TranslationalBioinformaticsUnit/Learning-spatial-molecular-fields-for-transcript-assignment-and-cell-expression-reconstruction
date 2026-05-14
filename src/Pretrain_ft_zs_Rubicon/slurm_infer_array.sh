#!/bin/bash

# --array=0-1748 / prostate dataset
# --array=0-781 / brain dataset 1
# --array=0-811 / lung
# --array=0-1244 / colon
# --array=0-855 / brain dataset 2
# --array=0-816 / brain dataset 3
# --array=0-328 / stomach
# --array=0-6595 / kidney
# --array=0-1739 / prostate dataset 2
# --array=0-1678 / prostate liver


#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=50G
#SBATCH -J cellseg_infer
#SBATCH -o infer.%A.out
#SBATCH -e infer.%A.err
#SBATCH --array=0-1678


module load cuda/11.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm
set -euo pipefail

cd /../downstream_task1/preTrainModel_cellseg

TILES_JSON=tiles.json
CKPT=/../downstream_task1/preTrainModel_cellseg/preTrainModel_cellseg/finetune_runs/liver/finetuned_liver_best_cellsegcore.pt
OUT_ROOT=/../downstream_task1/preTrainModel_cellseg/output/tiles
CACHE_DIR=infer_cache

TID=${SLURM_ARRAY_TASK_ID}

echo "==== TILE ${TID} START $(date) ===="

# suggested seed_min_dist_xy; standard = 5 if tissue is very dense reduce it to 3-4 otherwise increase it to 6-7 is very sparse
python infer_tile.py \
  --tiles_json "$TILES_JSON" \
  --tile_id "$TID" \
  --ckpt "$CKPT" \
  --out_root "$OUT_ROOT" \
  --cache_dir "$CACHE_DIR" \
  --eval_chunk 32768 \
  --seed_min_dist_xy 5 \
  --voxel_xy 1.0 --voxel_z 1.0 \
  --knn_k 16 --knn_r 8.0 \
  --device cpu \

echo "==== TILE ${TID} END $(date) ===="








# ################################
# # For very large number of tiles
# ################################

# #!/bin/bash

# # Total tiles by dataset:
# # prostate: 1748 tiles  -> array 0-34   with CHUNK=50
# # brain:     782 tiles  -> array 0-15   with CHUNK=50
# # lung:      812 tiles  -> array 0-16   with CHUNK=50
# # colon:    1245 tiles  -> array 0-24   with CHUNK=50
# # full set: 6596 tiles  -> array 0-131  with CHUNK=50

# #SBATCH --time=330:30:00
# #SBATCH -N 1
# #SBATCH --partition=batch
# #SBATCH --mem=50G
# #SBATCH -J cellseg_infer
# #SBATCH -o infer.%A_%a.out
# #SBATCH -e infer.%A_%a.err
# #SBATCH --array=0-300

# module load cuda/11.8
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate llm
# set -euo pipefail

# cd /../downstream_task1/scale_cellseg

# TILES_JSON=tiles.json
# CKPT=output/implicit_field_proposals.pt
# OUT_ROOT=output/tiles

# CHUNK=300
# MAX_TILE_ID=6595

# ARRAY_ID=${SLURM_ARRAY_TASK_ID}
# START_ID=$((ARRAY_ID * CHUNK))
# END_ID=$((START_ID + CHUNK - 1))

# echo "==== ARRAY TASK ${ARRAY_ID} START $(date) ===="
# echo "Processing tile IDs ${START_ID} to ${END_ID}"

# for TID in $(seq "${START_ID}" "${END_ID}"); do
#     if [ "${TID}" -gt "${MAX_TILE_ID}" ]; then
#         break
#     fi

#     echo "==== TILE ${TID} START $(date) ===="

#     python -u infer_tile.py \
#       --tiles_json "$TILES_JSON" \
#       --tile_id "$TID" \
#       --ckpt "$CKPT" \
#       --out_root "$OUT_ROOT" \
#       --device cpu \
#       --seed_min_dist_xy 5 \
#       --voxel_xy 1.0 --voxel_z 1.0 \
#       --knn_k 16 --knn_r 8.0 \
#       --eval_chunk 4096

#     echo "==== TILE ${TID} END $(date) ===="
# done

# echo "==== ARRAY TASK ${ARRAY_ID} END $(date) ===="