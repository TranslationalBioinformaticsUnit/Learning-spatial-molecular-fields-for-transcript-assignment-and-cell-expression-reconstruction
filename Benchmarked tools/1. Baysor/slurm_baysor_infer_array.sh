#!/bin/bash
#SBATCH --time=96:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=80G
#SBATCH -J baysor_tiles
#SBATCH -o baysor_infer.%A.out
#SBATCH -e baysor_infer.%A.err
#SBATCH --array=0-1739

set -euo pipefail

cd ../downstream_task1/scale_baysor
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm

# IN_CSV=../HumanProstateCancerPatient1_detected_transcripts.csv
# IN_CSV=../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate1_detected_transcripts_S1R1.csv
# IN_CSV=../HumanLungCancerPatient1_detected_transcripts.csv
# IN_CSV=../HumanColonCancerPatient1_detected_transcripts.csv
# IN_CSV=../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate2_detected_transcripts_S1R2.csv
# IN_CSV=../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate3_detected_transcripts_S1R3.csv
# IN_CSV=../cosmx_stomach_tx_file_fov1_modified.csv
# IN_CSV=../xenium_kidney_transcripts_scs_formated_full_modified.csv
# IN_CSV=../HumanProstateCancerPatient2_detected_transcripts.csv
IN_CSV=../HumanLiverCancerPatient1_detected_transcripts.csv

OUT_ROOT=output_baysor/tiles
TILES_JSON=tiles.json
IN_CSV=../HumanLiverCancerPatient1_detected_transcripts.csv
OUT_ROOT=output_baysor/tiles

BAYSOR_BIN=../spatial_transcriptomics/baysor/Baysor/bin/baysor/bin/baysor

TID=${SLURM_ARRAY_TASK_ID}

echo "==== TILE ${TID} START $(date) ===="

python baysor_infer_tile.py \
  --in_csv "$IN_CSV" \
  --tiles_json "$TILES_JSON" \
  --tile_id "$TID" \
  --out_root "$OUT_ROOT" \
  --baysor_bin "$BAYSOR_BIN" \
  --voxel_xy 1.0 --voxel_z 1.0 \
  --min_halo_transcripts 500 \
  --min_poly_area_px 10 \
  --surface_max_cells 5000000 

echo "==== TILE ${TID} END $(date) ===="












# # ################################
# # # For very large number of tiles
# # ################################
# #SBATCH --time=330:30:00
# #SBATCH -N 1
# #SBATCH --partition=batch
# #SBATCH --mem=80G
# #SBATCH -J baysor_tiles
# #SBATCH -o baysor_infer.%A_%a.out
# #SBATCH -e baysor_infer.%A_%a.err
# #SBATCH --array=0-300

# set -euo pipefail

# cd ../downstream_task1/scale_baysor
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate llm

# # IN_CSV choices:
# # IN_CSV=../HumanProstateCancerPatient1_detected_transcripts.csv
# # IN_CSV=../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate1_detected_transcripts_S1R1.csv
# # IN_CSV=../HumanLungCancerPatient1_detected_transcripts.csv
# # IN_CSV=../HumanColonCancerPatient1_detected_transcripts.csv
# # IN_CSV=../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate2_detected_transcripts_S1R2.csv
# # IN_CSV=../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate3_detected_transcripts_S1R3.csv
# # IN_CSV=../cosmx_stomach_tx_file_fov1_modified.csv
# # IN_CSV=../xenium_kidney_transcripts_scs_formated_full_modified.csv
# # IN_CSV=../HumanProstateCancerPatient2_detected_transcripts.csv
# IN_CSV=../HumanLiverCancerPatient1_detected_transcripts.csv

# TILES_JSON=tiles.json
# OUT_ROOT=output_baysor/tiles
# BAYSOR_BIN=../spatial_transcriptomics/baysor/Baysor/bin/baysor/bin/baysor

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

#     python baysor_infer_tile.py \
#       --in_csv "$IN_CSV" \
#       --tiles_json "$TILES_JSON" \
#       --tile_id "$TID" \
#       --out_root "$OUT_ROOT" \
#       --baysor_bin "$BAYSOR_BIN" \
#       --voxel_xy 1.0 --voxel_z 1.0 \
#       --min_halo_transcripts 500 \
#       --min_poly_area_px 10 \
#       --surface_max_cells 5000000

#     echo "==== TILE ${TID} END $(date) ===="
# done

# echo "==== ARRAY TASK ${ARRAY_ID} END $(date) ===="