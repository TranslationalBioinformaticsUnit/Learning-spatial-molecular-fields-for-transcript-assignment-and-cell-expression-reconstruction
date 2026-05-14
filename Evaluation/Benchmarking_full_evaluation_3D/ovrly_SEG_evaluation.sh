#!/bin/bash
# #SBATCH --time=96:30:00
# #SBATCH -N 1
# #SBATCH --partition=batch
# #SBATCH --mem=1000G
# #SBATCH -J ovrlpy_seg_eval
# #SBATCH -o ovrlpy_seg_eval.%A.out
# #SBATCH -e ovrlpy_seg_eval.%A.err

# set -euo pipefail

# cd ../downstream_task1
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate llm

# SCRIPT=../downstream_task1/ovrlpy_SEG_evaluation.py

# echo "==== JOB START $(date) ===="
# python -u "$SCRIPT"
# echo "==== JOB END $(date) ===="








#!/bin/bash
#SBATCH --time=30:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=1000G
#SBATCH -J ovrlpy_seg_eval_multi
#SBATCH -o ovrlpy_seg_eval_multi.%A.out
#SBATCH -e ovrlpy_seg_eval_multi.%A.err

set -euo pipefail

cd ../downstream_task1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm

SCRIPT=../downstream_task1/ovrlpy_SEG_evaluation.py

# -------------------------
# DEFINE INPUT DATASET
# -------------------------
RAW_TX_PATH="../downstream_task1/datasets/HumanProstateCancerPatient2_detected_transcripts.csv"

# -------------------------
# DEFINE OUTPUT DIR
# -------------------------
OUT_DIR="../downstream_task1/EVALUATION"

# -------------------------
# DEFINE SEGMENTATIONS (ANY NUMBER)
# -------------------------
SEGMENTATIONS=(
"OurMethod_baseline=../downstream_task1/scale_cellseg/output_liver_dataset/transcript_assignments_global.filtered.parquet"
"OurMethod_p_ft=../downstream_task1/preTrainModel_cellseg/output_p_ft_liver_dataset/transcript_assignments_global.filtered.parquet"
"OurMethod_p_zs=../downstream_task1/preTrainModel_cellseg/output_p_zs_liver_dataset/transcript_assignments_global.filtered.parquet"
"Baysor=../downstream_task1/scale_baysor/output_baysor_liver_dataset/transcript_assignments_global.parquet"
"Proseg=../downstream_task1/scale_proseg/output_proseg_liver_dataset/transcript_assignments_global.parquet"
)

echo "==== JOB START $(date) ===="
echo "RAW_TX_PATH: $RAW_TX_PATH"
echo "OUT_DIR: $OUT_DIR"
echo "N segmentations: ${#SEGMENTATIONS[@]}"

python -u "$SCRIPT" \
    --raw-tx-path "$RAW_TX_PATH" \
    --out-dir "$OUT_DIR" \
    --segmentations "${SEGMENTATIONS[@]}"

echo "==== JOB END $(date) ===="