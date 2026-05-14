#!/bin/bash

#SBATCH --time=120:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=3000G
#SBATCH -J cellseg_infer
#SBATCH -o infer.%A.out
#SBATCH -e infer.%A.err

module load cuda/11.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm
set -euo pipefail

cd ../downstream_task1

echo "==== START $(date) ===="

python evaluation_parameter_ablation_study.py \
  --raw_tx_path ../downstream_task1/datasets/HumanLiverCancerPatient1_detected_transcripts.csv \
  --ablation_root /ibex/project/c2169/Xabier/diffusion/current_model/downstream_task1/scale_cellseg/output_ablation_fullgrid \
  --out_dir ../downstream_task1/EVALUATION_ABLATION_LIVER_MERGED \
  --assignment_name transcript_assignments_global.filtered.parquet \
  --max_purity_transcripts 2000000 \
  --max_boundary_transcripts 1000000 \
  --expected_cell_count 568000

echo "==== END $(date) ===="

