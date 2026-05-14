#!/bin/bash

#SBATCH --time=108:00:00
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH --mem=100G
#SBATCH -J cellseg_infer
#SBATCH -o infer.%A.out
#SBATCH -e infer.%A.err

module load cuda/11.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm
set -euo pipefail

cd ../downstream_task1

echo "==== START $(date) ===="

python DOWNSTREAM_MODEL_EVALUATION.py \
  --out_dir ../downstream_task1/DOWNSTREAM_MODEL_EVALUATION_liver \
  --tool our_model=../downstream_task1/scale_cellseg/output_liver_dataset/transcript_assignments_global.filtered.parquet \
  --tool baysor=../downstream_task1/scale_baysor/output_baysor_liver_dataset/transcript_assignments_global.parquet \
  --tool proseg=../downstream_task1/scale_proseg/output_proseg_liver_dataset/transcript_assignments_global.parquet \
  --k_values 8,12,16,20 \
  --plot_k 12 \
  --top_genes_svg 200 \
  --min_tx_svg 100 \
  --bin_xy 20 \
  --neighbor_k 8 \
  --knn_algorithm kd_tree \
  --top_markers_per_cluster 5 \
  --n_boot 8 \
  --frac_cells 0.8 \
  --spatial_point_size 1.5 \
  --spatial_alpha 0.35 \
  --spatial_elev 24 \
  --spatial_azim 38 \
  --real_slices 0,1,2,3,4,5,6 \
  --seed 0

echo "==== END $(date) ===="


