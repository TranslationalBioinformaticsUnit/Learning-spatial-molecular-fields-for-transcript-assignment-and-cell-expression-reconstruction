#!/bin/bash
#SBATCH --job-name=pretrain_multi
#SBATCH --output=logs/pretrain_multi_%j.out
#SBATCH --error=logs/pretrain_multi_%j.err
#SBATCH --time=330:00:00
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G

# #SBATCH --time=330:30:00
# #SBATCH -N 1
# #SBATCH --partition=batch
# #SBATCH --mem=1000G

set -euo pipefail

mkdir -p logs
mkdir -p preTrainModel_cellseg/pretrain_runs
mkdir -p preTrainModel_cellseg/pretrain_data

python train_pretrained_multidataset.py \
  --manifest datasets_manifest.json \
  --out_ckpt preTrainModel_cellseg/pretrain_runs/pretrained_multidataset_best.pt \
  --out_gene_vocab_json preTrainModel_cellseg/pretrain_data/gene_vocab_union.json \
  --device cuda \
  --seed 0 \
  --amp \
  --epochs 20 \
  --iters_per_epoch 100 \
  --print_every 5 \
  --csv_chunksize 2000000 \
  --skip_blank \
  --voxel_xy 1.0 \
  --voxel_z 1.0 \
  --dens_sigma_xy 0.8 \
  --dens_sigma_z 0.4 \
  --pseudo_rel_thr 0.010 \
  --pseudo_abs_thr 0.0 \
  --center_min_dist_xy 1 \
  --center_min_dist_z 1 \
  --pseudo_max_centers 0 \
  --center_tgt_sigma_xy 1.5 \
  --center_tgt_sigma_z 0.8 \
  --fg_soft_q 0.995 \
  --fg_soft_log \
  --fg_bin_thr 0.25 \
  --emb_dim 64 \
  --attn_sigma 3.0 \
  --attn_count_beta 0.75 \
  --empty_logit -10.0 \
  --offset_max 32.0 \
  --knn_k 16 \
  --knn_r 8.0 \
  --batch_occ 4096 \
  --batch_center 4096 \
  --lr 2e-3 \
  --focal_weight 1.0 \
  --mse_weight 0.75 \
  --dice_weight 0.5 \
  --center_weight 1.0 \
  --tv_weight 0.05 \
  --off_weight 1.0 \
  --off_smooth_weight 0.10 \
  --off_sup_max_dist 25.0 \
  --off_sup_fg_min 0.15 \
  --tv_crop_x 16 \
  --tv_crop_y 16 \
  --tv_crop_z 4 \
  --max_rows_gene_vocab 300000 \
  --max_rows_gene_mask 300000




  