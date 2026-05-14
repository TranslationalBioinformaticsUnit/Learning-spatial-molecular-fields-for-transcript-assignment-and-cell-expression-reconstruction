#!/bin/bash
#SBATCH --job-name=finetune_ds
#SBATCH --output=logs/finetune_%j.out
#SBATCH --error=logs/finetune_%j.err
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --constraint=[a100|v100]




set -euo pipefail

mkdir -p logs

TARGET_DATASET="liver"

python finetune_on_dataset.py \
  --manifest dataset_manifest_liver.json \
  --tile_index pretrain_data/tile_index_all.parquet \
  --gene_vocab_json preTrainModel_cellseg/pretrain_data/gene_vocab_union.json \
  --pretrained_ckpt preTrainModel_cellseg/pretrain_runs/pretrained_multidataset_best.pt \
  --dataset_id ${TARGET_DATASET} \
  --out_dir preTrainModel_cellseg/finetune_runs/${TARGET_DATASET} \
  --device cuda \
  --seed 0 \
  --epochs 10 \
  --steps_per_epoch 100 \
  --val_steps 0 \
  --val_frac 0.0 \
  --max_tiles 64 \
  --lr 5e-5 \
  --weight_decay 1e-4 \
  --voxel_xy 1.0 \
  --voxel_z 1.0 \
  --csv_chunksize 2000000 \
  --skip_blank