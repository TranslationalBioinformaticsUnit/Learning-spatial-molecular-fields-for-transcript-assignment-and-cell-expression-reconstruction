#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH -J cellseg_train
#SBATCH -o train.%J.out
#SBATCH -e train.%J.err

module load cuda/11.8
cd ../scale_cellseg
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm

set -euo pipefail

TILES_JSON=tiles.json
CACHE_DIR=train_cache
CKPT=output/implicit_field_proposals.pt

echo "===== CACHING TRAINING TILES ====="
python -u cache_train_tiles.py \
  --tiles_json "$TILES_JSON" \
  --out_dir "$CACHE_DIR" \
  --train_tiles 64

echo "===== TRAINING MODEL ====="
python -u train_tiles_cached.py \
  --cache_dir "$CACHE_DIR" \
  --tiles_json "$TILES_JSON" \
  --out_ckpt "$CKPT" \
  --device cuda \
  --epochs 10 --iters_per_epoch 100 --print_every 5

echo "===== DONE ====="


