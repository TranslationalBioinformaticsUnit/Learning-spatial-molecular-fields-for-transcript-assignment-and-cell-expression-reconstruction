#!/bin/bash
#SBATCH --job-name=build_tiles_all
#SBATCH --output=logs/build_tiles_all_%j.out
#SBATCH --error=logs/build_tiles_all_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail

mkdir -p logs

python build_multidataset_tiles.py \
  --manifest dataset_manifest_liver.json \
  --out_root preTrainModel_cellseg/pretrain_data/tiles_all \
  --make_tiles_py make_tiles.py

python make_global_tile_index.py \
  --manifest dataset_manifest_liver.json \
  --tiles_root preTrainModel_cellseg/pretrain_data/tiles_all \
  --out_parquet pretrain_data/tile_index_all.parquet

python build_gene_vocab.py \
  --manifest dataset_manifest_liver.json \
  --out_json preTrainModel_cellseg/pretrain_data/gene_vocab_union.json \
  --max_rows_per_dataset 300000