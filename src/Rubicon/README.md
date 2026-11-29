# Rubicon

Cell segmentation of imaging-based spatial transcriptomics from RNA coordinates (optional images). This folder trains a dataset-specific model and segments a sample. For shared pretraining, zero-shot inference and fine-tuning see `pretrain_ft_zs_rubicon`.

## Install

```bash
pip install -r requirements.txt
```

## Quick start

```bash
bash 1_prepare.sh mysample
bash 2_train.sh mysample
bash segment.sh mysample 2
```

Full instructions, input format, outputs and the **optional image-assisted mode** are in [howto.txt](howto.txt).

## Citation

If you use this code, please cite the Rubicon paper (add the reference here).
