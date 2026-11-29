# Rubicon: pretraining, zero-shot and fine-tuning

Train one shared Rubicon model across samples, apply it unchanged to a new sample, or fine-tune it on the target RNA. The shared checkpoint used in the paper is included in `weights/`.

## Install

```bash
pip install -r requirements.txt
```

## Quick start

```bash
bash 1_prepare.sh mysample
bash zero_shot.sh mysample 2
bash finetune.sh mysample 2
```

Full instructions, input format, outputs and the **optional image-assisted mode** are in [howto.txt](howto.txt).

## Citation

If you use this code, please cite the Rubicon paper (add the reference here).
