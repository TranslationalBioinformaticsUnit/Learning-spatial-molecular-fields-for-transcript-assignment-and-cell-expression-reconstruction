#!/usr/bin/env python3
"""Report how much of a prepared dataset is covered by a checkpoint's gene vocabulary."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from project import BASE, CODE

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset', required=True)
p.add_argument('--model', type=Path, default=CODE/'weights/shared_seed0/model.pt')
a = p.parse_args()
known = set(torch.load(a.model, map_location='cpu', weights_only=False)['genes'])
genes = pd.read_csv(BASE/'data'/a.dataset/'gene_counts.csv')
mask = genes.gene.isin(known)
print(f'Known genes: {mask.sum()} / {len(genes)}')
print(f'Known molecules: {100*genes[mask].molecules.sum()/genes.molecules.sum():.2f} %')
