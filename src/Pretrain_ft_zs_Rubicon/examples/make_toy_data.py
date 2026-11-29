#!/usr/bin/env python3
"""Write two small synthetic transcript tables (and a config) to check the installation.

Usage: python examples/make_toy_data.py WORKDIR
The data are random: they test that the pipeline runs, not segmentation quality.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

work = Path(sys.argv[1]).resolve()
(work/'configs').mkdir(parents=True, exist_ok=True)
genes = [f'G{i:02d}' for i in range(40)]
entries = []
for k, name in enumerate(['toy_a', 'toy_b']):
    rng = np.random.default_rng(k)
    centers = rng.uniform(5, 251, (225, 2))
    types = rng.integers(4, size=len(centers))
    cell = rng.integers(len(centers), size=22500)
    xy = centers[cell]+rng.normal(0, 3, (len(cell), 2))
    gene = (types[cell]*10+rng.integers(10, size=len(cell)))
    table = pd.DataFrame({'global_x': xy[:, 0], 'global_y': xy[:, 1], 'global_z': rng.integers(0, 7, len(cell)),
                          'gene': np.array(genes)[gene]})
    path = work/f'{name}.csv'
    table.to_csv(path, index=False)
    entries.append({'id': name, 'raw_path': str(path), 'platform': 'synthetic',
                    'pretraining_source': name == 'toy_a', 'xy_um_per_source_unit': 1.0})
(work/'configs/datasets.json').write_text(json.dumps(entries, indent=2))
print('Toy data written to', work)
