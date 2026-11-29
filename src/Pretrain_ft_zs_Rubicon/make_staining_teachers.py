#!/usr/bin/env python3
"""Build automatic staining teachers for training from image crops (needs cellpose 3).

Input: one folder per crop containing
    dapi.tif, cb1.tif [, cb2.tif, cb3.tif ...]   registered images at 0.108 um/pixel
    rna_spots.csv                                columns x, y (crop pixels), global_z, gene
No manual annotation is read. The training code assumes 0.108 um/pixel.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from tifffile import imread, imwrite
from cellpose import models
from prepare_dataset import tokenize

PIXEL = .108


def norm(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x-lo)/max(hi-lo, 1e-6), 0, 1).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--crops', type=Path, required=True, help='folder holding one sub-folder per crop')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    folders = sorted(f for f in a.crops.iterdir() if (f/'rna_spots.csv').exists())
    if not folders:
        raise SystemExit('No crop folders with rna_spots.csv')
    tables = []
    for folder in folders:
        spots = pd.read_csv(folder/'rna_spots.csv')
        tables.append(spots[~spots.gene.str.startswith('Blank')].copy())
    vocabulary = sorted(set().union(*[set(t.gene) for t in tables]))
    g2i = {g: i for i, g in enumerate(vocabulary)}
    a.output.mkdir(parents=True, exist_ok=True)
    model = models.CellposeModel(gpu=a.gpu, model_type='cyto3')
    records = []
    for i, (folder, spots) in enumerate(zip(folders, tables)):
        dapi = norm(imread(folder/'dapi.tif'))
        boundary = sorted(folder.glob('cb*.tif'))
        if not boundary:
            raise SystemExit(f'{folder}: no cb*.tif membrane channel')
        membrane = np.maximum.reduce([norm(imread(f)) for f in boundary])
        labels = model.eval(np.stack([membrane, dapi], axis=-1), diameter=60, channels=[1, 2],
                            flow_threshold=.4, cellprob_threshold=0., batch_size=8, normalize=False)[0]
        labels = labels.astype(np.int32)
        imwrite(a.output/f'{folder.name}_labels.tif', labels.astype(np.uint32))
        xyz = np.c_[spots.x.to_numpy()*PIXEL, spots.y.to_numpy()*PIXEL, spots.global_z.to_numpy()].astype(np.float32)
        tok = tokenize(xyz, spots.gene.map(g2i).to_numpy(np.int64), np.ones(len(spots)), len(vocabulary))
        tok['xyz'] += tok['origin'].astype(np.float32)
        tok['origin'] = np.zeros(3)
        centers, ids = [], []
        for label in np.unique(labels):
            if label:
                yy, xx = np.nonzero(labels == label)
                centers.append([xx.mean()*PIXEL, yy.mean()*PIXEL, 3.])
                ids.append(label)
        if not ids:
            raise SystemExit(f'{folder}: cellpose found no cells')
        name = f'staining_{i:02d}.npz'
        np.savez_compressed(a.output/name, **tok, teacher_labels=labels,
                            teacher_centers=np.asarray(centers, np.float32), teacher_ids=np.asarray(ids, np.int32),
                            teacher_kind=np.array('automated_staining'),
                            extent=np.array([labels.shape[1]*PIXEL, labels.shape[0]*PIXEL, 6.], np.float32))
        records.append({'path': name, 'rows': len(spots), 'kind': 'automated_staining', 'crop_id': folder.name})
        print(folder.name, 'cells', len(ids), 'RNA', len(spots), flush=True)
    (a.output/'manifest.json').write_text(json.dumps(
        {'records': records, 'vocabulary': vocabulary, 'manual_labels_used': False}, indent=2))


if __name__ == '__main__':
    main()
