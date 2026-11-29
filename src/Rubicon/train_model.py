#!/usr/bin/env python3
"""Fit Rubicon: one training pass over all target tiles, then one occupancy-only calibration pass.

  benchmark : one model per dataset (the dataset-specific model of the paper)
  pretrain  : one shared model on every dataset flagged "pretraining_source": true
  finetune  : start from the shared model and fit one target dataset
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from project import BASE, CODE, datasets, atomic_json

DEFAULT_TEACHERS = CODE/'assets/teachers'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['benchmark', 'pretrain', 'finetune'], required=True)
    p.add_argument('--dataset', help='required for benchmark and finetune')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu', help='cpu (used for the paper) or cuda')
    p.add_argument('--teachers', type=Path, default=DEFAULT_TEACHERS,
                   help='folder with automatic staining teachers (manifest.json + *.npz)')
    p.add_argument('--init', type=Path, help='finetune: shared checkpoint (default models/pretrain/shared/seedN/model.pt)')
    a = p.parse_args()
    if a.mode != 'pretrain' and not a.dataset:
        p.error('--dataset is required')
    sources = [d['id'] for d in datasets() if d.get('pretraining_source')] if a.mode == 'pretrain' else [a.dataset]
    if not sources:
        raise SystemExit('No dataset has "pretraining_source": true')
    tag = 'shared' if a.mode == 'pretrain' else a.dataset
    run = BASE/'models'/a.mode/tag/f'seed{a.seed}'
    if (run/'COMPLETE').exists():
        print('Already complete', run, flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)

    records, prior_counts, target_genes = [], {}, set()
    for ds in sources:
        root = BASE/'data'/ds
        if not (root/'COMPLETE').exists():
            raise SystemExit(f'Run prepare_dataset.py --dataset {ds} first')
        manifest = json.loads((root/'field_cache/manifest.json').read_text())
        records.extend(manifest['records'])
        target_genes.update(manifest['vocabulary'])
        for row in pd.read_csv(root/'gene_counts.csv').itertuples():
            prior_counts[row.gene] = prior_counts.get(row.gene, 0.)+row.molecules

    teacher_manifest = json.loads((a.teachers/'manifest.json').read_text())
    teachers = [r | {'path': str((a.teachers/r['path']).resolve())}
                for r in teacher_manifest['records'] if r['kind'] == 'automated_staining']
    if not teachers:
        raise SystemExit(f'No automatic staining teachers in {a.teachers}')

    initial = None
    if a.mode == 'finetune':
        import torch
        initial = (a.init or BASE/'models/pretrain/shared'/f'seed{a.seed}'/'model.pt').resolve()
        if not initial.exists():
            raise SystemExit(f'Shared pretrained checkpoint not found: {initial}')
        genes = torch.load(initial, map_location='cpu', weights_only=False)['genes']
    else:
        genes = sorted(target_genes | set(teacher_manifest['vocabulary']))
    background = np.array([prior_counts.get(g, 1.) for g in genes], np.float64)
    background /= background.sum()

    exp = BASE/'experiments'/a.mode/tag/f'seed{a.seed}'
    manifest_path = exp/'cache_manifest.json'
    atomic_json(manifest_path, {
        'records': records+teachers, 'vocabulary': genes, 'background': background.tolist(),
        'target_rows': sum(r['rows'] for r in records),
        'target_molecules': sum(r.get('molecules', r['rows']) for r in records),
        'training_sources': sources, 'automatic_staining_source': str(a.teachers.resolve()),
        'manual_labels_used': False,
        'oov_policy': 'unknown gene composition is zero; multiplicities retained',
        'target_oov_genes': sorted(target_genes-set(genes)),
        'mode': a.mode, 'initial_checkpoint': str(initial) if initial else None})

    cmd = [sys.executable, str(CODE/'run_training.py'), '--manifest', str(manifest_path),
           '--run-dir', str(exp/'initial'), '--arm', 'molecular', '--seed', str(a.seed),
           '--device', a.device, '--epochs', '1']
    if initial:
        cmd += ['--init', str(initial)]
    if not (exp/'initial/COMPLETE').exists():
        subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(CODE/'run_calibration.py'), '--model', str(exp/'initial/model.pt'),
                    '--manifest', str(manifest_path), '--run-dir', str(run), '--device', a.device], check=True)
    atomic_json(run/'experiment.json', {
        'mode': a.mode, 'training_sources': sources, 'vocabulary': len(genes),
        'target_oov_genes': sorted(target_genes-set(genes)),
        'checkpoint_sha256': hashlib.sha256((run/'model.pt').read_bytes()).hexdigest()})


if __name__ == '__main__':
    main()
