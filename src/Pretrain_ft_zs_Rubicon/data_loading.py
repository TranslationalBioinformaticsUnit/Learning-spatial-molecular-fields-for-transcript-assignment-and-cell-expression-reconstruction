"""Remap exact gene strings between cache vocabularies without unknown-name aliasing."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np


@lru_cache(maxsize=32)
def cache_vocabulary(parent):
    return json.loads((Path(parent)/'manifest.json').read_text())['vocabulary']


@lru_cache(maxsize=128)
def gene_map(parent, genes):
    target = {g:i for i,g in enumerate(genes)}
    return np.array([target.get(g,-1) for g in cache_vocabulary(parent)],np.int64)


def load_tokens(path,genes):
    path=Path(path)
    with np.load(path) as f:d={k:f[k] for k in f.files}
    mapping=gene_map(str(path.parent),tuple(genes))
    gi=mapping[d['expr_gene']]
    good=gi>=0
    composition=np.zeros((len(d['xyz']),len(genes)),np.float32)
    np.add.at(composition,(d['expr_row'][good],gi[good]),d['expr_count'][good])
    composition/=np.maximum(d['counts'][:,None],1)
    d['composition']=composition
    d['count_feat']=(np.log1p(d['counts'])/4).astype(np.float32)[:,None]
    d['oov_molecules']=float(d['expr_count'][~good].sum())
    return d
