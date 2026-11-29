"""Count-conserving random XY token-grid phases from the unchanged raw RNA."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from prepare_dataset import tokenize

@lru_cache(maxsize=16)
def teacher_raw(path,genes):
    frame=pd.read_csv(path,usecols=['x','y','global_z','gene'])
    frame=frame[~frame.gene.str.startswith('Blank')]
    g2i={g:i for i,g in enumerate(genes)}
    gi=frame.gene.map(g2i)
    if gi.isna().any():raise RuntimeError('Unexpected teacher gene outside fixed vocabulary')
    xyz=np.c_[frame.x.to_numpy()*.108,frame.y.to_numpy()*.108,frame.global_z.to_numpy()].astype(np.float32)
    return xyz,gi.to_numpy(np.int64),np.ones(len(frame),np.float64)

def augment_tokens(d,record,genes,rng):
    if record['kind']=='automated_staining':
        xyz,gi,weights=teacher_raw(record['raw_rna_spots'],tuple(genes))
    else:
        frame=pl.read_parquet(record['raw_partition'],columns=['source_x','source_y','source_z','gene','molecule_count'])
        xyz=frame.select(['source_x','source_y','source_z']).to_numpy().astype(np.float32)-np.asarray(record['raw_origin'],np.float32)
        g2i={g:i for i,g in enumerate(genes)}
        gi=np.array([g2i.get(g,-1) for g in frame['gene']],np.int64)
        if (gi<0).any():raise RuntimeError('This augmentation candidate requires known target genes')
        weights=frame['molecule_count'].to_numpy()
    shift=np.r_[rng.uniform(0,2,2),0.]
    tok=tokenize(xyz,gi,weights,len(genes),origin_override=shift)
    tok['xyz']+=shift.astype(np.float32)
    comp=np.zeros((len(tok['xyz']),len(genes)),np.float32)
    np.add.at(comp,(tok['expr_row'],tok['expr_gene']),tok['expr_count']);comp/=tok['counts'][:,None]
    result=dict(d);result.update(tok);result['origin']=d['origin'];result['composition']=comp
    result['count_feat']=(np.log1p(tok['counts'])/4).astype(np.float32)[:,None]
    result['token_grid_phase_um']=shift
    return result
