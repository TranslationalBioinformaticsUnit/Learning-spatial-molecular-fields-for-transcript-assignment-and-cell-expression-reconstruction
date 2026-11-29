#!/usr/bin/env python3
"""Stream every source record, retain identity and prepare count-conserving tiles."""
import argparse
import hashlib
import time
import itertools
import shutil
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.dataset as pads
import pyarrow.parquet as pq
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from project import BASE, dataset, atomic_json
from physical_coordinates import physical_xy


def tokenize(xyz, gi, weights, gene_count, origin_override=None):
    origin = np.floor(xyz.min(0)) if origin_override is None else np.asarray(origin_override,np.float64)
    local = xyz-origin
    bins = np.floor(local/np.array([2.,2.,3.])).astype(np.int32)
    _, owner = np.unique(bins,axis=0,return_inverse=True)
    n = int(owner.max())+1
    counts = np.bincount(owner,weights=weights,minlength=n).astype(np.float32)
    pos = np.column_stack([np.bincount(owner,weights=weights*local[:,j],minlength=n)/counts for j in range(3)]).astype(np.float32)
    packed, inv = np.unique(owner.astype(np.int64)*gene_count+gi,return_inverse=True)
    expression = np.bincount(inv,weights=weights).astype(np.float32)
    if int(counts.sum(dtype=np.float64)) != int(weights.sum(dtype=np.float64)):
        raise ValueError('RNA multiplicity was not conserved')
    return dict(xyz=pos,counts=counts,expr_row=(packed//gene_count).astype(np.int32),
        expr_gene=(packed%gene_count).astype(np.int32),expr_count=expression,
        origin=origin.astype(np.float64),raw_rows=np.array(len(xyz)),raw_molecules=np.array(weights.sum(),np.int64))


def density_target(xyz, weights, origin, shape):
    grid = np.zeros(shape[::-1],np.float32)
    ij = np.clip(np.floor(xyz[:,:2]-origin[:2]).astype(int),0,shape-1)
    np.add.at(grid,(ij[:,1],ij[:,0]),weights)
    density = ndi.gaussian_filter(grid,2.5)
    peaks = peak_local_max(density,min_distance=7,threshold_abs=max(.01*density.max(),.025),exclude_border=False)
    if not len(peaks):
        peaks = np.array([np.unravel_index(density.argmax(),density.shape)])
    centers = np.c_[peaks[:,1]+.5,peaks[:,0]+.5,np.full(len(peaks),3.)].astype(np.float32)
    positive = density[density>0]
    scale = max(float(np.log1p(np.quantile(positive,.8))) if len(positive) else 0.,1e-6)
    return np.clip(np.log1p(density)/scale,0,1).astype(np.float32),centers


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--stop-after-partition',action='store_true');a=p.parse_args()
    cfg=dataset(a.dataset);out=BASE/'data'/a.dataset;out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE').exists():
        print('Already complete',a.dataset,flush=True);return
    start=time.time();raw=out/'source.parquet'
    if not raw.exists():
        scan=pl.scan_csv(cfg['raw_path'],infer_schema_length=10000,row_index_name='source_row',
                         schema_overrides={'global_x':pl.Float64,'global_y':pl.Float64,'global_z':pl.Float64,'gene':pl.String})
        names=scan.collect_schema().names()
        ren={'global_x':'source_x','global_y':'source_y','global_z':'source_z'}
        if '' in names:ren['']='source_index'
        elif 'Unnamed: 0' in names:ren['Unnamed: 0']='source_index'
        scan=scan.rename(ren)
        if 'MIDCounts' in names:
            scan=scan.with_columns(pl.col('MIDCounts').cast(pl.Float64).alias('molecule_count'))
        else:scan=scan.with_columns(pl.lit(1.,dtype=pl.Float64).alias('molecule_count'))
        temporary=raw.with_suffix('.partial.parquet');scan.sink_parquet(temporary);temporary.replace(raw)
    scan=pl.scan_parquet(raw)
    stats=scan.select(pl.len().alias('source_records'),pl.col('molecule_count').sum().alias('source_molecules'),
        pl.col('source_z').min().alias('z_min'),pl.col('source_z').max().alias('z_max'),
        (pl.col('molecule_count')<=0).sum().alias('invalid_counts')).collect().to_dicts()[0]
    if stats['invalid_counts']:raise ValueError('Invalid input multiplicities')
    nonblank=scan.filter(~pl.col('gene').str.starts_with('Blank'))
    genes=nonblank.group_by('gene').agg(pl.len().alias('records'),pl.col('molecule_count').sum().alias('molecules')).collect(engine='streaming').sort('gene')
    genes.write_csv(out/'gene_counts.csv')
    stats.update(nonblank_records=int(genes['records'].sum()),nonblank_molecules=int(genes['molecules'].sum()),genes=len(genes))
    manifest={'dataset':cfg,**stats,'raw_bytes':__import__('os').path.getsize(cfg['raw_path']),
              'source_identity':'source_row is the unique row index in the unmodified input CSV',
              'blank_filter':'gene begins with Blank; all source rows retained in source.parquet',
              'code_sha256':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()}
    scale=cfg.get('xy_um_per_source_unit')
    if scale is None:
        atomic_json(out/'manifest.json',manifest|{'status':'raw_complete_coordinate_scale_unresolved','elapsed_seconds':time.time()-start})
        print('Raw preparation complete; physical scale unresolved:',a.dataset,flush=True);return
    parts=out/'partitions'
    if not (parts/'COMPLETE').exists():
        # Spatial sorting of the full source exhausted memory. Coarse buckets
        # bound working memory; each fine partition is then written exactly once.
        coarse=out/'coarse_1024um'
        if not (coarse/'COMPLETE').exists():
            if coarse.exists():shutil.rmtree(coarse)
            coarse.mkdir()
            def batches():
                for b in pq.ParquetFile(raw).iter_batches(batch_size=2000000):
                    frame=(pl.from_arrow(b).filter(~pl.col('gene').str.starts_with('Blank'))
                        .with_columns(*physical_xy(cfg),
                                      (pl.col('source_z')-stats['z_min']).alias('z_um'))
                        .with_columns((pl.col('x_um')/1024).floor().cast(pl.Int32).alias('bx'),
                                      (pl.col('y_um')/1024).floor().cast(pl.Int32).alias('by'))
                        .select(['source_row','source_x','source_y','source_z','gene','molecule_count',
                                 'x_um','y_um','z_um','bx','by']))
                    if len(frame):yield frame
            observed=0
            for batch_id,frame in enumerate(batches()):
                # Unique source-batch filenames avoid writer reopen/overwrite
                # behavior; write each bounded piece as a complete Arrow table.
                pieces=frame.partition_by(['bx','by'],as_dict=True)
                if sum(len(x) for x in pieces.values())!=len(frame):
                    raise RuntimeError('Coarse grouping did not conserve rows')
                for (bx,by),piece in pieces.items():
                    dest=coarse/f'bx={bx}'/f'by={by}'/f'batch_{batch_id:06d}.parquet'
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    piece.drop('bx','by').write_parquet(dest)
                    if pq.ParquetFile(dest).metadata.num_rows!=len(piece):
                        raise RuntimeError('Coarse piece write did not conserve rows')
                observed+=len(frame)
                if batch_id%20==0:print('Source partition batches',a.dataset,batch_id,'rows',observed,flush=True)
            if observed!=stats['nonblank_records']:
                raise RuntimeError(f'Coarse input count {observed} differs from source {stats["nonblank_records"]}')
            (coarse/'COMPLETE').write_text('Bounded-memory coarse spatial partition complete.\n')
        parts.mkdir(exist_ok=True)
        for j,folder in enumerate(sorted(coarse.glob('bx=*/by=*'))):
            frame=pl.read_parquet(list(folder.glob('*.parquet')),hive_partitioning=False)
            frame=frame.with_columns((pl.col('x_um')/128).floor().cast(pl.Int32).alias('tx'),
                                     (pl.col('y_um')/128).floor().cast(pl.Int32).alias('ty'))
            for (tx,ty),part in frame.partition_by(['tx','ty'],as_dict=True).items():
                dest=parts/f'tx={tx}'/f'ty={ty}'/'part.parquet'
                dest.parent.mkdir(parents=True,exist_ok=True)
                temporary=dest.with_suffix('.partial.parquet');part.write_parquet(temporary);temporary.replace(dest)
            if j%25==0:print('Spatial buckets',a.dataset,j,flush=True)
        (parts/'COMPLETE').write_text('All nonblank input records partitioned with source identity.\n')
    if a.stop_after_partition:
        atomic_json(out/'manifest.json',manifest|{'status':'source_and_partitions_complete','elapsed_seconds':time.time()-start})
        print('PARTITIONS_COMPLETE',a.dataset,flush=True);return
    vocab=genes['gene'].to_list();g2i={g:i for i,g in enumerate(vocab)}
    cache=out/'field_cache';cache.mkdir(exist_ok=True);records=[]
    for i,path in enumerate(sorted(parts.rglob('*.parquet'))):
        dest=cache/f'target_{i:05d}.npz'
        if not dest.exists():
            d=pl.read_parquet(path)
            xyz=d.select(['x_um','y_um','z_um']).to_numpy().astype(np.float32)
            weights=d['molecule_count'].to_numpy().astype(np.float64)
            tok=tokenize(xyz,np.array([g2i[g] for g in d['gene']],np.int64),weights,len(vocab))
            shape=np.maximum(np.ceil(xyz[:,:2].max(0)-tok['origin'][:2]+1).astype(int),1)
            occ,centers=density_target(xyz,weights,tok['origin'],shape)
            tmp=dest.with_suffix('.partial.npz')
            np.savez_compressed(tmp,**tok,teacher_occ=occ,teacher_centers=centers,
                teacher_kind=np.array('cell_scale_density'),extent=np.r_[shape,6.].astype(np.float32))
            tmp.replace(dest)
        with np.load(dest) as d:
            records.append({'path':str(dest),'partition':str(path),'rows':int(d['raw_rows']),
                'molecules':int(d['raw_molecules']),'kind':'target'})
        if i%200==0:print('Cache',a.dataset,i,flush=True)
    if sum(r['rows'] for r in records)!=stats['nonblank_records']:raise RuntimeError('Partition row conservation failed')
    if sum(r['molecules'] for r in records)!=stats['nonblank_molecules']:raise RuntimeError('Partition molecule conservation failed')
    atomic_json(cache/'manifest.json',{'records':records,'vocabulary':vocab,'target_rows':stats['nonblank_records'],
        'target_molecules':stats['nonblank_molecules'],'projection':'2.5D shared center plane; XYZ fields',
        'manual_labels_used':False,'token_voxel_um':[2,2,3]})
    atomic_json(out/'manifest.json',manifest|{'status':'complete','tiles':len(records),'elapsed_seconds':time.time()-start})
    (out/'COMPLETE').write_text('Source rows and molecules conserved; full target cache complete.\n')
    print('COMPLETE',a.dataset,len(records),stats,flush=True)


if __name__=='__main__':main()
