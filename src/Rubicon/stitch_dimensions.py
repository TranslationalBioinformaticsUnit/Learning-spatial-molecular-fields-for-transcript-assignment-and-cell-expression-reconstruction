#!/usr/bin/env python3
"""Stitch full-overlap field masks while forbidding same-tile transitive merges."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
from project import BASE,atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--dimension',type=int,choices=[2,3],required=True);p.add_argument('--dataset',required=True);p.add_argument('--mode',default='benchmark')
    p.add_argument('--output-dir',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--shards',type=int,default=32)
    p.add_argument('--diagnostic-tile-ids',type=Path);a=p.parse_args()
    source=BASE/'data'/a.dataset;out=a.output_dir or BASE/'results'/f'{a.mode}_{a.dimension}d'/a.dataset/f'seed{a.seed}'
    manifest=json.loads((source/'field_cache/manifest.json').read_text());allrecords=manifest['records']
    selected=sorted(set(json.loads(a.diagnostic_tile_ids.read_text()))) if a.diagnostic_tile_ids else list(range(len(allrecords)))
    records=[(tid,allrecords[tid]) for tid in selected];n=len(records)
    if len(list((out/'shards').glob('*.json')))!=a.shards:raise RuntimeError('Inference shards incomplete')
    metadata=[];paths=[]
    for tid,record in records:
        tile=out/'tiles'/f'tile_{tid:06d}';m=json.loads((tile/'COMPLETE.json').read_text())
        ids=pl.read_parquet(record['partition'],columns=['source_row'])['source_row'].to_numpy().astype(np.uint64)
        if m['rows']!=len(ids) or m['source_ids_sha256']!=hashlib.sha256(ids.tobytes()).hexdigest():
            raise RuntimeError('Output/source partition identity mismatch')
        if a.dimension==2 and m.get('planar_RNA_z_model')!=0.:raise RuntimeError('Wrong planar RNA reference frame')
        metadata.append(m);paths.append(tile/'transcript_assignments_core.parquet')
    expected_rows=sum(r['rows'] for _,r in records)
    if sum(m['rows'] for m in metadata)!=expected_rows:raise RuntimeError('Missing source RNA rows')
    sizes=np.array([m['centers'] for m in metadata],np.int64);starts=np.r_[0,np.cumsum(sizes)]
    parent=np.arange(starts[-1],dtype=np.int64)
    tile_for_node=np.repeat(np.array(selected,dtype=np.int32),sizes)
    coord={(m['tx'],m['ty']):i for i,m in enumerate(metadata)}
    edges=[]
    for i,m in enumerate(metadata):
        with np.load(out/'tiles'/f"tile_{m['tile_id']:06d}/continuous_fields.npz") as f:
            lab=f['instance_labels'];lo=f['mesh_min_xyz_um' if a.dimension==3 else 'mesh_min_xy_um'].astype(int)
            if lab.ndim!=a.dimension:raise RuntimeError('Wrong mask dimensionality')
        for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
            j=coord.get((m['tx']+dx,m['ty']+dy))
            if j is None:continue
            with np.load(out/'tiles'/f"tile_{metadata[j]['tile_id']:06d}/continuous_fields.npz") as f:
                other=f['instance_labels'];olo=f['mesh_min_xyz_um' if a.dimension==3 else 'mesh_min_xy_um'].astype(int)
            low=np.maximum(lo,olo);high=np.minimum(lo+lab.shape[::-1],olo+other.shape[::-1])
            if np.any(high<=low):continue
            aa=lab[tuple(slice(int(low[k]-lo[k]),int(high[k]-lo[k])) for k in reversed(range(a.dimension)))].ravel()
            bb=other[tuple(slice(int(low[k]-olo[k]),int(high[k]-olo[k])) for k in reversed(range(a.dimension)))].ravel()
            # Marginals include singly occupied foreground in the entire overlap.
            ca=np.bincount(aa,minlength=sizes[i]+1);cb=np.bincount(bb,minlength=sizes[j]+1)
            good=(aa>0)&(bb>0)
            values,intersection=np.unique(aa[good].astype(np.int64)*(sizes[j]+1)+bb[good],return_counts=True)
            ia=values//(sizes[j]+1);ib=values%(sizes[j]+1)
            iou=intersection/np.maximum(ca[ia]+cb[ib]-intersection,1)
            for x,y,score in zip(ia[(iou>=.3)&(intersection>=5)],ib[(iou>=.3)&(intersection>=5)],iou[(iou>=.3)&(intersection>=5)]):
                edges.append((float(score),starts[i]+int(x)-1,starts[j]+int(y)-1))
        if i%500==0:print('Overlap audit',a.dataset,a.seed,i,'/',n,flush=True)
    members={}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return int(x)
    merged=rejected=0
    for score,x,y in sorted(edges,reverse=True):
        x,y=find(x),find(y)
        if x==y:continue
        sx=members.get(x,{int(tile_for_node[x])});sy=members.get(y,{int(tile_for_node[y])})
        if sx&sy:rejected+=1;continue
        if len(sx)<len(sy):x,y,sx,sy=y,x,sy,sx
        parent[y]=x;members[x]=sx|sy;members.pop(y,None);merged+=1
    roots=np.array([find(i) for i in range(len(parent))],np.int64)
    _,labels=np.unique(roots,return_inverse=True);labels=labels.astype(np.int64)+1
    mapping=pl.DataFrame({'tile_id':tile_for_node,'tile_local_cell':np.concatenate([np.arange(1,k+1,dtype=np.int32) for k in sizes]),
                          'global_cell_id':labels})
    mapping.write_parquet(out/'tile_local_to_global.parquet')
    scan=pl.scan_parquet(paths).join(mapping.lazy(),on=['tile_id','tile_local_cell'],how='left').with_columns(pl.col('global_cell_id').fill_null(0))
    counts=(scan.filter(pl.col('global_cell_id')>0).group_by('global_cell_id')
            .agg(pl.len().alias('source_records'),pl.col('molecule_count').sum().alias('molecules')).collect(engine='streaming'))
    counts.write_parquet(out/'global_cell_counts.parquet')
    keep=counts.filter(pl.col('molecules')>=25).select('global_cell_id').with_columns(pl.lit(True).alias('keep'))
    scan=(scan.join(keep.lazy(),on='global_cell_id',how='left')
          .with_columns(pl.when(pl.col('keep').fill_null(False)).then(pl.col('global_cell_id')).otherwise(0).alias('global_cell_id')).drop('keep'))
    # x/y/z retain input coordinates for source matching; *_um are physical coordinates.
    scan=scan.with_columns(pl.col('source_x').alias('x'),pl.col('source_y').alias('y'),pl.col('source_z').alias('z'))
    dest=out/'transcript_assignments_global.parquet';tmp=dest.with_suffix('.partial.parquet')
    scan.sink_parquet(tmp);tmp.replace(dest)
    summary=pl.scan_parquet(dest).select(pl.len().alias('nonblank_source_rows'),
        (pl.col('global_cell_id')>0).sum().alias('assigned_source_rows'),
        pl.col('molecule_count').sum().alias('nonblank_molecules')).collect().to_dicts()[0]
    raw=json.loads((source/'manifest.json').read_text())
    summary.update(dimension=a.dimension,planar_RNA_z_model=0. if a.dimension==2 else None,center_query_z_model=3. if a.dimension==2 else None,segmentation_scope='Projected XY' if a.dimension==2 else 'XYZ volumetric fields and overlap masks',raw_source_rows=raw['source_records'],source_molecules=raw['source_molecules'],
        assigned_fraction_of_all_source_rows=summary['assigned_source_rows']/raw['source_records'],
        retained_cells=len(keep),overlap_merges=merged,same_tile_transitive_merges_rejected=rejected,
        global_minimum_molecules=25,blank_export='Blank source rows retained in data/source.parquet, implicit unassigned in assignment export',
        stitching_iou_threshold=.3,stitching_minimum_overlap_pixels=5,all_source_partitions_verified=not bool(a.diagnostic_tile_ids),
        whole_dataset=not bool(a.diagnostic_tile_ids),diagnostic_selected_tile_ids=selected if a.diagnostic_tile_ids else None)
    atomic_json(out/'COMPLETE.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
