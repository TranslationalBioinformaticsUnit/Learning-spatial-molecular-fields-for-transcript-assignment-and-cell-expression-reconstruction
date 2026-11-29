#!/usr/bin/env python3
"""Separate XY-projected 2D and XYZ volumetric decoding with frozen Rubicon weights."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
import polars as pl
import torch
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from project import BASE, atomic_json
from rubicon_v2 import FullModel
from rubicon_predict import predict
from prepare_dataset import tokenize

COLUMNS=['source_row','source_x','source_y','source_z','gene','molecule_count','x_um','y_um','z_um']


def run_dir(mode,ds,seed):
    return BASE/'results'/mode/ds/f'seed{seed}'


def checkpoint(mode,ds,seed):
    if mode=='zero_shot':return BASE/'models/pretrain/shared'/f'seed{seed}'/'model.pt'
    return BASE/'models'/mode/ds/f'seed{seed}'/'model.pt'


def main():
    p=argparse.ArgumentParser();p.add_argument('--dimension',type=int,choices=[2,3],required=True);p.add_argument('--tile-ids',type=Path);p.add_argument('--dataset',required=True)
    p.add_argument('--mode',choices=['benchmark','zero_shot','finetune'],default='benchmark')
    p.add_argument('--seed',type=int,required=True);p.add_argument('--shard',type=int,required=True)
    p.add_argument('--shards',type=int,default=32);p.add_argument('--model',type=Path);p.add_argument('--output-dir',type=Path);p.add_argument('--input-halo-um',type=int,default=48);p.add_argument('--fixed-token-grid',action='store_true');a=p.parse_args();torch.set_num_threads(4)
    raw_manifest=json.loads((BASE/'data'/a.dataset/'manifest.json').read_text())
    if a.dimension==3 and raw_manifest['z_max']<=raw_manifest['z_min']:raise ValueError('No native z extent for 3D')
    selected=set(json.loads(a.tile_ids.read_text())) if a.tile_ids else None
    if a.input_halo_um<44 or a.input_halo_um>128:raise ValueError('Input halo must cover the24um prediction halo plus local query context')
    source=BASE/'data'/a.dataset
    if not (source/'COMPLETE').exists():raise RuntimeError('Full target preparation incomplete')
    manifest=json.loads((source/'field_cache/manifest.json').read_text())
    records=manifest['records'];lookup={}
    for i,item in enumerate(records):
        path=Path(item['partition'])
        tx=int(re.search(r'tx=(-?\d+)',str(path)).group(1));ty=int(re.search(r'ty=(-?\d+)',str(path)).group(1))
        if (tx,ty) in lookup:raise RuntimeError('Duplicate source partition coordinates')
        lookup[tx,ty]=(i,path)
    model_path=a.model or checkpoint(a.mode,a.dataset,a.seed)
    if not (model_path.parent/'COMPLETE').exists():raise RuntimeError('Checkpoint is incomplete')
    ck=torch.load(model_path,map_location='cpu',weights_only=False)
    if ck['cfg'].get('coordinate_frame')=='point_local':
        from rubicon_local_context import FullModel as ModelClass
        if a.input_halo_um<64:raise ValueError('Point-local features need40um two-hop context beyond the24um prediction halo')
    else:ModelClass=FullModel
    model=ModelClass(len(ck['genes']));model.load_state_dict(ck['model']);model.eval()
    g2i={g:i for i,g in enumerate(ck['genes'])};G=len(g2i)
    out=a.output_dir or BASE/'results'/f'{a.mode}_{a.dimension}d'/a.dataset/f'seed{a.seed}';model_sha=hashlib.sha256(model_path.read_bytes()).hexdigest();out.mkdir(parents=True,exist_ok=True)
    completed=[]
    for (tx,ty),(tile_id,path) in lookup.items():
        if tile_id%a.shards!=a.shard or (selected is not None and tile_id not in selected):continue
        dest=out/'tiles'/f'tile_{tile_id:06d}';dest.mkdir(parents=True,exist_ok=True)
        if (dest/'COMPLETE.json').exists():
            previous=json.loads((dest/'COMPLETE.json').read_text())
            if a.dimension==2 and previous.get('planar_RNA_z_model')!=0.:raise RuntimeError('Superseded planar reference frame')
            if previous.get('dimension')!=a.dimension or previous.get('checkpoint_sha256')!=model_sha:raise RuntimeError('Incompatible existing dimensional tile')
            if a.model or a.fixed_token_grid or a.input_halo_um!=48:
                if previous.get('checkpoint_sha256')!=model_sha or previous.get('input_halo_um')!=a.input_halo_um or previous.get('fixed_token_grid')!=a.fixed_token_grid:raise RuntimeError('Existing tile uses a different checkpoint or deployment protocol')
            completed.append(tile_id);continue
        t=time.time();core=pl.read_parquet(path,columns=COLUMNS)
        neighbors=[lookup[(tx+dx,ty+dy)][1] for dx in [-1,0,1] for dy in [-1,0,1] if (tx+dx,ty+dy) in lookup]
        x0,y0=tx*128,ty*128
        context=pl.read_parquet(neighbors,columns=COLUMNS,hive_partitioning=False)
        halo=a.input_halo_um
        context=context.filter((pl.col('x_um')>=x0-halo)&(pl.col('x_um')<x0+128+halo)&
                               (pl.col('y_um')>=y0-halo)&(pl.col('y_um')<y0+128+halo))
        # Translate the halo into a stable physical frame, with the shared z=3 plane.
        origin=np.array([x0-halo,y0-halo,0.],np.float64)
        xyz=(context.select(['x_um','y_um','z_um']).to_numpy()-origin).astype(np.float32)
        if a.dimension==2:xyz[:,2]=0.
        weights=context['molecule_count'].to_numpy()
        gi=np.array([g2i.get(g,G) for g in context['gene']],np.int64)
        tokens=tokenize(xyz,gi,weights,G+1,origin_override=(np.zeros(3) if a.fixed_token_grid else None))
        tokens['xyz']+=tokens['origin'].astype(np.float32)
        comp=np.zeros((len(tokens['xyz']),G),np.float32)
        known=tokens['expr_gene']<G
        np.add.at(comp,(tokens['expr_row'][known],tokens['expr_gene'][known]),tokens['expr_count'][known])
        comp/=np.maximum(tokens['counts'][:,None],1)
        tokens['composition']=comp;tokens['count_feat']=(np.log1p(tokens['counts'])/4).astype(np.float32)[:,None]
        zvalues=np.arange(0.,np.ceil(raw_manifest['z_max']-raw_manifest['z_min'])+1,dtype=np.float32) if a.dimension==3 else np.array([3.],np.float32)
        zz,yy,xx=np.meshgrid(zvalues,np.arange(176)+halo-24+.5,np.arange(176)+halo-24+.5,indexing='ij')
        queries=np.c_[xx.ravel(),yy.ravel(),zz.ravel()].astype(np.float32)
        shape=(len(zvalues),176,176) if a.dimension==3 else (176,176)
        occ,cen,off=predict(model,tokens,queries,'cpu')
        occgrid=occ.reshape(shape);cengrid=cen.reshape(shape)
        signal=ndi.gaussian_filter(cengrid,.6);signal[occgrid<.5]=0
        peaks=peak_local_max(signal,min_distance=4,threshold_abs=.2,exclude_border=False)
        if a.dimension==3:
            seeds=np.c_[peaks[:,2]+halo-24+.5,peaks[:,1]+halo-24+.5,zvalues[peaks[:,0]]].astype(np.float32)
        else:
            seeds=np.c_[peaks[:,1]+halo-24+.5,peaks[:,0]+halo-24+.5,np.full(len(peaks),3.)].astype(np.float32)
        meshlabels=np.zeros(len(queries),np.int32)
        corexyz=(core.select(['x_um','y_um','z_um']).to_numpy()-origin).astype(np.float32)
        if a.dimension==2:corexyz[:,2]=0.
        po,pc,pf=predict(model,tokens,corexyz,'cpu')
        labels=np.zeros(len(core),np.int32)
        if len(seeds):
            tree=cKDTree(seeds[:,:a.dimension])
            distance,index=tree.query((queries+off)[:,:a.dimension])
            good=(occ>=.5)&(distance<=8);meshlabels[good]=index[good]+1
            distance,index=tree.query((corexyz+pf)[:,:a.dimension])
            good=(po>=.5)&(distance<=8);labels[good]=index[good]+1
        frame=core.with_columns(pl.lit(tile_id,dtype=pl.Int32).alias('tile_id'),
            pl.Series('tile_local_cell',labels),pl.Series('occupancy',po),pl.Series('center_likelihood',pc),
            pl.Series('offset_x_um',pf[:,0]),pl.Series('offset_y_um',pf[:,1]),pl.Series('offset_z_um',pf[:,2]))
        ids=core['source_row'].to_numpy().astype(np.uint64)
        if not np.array_equal(frame['source_row'].to_numpy(),ids):raise RuntimeError('Source identity changed')
        tmp=dest/'transcript_assignments_core.partial.parquet';frame.write_parquet(tmp);tmp.replace(dest/'transcript_assignments_core.parquet')
        np.savez_compressed(dest/'continuous_fields.npz',occupancy=occgrid,center=cengrid,
            offsets=off.reshape(*shape,3),instance_labels=meshlabels.reshape(shape),
            seeds_xyz_um=seeds+origin,mesh_min_xy_um=np.array([x0-24,y0-24]),
            mesh_voxel_um=np.array(1.),query_plane_z_um=np.array(3.) if a.dimension==2 else np.array(np.nan),
            mesh_min_xyz_um=np.array([x0-24,y0-24,0.]),mesh_z_um=zvalues,dimension=np.array(a.dimension))
        atomic_json(dest/'COMPLETE.json',{'dimension':a.dimension,'planar_RNA_z_model':0. if a.dimension==2 else None,'center_query_z_model':3. if a.dimension==2 else None,'tile_id':tile_id,'tx':tx,'ty':ty,'rows':len(core),
            'molecules':float(core['molecule_count'].sum()),'assigned_rows_before_global_filter':int((labels>0).sum()),
            'centers':len(seeds),'source_ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),
            'input_halo_um':halo,'fixed_token_grid':a.fixed_token_grid,'checkpoint_sha256':model_sha,'prediction_halo_um':24,'field_step_um':1,
            'oov_context_molecules':float(weights[gi==G].sum()),'elapsed_seconds':time.time()-t})
        completed.append(tile_id);print(a.dataset,a.mode,a.seed,'tile',tile_id,'rows',len(core),'seconds',time.time()-t,flush=True)
    atomic_json(out/'shards'/f'{a.shard:03d}.json',{'shard':a.shard,'shards':a.shards,'tile_ids':completed,
        'checkpoint':str(model_path),'checkpoint_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'input_halo_um':a.input_halo_um,'fixed_token_grid':a.fixed_token_grid,'coordinate_frame':ck['cfg'].get('coordinate_frame','tile_mean'),'inference_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'dimension':a.dimension,'planar_RNA_z_model':0. if a.dimension==2 else None,'center_query_z_model':3. if a.dimension==2 else None,'diagnostic_tile_ids':sorted(selected) if selected is not None else None,'mode':a.mode,'target_weight_updates':a.mode=='finetune','inference_inputs':'RNA only'})


if __name__=='__main__':main()
