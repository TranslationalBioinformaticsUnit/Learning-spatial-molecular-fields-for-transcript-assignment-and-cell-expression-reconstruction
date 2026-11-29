"""Approved image-center prior rule applied to unchanged whole-target Rubicon fields."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import polars as pl
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from project import BASE,atomic_json

def choose_seeds(q,occ,center,priors):
 tree=cKDTree(q[:,:2]);seeds=[]
 for prior in priors:
  indices=np.sort(np.asarray(tree.query_ball_point(prior[:2],3.),int))
  if not len(indices):continue
  score=np.log(np.maximum(center[indices],1e-7))-.5*np.sum((q[indices,:2]-prior[:2])**2,axis=1)/1.5**2
  best=indices[score.argmax()]
  if occ[best]>=.5:seeds.append(q[best])
 return np.asarray(seeds,np.float32).reshape(-1,3)

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=32);p.add_argument('--max-tiles',type=int);p.add_argument('--mode',choices=['benchmark','zero_shot','finetune'],default='benchmark');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
 source=BASE/'results'/a.mode/a.dataset/f'seed{a.seed}';proposal=BASE/'results/image_proposals'/a.dataset
 if not(source/'COMPLETE.json').exists():raise RuntimeError('Run infer_target.py and stitch_target.py (RNA only) first')
 manifest=json.loads((BASE/'data'/a.dataset/'field_cache/manifest.json').read_text())
 root=BASE/'results/image_assisted'/a.mode/a.dataset/f'seed{a.seed}';control=BASE/'results/image_only'/a.mode/a.dataset/f'seed{a.seed}';done=[]
 for tid,record in enumerate(manifest['records']):
  if tid%a.shards!=a.shard:continue
  dest=root/'tiles'/f'tile_{tid:06d}';co=control/'tiles'/f'tile_{tid:06d}';tile=source/'tiles'/f'tile_{tid:06d}';image=proposal/'tiles'/f'tile_{tid:06d}'
  if (dest/'COMPLETE.json').exists() and(co/'COMPLETE.json').exists():done.append(tid);continue
  t=time.time();dest.mkdir(parents=True,exist_ok=True);co.mkdir(parents=True,exist_ok=True)
  meta=json.loads((tile/'COMPLETE.json').read_text());imeta=json.loads((image/'COMPLETE.json').read_text())
  d=pl.read_parquet(tile/'transcript_assignments_core.parquet')
  with np.load(tile/'continuous_fields.npz') as f:fields={k:f[k].copy() for k in f.files}
  with np.load(image/'proposals.npz') as f:priors=f['centers_xyz_um'];masks=f['labels'];ilo=f['mesh_min_xy_um'];istep=float(f['voxel_um'])
  occ=fields['occupancy'].ravel();center=fields['center'].ravel();lo=fields['mesh_min_xy_um'];h,w=fields['occupancy'].shape
  yy,xx=np.mgrid[:h,:w];q=np.c_[lo[0]+xx.ravel()+.5,lo[1]+yy.ravel()+.5,np.full(h*w,3.)]
  seeds=choose_seeds(q,occ,center,priors)
  xyz=d.select(['x_um','y_um','z_um']).to_numpy();off=d.select(['offset_x_um','offset_y_um','offset_z_um']).to_numpy();po=d['occupancy'].to_numpy()
  labels=np.zeros(len(d),np.int32);meshlabels=np.zeros(len(q),np.int32)
  if len(seeds):
   tree=cKDTree(seeds);dist,ix=tree.query(xyz+off);good=(po>=.5)&(dist<=8);labels[good]=ix[good]+1
   # As in the approved decoder, proposal groups require25observed molecules.
   counts=np.bincount(labels,weights=d['molecule_count'].to_numpy(),minlength=len(seeds)+1);keep=counts>=25;keep[0]=False;labels[~keep[labels]]=0
   dist,ix=tree.query(q+fields['offsets'].reshape(-1,3));good=(occ>=.5)&(dist<=8)&keep[ix+1];meshlabels[good]=ix[good]+1
  d.with_columns(pl.Series('tile_local_cell',labels)).write_parquet(dest/'transcript_assignments_core.parquet')
  np.savez_compressed(dest/'continuous_fields.npz',**{k:v for k,v in fields.items() if k not in ['seeds_xyz_um','instance_labels']},seeds_xyz_um=seeds,instance_labels=meshlabels.reshape(h,w))
  atomic_json(dest/'COMPLETE.json',meta|{'centers':len(seeds),'assigned_rows_before_global_filter':int((labels>0).sum()),'source_RNA_fields':str(tile),'same_continuous_fields':True,'inference_inputs':'RNA plus registered automatic image-derived centers','image_proposal_metadata':imeta,'elapsed_seconds':time.time()-t})
  # Image-only control assigns by the actual stain-derived cyto3 mask.
  xy=d.select(['x_um','y_um']).to_numpy();ij=(xy-ilo)/istep-.5
  direct=map_coordinates(masks,[ij[:,1],ij[:,0]],order=0,mode='constant',cval=0).astype(np.int32)
  meshij=(q[:,:2]-ilo)/istep-.5;directmesh=map_coordinates(masks,[meshij[:,1],meshij[:,0]],order=0,mode='constant',cval=0).astype(np.int32)
  d.with_columns(pl.Series('tile_local_cell',direct)).write_parquet(co/'transcript_assignments_core.parquet')
  np.savez_compressed(co/'continuous_fields.npz',instance_labels=directmesh.reshape(h,w),seeds_xyz_um=priors,mesh_min_xy_um=lo,mesh_voxel_um=np.array(1.),query_plane_z_um=np.array(3.))
  atomic_json(co/'COMPLETE.json',meta|{'centers':len(priors),'assigned_rows_before_global_filter':int((direct>0).sum()),'control':'image-only cyto3 mask; RNA only sampled for assignment','Rubicon_fields_used_for_assignments':False,'image_proposal_metadata':imeta})
  done.append(tid);print(a.dataset,tid,'priors',len(priors),'retained_seed_proposals',len(seeds),flush=True)
  if a.max_tiles and len(done)>=a.max_tiles:break
 if not a.max_tiles:
  for out in [root,control]:atomic_json(out/'shards'/f'{a.shard:03d}.json',{'shard':a.shard,'shards':a.shards,'tile_ids':done,'checkpoint_sha256':json.loads((source/'shards'/f'{a.shard:03d}.json').read_text())['checkpoint_sha256'],'inference_inputs':'Registered morphology plus RNA; network unchanged','manual_annotations_used':False})
if __name__=='__main__':main()
