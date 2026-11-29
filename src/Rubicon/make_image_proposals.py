"""Cellpose cyto3 morphology proposals on physical tiles; no RNA labels or manual masks."""
import argparse,hashlib,json,os,re,time
from pathlib import Path
import numpy as np
import polars as pl
import tifffile
import torch
from scipy import ndimage as ndi
from cellpose import models,version
from project import BASE,atomic_json

def norm(a):
 lo,hi=np.percentile(a,[1,99.5]);return np.clip((a-lo)/max(hi-lo,1e-6),0,1).astype(np.float32)

def image_array(channel):
 p=Path(channel['path']);page=channel.get('page')
 try:return tifffile.memmap(p,page=page) if page is not None else tifffile.memmap(p).squeeze()
 except (ValueError,TypeError):return (tifffile.imread(p,key=page) if page is not None else tifffile.imread(p)).squeeze()

def main():
 p=argparse.ArgumentParser();p.add_argument('--image-config',type=Path,required=True);p.add_argument('--dataset',required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=32);p.add_argument('--max-tiles',type=int);a=p.parse_args()
 torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK',4)))
 cfg=json.loads(a.image_config.read_text())
 if not cfg['registration_verified']:raise RuntimeError('Image registration unverified')
 M=np.asarray(cfg['micron_to_image_pixel']);arrays=[image_array(c) for c in cfg['channels']]
 if any(z.ndim!=2 for z in arrays) or len({z.shape for z in arrays})!=1:raise RuntimeError('Morphology channel shape mismatch')
 H,W=arrays[0].shape
 data=BASE/'data'/a.dataset
 if not(data/'COMPLETE').exists():raise RuntimeError('RNA preparation incomplete')
 manifest=json.loads((data/'field_cache/manifest.json').read_text())
 out=BASE/'results/image_proposals'/a.dataset;out.mkdir(parents=True,exist_ok=True)
 model=models.CellposeModel(gpu=False,model_type='cyto3');done=[]
 fingerprint=hashlib.sha256(a.image_config.read_bytes()).hexdigest()
 for tid,record in enumerate(manifest['records']):
  if tid%a.shards!=a.shard:continue
  dest=out/'tiles'/f'tile_{tid:06d}';dest.mkdir(parents=True,exist_ok=True)
  if (dest/'COMPLETE.json').exists():
   if json.loads((dest/'COMPLETE.json').read_text())['image_config_sha256']!=fingerprint:raise RuntimeError('Image configuration changed')
   done.append(tid);continue
  t=time.time();tx=int(re.search(r'tx=(-?\d+)',record['partition']).group(1));ty=int(re.search(r'ty=(-?\d+)',record['partition']).group(1))
  lo=np.array([tx*128-24,ty*128-24]);step=.5
  yy,xx=np.mgrid[:352,:352];wx=lo[0]+(xx+.5)*step;wy=lo[1]+(yy+.5)*step
  px=M[0,0]*wx+M[0,1]*wy+M[0,2];py=M[1,0]*wx+M[1,1]*wy+M[1,2]
  # Crop the image first. Reading an entire multi-gigapixel image as float is forbidden.
  x0=max(0,int(np.floor(px.min()))-1);y0=max(0,int(np.floor(py.min()))-1)
  x1=min(W,int(np.ceil(px.max()))+2);y1=min(H,int(np.ceil(py.max()))+2)
  channels=[]
  for z in arrays:
   if x1<=x0 or y1<=y0:channels.append(np.zeros(wx.shape,np.float32));continue
   patch=np.asarray(z[y0:y1,x0:x1],np.float32)
   channels.append(norm(ndi.map_coordinates(patch,[py-y0,px-x0],order=1,mode='constant',cval=0)))
  dapi=channels[0]
  if len(channels)>1:image=np.stack([np.maximum.reduce(channels[1:]),dapi],axis=-1);use_channels=[1,2]
  else:image=dapi;use_channels=[0,0]
  if image.max()>0:
   masks,_,_=model.eval(image,diameter=6.48/step,channels=use_channels,flow_threshold=.4,cellprob_threshold=0.,batch_size=8,normalize=False)
  else:masks=np.zeros(wx.shape,np.int32)
  masks=masks.astype(np.int32);ids=np.unique(masks);ids=ids[ids>0]
  # Cellpose masks label connected instances; preserve their IDs and centroids.
  centers=ndi.center_of_mass(np.ones(masks.shape,np.float32),masks,ids) if len(ids) else []
  centers=np.asarray(centers).reshape(-1,2)
  xyz=np.c_[lo[0]+(centers[:,1]+.5)*step,lo[1]+(centers[:,0]+.5)*step,np.full(len(centers),3.)].astype(np.float32)
  if len(ids) and not np.array_equal(ids,np.arange(1,len(ids)+1)):
   lookup=np.zeros(int(masks.max())+1,np.int32);lookup[ids]=np.arange(1,len(ids)+1);masks=lookup[masks]
  coords=pl.read_parquet(record['partition'],columns=['x_um','y_um']).to_numpy();pixel=coords@M[:2,:2].T+M[:2,2]
  covered=(pixel[:,0]>=0)&(pixel[:,0]<=W-1)&(pixel[:,1]>=0)&(pixel[:,1]<=H-1)
  np.savez_compressed(dest/'proposals.npz',labels=masks,centers_xyz_um=xyz,mesh_min_xy_um=lo,voxel_um=np.array(step),dapi_thumbnail=dapi[::2,::2])
  atomic_json(dest/'COMPLETE.json',{'tile_id':tid,'tx':tx,'ty':ty,'centers':len(xyz),'rows':len(coords),'image_covered_source_rows':int(covered.sum()),'image_shape_yx':[H,W],'image_config_sha256':fingerprint,'cellpose_version':version,'model':'cyto3','diameter_um':6.48,'sampling_um':step,'channels':[c['channel'] for c in cfg['channels']],'manual_annotations_used':False,'elapsed_seconds':time.time()-t})
  done.append(tid);print(a.dataset,tid,'centers',len(xyz),'seconds',time.time()-t,flush=True)
  if a.max_tiles and len(done)>=a.max_tiles:break
 if not a.max_tiles:atomic_json(out/'shards'/f'{a.shard:03d}.json',{'shard':a.shard,'shards':a.shards,'tile_ids':done,'image_config_sha256':fingerprint,'manual_annotations_used':False})
if __name__=='__main__':main()
