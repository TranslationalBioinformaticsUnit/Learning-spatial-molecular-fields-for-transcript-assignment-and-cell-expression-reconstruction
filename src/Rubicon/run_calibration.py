#!/usr/bin/env python3
"""Restore Rubicon occupancy as RNA support, preserving learned cell geometry.

The staining-guided stage learns useful center/offset fields but image-mask
foreground is narrower than RNA support. Fit only the existing occupancy head
to full-target RNA-density targets. No manual references are read.
"""
from pathlib import Path
import argparse,json,time,hashlib,os
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from rubicon_v2 import FullModel
from data_loading import load_tokens
from run_training import shuffle_tokens


def batch(d,rng,n=640):
    q=rng.random((n,3)).astype(np.float32)*d['extent']
    q[:,2]=rng.uniform(0,6,n)
    npoint=n//2
    source=rng.integers(len(d['xyz']),size=npoint)
    q[:npoint]=d['xyz'][source]+rng.normal(size=(npoint,3)).astype(np.float32)*.35
    q=np.clip(q,0,np.maximum(d['extent']-1e-3,0))
    grid=d['teacher_occ'];xy=np.floor(q[:,:2]).astype(int)
    target=grid[np.clip(xy[:,1],0,grid.shape[0]-1),np.clip(xy[:,0],0,grid.shape[1]-1)]
    return q,target.astype(np.float32)

def evaluate(model,d,q,target,device):
    xyz=torch.as_tensor(d['xyz'],device=device);cnt=torch.as_tensor(d['count_feat'],device=device)
    comp=torch.as_tensor(d['composition'],device=device)
    dd,ii=cKDTree(d['xyz']).query(q,k=min(64,len(d['xyz'])),workers=min(4,int(os.environ.get("SLURM_CPUS_PER_TASK",4))))
    if ii.ndim==1:ii=ii[:,None];dd=dd[:,None]
    emb=model.forward_points(xyz,comp,cnt)
    occ,_,_=model.forward_queries(torch.as_tensor(q,device=device),xyz,emb,cnt,
        torch.as_tensor(ii,device=device),torch.as_tensor(dd<=20,device=device))
    target=torch.as_tensor(target,device=device)
    return F.binary_cross_entropy_with_logits(occ[:,0],target)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(min(4,int(os.environ.get("SLURM_CPUS_PER_TASK",4))));ck=torch.load(a.model,map_location='cpu',weights_only=False)
    seed=ck['cfg']['seed'];rng=np.random.default_rng(seed);shuffler=np.random.default_rng(seed+204749)
    if ck['cfg'].get('coordinate_frame')=='point_local':
        from rubicon_local_context import FullModel as ModelClass
    else:ModelClass=FullModel
    model=ModelClass(len(ck['genes'])).to(a.device);model.load_state_dict(ck['model']);model.eval()
    frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('field.head_occ.')}
    for name,param in model.named_parameters():param.requires_grad_(name.startswith('field.head_occ.'))
    opt=torch.optim.Adam(model.field.head_occ.parameters(),lr=2e-3)
    manifest=json.loads(a.manifest.read_text())
    records=[r for r in manifest['records'] if r['kind']=='target']
    run=a.run_dir;run.mkdir(parents=True,exist_ok=True)
    trace=[];t=time.time();visited=[]
    # Fixed unlabeled-density diagnostic, evaluated before and after the fit.
    validation=[];before=[]
    validation_rng=np.random.default_rng(8128)
    for j in np.linspace(0,len(records)-1,12,dtype=int):
        d=load_tokens(records[j]['path'],ck['genes'])
        if ck['cfg']['arm']=='spatial':d['composition'][:]=0
        elif ck['cfg']['arm']=='gene_shuffled':d['composition']=shuffle_tokens(d,validation_rng)
        q,target=batch(d,validation_rng,256);validation.append((d,q,target))
        with torch.no_grad():before.append(float(evaluate(model,d,q,target,a.device)))
    for step,j in enumerate(rng.permutation(len(records)),1):
        d=load_tokens(records[j]['path'],ck['genes'])
        if ck['cfg']['arm']=='spatial':d['composition'][:]=0
        elif ck['cfg']['arm']=='gene_shuffled':d['composition']=shuffle_tokens(d,shuffler)
        q,target=batch(d,rng)
        opt.zero_grad(set_to_none=True);loss=evaluate(model,d,q,target,a.device)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite occupancy calibration loss')
        loss.backward();opt.step();visited.append(records[j]['path'])
        trace.append({'step':step,'rna_support_bce':float(loss.detach()),'elapsed_seconds':time.time()-t})
        if step%200==0:print(json.dumps(trace[-1]),flush=True)
    after=[]
    for d,q,target in validation:
        with torch.no_grad():after.append(float(evaluate(model,d,q,target,a.device)))
    for k,v in model.state_dict().items():
        if k in frozen and not torch.equal(v.detach().cpu(),frozen[k]):raise RuntimeError(f'Frozen parameter changed: {k}')
    cfg=ck['cfg']|{'occupancy_calibration':'existing occupancy head only; full-target RNA-density support',
        'source_model':str(a.model),'source_checkpoint_sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),
        'calibration_updates':len(visited),'calibration_target_tiles_seen':len(set(visited)),
        'manual_labels_used':False,'center_offset_and_backbone_unchanged':True,
        'calibration_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    ck.update({'model':model.state_dict(),'cfg':cfg,'occupancy_validation_bce_before':float(np.mean(before)),
        'occupancy_validation_bce_after':float(np.mean(after)),'calibration_elapsed_seconds':time.time()-t})
    torch.save(ck,run/'model.pt');pd.DataFrame(trace).to_csv(run/'occupancy_training_trace.csv',index=False)
    (run/'design.json').write_text(json.dumps(cfg,indent=2))
    (run/'COMPLETE').write_text(json.dumps({'all_target_tiles_seen':len(set(visited))==len(records),
        'center_offset_and_backbone_unchanged':True,'rna_density_bce_before':float(np.mean(before)),
        'rna_density_bce_after':float(np.mean(after)),'elapsed_seconds':time.time()-t},indent=2))
    print('COMPLETE',run,(run/'COMPLETE').read_text(),flush=True)

if __name__=='__main__':main()
