#!/usr/bin/env python3
"""Train the updated original Rubicon network on the complete target cache."""
from pathlib import Path
import argparse,hashlib,json,random,time,os
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F
from rubicon_v2 import FullModel
from data_loading import load_tokens

CODE=Path(__file__).resolve().parent
PIXEL=.108

def queries(d,rng,n=640):
    extent=d['extent'].copy();extent[2]=6
    q=rng.random((n,3)).astype(np.float32)*extent
    centers=d['teacher_centers']
    nnear=n//3
    if len(centers):
        near=centers[rng.integers(len(centers),size=nnear)]+rng.normal(size=(nnear,3))*np.array([1.8,1.8,1.2])
        q[:nnear]=np.clip(near,[0,0,0],extent-1e-3)
    dist,ci=cKDTree(centers[:,:2]).query(q[:,:2])
    if str(d['teacher_kind'])=='automated_staining':
        labels=d['teacher_labels'];pix=np.rint(q[:,:2]/PIXEL).astype(int)
        lab=labels[np.clip(pix[:,1],0,labels.shape[0]-1),np.clip(pix[:,0],0,labels.shape[1]-1)]
        lut=np.full(int(d['teacher_ids'].max())+1,-1,int);lut[d['teacher_ids']]=np.arange(len(centers))
        ci=lut[lab];occ=(lab>0).astype(np.float32);valid=ci>=0
        target_off=centers[np.maximum(ci,0)]-q
    else:
        occ_grid=d['teacher_occ'];pix=np.floor(q[:,:2]).astype(int)
        occ=occ_grid[np.clip(pix[:,1],0,occ_grid.shape[0]-1),np.clip(pix[:,0],0,occ_grid.shape[1]-1)]
        valid=occ>.35;target_off=centers[ci]-q;lab=np.where(valid,ci+1,0)
    heat=np.exp(-dist**2/(2*1.25**2))*np.exp(-(q[:,2]-3)**2/(2*1.75**2))
    return q,occ.astype(np.float32),heat.astype(np.float32),target_off.astype(np.float32),valid.astype(np.float32),lab

def shuffle_tokens(d,rng):
    # Shuffle individual gene labels, preserving exact per-tile gene totals.
    total=int(d['counts'].sum())
    genes=np.repeat(d['expr_gene'],d['expr_count'].astype(int))
    if len(genes)!=total:raise ValueError('Token count mismatch')
    rng.shuffle(genes)
    owner=np.repeat(np.arange(len(d['counts'])),d['counts'].astype(int))
    comp=np.zeros_like(d['composition']);np.add.at(comp,(owner,genes),1)
    return comp/np.maximum(d['counts'][:,None],1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['molecular','spatial','gene_shuffled','density_molecular'],default='molecular')
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--init',type=Path);p.add_argument('--seed',type=int,default=0);p.add_argument('--device',default='cuda')
    p.add_argument('--token-grid-jitter',action='store_true');p.add_argument('--coordinate-frame',choices=['tile_mean','point_local'],default='tile_mean');p.add_argument('--learning-rate',type=float,default=5e-4);p.add_argument('--sampling-seed',type=int);p.add_argument('--epochs',type=int,default=1);p.add_argument('--pilot-steps',type=int,default=0)
    a=p.parse_args();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_num_threads(min(4,int(os.environ.get('SLURM_CPUS_PER_TASK',4))))
    device=torch.device(a.device)
    manifest_path=a.manifest;manifest=json.loads(manifest_path.read_text())
    genes=manifest['vocabulary'];targets=[r for r in manifest['records'] if r['kind']=='target']
    image=[r for r in manifest['records'] if r['kind']=='automated_staining']
    run=a.run_dir;run.mkdir(parents=True,exist_ok=True)
    if a.pilot_steps:run=run/'pilot';run.mkdir(exist_ok=True)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}|{'architecture':'Rubicon point encoder + implicit occupancy/center/offset field',
        'target_tiles':len(targets),'target_rows':manifest['target_rows'],'manual_labels_used':False,
        'automated_staining_teacher':a.arm!='density_molecular',
        'primary_model_selection':'molecular seed 0 fixed before manual scoring',
        'cache_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'training_sources':manifest['training_sources'],'automatic_staining_source':manifest['automatic_staining_source'],'knn_k':64,'knn_radius_um':20,'field_units':'microns','projection':'2.5D targets; continuous xyz queries',
        'source_sha256':{x:hashlib.sha256((CODE/x).read_bytes()).hexdigest() for x in ['rubicon_v2.py','run_training.py','data_loading.py']+(['rubicon_local_context.py'] if a.coordinate_frame=='point_local' else [])+(['token_grid_augmentation.py','prepare_dataset.py'] if a.token_grid_jitter else [])}}
    (run/'design.json').write_text(json.dumps(cfg,indent=2))
    if a.coordinate_frame=='point_local':
        from rubicon_local_context import FullModel as ModelClass
    else:ModelClass=FullModel
    model=ModelClass(len(genes)).to(device)
    prior=np.asarray(manifest['background'],np.float32)
    if a.init:
        initial=torch.load(a.init,map_location=device,weights_only=False)
        if initial['genes']!=genes:raise RuntimeError('Fine-tuning vocabulary must equal pretrained vocabulary')
        model.load_state_dict(initial['model'])
    else:
        with torch.no_grad():model.field.head_gene.bias.copy_(torch.tensor(np.log(prior+1e-8),device=device,dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=1e-4)
    rng=np.random.default_rng(a.seed if a.sampling_seed is None else a.sampling_seed)
    # Molecular ablations must not alter the spatial query/minibatch schedule.
    shuffle_rng=np.random.default_rng(a.seed+104729)
    augmentation_rng=np.random.default_rng(a.seed+200003)
    t=time.time();step=0;visited=set();trace=[]
    image_cache={r['path']:load_tokens(r['path'],genes) for r in image}
    for epoch in range(a.epochs):
        order=rng.permutation(len(targets))
        sequence=[]
        for i in order:
            sequence.append(targets[i])
            if a.arm!='density_molecular':sequence.append(image[int(rng.integers(len(image)))])
        for record in sequence:
            if a.pilot_steps and step>=a.pilot_steps:break
            step+=1
            d=image_cache.get(record['path'])
            if d is None:d=load_tokens(record['path'],genes)
            if a.token_grid_jitter:
                from token_grid_augmentation import augment_tokens
                d=augment_tokens(d,record,genes,augmentation_rng)
            if len(d['xyz'])==0:raise ValueError('Empty target cache entry')
            if record['kind']=='target':visited.add(record['path'])
            q,occ,heat,off,valid,labels=queries(d,rng)
            composition=d['composition'].copy()
            if a.arm=='gene_shuffled':composition=shuffle_tokens(d,shuffle_rng)
            gene_q=rng.choice(len(d['xyz']),min(96,len(d['xyz'])),replace=False)
            gene_target=composition[gene_q].copy()
            # Withhold the query's own molecular vector and randomly mask other
            # tokens, so the auxiliary prediction must use spatial context.
            drop=rng.random(len(composition))<.15;drop[gene_q]=True
            composition[drop]=0
            if a.arm=='spatial':composition[:]=0
            allq=np.r_[q,d['xyz'][gene_q]].astype(np.float32)
            dd,ii=cKDTree(d['xyz']).query(allq,k=min(64,len(d['xyz'])),workers=min(4,int(os.environ.get("SLURM_CPUS_PER_TASK",4))))
            if ii.ndim==1:ii=ii[:,None];dd=dd[:,None]
            mask=dd<=20
            pt=torch.as_tensor(d['xyz'],device=device)
            pc=torch.as_tensor(d['count_feat'],device=device)
            comp=torch.as_tensor(composition,device=device)
            qt=torch.as_tensor(allq,device=device)
            idx=torch.as_tensor(ii,device=device);vm=torch.as_tensor(mask,device=device)
            opt.zero_grad(set_to_none=True)
            emb=model.forward_points(pt,comp,pc)
            ol,cl,of,gl,aff=model.forward_queries(qt,pt,emb,pc,idx,vm,True)
            n=len(q);ot=torch.as_tensor(occ,device=device);ht=torch.as_tensor(heat,device=device)
            vt=torch.as_tensor(valid,device=device);ft=torch.as_tensor(off,device=device)
            prob=ol[:n,0].sigmoid()
            locc=F.binary_cross_entropy_with_logits(ol[:n,0],ot)
            dice=1-(2*(prob*ot).sum()+1)/((prob.square()+ot.square()).sum()+1)
            lcenter=((1+8*ht)*F.binary_cross_entropy_with_logits(cl[:n,0],ht,reduction='none')).mean()
            loffset=(F.smooth_l1_loss(of[:n]/4,ft/4,reduction='none').sum(-1)*vt).sum()/vt.sum().clamp_min(1)
            gt=torch.as_tensor(gene_target,device=device)
            lgene=-(gt*F.log_softmax(gl[n:],-1)).sum(-1).mean()
            # Same-cell landing coordinates should agree; never smooth offsets
            # across a teacher boundary, unlike global vector smoothness.
            center_votes=of[:n]+qt[:n]
            unique,inverse=np.unique(labels,return_inverse=True)
            inverse=torch.as_tensor(inverse,device=device)
            sums=torch.zeros((len(unique),3),device=device).index_add(0,inverse,center_votes)
            sizes=torch.bincount(inverse,minlength=len(unique)).clamp_min(1)
            means=sums/sizes[:,None]
            differences=(center_votes-means[inverse]).square().mean(-1)
            foreground=torch.as_tensor(labels>0,device=device)
            coherence=(differences*foreground).sum()/foreground.sum().clamp_min(1)
            supervision=1. if record['kind']=='automated_staining' else .2
            loss=locc+.5*dice+supervision*(2*lcenter+loffset+.03*coherence)
            if a.arm!='spatial':loss=loss+.3*lgene
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at {step}')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            trace.append({'step':step,'epoch':epoch,'kind':record['kind'],'loss':float(loss.detach()),
                'occupancy':float(locc.detach()),'center':float(lcenter.detach()),'offset':float(loffset.detach()),
                'gene':float(lgene.detach()),'elapsed_seconds':time.time()-t})
            if step%100==0:print(json.dumps(trace[-1]),'target_tiles_seen',len(visited),'/',len(targets),flush=True)
            if step%500==0:
                torch.save({'model':model.state_dict(),'genes':genes,'cfg':cfg,'steps':step,'target_tiles_seen':len(visited)},run/'checkpoint_latest.pt')
    checkpoint={'model':model.state_dict(),'genes':genes,'cfg':cfg,'steps':step,
        'target_tiles_seen':len(visited),'all_target_tiles_seen':len(visited)==len(targets),
        'training_elapsed_seconds':time.time()-t}
    torch.save(checkpoint,run/'model.pt')
    __import__('pandas').DataFrame(trace).to_csv(run/'training_trace.csv',index=False)
    (run/'visited_target_tiles.json').write_text(json.dumps(sorted(visited),indent=2))
    if not a.pilot_steps and len(visited)!=len(targets):raise RuntimeError('Full target coverage was not achieved')
    (run/'COMPLETE').write_text(json.dumps({k:v for k,v in checkpoint.items() if k not in ['model','genes']},indent=2))
    print('COMPLETE',run,'steps',step,'seconds',time.time()-t,flush=True)

if __name__=='__main__':main()
