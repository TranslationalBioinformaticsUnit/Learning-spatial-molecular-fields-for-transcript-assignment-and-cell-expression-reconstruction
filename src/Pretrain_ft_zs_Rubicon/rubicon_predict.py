"""Evaluate the continuous occupancy / center / offset fields at arbitrary XYZ points."""
import numpy as np
import torch
from scipy.spatial import cKDTree


def predict(model,d,queries,device,chunk=1024):
    pt=torch.as_tensor(d['xyz'],device=device)
    pc=torch.as_tensor(d['count_feat'],device=device)
    comp=torch.as_tensor(d['composition'],device=device)
    tree=cKDTree(d['xyz']);outputs=[[],[],[]]
    with torch.inference_mode():
        emb=model.forward_points(pt,comp,pc)
        for start in range(0,len(queries),chunk):
            q=np.asarray(queries[start:start+chunk],np.float32)
            dd,ii=tree.query(q,k=min(64,len(d['xyz'])),workers=4)
            if ii.ndim==1:ii=ii[:,None];dd=dd[:,None]
            qt=torch.as_tensor(q,device=device);idx=torch.as_tensor(ii,device=device)
            mask=torch.as_tensor(dd<=20,device=device)
            out=model.forward_queries(qt,pt,emb,pc,idx,mask)
            for j,x in enumerate(out):outputs[j].append(x.cpu().numpy())
    occ,cen,off=[np.concatenate(parts) for parts in outputs]
    return 1/(1+np.exp(-occ[:,0])),1/(1+np.exp(-cen[:,0])),off
