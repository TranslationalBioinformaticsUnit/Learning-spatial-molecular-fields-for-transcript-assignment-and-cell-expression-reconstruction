"""Rubicon with a point-local coordinate reference, preserving all learned layers.

A point's coordinate feature uses nearby tokens instead of the full input-window
mean. With complete 40um two-hop context, changing a remote input boundary cannot
change a query's output. kNN ties, tokenization and finite halos still need audit.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree
from rubicon_v2 import PointEncoder as OriginalPointEncoder,FullModel as OriginalFullModel

class PointEncoder(OriginalPointEncoder):
    def forward(self,xyz,gene_composition,count_feat):
        coords=xyz.detach().cpu().numpy()
        distances,indices=cKDTree(coords).query(coords,k=min(64,len(coords)),workers=1)
        if indices.ndim==1:indices=indices[:,None];distances=distances[:,None]
        mask=(distances<=20).astype(np.float32)
        mean=(coords[indices]*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1)[:,None],1)
        local=(xyz-torch.as_tensor(mean,device=xyz.device,dtype=xyz.dtype))/32.
        molecular=self.gene_norm(torch.sqrt(torch.clamp(gene_composition,min=0)))
        return self.out_norm(self.net(torch.cat([local,molecular,count_feat],dim=-1)))

class FullModel(OriginalFullModel):
    def __init__(self,gene_dim,emb_dim=64):
        super().__init__(gene_dim,emb_dim)
        self.encoder=PointEncoder(gene_dim,emb_dim)
