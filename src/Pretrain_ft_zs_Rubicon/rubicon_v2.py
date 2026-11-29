"""An update of Rubicon's point encoder and three-head neural implicit field.

The original architecture remains recognizable: PointEncoder -> neighbor
messages -> aggregation -> occupancy / center / offset heads. Changes balance
gene inputs, normalize coordinates, expand context, learn attention and add a
masked composition head. Instances are still decoded from continuous fields.
"""
import math
import numpy as np
import torch
from torch import nn
from rubicon_core_base import FourierPosEnc

class PointEncoder(nn.Module):
    def __init__(self,gene_dim,emb_dim=64):
        super().__init__()
        self.gene_norm=nn.LayerNorm(gene_dim,elementwise_affine=False)
        # Same three-layer point MLP as the original network.
        self.net=nn.Sequential(nn.Linear(3+gene_dim+1,128),nn.ReLU(),
            nn.Linear(128,128),nn.ReLU(),nn.Linear(128,emb_dim))
        self.out_norm=nn.LayerNorm(emb_dim)

    def forward(self,xyz,gene_composition,count_feat):
        # Translation-invariant, bounded local coordinates. Gene features and
        # spatial features now enter on comparable numerical scales.
        local=(xyz-xyz.mean(0,keepdim=True))/32.
        molecular=self.gene_norm(torch.sqrt(torch.clamp(gene_composition,min=0)))
        return self.out_norm(self.net(torch.cat([local,molecular,count_feat],dim=-1)))

class ImplicitField(nn.Module):
    def __init__(self,gene_dim,emb_dim=64,hidden=128):
        super().__init__()
        self.pe=FourierPosEnc(in_dim=3,num_bands=6,scale=1/8)
        self.msg=nn.Sequential(nn.Linear(emb_dim+self.pe.out_dim+1,hidden),nn.ReLU(),
                               nn.Linear(hidden,hidden),nn.ReLU())
        self.attn=nn.Linear(hidden,1)
        self.multiscale=nn.Linear(hidden*3,hidden)
        self.density=nn.Linear(3,hidden)
        self.agg=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU())
        self.head_occ=nn.Linear(hidden,1)
        self.head_center=nn.Linear(hidden,1)
        self.head_off=nn.Linear(hidden,3)
        self.head_gene=nn.Linear(hidden,gene_dim)
        self.head_affinity=nn.Linear(hidden,16)

    def forward(self,rel_xyz,neigh_emb,neigh_cnt,valid_mask=None,auxiliary=False):
        msg=self.msg(torch.cat([self.pe(rel_xyz),neigh_emb,neigh_cnt],dim=-1))
        dist2=rel_xyz.square().sum(-1)
        if valid_mask is None:valid_mask=torch.ones_like(dist2,dtype=torch.bool)
        score=torch.tanh(self.attn(msg).squeeze(-1))*2
        pooled=[];density=[]
        for sigma in [3.,6.,12.]:
            logits=score-dist2/(2*sigma*sigma)
            weights=torch.exp(logits-logits.max(-1,keepdim=True).values)*valid_mask
            weights=weights/(weights.sum(-1,keepdim=True)+1e-8)
            pooled.append((msg*weights[...,None]).sum(1))
            spatial=torch.exp(-dist2/(2*sigma*sigma))*valid_mask
            density.append(torch.log1p((spatial*torch.expm1(neigh_cnt.squeeze(-1)*4)).sum(-1)))
        h=self.agg(self.multiscale(torch.cat(pooled,-1))+self.density(torch.stack(density,-1)/8))
        occ=self.head_occ(h);center=self.head_center(h)
        offsets=32*torch.tanh(self.head_off(h)/32)  # physical microns
        empty=~valid_mask.any(-1)
        occ=occ.masked_fill(empty[:,None],-12);center=center.masked_fill(empty[:,None],-12)
        offsets=offsets.masked_fill(empty[:,None],0)
        if auxiliary:return occ,center,offsets,self.head_gene(h),nn.functional.normalize(self.head_affinity(h),dim=-1)
        return occ,center,offsets

class FullModel(nn.Module):
    def __init__(self,gene_dim,emb_dim=64):
        super().__init__();self.encoder=PointEncoder(gene_dim,emb_dim);self.field=ImplicitField(gene_dim,emb_dim)

    def forward_points(self,xyz,gene_onehot,count_feat):
        if count_feat.ndim==1:count_feat=count_feat[:,None]
        return self.encoder(xyz,gene_onehot,count_feat)

    def forward_queries(self,query,point_xyz,point_emb,point_count,indices,valid,auxiliary=False):
        rel=point_xyz[indices]-query[:,None,:]
        return self.field(rel,point_emb[indices],point_count[indices],valid,auxiliary)

def load_tokens(path,genes):
    with np.load(path) as data:
        d={k:data[k] for k in data.files}
    composition=np.zeros((len(d['xyz']),len(genes)),np.float32)
    composition[d['expr_row'],d['expr_gene']]=d['expr_count']
    composition/=np.maximum(d['counts'][:,None],1)
    d['composition']=composition
    d['count_feat']=(np.log1p(d['counts'])/4).astype(np.float32)[:,None]
    return d
