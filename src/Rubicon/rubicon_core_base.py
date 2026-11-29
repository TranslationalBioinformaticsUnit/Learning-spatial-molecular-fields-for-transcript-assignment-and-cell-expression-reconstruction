from __future__ import annotations
import os, math, json
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from scipy.spatial import cKDTree

# ----------------------------
# Model (same as your Option3)
# ----------------------------
class FourierPosEnc(nn.Module):
    def __init__(self, in_dim=3, num_bands=6, include_input=True, base=2.0, scale=1.0, use_pi=True):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_bands = int(num_bands)
        self.include_input = bool(include_input)
        self.base = float(base)
        self.scale = float(scale)
        self.use_pi = bool(use_pi)

        per = (1 if self.include_input else 0) + 2 * self.num_bands
        self.out_dim = self.in_dim * per

        if self.num_bands > 0:
            exps = torch.arange(self.num_bands, dtype=torch.float32)
            freqs = (self.base ** exps)
            if self.use_pi:
                freqs = freqs * math.pi
            self.register_buffer("freqs", freqs, persistent=False)
        else:
            self.register_buffer("freqs", torch.zeros((0,), dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale
        outs = []
        if self.include_input:
            outs.append(x)
        if self.num_bands > 0:
            xb = x.unsqueeze(-1) * self.freqs.view(*([1] * (x.ndim - 1)), -1)
            enc = torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1).flatten(start_dim=-2)
            outs.append(enc)
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


class PointEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImplicitField(nn.Module):
    def __init__(
        self,
        emb_dim: int = 64,
        hidden: int = 128,
        attn_sigma: float = 6.0,
        *,
        pe_num_bands: int = 6,
        pe_include_input: bool = True,
        pe_base: float = 2.0,
        pe_scale: float = 1.0,
        pe_use_pi: bool = True,
        attn_count_beta: float = 0.75,
        empty_logit: float = -10.0,
        offset_max: float = 32.0,
    ):
        super().__init__()
        self.attn_sigma = float(attn_sigma)
        self.attn_count_beta = float(attn_count_beta)
        self.empty_logit = float(empty_logit)
        self.offset_max = float(offset_max)

        self.pe = FourierPosEnc(
            in_dim=3,
            num_bands=int(pe_num_bands),
            include_input=bool(pe_include_input),
            base=float(pe_base),
            scale=float(pe_scale),
            use_pi=bool(pe_use_pi),
        )
        pe_dim = self.pe.out_dim

        self.msg = nn.Sequential(
            nn.Linear(emb_dim + pe_dim + 1, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.agg = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True))

        self.head_occ = nn.Linear(hidden, 1)
        self.head_center = nn.Linear(hidden, 1)
        self.head_off = nn.Linear(hidden, 3)

    def forward(self, rel_xyz, neigh_emb, neigh_cnt, valid_mask=None):
        if valid_mask is not None:
            valid_any = (valid_mask.sum(dim=1) > 0)
        else:
            valid_any = torch.ones((rel_xyz.shape[0],), device=rel_xyz.device, dtype=torch.bool)

        rel_enc = self.pe(rel_xyz)
        x = torch.cat([rel_enc, neigh_emb, neigh_cnt], dim=-1)
        m = self.msg(x)

        dist2 = torch.sum(rel_xyz * rel_xyz, dim=-1)
        w = torch.exp(-dist2 / (2.0 * (self.attn_sigma ** 2) + 1e-12))
        if valid_mask is not None:
            w = w * valid_mask.float()

        if self.attn_count_beta != 0.0:
            c = neigh_cnt.squeeze(-1)
            w = w * (1.0 + self.attn_count_beta * torch.clamp(c, 0.0, 10.0))

        w = w / (torch.sum(w, dim=-1, keepdim=True) + 1e-8)
        h = torch.sum(m * w.unsqueeze(-1), dim=1)
        h = self.agg(h)

        occ = self.head_occ(h)
        cen = self.head_center(h)
        off = torch.clamp(self.head_off(h), -self.offset_max, self.offset_max)

        if valid_mask is not None and (~valid_any).any():
            occ = occ.clone(); cen = cen.clone(); off = off.clone()
            occ[~valid_any] = self.empty_logit
            cen[~valid_any] = self.empty_logit
            off[~valid_any] = 0.0

        return occ, cen, off


class FullModel(nn.Module):
    def __init__(
        self,
        gene_dim: int,
        emb_dim: int = 64,
        attn_sigma: float = 6.0,
        *,
        pe_num_bands: int = 6,
        pe_include_input: bool = True,
        pe_base: float = 2.0,
        pe_scale: float = 1.0,
        pe_use_pi: bool = True,
        attn_count_beta: float = 0.75,
        empty_logit: float = -10.0,
        offset_max: float = 32.0,
    ):
        super().__init__()
        self.encoder = PointEncoder(in_dim=3 + gene_dim + 1, emb_dim=emb_dim)
        self.field = ImplicitField(
            emb_dim=emb_dim,
            hidden=128,
            attn_sigma=attn_sigma,
            pe_num_bands=pe_num_bands,
            pe_include_input=pe_include_input,
            pe_base=pe_base,
            pe_scale=pe_scale,
            pe_use_pi=pe_use_pi,
            attn_count_beta=attn_count_beta,
            empty_logit=empty_logit,
            offset_max=offset_max,
        )

    def forward_points(self, xyz, gene_onehot, count_feat):
        if count_feat.ndim == 1:
            count_feat = count_feat.unsqueeze(-1)
        return self.encoder(torch.cat([xyz, gene_onehot, count_feat], dim=-1))


# ----------------------------
# Tile spec + IO
# ----------------------------
@dataclass
class TileSpec:
    tile_id: int
    core_min_xyz: Tuple[float, float, float]
    core_max_xyz: Tuple[float, float, float]
    halo_min_xyz: Tuple[float, float, float]
    halo_max_xyz: Tuple[float, float, float]


def save_ckpt(path: str, model: FullModel, genes: List[str], cfg: Dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"model": model.state_dict(), "genes": genes, "cfg": cfg}, path)


def load_ckpt(path: str, device: str = "cuda"):
    ck = torch.load(path, map_location="cpu")
    genes = ck["genes"]
    cfg = ck.get("cfg", {})
    # rebuild with config defaults if missing
    model = FullModel(
        gene_dim=len(genes),
        emb_dim=int(cfg.get("emb_dim", 64)),
        attn_sigma=float(cfg.get("attn_sigma", 3.0)),
        pe_num_bands=int(cfg.get("pe_num_bands", 6)),
        pe_include_input=bool(cfg.get("pe_include_input", True)),
        pe_base=float(cfg.get("pe_base", 2.0)),
        pe_scale=float(cfg.get("pe_scale", 1.0)),
        pe_use_pi=bool(cfg.get("pe_use_pi", True)),
        attn_count_beta=float(cfg.get("attn_count_beta", 0.75)),
        empty_logit=float(cfg.get("empty_logit", -10.0)),
        offset_max=float(cfg.get("offset_max", 32.0)),
    )
    model.load_state_dict(ck["model"], strict=True)
    model.eval().to(torch.device(device))
    return model, genes, cfg


# ----------------------------
# Basic features
# ----------------------------
def make_count_feat(count: np.ndarray, mode: str = "log1p", clip: float = 20.0) -> np.ndarray:
    c = count.astype(np.float32)
    if mode == "raw":
        out = c
    elif mode == "sqrt":
        out = np.sqrt(np.maximum(c, 0.0))
    else:
        out = np.log1p(np.maximum(c, 0.0))
    if clip and float(clip) > 0:
        out = np.clip(out, 0.0, float(clip))
    return out.astype(np.float32)


def onehot_from_genes(gene_series: pd.Series, genes: List[str]) -> np.ndarray:
    g2i = {g: i for i, g in enumerate(genes)}
    gi = gene_series.astype(str).map(g2i).fillna(-1).to_numpy(np.int64)
    G = len(genes)
    out = np.zeros((gi.shape[0], G), dtype=np.float32)
    known = gi >= 0
    out[np.arange(gi.shape[0])[known], gi[known]] = 1.0
    return out


# ----------------------------
# Volumes + pseudo centers + soft FG
# ----------------------------
def build_query_grid_for_tile(halo_min_xyz, halo_max_xyz, voxel_xy, voxel_z):
    x0, y0, z0 = halo_min_xyz
    x1, y1, z1 = halo_max_xyz
    X = int(math.ceil((x1 - x0) / voxel_xy))
    Y = int(math.ceil((y1 - y0) / voxel_xy))
    Z = int(max(1, math.ceil((z1 - z0) / voxel_z)))
    xs = (np.arange(X, dtype=np.float32) + 0.5) * voxel_xy + x0
    ys = (np.arange(Y, dtype=np.float32) + 0.5) * voxel_xy + y0
    zs = (np.arange(Z, dtype=np.float32) + 0.5) * voxel_z + z0
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    q_xyz = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
    return q_xyz, (Z, Y, X)


def xyz_to_zyx_idx_world(xyz_world: np.ndarray, meta: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, z0 = meta["halo_min_xyz"]
    vx = float(meta["voxel_xy"])
    vz = float(meta["voxel_z"])
    Z, Y, X = meta["shape_zyx"]
    x = xyz_world[:, 0]; y = xyz_world[:, 1]; z = xyz_world[:, 2]
    xi = np.clip(np.floor((x - x0) / vx).astype(np.int32), 0, X - 1)
    yi = np.clip(np.floor((y - y0) / vx).astype(np.int32), 0, Y - 1)
    zi = np.clip(np.floor((z - z0) / vz).astype(np.int32), 0, Z - 1)
    return zi, yi, xi


def make_density_from_transcripts(df_halo: pd.DataFrame, meta: Dict, sigma_xy: float, sigma_z: float):
    Z, Y, X = meta["shape_zyx"]
    vol = np.zeros((Z, Y, X), dtype=np.float32)
    xyz = df_halo[["x", "y", "z"]].to_numpy(np.float32)
    zi, yi, xi = xyz_to_zyx_idx_world(xyz, meta)
    np.add.at(vol, (zi, yi, xi), 1.0)
    vol = ndi.gaussian_filter(vol, sigma=(float(sigma_z), float(sigma_xy), float(sigma_xy)), mode="constant", cval=0.0)
    return vol.astype(np.float32)


def _anisotropic_peak_local_max(vol_zyx, min_dist_xy, min_dist_z, threshold_abs, max_peaks=0):
    Z, Y, X = vol_zyx.shape
    md_xy = max(1, int(min_dist_xy))
    md_z = max(1, int(min_dist_z))
    num_peaks = int(max_peaks) if int(max_peaks) > 0 else np.inf

    if md_z > 1 and Z > 1:
        Z2 = int(math.ceil(Z / md_z))
        warped = np.zeros((Z2, Y, X), dtype=np.float32)
        for zi in range(Z2):
            z0 = zi * md_z
            z1 = min(Z, (zi + 1) * md_z)
            warped[zi] = np.max(vol_zyx[z0:z1], axis=0)
    else:
        warped = vol_zyx.astype(np.float32, copy=False)

    coords_w = peak_local_max(warped, min_distance=md_xy, threshold_abs=float(threshold_abs),
                              exclude_border=False, num_peaks=num_peaks)
    if coords_w is None or len(coords_w) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    coords_w = np.asarray(coords_w, dtype=np.int32)

    if md_z > 1 and Z > 1:
        coords = []
        for (z2, y, x) in coords_w:
            z0 = int(z2) * md_z
            z1 = min(Z, (int(z2) + 1) * md_z)
            slab = vol_zyx[z0:z1, int(y), int(x)]
            if slab.size == 0:
                continue
            z_best = z0 + int(np.argmax(slab))
            coords.append([z_best, int(y), int(x)])
        return np.asarray(coords, dtype=np.int32) if coords else np.zeros((0, 3), np.int32)

    return coords_w.astype(np.int32)


def make_pseudo_centers(dens_vol, rel_thr, abs_thr, min_dist_xy, min_dist_z, max_centers, center_sigma_xy, center_sigma_z):
    mx = float(dens_vol.max() + 1e-8)
    thr = max(float(abs_thr), float(rel_thr) * mx)
    coords = _anisotropic_peak_local_max(dens_vol, min_dist_xy, min_dist_z, thr, max_peaks=max_centers)
    if coords.shape[0] == 0:
        z, y, x = np.unravel_index(int(np.argmax(dens_vol)), dens_vol.shape)
        coords = np.array([[z, y, x]], dtype=np.int32)

    center_tgt = np.zeros_like(dens_vol, dtype=np.float32)
    for (z, y, x) in coords.tolist():
        center_tgt[int(z), int(y), int(x)] = 1.0
    center_tgt = ndi.gaussian_filter(center_tgt, sigma=(float(center_sigma_z), float(center_sigma_xy), float(center_sigma_xy)))
    if float(center_tgt.max()) > 0:
        center_tgt /= (float(center_tgt.max()) + 1e-8)
    return center_tgt.astype(np.float32), coords.astype(np.int32)


def make_soft_fg_from_density(dens_vol, fg_q=0.995, use_log=True):
    d = dens_vol.astype(np.float32, copy=False)
    pos = d[d > 0]
    if pos.size == 0:
        return np.zeros_like(d, dtype=np.float32)
    q = float(np.quantile(pos, float(fg_q)))
    q = max(q, 1e-8)
    if use_log:
        soft = np.log1p(d) / (np.log1p(q) + 1e-8)
    else:
        soft = d / (q + 1e-8)
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


# ----------------------------
# kNN helpers
# ----------------------------
class ExactKNNRadiusIndex:
    """
    Exact radius/kNN search backed by scipy.spatial.cKDTree.

    This is intended mainly for inference speedups on large dense query grids.
    It preserves the same neighbor definition as the brute-force version:
    keep up to k nearest neighbors and mark neighbors beyond r_max as invalid.
    """
    def __init__(self, pts_xyz: np.ndarray):
        pts = np.asarray(pts_xyz, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"pts_xyz must have shape (N, 3), got {pts.shape}")
        self.pts_xyz = pts
        self.n_pts = int(pts.shape[0])
        self.tree = cKDTree(pts) if self.n_pts > 0 else None

    def query_torch(self, query_xyz: torch.Tensor, k: int, r_max: float):
        q_np = query_xyz.detach().float().cpu().numpy()
        idx_np, valid_np = knn_indices_radius_ckdtree_np(q_np, self.tree, self.n_pts, k=k, r_max=r_max)
        idx = torch.from_numpy(idx_np).to(device=query_xyz.device, dtype=torch.long)
        valid = torch.from_numpy(valid_np).to(device=query_xyz.device, dtype=torch.bool)
        return idx, valid


def knn_indices_radius_ckdtree_np(query_xyz: np.ndarray, tree: Optional[cKDTree], n_pts: int, k: int, r_max: float):
    q = np.asarray(query_xyz, dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError(f"query_xyz must have shape (M, 3), got {q.shape}")

    k = max(1, int(k))
    n_pts = int(n_pts)
    n_query = int(q.shape[0])

    idx = np.zeros((n_query, k), dtype=np.int64)
    valid = np.zeros((n_query, k), dtype=bool)

    if tree is None or n_pts <= 0 or n_query == 0:
        return idx, valid

    kk = min(k, n_pts)
    dist, ind = tree.query(q, k=kk, workers=-1)

    if kk == 1:
        dist = dist[:, None]
        ind = ind[:, None]

    keep = np.isfinite(dist) & (dist <= float(r_max))
    idx[:, :kk] = ind.astype(np.int64, copy=False)
    valid[:, :kk] = keep

    return idx, valid


@torch.no_grad()
def knn_indices_radius(query_xyz: torch.Tensor, pts_xyz: torch.Tensor, k: int, r_max: float):
    d = torch.cdist(query_xyz, pts_xyz)
    top = torch.topk(d, k=k, largest=False)
    idx = top.indices
    dd = top.values
    valid = dd <= float(r_max)
    return idx, valid


def gather_knn(pts_xyz, pts_emb, pts_cnt_feat, query_xyz, idx, valid=None):
    neigh_xyz = pts_xyz[idx]
    neigh_emb = pts_emb[idx]
    rel = neigh_xyz - query_xyz.unsqueeze(1)
    neigh_cnt = (pts_cnt_feat.unsqueeze(-1) if pts_cnt_feat.ndim == 1 else pts_cnt_feat)[idx]
    return rel, neigh_emb, neigh_cnt, valid


# ----------------------------
# Losses (training)
# ----------------------------
def focal_bce_with_logits(logits, targets, alpha=0.25, gamma=2.0):
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1.0 - targets) * (1.0 - p)
    w = (alpha * targets + (1.0 - alpha) * (1.0 - targets)) * (1.0 - pt).pow(gamma)
    return (w * bce).mean()


def dice_loss_probs(probs, targets, eps=1e-8):
    probs = probs.float(); targets = targets.float()
    inter = torch.sum(probs * targets)
    denom = torch.sum(probs) + torch.sum(targets) + eps
    return 1.0 - (2.0 * inter + eps) / denom


def tv_loss_3d(prob_vol_zyx: torch.Tensor) -> torch.Tensor:
    dz = torch.abs(prob_vol_zyx[1:, :, :] - prob_vol_zyx[:-1, :, :]).mean()
    dy = torch.abs(prob_vol_zyx[:, 1:, :] - prob_vol_zyx[:, :-1, :]).mean()
    dx = torch.abs(prob_vol_zyx[:, :, 1:] - prob_vol_zyx[:, :, :-1]).mean()
    return dx + dy + dz


def vec_smoothness_loss(off_zyx3: torch.Tensor) -> torch.Tensor:
    dz = torch.abs(off_zyx3[1:, :, :, :] - off_zyx3[:-1, :, :, :]).mean()
    dy = torch.abs(off_zyx3[:, 1:, :, :] - off_zyx3[:, :-1, :, :]).mean()
    dx = torch.abs(off_zyx3[:, :, 1:, :] - off_zyx3[:, :, :-1, :]).mean()
    return dx + dy + dz


def nearest_center_offsets(q_xyz: np.ndarray, centers_xyz: np.ndarray, max_dist: float):
    if centers_xyz.shape[0] == 0:
        return np.zeros_like(q_xyz, np.float32), np.zeros((q_xyz.shape[0],), np.bool_)
    d2 = np.sum((q_xyz[:, None, :] - centers_xyz[None, :, :]) ** 2, axis=-1)
    j = np.argmin(d2, axis=1)
    d = np.sqrt(d2[np.arange(q_xyz.shape[0]), j] + 1e-12)
    valid = d <= float(max_dist)
    off = centers_xyz[j] - q_xyz
    return off.astype(np.float32), valid.astype(np.bool_)


# ----------------------------
# Decode (same as before)
# ----------------------------
def decode_instances_by_offset_to_seeds(
    fg_vol, cen_vol, off_vol,
    fg_thr, center_thr,
    seed_min_dist_xy, seed_min_dist_z, max_centers,
    assign_max_dist, min_instance_voxels,
):
    Z, Y, X = fg_vol.shape
    fg_mask = fg_vol >= float(fg_thr)
    cen_masked = cen_vol.copy()
    cen_masked[~fg_mask] = 0.0

    seed_coords = _anisotropic_peak_local_max(cen_masked, seed_min_dist_xy, seed_min_dist_z, center_thr, max_peaks=max_centers)
    if seed_coords.shape[0] == 0:
        return np.zeros((Z, Y, X), np.int32), np.zeros((0, 3), np.float32)

    seeds_xyz = np.stack([seed_coords[:, 2] + 0.5, seed_coords[:, 1] + 0.5, seed_coords[:, 0] + 0.5], axis=1).astype(np.float32)

    from scipy.spatial import cKDTree
    tree = cKDTree(seeds_xyz)

    inst = np.zeros((Z, Y, X), dtype=np.int32)
    fg_idx = np.argwhere(fg_mask)
    if fg_idx.shape[0] == 0:
        return inst, seeds_xyz

    chunk = 250000
    for s in range(0, fg_idx.shape[0], chunk):
        e = min(fg_idx.shape[0], s + chunk)
        zyx = fg_idx[s:e]
        q_xyz = np.stack([zyx[:, 2] + 0.5, zyx[:, 1] + 0.5, zyx[:, 0] + 0.5], axis=1).astype(np.float32)
        off = off_vol[zyx[:, 0], zyx[:, 1], zyx[:, 2]].astype(np.float32)
        land = q_xyz + off

        dist, j = tree.query(land, k=1, workers=-1)
        ok = dist <= float(assign_max_dist)
        lab = (j + 1).astype(np.int32)
        lab[~ok] = 0
        inst[zyx[:, 0], zyx[:, 1], zyx[:, 2]] = lab

    if int(min_instance_voxels) > 1:
        counts = np.bincount(inst.reshape(-1), minlength=(seeds_xyz.shape[0] + 1))
        bad = np.where(counts < int(min_instance_voxels))[0]
        bad = bad[bad > 0]
        if bad.size > 0:
            inst[np.isin(inst, bad)] = 0

    ids = np.unique(inst); ids = ids[ids > 0]
    if ids.size == 0:
        return inst.astype(np.int32), seeds_xyz
    mapping = {int(old): i + 1 for i, old in enumerate(ids.tolist())}
    out = np.zeros_like(inst, dtype=np.int32)
    for old, new in mapping.items():
        out[inst == old] = int(new)

    kept = np.array([old - 1 for old in ids.tolist()], dtype=np.int32)
    seeds_xyz_kept = seeds_xyz[kept] if kept.size > 0 else np.zeros((0, 3), np.float32)
    return out.astype(np.int32), seeds_xyz_kept.astype(np.float32)


# ----------------------------
# Core ownership assignment
# ----------------------------
def mask_core_region_in_halo_grid(meta: Dict) -> Tuple[slice, slice, slice]:
    x0, y0, z0 = meta["halo_min_xyz"]
    vx = float(meta["voxel_xy"]); vz = float(meta["voxel_z"])
    cx0, cy0, cz0 = meta["core_min_xyz"]
    cx1, cy1, cz1 = meta["core_max_xyz"]
    Z, Y, X = meta["shape_zyx"]

    ix0 = int(np.floor((cx0 - x0) / vx)); ix1 = int(np.ceil((cx1 - x0) / vx))
    iy0 = int(np.floor((cy0 - y0) / vx)); iy1 = int(np.ceil((cy1 - y0) / vx))
    iz0 = int(np.floor((cz0 - z0) / vz)); iz1 = int(np.ceil((cz1 - z0) / vz))

    ix0 = max(0, min(X, ix0)); ix1 = max(0, min(X, ix1))
    iy0 = max(0, min(Y, iy0)); iy1 = max(0, min(Y, iy1))
    iz0 = max(0, min(Z, iz0)); iz1 = max(0, min(Z, iz1))
    return slice(iz0, iz1), slice(iy0, iy1), slice(ix0, ix1)


def assign_transcripts_core_owner(df_core: pd.DataFrame, meta: Dict, inst_halo_zyx: np.ndarray) -> np.ndarray:
    x0, y0, z0 = meta["halo_min_xyz"]
    vx = float(meta["voxel_xy"]); vz = float(meta["voxel_z"])
    Z, Y, X = meta["shape_zyx"]
    x = df_core["x"].to_numpy(np.float32)
    y = df_core["y"].to_numpy(np.float32)
    z = df_core["z"].to_numpy(np.float32)
    xi = np.clip(np.floor((x - x0) / vx).astype(np.int32), 0, X - 1)
    yi = np.clip(np.floor((y - y0) / vx).astype(np.int32), 0, Y - 1)
    zi = np.clip(np.floor((z - z0) / vz).astype(np.int32), 0, Z - 1)
    return inst_halo_zyx[zi, yi, xi].astype(np.int32)
