#!/usr/bin/env python3
from __future__ import annotations

import os
import json
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast

from cellseg_core import (
    FullModel, TileSpec,
    onehot_from_genes, make_count_feat,
    build_query_grid_for_tile,
    make_density_from_transcripts, make_pseudo_centers, make_soft_fg_from_density,
    nearest_center_offsets,
    knn_indices_radius, gather_knn,
    focal_bce_with_logits, dice_loss_probs,
    tv_loss_3d, vec_smoothness_loss,
    save_ckpt,
)


# ------------------------------------------------------------
# Utils
# ------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_manifest(path: str) -> list[dict]:
    with open(path, "r") as f:
        obj = json.load(f)
    if not isinstance(obj, list) or len(obj) == 0:
        raise ValueError("Manifest must be a non-empty list")
    return obj


def load_tile_specs_from_json(tiles_json: str) -> tuple[list[TileSpec], dict]:
    with open(tiles_json, "r") as f:
        obj = json.load(f)

    tiles = []
    for t in obj["tiles"]:
        tile_id = int(t["tile_id"]) if "tile_id" in t else len(tiles)
        tiles.append(
            TileSpec(
                tile_id=tile_id,
                core_min_xyz=tuple(map(float, t["core_min_xyz"])),
                core_max_xyz=tuple(map(float, t["core_max_xyz"])),
                halo_min_xyz=tuple(map(float, t["halo_min_xyz"])),
                halo_max_xyz=tuple(map(float, t["halo_max_xyz"])),
            )
        )
    return tiles, obj


def read_halo_df(
    csv_path: str,
    tile: TileSpec,
    x_col: str,
    y_col: str,
    z_col: str,
    gene_col: str,
    chunksize: int,
    skip_blank: bool,
) -> pd.DataFrame:
    usecols = [x_col, y_col, z_col, gene_col]
    dtypes = {x_col: "float32", y_col: "float32", z_col: "float32", gene_col: "category"}

    x0, y0, z0 = tile.halo_min_xyz
    x1, y1, z1 = tile.halo_max_xyz

    parts = []
    for chunk in pd.read_csv(csv_path, usecols=usecols, dtype=dtypes, chunksize=chunksize):
        if len(chunk) == 0:
            continue

        if skip_blank:
            chunk = chunk[~chunk[gene_col].astype(str).str.startswith("Blank", na=False)]
            if len(chunk) == 0:
                continue

        x = chunk[x_col].to_numpy(np.float32, copy=False)
        y = chunk[y_col].to_numpy(np.float32, copy=False)
        z = chunk[z_col].to_numpy(np.float32, copy=False)

        m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
        if not np.any(m):
            continue

        sub = chunk.loc[m, [x_col, y_col, z_col, gene_col]].copy()
        sub = sub.rename(columns={x_col: "x", y_col: "y", z_col: "z", gene_col: "gene"})
        parts.append(sub)

    if not parts:
        return pd.DataFrame({"x": [], "y": [], "z": [], "gene": []})

    df = pd.concat(parts, ignore_index=True)
    df["x"] = df["x"].astype(np.float32)
    df["y"] = df["y"].astype(np.float32)
    df["z"] = df["z"].astype(np.float32)
    df["gene"] = df["gene"].astype(str)
    return df


def build_union_gene_vocab_from_manifest(manifest: list[dict], max_rows_per_dataset: int = 300000) -> list[str]:
    genes = set()
    for ds in manifest:
        gcol = ds["gene_col"]
        df = pd.read_csv(ds["in_csv"], usecols=[gcol], nrows=max_rows_per_dataset)
        gs = df[gcol].astype(str).unique().tolist()
        genes.update(gs)
        print(f"[VOCAB] {ds['dataset_id']}: {len(gs)} unique genes in sampled rows", flush=True)
    genes = sorted(list(genes))
    print(f"[VOCAB] union size: {len(genes)}", flush=True)
    return genes


def build_gene_mask_for_dataset(
    in_csv: str,
    gene_col: str,
    gene_to_idx: dict[str, int],
    max_rows: int = 300000,
) -> np.ndarray:
    df = pd.read_csv(in_csv, usecols=[gene_col], nrows=max_rows)
    mask = np.zeros((len(gene_to_idx),), dtype=np.float32)
    for g in df[gene_col].astype(str).unique().tolist():
        j = gene_to_idx.get(g, None)
        if j is not None:
            mask[j] = 1.0
    return mask


def sample_tv_coords(meta: dict, rng: np.random.Generator, tv_crop_z: int, tv_crop_y: int, tv_crop_x: int):
    Z, Y, X = meta["shape_zyx"]
    cz, cy, cx = int(tv_crop_z), int(tv_crop_y), int(tv_crop_x)

    z0 = int(rng.integers(0, max(1, Z - cz + 1)))
    y0 = int(rng.integers(0, max(1, Y - cy + 1)))
    x0 = int(rng.integers(0, max(1, X - cx + 1)))

    xw0, yw0, zw0 = meta["halo_min_xyz"]
    vx, vz = float(meta["voxel_xy"]), float(meta["voxel_z"])

    xs = (np.arange(x0, x0 + cx, dtype=np.float32) + 0.5) * vx + xw0
    ys = (np.arange(y0, y0 + cy, dtype=np.float32) + 0.5) * vx + yw0
    zs = (np.arange(z0, z0 + cz, dtype=np.float32) + 0.5) * vz + zw0

    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    crop_xyz = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
    return crop_xyz, (cz, cy, cx)


# ------------------------------------------------------------
# Training sample generation
# ------------------------------------------------------------
def make_training_sample_for_tile(
    df: pd.DataFrame,
    tile: TileSpec,
    args,
    rng: np.random.Generator,
):
    if len(df) < 100:
        return None

    q_xyz_all, shape_zyx = build_query_grid_for_tile(
        tile.halo_min_xyz, tile.halo_max_xyz, args.voxel_xy, args.voxel_z
    )

    meta = {
        "tile_id": tile.tile_id,
        "core_min_xyz": list(tile.core_min_xyz),
        "core_max_xyz": list(tile.core_max_xyz),
        "halo_min_xyz": list(tile.halo_min_xyz),
        "halo_max_xyz": list(tile.halo_max_xyz),
        "voxel_xy": float(args.voxel_xy),
        "voxel_z": float(args.voxel_z),
        "shape_zyx": list(map(int, shape_zyx)),
    }

    dens = make_density_from_transcripts(df, meta, args.dens_sigma_xy, args.dens_sigma_z)
    center_tgt, pseudo_coords = make_pseudo_centers(
        dens,
        rel_thr=args.pseudo_rel_thr,
        abs_thr=args.pseudo_abs_thr,
        min_dist_xy=args.center_min_dist_xy,
        min_dist_z=args.center_min_dist_z,
        max_centers=args.pseudo_max_centers,
        center_sigma_xy=args.center_tgt_sigma_xy,
        center_sigma_z=args.center_tgt_sigma_z,
    )
    fg_soft = make_soft_fg_from_density(dens, fg_q=args.fg_soft_q, use_log=args.fg_soft_log)

    xw0, yw0, zw0 = tile.halo_min_xyz
    vx, vz = args.voxel_xy, args.voxel_z
    pseudo_centers_xyz = np.stack([
        (pseudo_coords[:, 2] + 0.5) * vx + xw0,
        (pseudo_coords[:, 1] + 0.5) * vx + yw0,
        (pseudo_coords[:, 0] + 0.5) * vz + zw0,
    ], axis=1).astype(np.float32)

    V = q_xyz_all.shape[0]
    take_occ = rng.choice(V, size=min(args.batch_occ, V), replace=(V < args.batch_occ))
    take_cen = rng.choice(V, size=min(args.batch_center, V), replace=(V < args.batch_center))

    q_occ_np = q_xyz_all[take_occ].astype(np.float32)
    q_cen_np = q_xyz_all[take_cen].astype(np.float32)

    fg_soft_flat = fg_soft.reshape(-1)[take_occ].astype(np.float32)
    cen_tgt_flat = center_tgt.reshape(-1)[take_cen].astype(np.float32)

    off_tgt_np, off_valid_np = nearest_center_offsets(
        q_occ_np, pseudo_centers_xyz, args.off_sup_max_dist
    )

    return {
        "meta": meta,
        "q_occ_np": q_occ_np,
        "q_cen_np": q_cen_np,
        "fg_soft_flat": fg_soft_flat,
        "cen_tgt_flat": cen_tgt_flat,
        "off_tgt_np": off_tgt_np,
        "off_valid_np": off_valid_np.astype(np.float32),
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--manifest", required=True, help="datasets_manifest_pretrain.json")
    ap.add_argument("--out_ckpt", required=True)
    ap.add_argument("--out_gene_vocab_json", default="", help="Optional: save union gene list JSON")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true"); ap.set_defaults(amp=True)

    # training schedule
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--iters_per_epoch", type=int, default=1000)
    ap.add_argument("--print_every", type=int, default=10)

    # data loading
    ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true"); ap.set_defaults(skip_blank=True)

    # voxelization
    ap.add_argument("--voxel_xy", type=float, default=1.0)
    ap.add_argument("--voxel_z", type=float, default=1.0)

    # density -> pseudo centers
    ap.add_argument("--dens_sigma_xy", type=float, default=0.8)
    ap.add_argument("--dens_sigma_z", type=float, default=0.4)
    ap.add_argument("--pseudo_rel_thr", type=float, default=0.010)
    ap.add_argument("--pseudo_abs_thr", type=float, default=0.0)
    ap.add_argument("--center_min_dist_xy", type=int, default=1)
    ap.add_argument("--center_min_dist_z", type=int, default=1)
    ap.add_argument("--pseudo_max_centers", type=int, default=0)
    ap.add_argument("--center_tgt_sigma_xy", type=float, default=1.5)
    ap.add_argument("--center_tgt_sigma_z", type=float, default=0.8)

    # soft FG
    ap.add_argument("--fg_soft_q", type=float, default=0.995)
    ap.add_argument("--fg_soft_log", action="store_true"); ap.set_defaults(fg_soft_log=True)
    ap.add_argument("--fg_bin_thr", type=float, default=0.25)

    # model
    ap.add_argument("--emb_dim", type=int, default=64)
    ap.add_argument("--attn_sigma", type=float, default=3.0)
    ap.add_argument("--attn_count_beta", type=float, default=0.75)
    ap.add_argument("--empty_logit", type=float, default=-10.0)
    ap.add_argument("--offset_max", type=float, default=32.0)

    # knn
    ap.add_argument("--knn_k", type=int, default=16)
    ap.add_argument("--knn_r", type=float, default=8.0)

    # batches
    ap.add_argument("--batch_occ", type=int, default=4096)
    ap.add_argument("--batch_center", type=int, default=4096)

    # losses
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--focal_weight", type=float, default=1.0)
    ap.add_argument("--mse_weight", type=float, default=0.75)
    ap.add_argument("--dice_weight", type=float, default=0.5)
    ap.add_argument("--center_weight", type=float, default=1.0)
    ap.add_argument("--tv_weight", type=float, default=0.05)
    ap.add_argument("--off_weight", type=float, default=1.0)
    ap.add_argument("--off_smooth_weight", type=float, default=0.10)
    ap.add_argument("--off_sup_max_dist", type=float, default=25.0)
    ap.add_argument("--off_sup_fg_min", type=float, default=0.15)

    # TV crop
    ap.add_argument("--tv_crop_x", type=int, default=16)
    ap.add_argument("--tv_crop_y", type=int, default=16)
    ap.add_argument("--tv_crop_z", type=int, default=4)

    # multitask / multidataset
    ap.add_argument("--max_rows_gene_vocab", type=int, default=300000)
    ap.add_argument("--max_rows_gene_mask", type=int, default=300000)

    args = ap.parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    manifest = read_manifest(args.manifest)

    # --------------------------------------------------------
    # Load all datasets / tile specs
    # --------------------------------------------------------
    datasets = []
    for ds in manifest:
        dataset_id = ds["dataset_id"]
        tiles_json = ds["tiles_json"] if "tiles_json" in ds else None
        if tiles_json is None:
            raise ValueError(f"{dataset_id}: manifest must include tiles_json")

        tiles, tiles_obj = load_tile_specs_from_json(tiles_json)
        if len(tiles) == 0:
            print(f"[WARN] {dataset_id}: no tiles found in {tiles_json}", flush=True)
            continue

        datasets.append({
            "dataset_id": dataset_id,
            "platform": ds.get("platform", "unknown"),
            "in_csv": ds["in_csv"],
            "x_col": ds["x_col"],
            "y_col": ds["y_col"],
            "z_col": ds["z_col"],
            "gene_col": ds["gene_col"],
            "tiles_json": tiles_json,
            "tiles": tiles,
        })

        print(f"[DATASET] {dataset_id}: {len(tiles)} tiles", flush=True)

    if len(datasets) == 0:
        raise RuntimeError("No usable datasets found in manifest.")

    # --------------------------------------------------------
    # Union gene vocab
    # --------------------------------------------------------
    genes = build_union_gene_vocab_from_manifest(
        manifest, max_rows_per_dataset=args.max_rows_gene_vocab
    )
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    if args.out_gene_vocab_json:
        Path(args.out_gene_vocab_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_gene_vocab_json, "w") as f:
            json.dump(genes, f, indent=2)
        print("Wrote gene vocab:", args.out_gene_vocab_json, flush=True)

    # --------------------------------------------------------
    # Per-dataset gene masks
    # --------------------------------------------------------
    dataset_gene_masks = {}
    for ds in datasets:
        dataset_gene_masks[ds["dataset_id"]] = build_gene_mask_for_dataset(
            ds["in_csv"],
            ds["gene_col"],
            gene_to_idx,
            max_rows=args.max_rows_gene_mask,
        )
        print(
            f"[MASK] {ds['dataset_id']}: {int(dataset_gene_masks[ds['dataset_id']].sum())}/{len(genes)} genes present",
            flush=True,
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = FullModel(
        gene_dim=len(genes),
        emb_dim=args.emb_dim,
        attn_sigma=args.attn_sigma,
        attn_count_beta=args.attn_count_beta,
        empty_logit=args.empty_logit,
        offset_max=args.offset_max,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    amp_enabled = bool(args.amp) and (device.type == "cuda")

    # --------------------------------------------------------
    # Balanced sampling over datasets
    # --------------------------------------------------------
    dataset_ids = [d["dataset_id"] for d in datasets]
    dataset_id_to_obj = {d["dataset_id"]: d for d in datasets}

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        done = 0

        for it in range(1, args.iters_per_epoch + 1):
            # balanced dataset sampling
            dsid = dataset_ids[int(rng.integers(0, len(dataset_ids)))]
            ds = dataset_id_to_obj[dsid]
            tile = ds["tiles"][int(rng.integers(0, len(ds["tiles"])))]

            df = read_halo_df(
                ds["in_csv"],
                tile,
                ds["x_col"],
                ds["y_col"],
                ds["z_col"],
                ds["gene_col"],
                chunksize=args.csv_chunksize,
                skip_blank=args.skip_blank,
            )
            if len(df) < 100:
                continue

            sample = make_training_sample_for_tile(df, tile, args, rng)
            if sample is None:
                continue

            pts_xyz = df[["x", "y", "z"]].to_numpy(np.float32)

            # onehot over union genes, then mask out genes not present in that dataset
            pts_gene = onehot_from_genes(df["gene"], genes).astype(np.float32)
            pts_gene *= dataset_gene_masks[dsid][None, :]

            pts_cnt = np.ones((pts_xyz.shape[0],), np.float32)
            pts_cnt_feat = make_count_feat(pts_cnt, "log1p", 20.0)
            pts_cnt_feat = (pts_cnt_feat / (float(np.mean(pts_cnt_feat)) + 1e-6)).astype(np.float32)

            pts_xyz_t = torch.from_numpy(pts_xyz).to(device).float()
            pts_gene_t = torch.from_numpy(pts_gene).to(device).float()
            pts_cnt_t = torch.from_numpy(pts_cnt_feat).to(device).float()

            q_occ = torch.from_numpy(sample["q_occ_np"]).to(device).float()
            q_cen = torch.from_numpy(sample["q_cen_np"]).to(device).float()

            fg_soft_t = torch.from_numpy(sample["fg_soft_flat"]).to(device).float()
            fg_bin_t = (fg_soft_t >= float(args.fg_bin_thr)).float()
            cen_tgt_t = torch.from_numpy(sample["cen_tgt_flat"]).to(device).float()

            off_tgt = torch.from_numpy(sample["off_tgt_np"]).to(device).float()
            off_valid = torch.from_numpy(sample["off_valid_np"]).to(device).float()
            off_mask = ((fg_soft_t >= float(args.off_sup_fg_min)).float() * off_valid).unsqueeze(-1)

            opt.zero_grad(set_to_none=True)

            with autocast(enabled=amp_enabled):
                pts_emb = model.forward_points(pts_xyz_t, pts_gene_t, pts_cnt_t)

                # Occupancy + offset head
                idx_occ, valid_occ = knn_indices_radius(q_occ, pts_xyz_t, args.knn_k, args.knn_r)
                rel_occ, emb_occ, cnt_occ, valid_occ = gather_knn(
                    pts_xyz_t, pts_emb, pts_cnt_t, q_occ, idx_occ, valid_occ
                )
                occ_logit, _, off_pred = model.field(rel_occ, emb_occ, cnt_occ, valid_mask=valid_occ)
                occ_logit = occ_logit.squeeze(-1)
                occ_prob = torch.sigmoid(occ_logit)

                loss_focal = focal_bce_with_logits(occ_logit, fg_bin_t)
                loss_mse = torch.mean((occ_prob - fg_soft_t) ** 2)
                loss_dice = dice_loss_probs(occ_prob, fg_bin_t)

                # Center head
                idx_c, valid_c = knn_indices_radius(q_cen, pts_xyz_t, args.knn_k, args.knn_r)
                rel_c, emb_c, cnt_c, valid_c = gather_knn(
                    pts_xyz_t, pts_emb, pts_cnt_t, q_cen, idx_c, valid_c
                )
                _, cen_logit, _ = model.field(rel_c, emb_c, cnt_c, valid_mask=valid_c)
                cen_logit = cen_logit.squeeze(-1)
                loss_cen = torch.nn.functional.binary_cross_entropy_with_logits(cen_logit, cen_tgt_t)

                # Offset loss
                denom_sup = off_mask.sum().clamp_min(1.0)
                loss_off = torch.nn.functional.smooth_l1_loss(
                    off_pred * off_mask, off_tgt * off_mask, reduction="sum"
                ) / denom_sup

                # TV + vector smoothness
                loss_tv = torch.tensor(0.0, device=device)
                loss_vsm = torch.tensor(0.0, device=device)
                if args.tv_weight > 0 or args.off_smooth_weight > 0:
                    crop_xyz, (cz, cy, cx) = sample_tv_coords(
                        sample["meta"], rng, args.tv_crop_z, args.tv_crop_y, args.tv_crop_x
                    )
                    q_tv = torch.from_numpy(crop_xyz).to(device).float()
                    idx_tv, valid_tv = knn_indices_radius(q_tv, pts_xyz_t, args.knn_k, args.knn_r)
                    rel_tv, emb_tv, cnt_tv, valid_tv = gather_knn(
                        pts_xyz_t, pts_emb, pts_cnt_t, q_tv, idx_tv, valid_tv
                    )
                    occ_tv_logit, _cen_tv, off_tv = model.field(rel_tv, emb_tv, cnt_tv, valid_mask=valid_tv)

                    if args.tv_weight > 0:
                        p_tv = torch.sigmoid(occ_tv_logit.squeeze(-1)).reshape(cz, cy, cx)
                        loss_tv = tv_loss_3d(p_tv)

                    if args.off_smooth_weight > 0:
                        off_tv = off_tv.reshape(cz, cy, cx, 3)
                        loss_vsm = vec_smoothness_loss(off_tv)

                loss = (
                    args.focal_weight * loss_focal +
                    args.mse_weight * loss_mse +
                    args.dice_weight * loss_dice +
                    args.center_weight * loss_cen +
                    args.off_weight * loss_off +
                    args.tv_weight * loss_tv +
                    args.off_smooth_weight * loss_vsm
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            loss_sum += float(loss.item())
            done += 1

            if args.print_every > 0 and (it % args.print_every == 0):
                print(
                    f"[E{ep:03d} it={it:04d}] dataset={dsid} tile={tile.tile_id} "
                    f"n={len(df)} loss={loss_sum/max(1, done):.4f}",
                    flush=True,
                )

        print(f"[E{ep:03d}] mean_loss={loss_sum/max(1, done):.4f}", flush=True)

    cfg = {
        "emb_dim": args.emb_dim,
        "attn_sigma": args.attn_sigma,
        "pe_num_bands": 6,
        "pe_include_input": True,
        "pe_base": 2.0,
        "pe_scale": 1.0,
        "pe_use_pi": True,
        "attn_count_beta": args.attn_count_beta,
        "empty_logit": args.empty_logit,
        "offset_max": args.offset_max,
    }
    save_ckpt(args.out_ckpt, model, genes, cfg)
    print("Saved ckpt:", args.out_ckpt, flush=True)


if __name__ == "__main__":
    main()