# train_tiles.py
from __future__ import annotations
import os, json, argparse, random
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
    save_ckpt
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tiles(tiles_json: str):
    with open(tiles_json, "r") as f:
        obj = json.load(f)
    tiles = []
    for t in obj["tiles"]:
        tiles.append(TileSpec(
            tile_id=int(t["tile_id"]),
            core_min_xyz=tuple(map(float, t["core_min_xyz"])),
            core_max_xyz=tuple(map(float, t["core_max_xyz"])),
            halo_min_xyz=tuple(map(float, t["halo_min_xyz"])),
            halo_max_xyz=tuple(map(float, t["halo_max_xyz"])),
        ))
    cols = (obj["x_col"], obj["y_col"], obj["z_col"], obj["gene_col"])
    return tiles, cols, obj["in_csv"]


def read_halo_df(csv_path: str, tile: TileSpec, x_col, y_col, z_col, gene_col,
                 chunksize: int, skip_blank: bool) -> pd.DataFrame:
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
        x = chunk[x_col].to_numpy(np.float32)
        y = chunk[y_col].to_numpy(np.float32)
        z = chunk[z_col].to_numpy(np.float32)
        m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
        if not np.any(m):
            continue
        sub = chunk.loc[m, [x_col, y_col, z_col, gene_col]].copy()
        sub = sub.rename(columns={x_col: "x", y_col: "y", z_col: "z", gene_col: "gene"})
        parts.append(sub)

    if not parts:
        return pd.DataFrame({"x": [], "y": [], "z": [], "gene": []})
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_json", required=True)
    ap.add_argument("--out_ckpt", required=True)

    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true"); ap.set_defaults(amp=True)

    ap.add_argument("--train_tiles", type=int, default=64, help="How many tiles to sample as training pool.")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--iters_per_epoch", type=int, default=100)

    ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true"); ap.set_defaults(skip_blank=True)

    # voxelization within tile halo
    ap.add_argument("--voxel_xy", type=float, default=1.0)
    ap.add_argument("--voxel_z", type=float, default=1.0)

    # density → pseudo centers
    ap.add_argument("--dens_sigma_xy", type=float, default=0.8)
    ap.add_argument("--dens_sigma_z", type=float, default=0.4)
    ap.add_argument("--pseudo_rel_thr", type=float, default=0.010)
    ap.add_argument("--pseudo_abs_thr", type=float, default=0.0)
    ap.add_argument("--center_min_dist_xy", type=int, default=1)
    ap.add_argument("--center_min_dist_z", type=int, default=1)
    ap.add_argument("--pseudo_max_centers", type=int, default=0)
    ap.add_argument("--center_tgt_sigma_xy", type=float, default=1.5)
    ap.add_argument("--center_tgt_sigma_z", type=float, default=0.8)

    # soft fg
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

    # tv crop
    ap.add_argument("--tv_crop_x", type=int, default=16)
    ap.add_argument("--tv_crop_y", type=int, default=16)
    ap.add_argument("--tv_crop_z", type=int, default=4)

    args = ap.parse_args()
    set_seed(args.seed)

    tiles, (x_col, y_col, z_col, gene_col), csv_path = load_tiles(args.tiles_json)
    if args.train_tiles > 0 and args.train_tiles < len(tiles):
        rng = np.random.default_rng(args.seed)
        tiles_pool = [tiles[i] for i in rng.choice(len(tiles), size=args.train_tiles, replace=False)]
    else:
        tiles_pool = tiles

    # Determine gene list from a small sample (first tile that has data)
    genes = None
    for t in tiles_pool[:min(10, len(tiles_pool))]:
        df = read_halo_df(csv_path, t, x_col, y_col, z_col, gene_col, args.csv_chunksize, args.skip_blank)
        if len(df) > 0:
            genes = sorted(df["gene"].astype(str).unique().tolist())
            break
    if genes is None:
        raise RuntimeError("No training data found in selected tiles.")

    device = torch.device(args.device)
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

    rng = np.random.default_rng(args.seed)

    def sample_tv_coords(meta):
        # sample crop inside halo grid in world coords by sampling voxel indices and mapping back
        Z, Y, X = meta["shape_zyx"]
        cz, cy, cx = args.tv_crop_z, args.tv_crop_y, args.tv_crop_x
        z0 = int(rng.integers(0, max(1, Z - cz + 1)))
        y0 = int(rng.integers(0, max(1, Y - cy + 1)))
        x0 = int(rng.integers(0, max(1, X - cx + 1)))
        xw0, yw0, zw0 = meta["halo_min_xyz"]
        vx, vz = meta["voxel_xy"], meta["voxel_z"]
        xs = (np.arange(x0, x0 + cx, dtype=np.float32) + 0.5) * vx + xw0
        ys = (np.arange(y0, y0 + cy, dtype=np.float32) + 0.5) * vx + yw0
        zs = (np.arange(z0, z0 + cz, dtype=np.float32) + 0.5) * vz + zw0
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        return np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32), (cz, cy, cx)

    for ep in range(1, args.epochs + 1):
        model.train()
        acc = {"loss": 0.0}
        denom = 0

        for it in range(args.iters_per_epoch):
            # pick a tile, load its halo
            tile = tiles_pool[int(rng.integers(0, len(tiles_pool)))]
            df = read_halo_df(csv_path, tile, x_col, y_col, z_col, gene_col, args.csv_chunksize, args.skip_blank)
            if len(df) < 100:
                continue

            # build tile meta + query grid
            q_xyz_all, shape_zyx = build_query_grid_for_tile(tile.halo_min_xyz, tile.halo_max_xyz, args.voxel_xy, args.voxel_z)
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

            # pseudo centers to world xyz
            # coords are z,y,x in voxel indices within halo grid -> convert to world center coords
            xw0, yw0, zw0 = tile.halo_min_xyz
            vx, vz = args.voxel_xy, args.voxel_z
            pseudo_centers_xyz = np.stack([
                (pseudo_coords[:, 2] + 0.5) * vx + xw0,
                (pseudo_coords[:, 1] + 0.5) * vx + yw0,
                (pseudo_coords[:, 0] + 0.5) * vz + zw0,
            ], axis=1).astype(np.float32)

            # points tensors
            pts_xyz = df[["x", "y", "z"]].to_numpy(np.float32)
            pts_gene = onehot_from_genes(df["gene"], genes)
            pts_cnt = np.ones((pts_xyz.shape[0],), np.float32)
            pts_cnt_feat = make_count_feat(pts_cnt, "log1p", 20.0)
            pts_cnt_feat = (pts_cnt_feat / (float(np.mean(pts_cnt_feat)) + 1e-6)).astype(np.float32)

            pts_xyz_t = torch.from_numpy(pts_xyz).to(device).float()
            pts_gene_t = torch.from_numpy(pts_gene).to(device).float()
            pts_cnt_t = torch.from_numpy(pts_cnt_feat).to(device).float()

            # sample query voxels from full grid
            V = q_xyz_all.shape[0]
            take_occ = rng.choice(V, size=min(args.batch_occ, V), replace=(V < args.batch_occ))
            take_cen = rng.choice(V, size=min(args.batch_center, V), replace=(V < args.batch_center))
            q_occ_np = q_xyz_all[take_occ].astype(np.float32)
            q_cen_np = q_xyz_all[take_cen].astype(np.float32)

            fg_soft_flat = fg_soft.reshape(-1)[take_occ].astype(np.float32)
            cen_tgt_flat = center_tgt.reshape(-1)[take_cen].astype(np.float32)

            fg_soft_t = torch.from_numpy(fg_soft_flat).to(device).float()
            fg_bin_t = (fg_soft_t >= float(args.fg_bin_thr)).float()
            cen_tgt_t = torch.from_numpy(cen_tgt_flat).to(device).float()

            # offsets supervision targets
            off_tgt_np, off_valid_np = nearest_center_offsets(q_occ_np, pseudo_centers_xyz, args.off_sup_max_dist)
            off_tgt = torch.from_numpy(off_tgt_np).to(device).float()
            off_valid = torch.from_numpy(off_valid_np.astype(np.float32)).to(device).float()
            off_mask = ((fg_soft_t >= float(args.off_sup_fg_min)).float() * off_valid).unsqueeze(-1)

            q_occ = torch.from_numpy(q_occ_np).to(device).float()
            q_cen = torch.from_numpy(q_cen_np).to(device).float()

            opt.zero_grad(set_to_none=True)

            with autocast(enabled=amp_enabled):
                pts_emb = model.forward_points(pts_xyz_t, pts_gene_t, pts_cnt_t)

                # occ + off
                idx_occ, valid_occ = knn_indices_radius(q_occ, pts_xyz_t, args.knn_k, args.knn_r)
                rel_occ, emb_occ, cnt_occ, valid_occ = gather_knn(pts_xyz_t, pts_emb, pts_cnt_t, q_occ, idx_occ, valid_occ)
                occ_logit, _, off_pred = model.field(rel_occ, emb_occ, cnt_occ, valid_mask=valid_occ)
                occ_logit = occ_logit.squeeze(-1)
                occ_prob = torch.sigmoid(occ_logit)

                loss_focal = focal_bce_with_logits(occ_logit, fg_bin_t)
                loss_mse = torch.mean((occ_prob - fg_soft_t) ** 2)
                loss_dice = dice_loss_probs(occ_prob, fg_bin_t)

                # center
                idx_c, valid_c = knn_indices_radius(q_cen, pts_xyz_t, args.knn_k, args.knn_r)
                rel_c, emb_c, cnt_c, valid_c = gather_knn(pts_xyz_t, pts_emb, pts_cnt_t, q_cen, idx_c, valid_c)
                _, cen_logit, _ = model.field(rel_c, emb_c, cnt_c, valid_mask=valid_c)
                cen_logit = cen_logit.squeeze(-1)
                loss_cen = torch.nn.functional.binary_cross_entropy_with_logits(cen_logit, cen_tgt_t)

                # offset regression
                denom_sup = off_mask.sum().clamp_min(1.0)
                loss_off = torch.nn.functional.smooth_l1_loss(off_pred * off_mask, off_tgt * off_mask, reduction="sum") / denom_sup

                # TV + vector smoothness on a crop
                loss_tv = torch.tensor(0.0, device=device)
                loss_vsm = torch.tensor(0.0, device=device)
                if args.tv_weight > 0 or args.off_smooth_weight > 0:
                    crop_xyz, (cz, cy, cx) = sample_tv_coords(meta)
                    q_tv = torch.from_numpy(crop_xyz).to(device).float()
                    idx_tv, valid_tv = knn_indices_radius(q_tv, pts_xyz_t, args.knn_k, args.knn_r)
                    rel_tv, emb_tv, cnt_tv, valid_tv = gather_knn(pts_xyz_t, pts_emb, pts_cnt_t, q_tv, idx_tv, valid_tv)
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

            acc["loss"] += float(loss.item())
            denom += 1

        acc["loss"] /= max(1, denom)
        print(f"[E{ep:03d}] loss={acc['loss']:.4f}")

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
    print("Saved ckpt:", args.out_ckpt)


if __name__ == "__main__":
    main()
