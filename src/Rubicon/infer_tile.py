# # infer_tile.py
# from __future__ import annotations
# import os, json, argparse
# import numpy as np
# import pandas as pd

# from cellseg_core import (
#     TileSpec, load_ckpt,
#     build_query_grid_for_tile,
#     onehot_from_genes, make_count_feat,
#     knn_indices_radius, gather_knn,
#     decode_instances_by_offset_to_seeds,
#     mask_core_region_in_halo_grid,
#     assign_transcripts_core_owner,
# )
# from torch.cuda.amp import autocast
# import torch


# def load_tile(tiles_json: str, tile_id: int) -> tuple[TileSpec, dict]:
#     with open(tiles_json, "r") as f:
#         obj = json.load(f)
#     t = obj["tiles"][int(tile_id)]
#     tile = TileSpec(
#         tile_id=int(t["tile_id"]),
#         core_min_xyz=tuple(map(float, t["core_min_xyz"])),
#         core_max_xyz=tuple(map(float, t["core_max_xyz"])),
#         halo_min_xyz=tuple(map(float, t["halo_min_xyz"])),
#         halo_max_xyz=tuple(map(float, t["halo_max_xyz"])),
#     )
#     return tile, obj


# def read_halo_df(csv_path: str, tile: TileSpec, x_col, y_col, z_col, gene_col,
#                  chunksize: int = 2_000_000, skip_blank: bool = True) -> pd.DataFrame:
#     usecols = [x_col, y_col, z_col, gene_col]
#     dtypes = {x_col: "float32", y_col: "float32", z_col: "float32", gene_col: "category"}
#     x0, y0, z0 = tile.halo_min_xyz
#     x1, y1, z1 = tile.halo_max_xyz
#     parts = []
#     for chunk in pd.read_csv(csv_path, usecols=usecols, dtype=dtypes, chunksize=chunksize):
#         if len(chunk) == 0:
#             continue
#         if skip_blank:
#             chunk = chunk[~chunk[gene_col].astype(str).str.startswith("Blank", na=False)]
#             if len(chunk) == 0:
#                 continue
#         x = chunk[x_col].to_numpy(np.float32)
#         y = chunk[y_col].to_numpy(np.float32)
#         z = chunk[z_col].to_numpy(np.float32)
#         m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
#         if not np.any(m):
#             continue
#         sub = chunk.loc[m, [x_col, y_col, z_col, gene_col]].copy()
#         sub = sub.rename(columns={x_col: "x", y_col: "y", z_col: "z", gene_col: "gene"})
#         parts.append(sub)
#     if not parts:
#         return pd.DataFrame({"x": [], "y": [], "z": [], "gene": []})
#     return pd.concat(parts, ignore_index=True)


# def filter_core_df(df_halo: pd.DataFrame, tile: TileSpec) -> pd.DataFrame:
#     cx0, cy0, cz0 = tile.core_min_xyz
#     cx1, cy1, cz1 = tile.core_max_xyz
#     x = df_halo["x"].to_numpy(np.float32)
#     y = df_halo["y"].to_numpy(np.float32)
#     z = df_halo["z"].to_numpy(np.float32)
#     m = (x >= cx0) & (x <= cx1) & (y >= cy0) & (y <= cy1) & (z >= cz0) & (z <= cz1)
#     return df_halo.loc[m].copy()


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--tiles_json", required=True)
#     ap.add_argument("--tile_id", type=int, required=True)
#     ap.add_argument("--ckpt", required=True)
#     ap.add_argument("--out_root", required=True)
#     ap.add_argument("--device", default="cuda")
#     ap.add_argument("--amp", action="store_true"); ap.set_defaults(amp=True)

#     ap.add_argument("--voxel_xy", type=float, default=1.0)
#     ap.add_argument("--voxel_z", type=float, default=1.0)

#     ap.add_argument("--knn_k", type=int, default=16)
#     ap.add_argument("--knn_r", type=float, default=8.0)
#     ap.add_argument("--eval_chunk", type=int, default=4096)

#     ap.add_argument("--decode_fg_thr", type=float, default=0.65) #0.65
#     ap.add_argument("--center_thr", type=float, default=0.15) #0.15
#     ap.add_argument("--seed_min_dist_xy", type=int, default=5) # suggested standard = 5 if tissue is very dense reduce it to 3-4 otherwise increase it to 6-7 is very sparse
#     ap.add_argument("--seed_min_dist_z", type=int, default=1) #1
#     ap.add_argument("--max_centers", type=int, default=10000)
#     ap.add_argument("--decode_assign_max_dist", type=float, default=8) #8
#     ap.add_argument("--decode_min_instance_voxels", type=int, default=20) #15

#     ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
#     ap.add_argument("--skip_blank", action="store_true"); ap.set_defaults(skip_blank=True)

#     args = ap.parse_args()

#     tile, obj = load_tile(args.tiles_json, args.tile_id)
#     csv_path = obj["in_csv"]
#     x_col, y_col, z_col, gene_col = obj["x_col"], obj["y_col"], obj["z_col"], obj["gene_col"]

#     out_dir = os.path.join(args.out_root, f"tile_{tile.tile_id:06d}")
#     os.makedirs(out_dir, exist_ok=True)

#     model, genes, _cfg = load_ckpt(args.ckpt, device=args.device)
#     device = torch.device(args.device)
#     amp_enabled = bool(args.amp) and device.type == "cuda"

#     df_halo = read_halo_df(csv_path, tile, x_col, y_col, z_col, gene_col, args.csv_chunksize, args.skip_blank)
#     if len(df_halo) == 0:
#         with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
#             json.dump({"tile_id": tile.tile_id, "empty": True}, f)
#         print(f"Tile {tile.tile_id}: no transcripts in halo.")
#         return

#     q_xyz_all, shape_zyx = build_query_grid_for_tile(tile.halo_min_xyz, tile.halo_max_xyz, args.voxel_xy, args.voxel_z)
#     meta = {
#         "tile_id": tile.tile_id,
#         "core_min_xyz": list(tile.core_min_xyz),
#         "core_max_xyz": list(tile.core_max_xyz),
#         "halo_min_xyz": list(tile.halo_min_xyz),
#         "halo_max_xyz": list(tile.halo_max_xyz),
#         "voxel_xy": float(args.voxel_xy),
#         "voxel_z": float(args.voxel_z),
#         "shape_zyx": list(map(int, shape_zyx)),
#     }
#     with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
#         json.dump(meta, f, indent=2)

#     # points tensors
#     pts_xyz = df_halo[["x", "y", "z"]].to_numpy(np.float32)
#     pts_gene = onehot_from_genes(df_halo["gene"], genes)
#     pts_cnt_feat = make_count_feat(np.ones((pts_xyz.shape[0],), np.float32))
#     pts_cnt_feat = (pts_cnt_feat / (float(np.mean(pts_cnt_feat)) + 1e-6)).astype(np.float32)

#     pts_xyz_t = torch.from_numpy(pts_xyz).to(device).float()
#     pts_gene_t = torch.from_numpy(pts_gene).to(device).float()
#     pts_cnt_t = torch.from_numpy(pts_cnt_feat).to(device).float()

#     V = q_xyz_all.shape[0]
#     fg_prob_all = np.zeros((V,), np.float32)
#     cen_prob_all = np.zeros((V,), np.float32)
#     off_all = np.zeros((V, 3), np.float32)

#     model.eval()
#     with torch.no_grad():
#         with autocast(enabled=amp_enabled):
#             pts_emb = model.forward_points(pts_xyz_t, pts_gene_t, pts_cnt_t)
#             bs = int(args.eval_chunk)
#             for s in range(0, V, bs):
#                 e = min(V, s + bs)
#                 q_xyz = torch.from_numpy(q_xyz_all[s:e]).to(device).float()
#                 idx, valid = knn_indices_radius(q_xyz, pts_xyz_t, args.knn_k, args.knn_r)
#                 rel, neigh_emb, neigh_cnt, valid = gather_knn(pts_xyz_t, pts_emb, pts_cnt_t, q_xyz, idx, valid)
#                 occ_logit, cen_logit, off = model.field(rel, neigh_emb, neigh_cnt, valid_mask=valid)
#                 fg_prob_all[s:e] = torch.sigmoid(occ_logit).squeeze(-1).float().cpu().numpy()
#                 cen_prob_all[s:e] = torch.sigmoid(cen_logit).squeeze(-1).float().cpu().numpy()
#                 off_all[s:e] = off.float().cpu().numpy()

#     Z, Y, X = shape_zyx
#     fg_vol = fg_prob_all.reshape(Z, Y, X).astype(np.float32)
#     cen_vol = cen_prob_all.reshape(Z, Y, X).astype(np.float32)
#     off_vol = off_all.reshape(Z, Y, X, 3).astype(np.float32)

#     inst_halo, seeds_xyz = decode_instances_by_offset_to_seeds(
#         fg_vol, cen_vol, off_vol,
#         fg_thr=args.decode_fg_thr,
#         center_thr=args.center_thr,
#         seed_min_dist_xy=args.seed_min_dist_xy,
#         seed_min_dist_z=args.seed_min_dist_z,
#         max_centers=args.max_centers,
#         assign_max_dist=args.decode_assign_max_dist,
#         min_instance_voxels=args.decode_min_instance_voxels,
#     )

#     np.save(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy"), inst_halo.astype(np.int32))
#     np.save(os.path.join(out_dir, "seeds_xyz_halo.npy"), seeds_xyz.astype(np.float32))

#     # core-owned transcript assignments
#     df_core = filter_core_df(df_halo, tile)
#     labs = assign_transcripts_core_owner(df_core, meta, inst_halo)
#     out_assign = df_core.copy()
#     out_assign["tile_id"] = int(tile.tile_id)
#     out_assign["tile_local_cell"] = labs.astype(np.int32)
#     out_assign.to_parquet(os.path.join(out_dir, "transcript_assignments_core.parquet"), index=False)

#     zsl, ysl, xsl = mask_core_region_in_halo_grid(meta)
#     with open(os.path.join(out_dir, "core_slices.json"), "w") as f:
#         json.dump({"z": [zsl.start, zsl.stop], "y": [ysl.start, ysl.stop], "x": [xsl.start, xsl.stop]}, f, indent=2)

#     print(f"Tile {tile.tile_id} done. Halo transcripts={len(df_halo)} core transcripts={len(df_core)}")


# if __name__ == "__main__":
#     main()











from __future__ import annotations
import os, json, glob, time, argparse
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast

from cellseg_core import (
    TileSpec,
    load_ckpt,
    build_query_grid_for_tile,
    onehot_from_genes,
    make_count_feat,
    ExactKNNRadiusIndex,
    gather_knn,
    decode_instances_by_offset_to_seeds,
    mask_core_region_in_halo_grid,
    assign_transcripts_core_owner,
)


def load_tile(tiles_json: str, tile_id: int) -> tuple[TileSpec, dict]:
    with open(tiles_json, "r") as f:
        obj = json.load(f)
    t = obj["tiles"][int(tile_id)]
    tile = TileSpec(
        tile_id=int(t["tile_id"]),
        core_min_xyz=tuple(map(float, t["core_min_xyz"])),
        core_max_xyz=tuple(map(float, t["core_max_xyz"])),
        halo_min_xyz=tuple(map(float, t["halo_min_xyz"])),
        halo_max_xyz=tuple(map(float, t["halo_max_xyz"])),
    )
    return tile, obj


def read_halo_df(
    csv_path: str,
    tile: TileSpec,
    x_col: str,
    y_col: str,
    z_col: str,
    gene_col: str,
    chunksize: int = 2_000_000,
    skip_blank: bool = True,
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
    return pd.concat(parts, ignore_index=True)


def load_cached_halo_df(cache_dir: str, tile_id: int) -> pd.DataFrame:
    base = os.path.join(cache_dir, f"tile_{tile_id:06d}.parquet")
    parts = []
    if os.path.exists(base):
        parts.append(pd.read_parquet(base))
    for p in sorted(glob.glob(os.path.join(cache_dir, f"tile_{tile_id:06d}_part_*.parquet"))):
        parts.append(pd.read_parquet(p))
    if not parts:
        return pd.DataFrame({"x": [], "y": [], "z": [], "gene": []})
    out = pd.concat(parts, ignore_index=True)
    for col in ["x", "y", "z"]:
        out[col] = out[col].astype(np.float32)
    return out


def maybe_read_halo_df(
    cache_dir: Optional[str],
    csv_path: str,
    tile: TileSpec,
    x_col: str,
    y_col: str,
    z_col: str,
    gene_col: str,
    chunksize: int,
    skip_blank: bool,
) -> pd.DataFrame:
    if cache_dir:
        df = load_cached_halo_df(cache_dir, tile.tile_id)
        if len(df) > 0:
            return df
        print(f"[warn] cache miss for tile {tile.tile_id}, falling back to CSV")
    return read_halo_df(csv_path, tile, x_col, y_col, z_col, gene_col, chunksize, skip_blank)


def filter_core_df(df_halo: pd.DataFrame, tile: TileSpec) -> pd.DataFrame:
    cx0, cy0, cz0 = tile.core_min_xyz
    cx1, cy1, cz1 = tile.core_max_xyz
    x = df_halo["x"].to_numpy(np.float32, copy=False)
    y = df_halo["y"].to_numpy(np.float32, copy=False)
    z = df_halo["z"].to_numpy(np.float32, copy=False)
    m = (x >= cx0) & (x <= cx1) & (y >= cy0) & (y <= cy1) & (z >= cz0) & (z <= cz1)
    return df_halo.loc[m].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_json", required=True)
    ap.add_argument("--tile_id", type=int, required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")
    ap.set_defaults(amp=True)

    ap.add_argument("--voxel_xy", type=float, default=1.0)
    ap.add_argument("--voxel_z", type=float, default=1.0)

    ap.add_argument("--knn_k", type=int, default=16)
    ap.add_argument("--knn_r", type=float, default=8.0)
    ap.add_argument("--eval_chunk", type=int, default=16384)

    ap.add_argument("--decode_fg_thr", type=float, default=0.65)
    ap.add_argument("--center_thr", type=float, default=0.15)
    ap.add_argument("--seed_min_dist_xy", type=int, default=5) # suggested standard = 5 if tissue is very dense reduce it to 3-4 otherwise increase it to 6-7 is very sparse
    ap.add_argument("--seed_min_dist_z", type=int, default=1)
    ap.add_argument("--max_centers", type=int, default=10000)
    ap.add_argument("--decode_assign_max_dist", type=float, default=8.0)
    ap.add_argument("--decode_min_instance_voxels", type=int, default=20)

    ap.add_argument("--csv_chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true")
    ap.set_defaults(skip_blank=True)

    ap.add_argument("--cache_dir", default="", help="Optional directory with cached per-tile halo parquet files.")
    ap.add_argument("--timing_json", default="", help="Optional path to save stage timings as JSON.")

    args = ap.parse_args()

    t0 = time.perf_counter()
    tile, obj = load_tile(args.tiles_json, args.tile_id)
    csv_path = obj["in_csv"]
    x_col, y_col, z_col, gene_col = obj["x_col"], obj["y_col"], obj["z_col"], obj["gene_col"]

    out_dir = os.path.join(args.out_root, f"tile_{tile.tile_id:06d}")
    os.makedirs(out_dir, exist_ok=True)

    model, genes, _cfg = load_ckpt(args.ckpt, device=args.device)
    device = torch.device(args.device)
    amp_enabled = bool(args.amp) and device.type == "cuda"

    t1 = time.perf_counter()
    df_halo = maybe_read_halo_df(
        args.cache_dir or None,
        csv_path,
        tile,
        x_col,
        y_col,
        z_col,
        gene_col,
        args.csv_chunksize,
        args.skip_blank,
    )
    t2 = time.perf_counter()

    if len(df_halo) == 0:
        with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
            json.dump({"tile_id": tile.tile_id, "empty": True}, f)
        print(f"Tile {tile.tile_id}: no transcripts in halo.")
        return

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
    with open(os.path.join(out_dir, "tile_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t3 = time.perf_counter()
    pts_xyz = df_halo[["x", "y", "z"]].to_numpy(np.float32, copy=False)
    pts_gene = onehot_from_genes(df_halo["gene"], genes)
    pts_cnt_feat = make_count_feat(np.ones((pts_xyz.shape[0],), np.float32))
    pts_cnt_feat = (pts_cnt_feat / (float(np.mean(pts_cnt_feat)) + 1e-6)).astype(np.float32)

    pts_xyz_t = torch.from_numpy(pts_xyz).to(device).float()
    pts_gene_t = torch.from_numpy(pts_gene).to(device).float()
    pts_cnt_t = torch.from_numpy(pts_cnt_feat).to(device).float()
    knn_index = ExactKNNRadiusIndex(pts_xyz)
    t4 = time.perf_counter()

    V = q_xyz_all.shape[0]
    fg_prob_all = np.zeros((V,), np.float32)
    cen_prob_all = np.zeros((V,), np.float32)
    off_all = np.zeros((V, 3), np.float32)

    model.eval()
    with torch.no_grad():
        with autocast(enabled=amp_enabled):
            pts_emb = model.forward_points(pts_xyz_t, pts_gene_t, pts_cnt_t)
            bs = int(args.eval_chunk)
            for s in range(0, V, bs):
                e = min(V, s + bs)
                q_xyz = torch.from_numpy(q_xyz_all[s:e]).to(device).float()
                idx, valid = knn_index.query_torch(q_xyz, args.knn_k, args.knn_r)
                rel, neigh_emb, neigh_cnt, valid = gather_knn(pts_xyz_t, pts_emb, pts_cnt_t, q_xyz, idx, valid)
                occ_logit, cen_logit, off = model.field(rel, neigh_emb, neigh_cnt, valid_mask=valid)
                fg_prob_all[s:e] = torch.sigmoid(occ_logit).squeeze(-1).float().cpu().numpy()
                cen_prob_all[s:e] = torch.sigmoid(cen_logit).squeeze(-1).float().cpu().numpy()
                off_all[s:e] = off.float().cpu().numpy()
    t5 = time.perf_counter()

    Z, Y, X = shape_zyx
    fg_vol = fg_prob_all.reshape(Z, Y, X).astype(np.float32)
    cen_vol = cen_prob_all.reshape(Z, Y, X).astype(np.float32)
    off_vol = off_all.reshape(Z, Y, X, 3).astype(np.float32)

    inst_halo, seeds_xyz = decode_instances_by_offset_to_seeds(
        fg_vol,
        cen_vol,
        off_vol,
        fg_thr=args.decode_fg_thr,
        center_thr=args.center_thr,
        seed_min_dist_xy=args.seed_min_dist_xy,
        seed_min_dist_z=args.seed_min_dist_z,
        max_centers=args.max_centers,
        assign_max_dist=args.decode_assign_max_dist,
        min_instance_voxels=args.decode_min_instance_voxels,
    )
    t6 = time.perf_counter()

    np.save(os.path.join(out_dir, "pred_fg_prob_zyx_halo.npy"), fg_vol)
    np.save(os.path.join(out_dir, "pred_center_prob_zyx_halo.npy"), cen_vol)
    np.save(os.path.join(out_dir, "pred_offsets_zyx_halo.npy"), off_vol)
    np.save(os.path.join(out_dir, "pred_instance_labels_zyx_halo.npy"), inst_halo.astype(np.int32))
    np.save(os.path.join(out_dir, "seeds_xyz_halo.npy"), seeds_xyz.astype(np.float32))

    df_core = filter_core_df(df_halo, tile)
    labs = assign_transcripts_core_owner(df_core, meta, inst_halo)
    out_assign = df_core.copy()
    out_assign["tile_id"] = int(tile.tile_id)
    out_assign["tile_local_cell"] = labs.astype(np.int32)
    out_assign.to_parquet(os.path.join(out_dir, "transcript_assignments_core.parquet"), index=False)

    zsl, ysl, xsl = mask_core_region_in_halo_grid(meta)
    with open(os.path.join(out_dir, "core_slices.json"), "w") as f:
        json.dump({"z": [zsl.start, zsl.stop], "y": [ysl.start, ysl.stop], "x": [xsl.start, xsl.stop]}, f, indent=2)

    timings = {
        "load_model_sec": t1 - t0,
        "load_halo_sec": t2 - t1,
        "build_grid_sec": t3 - t2,
        "prep_points_and_index_sec": t4 - t3,
        "dense_forward_sec": t5 - t4,
        "decode_sec": t6 - t5,
        "total_sec": t6 - t0,
        "n_halo_transcripts": int(len(df_halo)),
        "n_core_transcripts": int(len(df_core)),
        "n_query_voxels": int(V),
        "n_cells": int((np.unique(inst_halo) > 0).sum()),
        "eval_chunk": int(args.eval_chunk),
        "used_cache": bool(args.cache_dir),
    }
    if args.timing_json:
        with open(args.timing_json, "w") as f:
            json.dump(timings, f, indent=2)

    print(
        f"Tile {tile.tile_id} done. "
        f"Halo transcripts={len(df_halo)} core transcripts={len(df_core)} "
        f"query_voxels={V} cells={(np.unique(inst_halo) > 0).sum()} "
        f"time={timings['total_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
