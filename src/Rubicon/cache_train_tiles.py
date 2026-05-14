#!/usr/bin/env python3
# cache_train_tiles.py
from __future__ import annotations
import os, json, argparse, math
import numpy as np
import pandas as pd


def load_tiles(tiles_json: str):
    obj = json.load(open(tiles_json))
    tiles = obj["tiles"]
    x_col, y_col, z_col, gene_col = obj["x_col"], obj["y_col"], obj["z_col"], obj["gene_col"]
    in_csv = obj["in_csv"]
    tile_xy = float(obj["tile_xy"])
    halo_xy = float(obj["halo_xy"])
    halo_z  = float(obj["halo_z"])
    return obj, tiles, in_csv, (x_col, y_col, z_col, gene_col), tile_xy, halo_xy, halo_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--train_tiles", type=int, default=64, help="How many tiles to cache.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true"); ap.set_defaults(skip_blank=True)
    ap.add_argument("--max_rows", type=int, default=0, help="Debug: stop after this many kept rows (0=all).")
    args = ap.parse_args()

    obj, tiles, in_csv, (x_col, y_col, z_col, gene_col), tile_xy, halo_xy, halo_z = load_tiles(args.tiles_json)

    os.makedirs(args.out_dir, exist_ok=True)

    # Choose a training tile subset (fixed pool)
    rng = np.random.default_rng(args.seed)
    n_tiles_total = len(tiles)
    n_pick = min(int(args.train_tiles), n_tiles_total)
    pick = rng.choice(n_tiles_total, size=n_pick, replace=False)
    pick = np.sort(pick)

    # Extract halo bounds for picked tiles
    picked_tiles = [tiles[i] for i in pick.tolist()]
    tile_ids = np.array([int(t["tile_id"]) for t in picked_tiles], dtype=np.int32)

    hx0 = np.array([float(t["halo_min_xyz"][0]) for t in picked_tiles], dtype=np.float32)
    hy0 = np.array([float(t["halo_min_xyz"][1]) for t in picked_tiles], dtype=np.float32)
    hz0 = np.array([float(t["halo_min_xyz"][2]) for t in picked_tiles], dtype=np.float32)
    hx1 = np.array([float(t["halo_max_xyz"][0]) for t in picked_tiles], dtype=np.float32)
    hy1 = np.array([float(t["halo_max_xyz"][1]) for t in picked_tiles], dtype=np.float32)
    hz1 = np.array([float(t["halo_max_xyz"][2]) for t in picked_tiles], dtype=np.float32)

    # Write a manifest so training can find which tiles were cached
    manifest = {
        "tiles_json": os.path.abspath(args.tiles_json),
        "in_csv": in_csv,
        "x_col": x_col, "y_col": y_col, "z_col": z_col, "gene_col": gene_col,
        "cached_tile_ids": tile_ids.tolist(),
    }
    json.dump(manifest, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=2)

    # We'll accumulate per-tile small buffers and flush periodically
    buffers: dict[int, list[pd.DataFrame]] = {int(tid): [] for tid in tile_ids.tolist()}
    kept_total = 0

    usecols = [x_col, y_col, z_col, gene_col]
    dtypes = {x_col: "float32", y_col: "float32", z_col: "float32", gene_col: "category"}

    print(f"Caching {n_pick} tiles into: {args.out_dir}")
    print(f"Reading CSV once: {in_csv}")

    for ci, chunk in enumerate(pd.read_csv(in_csv, usecols=usecols, dtype=dtypes, chunksize=args.chunksize)):
        if len(chunk) == 0:
            continue
        if args.skip_blank:
            chunk = chunk[~chunk[gene_col].astype(str).str.startswith("Blank", na=False)]
            if len(chunk) == 0:
                continue

        x = chunk[x_col].to_numpy(np.float32, copy=False)
        y = chunk[y_col].to_numpy(np.float32, copy=False)
        z = chunk[z_col].to_numpy(np.float32, copy=False)

        # For each picked tile, filter this chunk by halo bounds (vectorized over points)
        # n_pick is small (64/128), so this is OK and still only ONE CSV pass.
        for j, tid in enumerate(tile_ids.tolist()):
            m = (x >= hx0[j]) & (x <= hx1[j]) & (y >= hy0[j]) & (y <= hy1[j]) & (z >= hz0[j]) & (z <= hz1[j])
            if not np.any(m):
                continue
            sub = chunk.loc[m, [x_col, y_col, z_col, gene_col]].copy()
            sub = sub.rename(columns={x_col: "x", y_col: "y", z_col: "z", gene_col: "gene"})
            buffers[int(tid)].append(sub)
            kept_total += int(len(sub))

        # Flush every few chunks to avoid RAM growth
        if (ci + 1) % 5 == 0:
            for tid, parts in buffers.items():
                if not parts:
                    continue
                df_out = pd.concat(parts, ignore_index=True)
                outp = os.path.join(args.out_dir, f"tile_{tid:06d}.parquet")
                if os.path.exists(outp):
                    # append by reading+concat is expensive; instead write chunked “parts”
                    # easiest robust approach: write partitioned files
                    partp = os.path.join(args.out_dir, f"tile_{tid:06d}_part_{ci:06d}.parquet")
                    df_out.to_parquet(partp, index=False)
                else:
                    df_out.to_parquet(outp, index=False)
                buffers[tid] = []
            print(f"[chunk {ci+1}] kept_rows_so_far={kept_total}", flush=True)

        if args.max_rows > 0 and kept_total >= int(args.max_rows):
            break

    # Final flush
    for tid, parts in buffers.items():
        if not parts:
            continue
        df_out = pd.concat(parts, ignore_index=True)
        partp = os.path.join(args.out_dir, f"tile_{tid:06d}_part_final.parquet")
        df_out.to_parquet(partp, index=False)

    print("Done caching. kept_rows_total=", kept_total)
    print("Manifest:", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()
