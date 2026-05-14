#!/usr/bin/env python3
from __future__ import annotations
import os, json, argparse
import numpy as np
import pandas as pd


def load_tiles(tiles_json: str):
    obj = json.load(open(tiles_json))
    tiles = obj["tiles"]
    x_col, y_col, z_col, gene_col = obj["x_col"], obj["y_col"], obj["z_col"], obj["gene_col"]
    in_csv = obj["in_csv"]
    return obj, tiles, in_csv, (x_col, y_col, z_col, gene_col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tile_ids", default="", help="Comma-separated tile ids to cache. Empty = cache all tiles.")
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true")
    ap.set_defaults(skip_blank=True)
    ap.add_argument("--max_rows", type=int, default=0)
    args = ap.parse_args()

    obj, tiles, in_csv, (x_col, y_col, z_col, gene_col) = load_tiles(args.tiles_json)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.tile_ids.strip():
        keep = {int(x) for x in args.tile_ids.split(",") if x.strip()}
        tiles = [t for t in tiles if int(t["tile_id"]) in keep]

    tile_ids = np.array([int(t["tile_id"]) for t in tiles], dtype=np.int32)
    hx0 = np.array([float(t["halo_min_xyz"][0]) for t in tiles], dtype=np.float32)
    hy0 = np.array([float(t["halo_min_xyz"][1]) for t in tiles], dtype=np.float32)
    hz0 = np.array([float(t["halo_min_xyz"][2]) for t in tiles], dtype=np.float32)
    hx1 = np.array([float(t["halo_max_xyz"][0]) for t in tiles], dtype=np.float32)
    hy1 = np.array([float(t["halo_max_xyz"][1]) for t in tiles], dtype=np.float32)
    hz1 = np.array([float(t["halo_max_xyz"][2]) for t in tiles], dtype=np.float32)

    manifest = {
        "tiles_json": os.path.abspath(args.tiles_json),
        "in_csv": in_csv,
        "x_col": x_col,
        "y_col": y_col,
        "z_col": z_col,
        "gene_col": gene_col,
        "cached_tile_ids": tile_ids.tolist(),
    }
    json.dump(manifest, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=2)

    buffers: dict[int, list[pd.DataFrame]] = {int(tid): [] for tid in tile_ids.tolist()}
    kept_total = 0

    usecols = [x_col, y_col, z_col, gene_col]
    dtypes = {x_col: "float32", y_col: "float32", z_col: "float32", gene_col: "category"}

    print(f"Caching {len(tile_ids)} tiles into: {args.out_dir}")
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

        for j, tid in enumerate(tile_ids.tolist()):
            m = (x >= hx0[j]) & (x <= hx1[j]) & (y >= hy0[j]) & (y <= hy1[j]) & (z >= hz0[j]) & (z <= hz1[j])
            if not np.any(m):
                continue
            sub = chunk.loc[m, [x_col, y_col, z_col, gene_col]].copy()
            sub = sub.rename(columns={x_col: "x", y_col: "y", z_col: "z", gene_col: "gene"})
            buffers[int(tid)].append(sub)
            kept_total += int(len(sub))

        if (ci + 1) % 5 == 0:
            for tid, parts in buffers.items():
                if not parts:
                    continue
                df_out = pd.concat(parts, ignore_index=True)
                outp = os.path.join(args.out_dir, f"tile_{tid:06d}.parquet")
                if os.path.exists(outp):
                    partp = os.path.join(args.out_dir, f"tile_{tid:06d}_part_{ci:06d}.parquet")
                    df_out.to_parquet(partp, index=False)
                else:
                    df_out.to_parquet(outp, index=False)
                buffers[tid] = []
            print(f"[chunk {ci+1}] kept_rows_so_far={kept_total}", flush=True)

        if args.max_rows > 0 and kept_total >= int(args.max_rows):
            break

    for tid, parts in buffers.items():
        if not parts:
            continue
        df_out = pd.concat(parts, ignore_index=True)
        partp = os.path.join(args.out_dir, f"tile_{tid:06d}_part_final.parquet")
        df_out.to_parquet(partp, index=False)

    print(f"Done. kept_rows_total={kept_total}")


if __name__ == "__main__":
    main()
