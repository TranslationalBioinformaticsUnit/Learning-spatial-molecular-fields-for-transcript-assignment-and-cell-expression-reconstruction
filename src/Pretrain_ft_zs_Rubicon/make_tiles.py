#!/usr/bin/env python3
# make_tiles_v2.py  (FAST)
from __future__ import annotations

import os, json, argparse, math
import numpy as np
import pandas as pd


def read_bounds(csv_path: str, x_col: str, y_col: str, z_col: str, gene_col: str, chunksize: int, skip_blank: bool):
    mn = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    mx = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)

    usecols = [x_col, y_col, z_col, gene_col]
    dtypes = {x_col: "float32", y_col: "float32", z_col: "float32", gene_col: "category"}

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

        mn = np.minimum(mn, np.array([float(x.min()), float(y.min()), float(z.min())], dtype=np.float64))
        mx = np.maximum(mx, np.array([float(x.max()), float(y.max()), float(z.max())], dtype=np.float64))

    if not np.isfinite(mn).all():
        raise ValueError("Could not read bounds from CSV (maybe all rows filtered?).")
    return mn, mx


def build_tile_grid(mn, mx, tile_xy: float, z_min: float | None, z_max: float | None):
    x0, y0, z0 = map(float, mn)
    x1, y1, z1 = map(float, mx)
    if z_min is not None:
        z0 = max(z0, float(z_min))
    if z_max is not None:
        z1 = min(z1, float(z_max))

    nx = int(math.ceil((x1 - x0) / float(tile_xy)))
    ny = int(math.ceil((y1 - y0) / float(tile_xy)))

    # core bounds for each ix / iy (edges are clipped to x1/y1)
    core_x0 = (x0 + np.arange(nx, dtype=np.float64) * float(tile_xy))
    core_x1 = np.minimum(core_x0 + float(tile_xy), x1)

    core_y0 = (y0 + np.arange(ny, dtype=np.float64) * float(tile_xy))
    core_y1 = np.minimum(core_y0 + float(tile_xy), y1)

    return (x0, y0, z0, x1, y1, z1), nx, ny, core_x0, core_x1, core_y0, core_y1


def fast_halo_counts(
    csv_path: str,
    *,
    x_col: str, y_col: str, z_col: str, gene_col: str,
    chunksize: int,
    skip_blank: bool,
    grid_meta: tuple[float, float, float, float, float, float],
    nx: int, ny: int,
    core_x0: np.ndarray, core_x1: np.ndarray,
    core_y0: np.ndarray, core_y1: np.ndarray,
    tile_xy: float,
    halo_xy: float,
    halo_z: float,
):
    x0, y0, z0, x1, y1, z1 = grid_meta
    tile_xy = float(tile_xy)
    halo_xy = float(halo_xy)
    halo_z = float(halo_z)

    # z halo bounds are global (same for all tiles)
    hz0 = z0 - halo_z
    hz1 = z1 + halo_z

    # for each ix/iy precompute halo bounds
    halo_x0 = (core_x0 - halo_xy).astype(np.float32)
    halo_x1 = (core_x1 + halo_xy).astype(np.float32)
    halo_y0 = (core_y0 - halo_xy).astype(np.float32)
    halo_y1 = (core_y1 + halo_xy).astype(np.float32)

    counts = np.zeros((nx * ny,), dtype=np.int64)

    # how many neighbor tiles can a point belong to due to halo?
    # Usually halo_xy < tile_xy => reach=1 => at most 9 tiles (3x3) per point.
    reach = int(math.ceil(halo_xy / tile_xy))
    offsets = [(dx, dy) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]

    usecols = [x_col, y_col, z_col, gene_col]
    dtypes = {x_col: "float32", y_col: "float32", z_col: "float32", gene_col: "category"}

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

        # quick z filter once (shared by all tiles)
        mz = (z >= hz0) & (z <= hz1)
        if not np.any(mz):
            continue
        x = x[mz]; y = y[mz]; z = z[mz]

        # base tile indices by core grid (not halo)
        ix0 = np.floor((x.astype(np.float64) - x0) / tile_xy).astype(np.int32)
        iy0 = np.floor((y.astype(np.float64) - y0) / tile_xy).astype(np.int32)

        # clamp to grid range
        ix0 = np.clip(ix0, 0, nx - 1)
        iy0 = np.clip(iy0, 0, ny - 1)

        # for each neighbor offset, test halo inclusion and bincount tile_id
        for dx, dy in offsets:
            ix = ix0 + dx
            iy = iy0 + dy
            in_grid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            if not np.any(in_grid):
                continue

            ixg = ix[in_grid]
            iyg = iy[in_grid]
            xg = x[in_grid]
            yg = y[in_grid]
            zg = z[in_grid]

            # halo bounds lookup per point's candidate tile
            ok = (
                (xg >= halo_x0[ixg]) & (xg <= halo_x1[ixg]) &
                (yg >= halo_y0[iyg]) & (yg <= halo_y1[iyg]) &
                (zg >= hz0) & (zg <= hz1)
            )
            if not np.any(ok):
                continue

            tile_id = (iyg[ok].astype(np.int64) * nx + ixg[ok].astype(np.int64))
            bc = np.bincount(tile_id, minlength=nx * ny)
            counts += bc.astype(np.int64)

    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_json", required=True)

    ap.add_argument("--x_col", default="global_x")
    ap.add_argument("--y_col", default="global_y")
    ap.add_argument("--z_col", default="global_z")
    ap.add_argument("--gene_col", default="gene")

    ap.add_argument("--tile_xy", type=float, default=250.0)
    ap.add_argument("--halo_xy", type=float, default=60.0)
    ap.add_argument("--halo_z", type=float, default=2.0)

    ap.add_argument("--z_min", type=float, default=None)
    ap.add_argument("--z_max", type=float, default=None)

    ap.add_argument("--min_halo_transcripts", type=int, default=500)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    ap.add_argument("--skip_blank", action="store_true"); ap.set_defaults(skip_blank=True)

    args = ap.parse_args()

    mn, mx = read_bounds(args.in_csv, args.x_col, args.y_col, args.z_col, args.gene_col, args.chunksize, args.skip_blank)
    grid_meta, nx, ny, core_x0, core_x1, core_y0, core_y1 = build_tile_grid(mn, mx, args.tile_xy, args.z_min, args.z_max)

    total_tiles = nx * ny
    print(f"Initial tiles: {total_tiles} (before pruning empties)")

    counts = fast_halo_counts(
        args.in_csv,
        x_col=args.x_col, y_col=args.y_col, z_col=args.z_col, gene_col=args.gene_col,
        chunksize=args.chunksize,
        skip_blank=args.skip_blank,
        grid_meta=grid_meta,
        nx=nx, ny=ny,
        core_x0=core_x0, core_x1=core_x1,
        core_y0=core_y0, core_y1=core_y1,
        tile_xy=args.tile_xy,
        halo_xy=args.halo_xy,
        halo_z=args.halo_z,
    )

    keep = counts >= int(args.min_halo_transcripts)
    kept_ids = np.nonzero(keep)[0].astype(np.int64)
    print(f"Kept tiles: {kept_ids.size} (>= {args.min_halo_transcripts} transcripts in halo)")

    x0, y0, z0, x1, y1, z1 = grid_meta

    # Build tile list with NEW dense ids 0..N-1
    tiles = []
    for new_id, flat in enumerate(kept_ids.tolist()):
        iy = int(flat // nx)
        ix = int(flat % nx)

        cx0 = float(core_x0[ix]); cx1 = float(core_x1[ix])
        cy0 = float(core_y0[iy]); cy1 = float(core_y1[iy])

        core_min = [cx0, cy0, float(z0)]
        core_max = [cx1, cy1, float(z1)]
        halo_min = [cx0 - float(args.halo_xy), cy0 - float(args.halo_xy), float(z0) - float(args.halo_z)]
        halo_max = [cx1 + float(args.halo_xy), cy1 + float(args.halo_xy), float(z1) + float(args.halo_z)]

        tiles.append({
            "tile_id": int(new_id),
            "core_min_xyz": core_min,
            "core_max_xyz": core_max,
            "halo_min_xyz": halo_min,
            "halo_max_xyz": halo_max,
        })

    out = {
        "in_csv": os.path.abspath(args.in_csv),
        "x_col": args.x_col, "y_col": args.y_col, "z_col": args.z_col, "gene_col": args.gene_col,
        "tile_xy": float(args.tile_xy),
        "halo_xy": float(args.halo_xy),
        "halo_z": float(args.halo_z),
        "min_halo_transcripts": int(args.min_halo_transcripts),
        "grid": {"nx": int(nx), "ny": int(ny)},
        "tiles": tiles,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    print("Wrote:", os.path.abspath(args.out_json))


if __name__ == "__main__":
    main()
