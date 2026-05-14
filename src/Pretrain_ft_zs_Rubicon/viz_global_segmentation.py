#!/usr/bin/env python3
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def hash_colors(ids: np.ndarray) -> np.ndarray:
    """
    Deterministic pseudo-random color index per cell id.
    Returns float in [0,1] for colormap.
    """
    x = ids.astype(np.uint64)
    x = (x ^ (x >> 33)) * np.uint64(0xff51afd7ed558ccd)
    x = (x ^ (x >> 33)) * np.uint64(0xc4ceb9fe1a85ec53)
    x = x ^ (x >> 33)
    return (x % np.uint64(1024)).astype(np.float32) / 1024.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_parquet", required=True)
    ap.add_argument("--out_png", required=True)
    ap.add_argument("--max_points", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)

    # optional: visualize a single z slice (exact match) or a z range
    ap.add_argument("--z_eq", type=float, default=None)
    ap.add_argument("--z_min", type=float, default=None)
    ap.add_argument("--z_max", type=float, default=None)

    # show/hide background zeros (unassigned)
    ap.add_argument("--include_unassigned", action="store_true")
    ap.set_defaults(include_unassigned=False)

    # rendering controls
    ap.add_argument("--point_size", type=float, default=0.15)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--dpi", type=int, default=250)

    args = ap.parse_args()

    cols = ["x", "y", "z", "global_cell_id"]
    df = pd.read_parquet(args.in_parquet, columns=cols)

    if not args.include_unassigned:
        df = df[df["global_cell_id"].astype("int64") > 0]

    if args.z_eq is not None:
        df = df[df["z"].astype(np.float32) == np.float32(args.z_eq)]
    else:
        if args.z_min is not None:
            df = df[df["z"].astype(np.float32) >= np.float32(args.z_min)]
        if args.z_max is not None:
            df = df[df["z"].astype(np.float32) <= np.float32(args.z_max)]

    n = len(df)
    if n == 0:
        raise RuntimeError("No points left after filtering (z / unassigned).")

    rng = np.random.default_rng(int(args.seed))
    if n > int(args.max_points):
        take = rng.choice(n, size=int(args.max_points), replace=False)
        df = df.iloc[take].copy()

    x = df["x"].to_numpy(np.float32, copy=False)
    y = df["y"].to_numpy(np.float32, copy=False)
    gid = df["global_cell_id"].to_numpy(np.int64, copy=False)

    c = hash_colors(gid)

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111)

    # Rasterize scatter so it's fast even with millions of points
    sc = ax.scatter(
        x, y,
        c=c,
        s=float(args.point_size),
        cmap="hsv",
        marker=".",
        linewidths=0,
        alpha=float(args.alpha),
        rasterized=True,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("global_x")
    ax.set_ylabel("global_y")
    ax.set_title(f"Global segmentation (sampled n={len(df):,})")

    plt.tight_layout()
    plt.savefig(args.out_png, dpi=int(args.dpi))
    plt.close(fig)

    print("Wrote:", args.out_png)


if __name__ == "__main__":
    main()
