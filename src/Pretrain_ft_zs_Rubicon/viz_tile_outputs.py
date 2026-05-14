#!/usr/bin/env python3
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def load_optional(tile_dir: str, name: str):
    p = os.path.join(tile_dir, name)
    if not os.path.exists(p):
        return None
    try:
        return np.load(p)
    except Exception:
        return None


def filter_instances_by_global_keep(
    inst_zyx: np.ndarray,
    tile_id: int,
    mapping_parquet: str,
    keep_ids_npy: str,
) -> np.ndarray:
    keep = set(np.load(keep_ids_npy).astype(np.int64).tolist())

    mp = pd.read_parquet(mapping_parquet, columns=["tile_id", "tile_local_cell", "global_cell_id"])
    mp = mp[mp["tile_id"].astype(np.int64) == int(tile_id)].copy()
    if len(mp) == 0:
        # no mapping => return empty
        return np.zeros_like(inst_zyx, dtype=np.int32)

    # build local -> global dict
    local = mp["tile_local_cell"].to_numpy(np.int64)
    glob  = mp["global_cell_id"].to_numpy(np.int64)

    # local id 0 is background
    local_to_global = dict(zip(local.tolist(), glob.tolist()))

    # ids present in this tile
    ids = np.unique(inst_zyx).astype(np.int64)
    ids = ids[ids > 0]

    # decide which local ids to drop
    drop_local = []
    for lid in ids.tolist():
        gid = local_to_global.get(int(lid), 0)
        if gid <= 0 or gid not in keep:
            drop_local.append(int(lid))

    if not drop_local:
        return inst_zyx.astype(np.int32, copy=False)

    out = inst_zyx.copy().astype(np.int32)
    # drop in-place
    for lid in drop_local:
        out[out == lid] = 0
    return out


def write_debug_pdf(tile_dir: str, out_pdf: str, inst: np.ndarray, max_slices: int = 64):
    fg   = load_optional(tile_dir, "pred_fg_prob_zyx_halo.npy")
    cen  = load_optional(tile_dir, "pred_center_prob_zyx_halo.npy")
    dens = load_optional(tile_dir, "dens_vol_zyx_halo.npy")

    Z, Y, X = inst.shape
    if dens is None: dens = np.zeros((Z, Y, X), np.float32)
    if fg   is None: fg   = np.zeros((Z, Y, X), np.float32)
    if cen  is None: cen  = np.zeros((Z, Y, X), np.float32)

    dens_max = float(dens.max())
    dens_disp = dens / (dens_max + 1e-8) if dens_max > 0 else dens

    if Z <= max_slices:
        zs = list(range(Z))
    else:
        zs = np.linspace(0, Z - 1, max_slices).astype(int).tolist()

    with PdfPages(out_pdf) as pdf:
        for z in zs:
            ids = np.unique(inst[z])
            n_ids = int((ids > 0).sum())

            fig, axes = plt.subplots(1, 4, figsize=(18, 5))
            axes[0].imshow(dens_disp[z], cmap="gray", vmin=0, vmax=1)
            axes[0].set_title(f"Density z={z}")
            axes[0].axis("off")

            axes[1].imshow(cen[z], cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("Center prob")
            axes[1].axis("off")

            axes[2].imshow(fg[z], cmap="gray", vmin=0, vmax=1)
            axes[2].set_title("FG prob")
            axes[2].axis("off")

            axes[3].imshow(inst[z] % 256, cmap="tab20")
            axes[3].set_title(f"Instances (filtered, ids={n_ids})")
            axes[3].axis("off")

            fig.suptitle(f"Tile debug: {os.path.basename(tile_dir)}", fontsize=14)
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            pdf.savefig(fig)
            plt.close(fig)

    print("Wrote:", out_pdf)


def write_3d_surface_pdf(tile_dir: str, out_pdf: str, inst: np.ndarray, max_cells: int = 800, seed: int = 0, alpha: float = 0.6):
    Z, Y, X = inst.shape
    ids = np.unique(inst)
    ids = ids[ids > 0].astype(np.int32)

    rng = np.random.default_rng(int(seed))
    if ids.size > max_cells:
        ids = np.sort(rng.choice(ids, size=int(max_cells), replace=False))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    if ids.size == 0:
        ax.set_title("No instances found (after filtering)", fontsize=14)
    else:
        objs = ndi.find_objects(inst)
        drawn = 0
        for cid in ids.tolist():
            if cid <= 0 or cid > len(objs) or objs[cid - 1] is None:
                continue
            sl = objs[cid - 1]
            z0, z1 = sl[0].start, sl[0].stop
            y0, y1 = sl[1].start, sl[1].stop
            x0, x1 = sl[2].start, sl[2].stop

            z0 = max(0, z0 - 1); z1 = min(Z, z1 + 1)
            y0 = max(0, y0 - 1); y1 = min(Y, y1 + 1)
            x0 = max(0, x0 - 1); x1 = min(X, x1 + 1)

            crop = (inst[z0:z1, y0:y1, x0:x1] == cid).astype(np.uint8)
            if crop.sum() < 10:
                continue
            try:
                verts, faces, _, _ = marching_cubes(crop, level=0.5)
            except Exception:
                continue

            verts[:, 0] += z0
            verts[:, 1] += y0
            verts[:, 2] += x0
            tris = verts[faces][:, :, [2, 1, 0]]

            mesh = Poly3DCollection(tris, alpha=float(alpha))
            c_rng = np.random.default_rng(int(seed) + 1000003 * int(cid))
            mesh.set_facecolor(tuple(c_rng.uniform(0.2, 0.9, size=3)))
            mesh.set_edgecolor("none")
            ax.add_collection3d(mesh)
            drawn += 1

        ax.set_title(f"Tile 3D surfaces (filtered, showing {drawn})", fontsize=14)

    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z)
    ax.set_xlabel("X (voxels)"); ax.set_ylabel("Y (voxels)"); ax.set_zlabel("Z (voxels)")
    ax.set_box_aspect((X, Y, max(Z, 1)))
    ax.view_init(elev=20, azim=-45)

    plt.tight_layout()
    plt.savefig(out_pdf, dpi=150)
    plt.close(fig)
    print("Wrote:", out_pdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_root", required=True)
    ap.add_argument("--tile_id", type=int, required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--mapping_parquet", required=True, help="output/tile_local_to_global.parquet")
    ap.add_argument("--keep_ids_npy", required=True, help="output/keep_global_cell_ids.npy")

    ap.add_argument("--max_slices", type=int, default=64)
    ap.add_argument("--max_cells", type=int, default=800)
    args = ap.parse_args()

    tile_dir = os.path.join(args.tiles_root, f"tile_{args.tile_id:06d}")
    if not os.path.isdir(tile_dir):
        raise FileNotFoundError(tile_dir)

    inst = np.load(os.path.join(tile_dir, "pred_instance_labels_zyx_halo.npy")).astype(np.int32)
    inst_f = filter_instances_by_global_keep(
        inst, tile_id=int(args.tile_id),
        mapping_parquet=args.mapping_parquet,
        keep_ids_npy=args.keep_ids_npy
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_debug = os.path.join(args.out_dir, f"tile_{args.tile_id:06d}_debug_filtered.pdf")
    out_3d = os.path.join(args.out_dir, f"tile_{args.tile_id:06d}_surface_filtered.pdf")

    write_debug_pdf(tile_dir, out_debug, inst_f, max_slices=int(args.max_slices))
    write_3d_surface_pdf(tile_dir, out_3d, inst_f, max_cells=int(args.max_cells))


if __name__ == "__main__":
    main()